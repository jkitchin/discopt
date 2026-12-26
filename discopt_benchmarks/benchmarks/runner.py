"""
discopt Benchmark Runner

Orchestrates benchmark execution across solvers and instances,
collects results, computes metrics, and generates reports.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from benchmarks.metrics import (
    DISCOPT_STATUS_MAP,
    BenchmarkResults,
    InstanceInfo,
    SolveResult,
    SolveStatus,
    time_fraction,
)


def _downsample_trajectory(points: list, max_points: int) -> list:
    """Downsample a bound trajectory to at most ``max_points`` entries.

    Preserves the first and last points and takes a uniform stride over the
    interior, so the time axis stays monotone and the endpoints (root bound,
    final bound) are always retained.
    """
    n = len(points)
    if max_points <= 0 or n <= max_points:
        return list(points)
    # Uniform indices across [0, n-1], inclusive of both endpoints.
    idx = sorted({round(i * (n - 1) / (max_points - 1)) for i in range(max_points)})
    return [points[i] for i in idx]


@dataclass
class SolverConfig:
    """Configuration for a solver executable."""

    name: str
    command: str
    solver_type: str  # "internal" (discopt) or "external"
    nl_interface: bool = False
    options: dict = None
    # Key into PREFLIGHT_PROBES: the instance this solver must solve correctly
    # before a run starts. "minlp" for the MINLP solvers; an LP/MILP-only solver
    # (HiGHS) declares ``preflight_probe = "milp"`` in its [solvers.*] table.
    preflight_probe: str = "minlp"
    # A command that builds ``command``, run at the root of the repository before the
    # probe, so a run measures the code of this checkout and not an older binary.
    build: list[str] | None = None

    def __post_init__(self):
        if self.options is None:
            self.options = {}
        if len(Path(self.command).parts) > 1:  # a bare name is looked up on PATH
            self.command = str(_REPO_ROOT / self.command)


class SolverUnavailableError(RuntimeError):
    """An external solver failed the preflight probe; the run must not start."""


@dataclass(frozen=True)
class PreflightProbe:
    """An instance every external solver must solve before a run starts."""

    nl_path: Path
    optimum: float
    why: str


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Both probes are larger than 10 variables AND 10 constraints, the cap of the
# AMPL-bundle demo licenses, so a demo-licensed binary refuses the probe rather
# than passing it and then refusing every real instance. Both optima are checked,
# so a binary that runs but cannot read the model (the GAMS ``.bar``-only BARON,
# which prints usage and exits rc=0) fails too.
PREFLIGHT_PROBES: dict[str, PreflightProbe] = {
    "minlp": PreflightProbe(
        nl_path=_REPO_ROOT / "python/tests/data/minlplib_nl/flay03m.nl",
        optimum=48.98979486,  # MINLPLib .solu
        why="MINLPLib flay03m: 26 vars, 24 cons, convex MINLP (exact for local Bonmin)",
    ),
    "milp": PreflightProbe(
        nl_path=_REPO_ROOT / "discopt_benchmarks/data/preflight/probe_milp.nl",
        optimum=16.0,  # brute force over all 120 assignments; see make_probe_milp.py
        why="5x5 assignment + 1 binding side row: 25 binaries, 11 rows",
    ),
}
PREFLIGHT_TIME_LIMIT = 30

# What the linear algebra under an external solver takes its number of threads from.
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _solver_env(solver: SolverConfig) -> dict[str, str]:
    """The environment to run ``solver`` in, with its ``threads`` option applied.

    Left alone, the Ipopt in SCIP starts a thread per CPU: ``flay02m`` took 1.11 s, and 0.23 s
    with one thread; 10.4 s with two other solves on the same four CPUs.
    """
    threads = solver.options.get("threads")
    limits = {} if threads is None else dict.fromkeys(_THREAD_VARIABLES, str(threads))
    return {**os.environ, **limits}


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    suite_name: str
    time_limit: int = 3600
    memory_limit_mb: int = 32768
    num_runs: int = 3
    solvers: list[SolverConfig] = None
    instance_filter: dict | None = None
    output_dir: Path = Path("reports")
    # Directory holding the .nl files for this panel. ``_find_nl_file`` has always
    # consulted ``config.data_dir``, but the field did not exist, so the lookup was
    # dead code and every run silently fell back to the 61-file in-repo corpus --
    # including ``--use-cache`` runs whose instances were selected from the ~1700-file
    # MINLPLib cache. A 150-instance MIQP panel then reported "12/150" for BOTH
    # solvers: not a result, a size-biased subset of whatever happened to be vendored.
    data_dir: Path | None = None
    # Opt-in bound-trajectory recording (cert:T0.2). Default OFF: attaching a
    # node_callback disables discopt's GP fast path (solver.py auto-GP probe),
    # which would change node_count on geometric-program instances — so the
    # default (and every bound-neutrality baseline) runs without it.
    record_trajectory: bool = False
    trajectory_max_points: int = 500

    def __post_init__(self):
        if self.solvers is None:
            self.solvers = []


class BenchmarkRunner:
    """
    Main benchmark orchestrator.

    Workflow:
    1. Load instance list from problem library
    2. For each solver × instance × run:
       a. Launch solver with time/memory limits
       b. Parse output into SolveResult
       c. Validate correctness against known optima
    3. Compute aggregate metrics
    4. Check phase gate criteria
    5. Generate report
    """

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results = BenchmarkResults(
            suite=config.suite_name,
            timestamp=datetime.now().isoformat(),
        )
        self._known_optima: dict[str, float] = {}

    def load_instances(self, instances: list[InstanceInfo]):
        """Load instance metadata and apply filters."""
        for inst in instances:
            if self._passes_filter(inst):
                self.results.instance_info[inst.name] = inst

    def load_known_optima(self, optima: dict[str, float]):
        """Load known best objectives for correctness validation."""
        self._known_optima = optima

    def _passes_filter(self, inst: InstanceInfo) -> bool:
        """Check if instance passes suite filters."""
        f = self.config.instance_filter or {}
        if "max_variables" in f and inst.num_variables > f["max_variables"]:
            return False
        if "max_constraints" in f and inst.num_constraints > f["max_constraints"]:
            return False
        if "max_instances" in f:
            # Handled externally by truncating list
            pass
        return not ("problem_class" in f and inst.problem_class != f["problem_class"])

    def run_all(self, parallel: bool = False, max_workers: int = 4):
        """Run all solvers on all instances."""
        instances = sorted(self.results.instance_info.keys())
        total = len(instances) * len(self.config.solvers) * self.config.num_runs
        completed = 0

        print(f"\n{'=' * 70}")
        print(f"discopt Benchmark: {self.config.suite_name}")
        print(
            f"Instances: {len(instances)} | Solvers: {len(self.config.solvers)} "
            f"| Runs: {self.config.num_runs} | Total: {total}"
        )
        print(f"Time limit: {self.config.time_limit}s | Memory: {self.config.memory_limit_mb}MB")
        print(f"{'=' * 70}\n")

        # Instance-major, solver-minor: every solver sees the same instance in the
        # same few seconds of wall clock. The old solver-major order ran all of
        # solver A, then all of solver B, so any drift in machine load between the
        # two windows was charged to the solver -- the exact confound CLAUDE.md §9
        # requires an interleaved control against. Ordering only; per-instance
        # results are unchanged.
        for instance_name in instances:
            for solver_config in self.config.solvers:
                run_times = []
                best_result = None

                for run_idx in range(self.config.num_runs):
                    result = self._run_single(solver_config, instance_name, run_idx)
                    run_times.append(result.wall_time)

                    # Keep the result from the median-time run
                    if (
                        best_result is None
                        or (result.is_solved and not best_result.is_solved)
                        or (
                            result.is_solved
                            and best_result.is_solved
                            and result.wall_time < best_result.wall_time
                        )
                    ):
                        best_result = result

                    completed += 1

                # Validate correctness
                if best_result.is_solved and instance_name in self._known_optima:
                    ref = self._known_optima[instance_name]
                    if best_result.objective is not None:
                        diff = abs(best_result.objective - ref)
                        if diff > 1e-4 + 1e-3 * abs(ref):
                            print(
                                f"  ⚠ INCORRECT: {instance_name} "
                                f"obj={best_result.objective:.6e} "
                                f"ref={ref:.6e}"
                            )

                # Check determinism
                if self.config.num_runs > 1 and all(t < float("inf") for t in run_times):
                    cv = _coefficient_of_variation(run_times)
                    if cv > 0.1:
                        print(
                            f"  ⚠ Non-deterministic: {instance_name} "
                            f"times={[f'{t:.1f}' for t in run_times]} "
                            f"CV={cv:.2f}"
                        )

                self.results.add_result(best_result)

                # Status icon
                if best_result.is_solved:
                    icon = "✓"
                elif best_result.is_feasible:
                    icon = "~"
                elif best_result.status == SolveStatus.ERROR:
                    icon = "!"
                else:
                    icon = "✗"

                if best_result.status == SolveStatus.ERROR:
                    time_str = "ERR"  # not "TL": an error is not a time limit
                elif best_result.wall_time < float("inf"):
                    time_str = f"{best_result.wall_time:.2f}s"
                else:
                    time_str = "TL"

                # Objective and gap info
                obj_str = ""
                if best_result.objective is not None:
                    obj_str = f"obj={best_result.objective:.4g}"
                gap_str = ""
                gap = best_result.relative_gap
                if gap is not None:
                    gap_str = f"gap={gap:.1%}"

                parts = [f"  {icon} {instance_name:30s} {solver_config.name:<10s}"]
                if obj_str:
                    parts.append(f"{obj_str:>16s}")
                if gap_str:
                    parts.append(f"{gap_str:>10s}")
                parts.append(f"{time_str:>10s}")
                parts.append(f"nodes={best_result.node_count:>6d}")
                parts.append(f"[{completed}/{total}]")
                print("  ".join(parts))

    def _run_single(
        self,
        solver: SolverConfig,
        instance: str,
        run_idx: int,
    ) -> SolveResult:
        """Run a single solver on a single instance."""
        if solver.solver_type == "internal":
            return self._run_discopt(solver, instance, run_idx)
        else:
            return self._run_external(solver, instance, run_idx)

    def _run_discopt(
        self,
        solver: SolverConfig,
        instance: str,
        run_idx: int,
    ) -> SolveResult:
        """
        Run discopt solver on a .nl instance.

        Uses the Python API directly, capturing layer profiling data.

        A daemon-thread watchdog joins with ``time_limit + grace`` so a
        single hung instance (e.g. a JAX while_loop that ignored the
        wall clock, see issue #80) cannot hold the whole sweep hostage.
        The aborted thread is left to drain in the background; the
        returned result reflects the time-limit verdict.
        """
        import threading

        start_time = time.monotonic()
        try:
            import discopt.modeling as dm

            # Resolve .nl file path
            nl_path = self._find_nl_file(instance)
            if nl_path is None:
                return SolveResult(
                    instance=instance,
                    solver=solver.name,
                    status=SolveStatus.ERROR,
                    wall_time=float("inf"),
                )

            model = dm.from_nl(nl_path)

            # Map solver options
            opts = dict(solver.options)
            time_limit = opts.pop("time_limit", self.config.time_limit)
            gap_tol = opts.pop("gap_tolerance", 1e-4)
            max_nodes = opts.pop("max_nodes", 100_000)
            opts.pop("gpu", None)  # legacy option, ignored

            # Opt-in bound-trajectory recorder (cert:T0.2). Records
            # (t, node, bound, incumbent) per B&B iteration into a list, then
            # downsamples to <= trajectory_max_points after the solve. Off by
            # default so the standard (bound-neutral) path is unchanged.
            _traj: list[list] = []
            if getattr(self.config, "record_trajectory", False):

                def _traj_cb(ctx, _model, _sink=_traj) -> None:
                    try:
                        _sink.append(
                            [
                                float(ctx.elapsed_time),
                                int(ctx.node_count),
                                (None if ctx.best_bound is None else float(ctx.best_bound)),
                                (None if ctx.incumbent_obj is None else float(ctx.incumbent_obj)),
                            ]
                        )
                    except Exception:
                        pass

                opts["node_callback"] = _traj_cb

            box: dict = {}

            def _do_solve() -> None:
                try:
                    box["result"] = model.solve(
                        time_limit=time_limit,
                        gap_tolerance=gap_tol,
                        max_nodes=max_nodes,
                        **opts,
                    )
                except BaseException as e:  # propagate to caller
                    box["error"] = e

            grace = 30.0  # mirrors the external-solver path
            worker = threading.Thread(target=_do_solve, daemon=True)
            worker.start()
            worker.join(timeout=float(time_limit) + grace)
            if worker.is_alive():
                # Watchdog tripped: a JAX-compiled loop or other in-process
                # call ignored time_limit. Surface a TIME_LIMIT result and
                # let the daemon thread drain in the background.
                elapsed = time.monotonic() - start_time
                print(
                    f"  WATCHDOG {instance}: in-process solve exceeded "
                    f"time_limit+{int(grace)}s, abandoning thread"
                )
                return SolveResult(
                    instance=instance,
                    solver=solver.name,
                    status=SolveStatus.TIME_LIMIT,
                    wall_time=elapsed,
                )
            if "error" in box:
                raise box["error"]
            result = box["result"]

            # Map discopt status to benchmark status. One shared table
            # (``DISCOPT_STATUS_MAP``) so this runner, the subprocess worker and the
            # category runner cannot drift; anything unmapped falls to UNKNOWN,
            # which fails closed.
            bench_status = DISCOPT_STATUS_MAP.get(result.status, SolveStatus.UNKNOWN)

            # Compute layer profiling fractions.
            #
            # `is not None`, NOT truthiness. A measured 0.0 is a RESULT -- on the
            # global50 panel `jax_time` is exactly 0.0 on all 50 instances because
            # JAX no longer runs on the solve path, which is the single most
            # useful thing this profile can say. Truthiness mapped that to None,
            # `layer_profiling_summary` then filtered the Nones out, and
            # `mean_jax_fraction` came back `nan` -- indistinguishable from "this
            # was never instrumented". The instrument reported nothing precisely
            # when it had the strongest thing to report.
            wt = result.wall_time if result.wall_time > 0 else 1e-10
            rust_frac = time_fraction(getattr(result, "rust_time", None), wt)
            jax_frac = time_fraction(getattr(result, "jax_time", None), wt)
            py_frac = time_fraction(getattr(result, "python_time", None), wt)
            pounce_frac = time_fraction(getattr(result, "pounce_time", None), wt)

            traj = (
                _downsample_trajectory(_traj, getattr(self.config, "trajectory_max_points", 500))
                if _traj
                else None
            )

            return SolveResult(
                instance=instance,
                solver=solver.name,
                status=bench_status,
                objective=result.objective,
                bound=result.bound,
                wall_time=result.wall_time,
                node_count=result.node_count or 0,
                root_gap=getattr(result, "root_gap", None),
                root_time=getattr(result, "root_time", None),
                trajectory=traj,
                rust_time_fraction=rust_frac,
                jax_time_fraction=jax_frac,
                python_time_fraction=py_frac,
                pounce_time_fraction=pounce_frac,
                # #1134: carry the solver's own routing note. A wall regression
                # caused by an auto-routed algorithm that then abstains is
                # invisible in a table of nodes and seconds.
                algorithm_route=getattr(result, "algorithm_route", None),
            )
        except Exception as e:
            elapsed = time.monotonic() - start_time
            print(f"  ERROR {instance}: {e}")
            return SolveResult(
                instance=instance,
                solver=solver.name,
                status=SolveStatus.ERROR,
                wall_time=elapsed,
            )

    def _find_nl_file(self, instance: str) -> str | None:
        """Resolve instance name to .nl file path.

        Searches in order:
          1. Instance name as-is (if it's an absolute/relative path)
          2. data_dir / instance.nl
          3. python/tests/data/minlplib / instance.nl (development fallback)
        """
        # Direct path
        p = Path(instance)
        if p.suffix == ".nl" and p.exists():
            return str(p)

        # Data directory (set via config or default)
        data_dir = getattr(self.config, "data_dir", None)
        if data_dir:
            candidate = Path(data_dir) / f"{instance}.nl"
            if candidate.exists():
                return str(candidate)

        # Development fallback: test data directory
        project_root = Path(__file__).parent.parent.parent
        for subdir in ["python/tests/data/minlplib", "python/tests/data/minlplib_nl"]:
            candidate = project_root / subdir / f"{instance}.nl"
            if candidate.exists():
                return str(candidate)

        return None

    def preflight_external_solvers(self) -> None:
        """Refuse to start unless every external solver solves its probe.

        A run used to start with whatever ``command`` the config named. When the
        binary was gone (the 2026-11 global50 run: the miniforge env holding SCIP
        had been deleted) every launch raised, every row became ERROR with an
        infinite time, the log printed ``TL``, and the summary reported
        ``scip 0/50`` -- a solver column that read as a result. Checking that the
        file exists is not enough: a wrong binary or a demo license also runs.
        So each external solver must solve a probe whose optimum is known, and
        every failure is collected and raised before any instance runs.
        """
        failures = []
        for solver in self.config.solvers:
            if solver.solver_type != "external":
                continue
            problem = self._preflight_one(solver)
            if problem is None:
                print(f"  preflight: {solver.name} ({solver.command}) ok")
            else:
                failures.append(f"{solver.name} ({solver.command}): {problem}")
        if failures:
            raise SolverUnavailableError(
                "external solver preflight failed -- not running:\n  " + "\n  ".join(failures)
            )

    def _preflight_one(self, solver: SolverConfig) -> str | None:
        """Return why ``solver`` cannot be benchmarked, or None if it can."""
        probe = PREFLIGHT_PROBES.get(solver.preflight_probe)
        if probe is None:
            return (
                f"unknown preflight_probe {solver.preflight_probe!r} "
                f"(known: {sorted(PREFLIGHT_PROBES)})"
            )
        if not probe.nl_path.is_file():
            return f"probe instance {probe.nl_path} is missing from this checkout"
        if solver.build:
            print(f"  building {solver.name}: {' '.join(solver.build)}", flush=True)
            try:
                subprocess.run(solver.build, cwd=_REPO_ROOT, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                return f"could not be built: {exc}"
        if shutil.which(solver.command) is None:
            return "binary not found or not executable"

        cmd = self._build_command(solver, str(probe.nl_path), time_limit=PREFLIGHT_TIME_LIMIT)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=PREFLIGHT_TIME_LIMIT + 30,
                env=_solver_env(solver),
            )
        except subprocess.TimeoutExpired:
            return f"no answer on the probe within {PREFLIGHT_TIME_LIMIT + 30}s"
        except OSError as exc:
            return f"could not be launched: {exc!r}"
        elapsed = time.monotonic() - start

        name = probe.nl_path.stem
        result = self._parse_external_output(solver.name, name, proc.stdout, proc.stderr, elapsed)
        result = self._reject_non_result(solver, name, result, proc.stdout)
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-3:]
        if result.status != SolveStatus.OPTIMAL or result.objective is None:
            return (
                f"probe {name} ({probe.why}) returned status={result.status.value}, "
                f"objective={result.objective}, rc={proc.returncode}; output tail: {tail}"
            )
        if abs(result.objective - probe.optimum) > 1e-6 + 1e-4 * abs(probe.optimum):
            return (
                f"probe {name} returned objective {result.objective!r}, "
                f"known optimum {probe.optimum!r}"
            )
        return None

    def _run_external(
        self,
        solver: SolverConfig,
        instance: str,
        run_idx: int,
    ) -> SolveResult:
        """
        Run external solver via subprocess with time/memory limits.

        Parses .sol file or stdout for results.
        """
        # Build command line
        cmd = self._build_command(solver, instance)

        try:
            start_time = time.monotonic()
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.time_limit + 30,  # Grace period
                env=_solver_env(solver),
            )
            elapsed = time.monotonic() - start_time

            # Parse solver output (solver-specific parsing)
            result = self._parse_external_output(
                solver.name, instance, proc.stdout, proc.stderr, elapsed
            )
            return self._reject_non_result(solver, instance, result, proc.stdout)
        except subprocess.TimeoutExpired:
            return SolveResult(
                instance=instance,
                solver=solver.name,
                status=SolveStatus.TIME_LIMIT,
                wall_time=self.config.time_limit,
            )
        except Exception as exc:
            # Recorded as ERROR so one bad instance does not end the panel, but
            # never silently: this branch is where a missing binary used to vanish.
            print(f"    !! {solver.name} on {instance}: {exc!r} -- recorded as ERROR")
            return SolveResult(
                instance=instance,
                solver=solver.name,
                status=SolveStatus.ERROR,
            )

    def _reject_non_result(
        self,
        solver: SolverConfig,
        instance: str,
        result: SolveResult,
        stdout: str,
    ) -> SolveResult:
        """Turn a non-answer from an external solver into a loud ERROR.

        This is the class fix for a defect found by the 2026-08 release audit
        (CLAUDE.md §2: fix the class, not the instance). ``[solvers.baron]``
        carried ``command = "baron"``, which resolves on PATH to whichever BARON
        is installed; on a machine with GAMS that is the ``.bar``-only build,
        which answers a ``.nl`` argument by printing a usage message and exiting
        **rc = 0**. The parser saw no recognizable verdict, returned
        ``status=UNKNOWN, objective=None``, and the run recorded it as an
        instance BARON simply did not solve.

        Nothing about that is loud, and the failure mode generalizes to any
        wrong binary, unreadable format or refused license. Two shapes are
        rejected here for every external solver:

        * output containing a refusal/usage phrase -- the solver never read the
          model;
        * a claimed terminal success (``OPTIMAL``/``FEASIBLE``) with no
          objective -- a status we cannot check against a known optimum, which
          is exactly the input a correctness gate must never silently accept.
        """
        low = (stdout or "").lower()
        reason = None
        if any(p in low for p in self._EXTERNAL_REFUSAL_PHRASES):
            reason = "refused the model (usage/license message, solver never read it)"
        elif (
            result.status in (SolveStatus.OPTIMAL, SolveStatus.FEASIBLE)
            and result.objective is None
        ):
            reason = f"reported {result.status.value} with no objective"

        if reason is None:
            return result

        print(f"    !! {solver.name} on {instance}: {reason} -- recorded as ERROR")
        return SolveResult(
            instance=instance,
            solver=solver.name,
            status=SolveStatus.ERROR,
            wall_time=result.wall_time,
        )

    def _build_command(
        self, solver: SolverConfig, instance: str, time_limit: float | None = None
    ) -> list[str]:
        """Build a solver command line for the .nl-interface external solvers.

        SCIP is driven through its batch (``-c``) interface so we can set the
        time limit and dump the solution/statistics; the AMPL-ASL solvers
        (Couenne, BARON, Bonmin, HiGHS-ASL) read the ``.nl`` directly and report
        on stdout. The subprocess wrapper in :meth:`_run_external` enforces a
        hard wall-clock timeout regardless, so an internal limit is best-effort.
        """
        nl = self._find_nl_file(instance) or instance
        cmd = [solver.command]
        name = solver.name.lower()
        time_limit = int(self.config.time_limit if time_limit is None else time_limit)

        if name.startswith("scip"):
            cmd += [
                "-c",
                f"set limits time {time_limit}",
                "-c",
                f"read {nl}",
                "-c",
                "optimize",
                "-c",
                "display solution",
                "-c",
                "display statistics",
                "-c",
                "quit",
            ]
        elif name == "discopt-solver":
            cmd += ["-q", nl, f"time_limit={time_limit}"]
            cmd += [f"{option}={value}" for option, value in solver.options.items()]
        else:
            # Couenne / BARON / Bonmin / HiGHS-ASL: solve the .nl directly.
            cmd.append(nl)
        return cmd

    @staticmethod
    def _nl_is_maximize(nl_path: str) -> bool:
        """Read the .nl objective sense from the ``O`` segment.

        ``O<k> 0`` is minimize, ``O<k> 1`` is maximize. Couenne reports its
        Lower/Upper bounds in internal-minimization sense, so we need this to
        recover the original-sense objective.
        """
        # The ``O`` header is ASCII, but some vendored ``.nl`` files carry
        # non-UTF-8 bytes elsewhere (binary-format payloads, latin-1 comments).
        # Read tolerantly so a stray byte can't crash the whole sweep
        # (UnicodeDecodeError under the default utf-8 codec, observed mid-sweep).
        try:
            with open(nl_path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("O"):
                        parts = line.split()
                        return len(parts) >= 2 and parts[1].strip() == "1"
        except OSError:
            pass
        return False

    @staticmethod
    def _first_float(pattern: str, text: str) -> float | None:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if not m:
            return None
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        # AMPL/solvers use ~1e20/1e50 as +/-infinity sentinels for "no bound".
        return None if abs(val) >= 1e19 else val

    @staticmethod
    def _first_int(pattern: str, text: str) -> int:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if not m:
            return 0
        try:
            return int(m.group(1))
        except ValueError:
            return 0

    def _parse_external_output(
        self,
        solver_name: str,
        instance: str,
        stdout: str,
        stderr: str,
        elapsed: float,
    ) -> SolveResult:
        """Parse external-solver stdout into a :class:`SolveResult`."""
        name = solver_name.lower()
        if name.startswith("scip"):
            return self._parse_scip(instance, solver_name, stdout, elapsed)
        if name == "discopt-solver":
            return self._parse_discopt_solver(instance, solver_name, stdout, stderr, elapsed)
        if name.startswith("highs"):
            return self._parse_highs(instance, solver_name, stdout, elapsed)
        if name.startswith("baron"):
            return self._parse_baron(instance, solver_name, stdout, elapsed)
        # Couenne / Bonmin and other AMPL-ASL solvers.
        return self._parse_ampl_solver(instance, solver_name, stdout, elapsed)

    # Phrases an external solver emits when it never looked at the model at all:
    # a wrong binary invoked with an unreadable format, or a solver whose license
    # refuses the instance size. Both used to parse to UNKNOWN with no objective,
    # which is indistinguishable from "this solver tried and failed to solve it"
    # -- so a systematically broken solver reads as a merely weak one, and every
    # ratio computed against it flatters us. They are ERROR, loudly.
    _EXTERNAL_REFUSAL_PHRASES = (
        "demo license",
        "license is limited",
        "usage :",
        "usage:",
        "no license",
        "licensing@",
    )

    def _parse_baron(
        self, instance: str, solver_name: str, stdout: str, elapsed: float
    ) -> SolveResult:
        """Parse BARON's AMPL driver stdout.

        BARON is NOT Couenne and must not share its parser. Two differences, both
        verified against ``pointpack02`` (a maximize instance whose known optimum
        is ``+2.0``):

        * BARON reports ``Objective <value>`` in the model's **original** sense
          (it printed ``+2.0``), whereas Couenne reports ``Lower bound:`` /
          ``Upper bound:`` in *internal minimization* sense (it printed ``-2``).
          Running BARON through :meth:`_parse_ampl_solver` therefore found no
          objective at all -- it looks only for Couenne's bound lines -- and
          returned ``status=OPTIMAL, objective=None``, so no correctness check
          against a known optimum could fire.
        * BARON's status line is ``BARON <version>: <n> iterations, <verdict>``,
          which Couenne's ``^\\w+:`` verdict regex does not match (the version
          string sits between the name and the colon).
        """
        low = stdout.lower()
        if any(p in low for p in self._EXTERNAL_REFUSAL_PHRASES):
            return SolveResult(
                instance=instance,
                solver=solver_name,
                status=SolveStatus.ERROR,
                wall_time=elapsed,
            )

        status = SolveStatus.UNKNOWN
        if "infeasible" in low:
            status = SolveStatus.INFEASIBLE
        elif "unbounded" in low:
            status = SolveStatus.UNBOUNDED
        elif "optimal within tolerances" in low or "optimal solution found" in low:
            status = SolveStatus.OPTIMAL
        elif "max. allowable time" in low or "time limit" in low:
            status = SolveStatus.TIME_LIMIT
        elif "numerical difficulties" in low:
            status = SolveStatus.NUMERICAL_ERROR
        elif "max. allowable nodes" in low or "max. allowable iterations" in low:
            status = SolveStatus.FEASIBLE

        # Original sense -- deliberately NOT negated for maximize models.
        objective = self._first_float(r"^Objective\s+([+\-0-9.eE]+)", stdout)
        bound = self._first_float(r"Best possible:\s*([+\-0-9.eE]+)", stdout)
        return SolveResult(
            instance=instance,
            solver=solver_name,
            status=status,
            objective=objective,
            bound=bound,
            wall_time=elapsed,
            node_count=self._first_int(r"([0-9]+)\s+iterations", stdout),
        )

    def _parse_scip(
        self, instance: str, solver_name: str, stdout: str, elapsed: float
    ) -> SolveResult:
        status = SolveStatus.UNKNOWN
        m = re.search(r"SCIP Status\s*:\s*(.+)", stdout)
        line = m.group(1).lower() if m else ""
        if "optimal solution found" in line:
            status = SolveStatus.OPTIMAL
        elif "infeasible" in line and "unbounded" not in line:
            status = SolveStatus.INFEASIBLE
        elif "unbounded" in line:
            status = SolveStatus.UNBOUNDED
        elif "time limit" in line:
            status = SolveStatus.TIME_LIMIT
        elif "memory limit" in line:
            status = SolveStatus.MEMORY_LIMIT

        primal = self._first_float(r"Primal Bound\s*:\s*([+\-0-9.eE]+)", stdout)
        dual = self._first_float(r"Dual Bound\s*:\s*([+\-0-9.eE]+)", stdout)
        nodes = self._first_int(r"Solving Nodes\s*:\s*([0-9]+)", stdout)
        return SolveResult(
            instance=instance,
            solver=solver_name,
            status=status,
            objective=primal,
            bound=dual,
            wall_time=elapsed,
            node_count=nodes,
        )

    def _parse_discopt_solver(
        self, instance: str, solver_name: str, stdout: str, stderr: str, elapsed: float
    ) -> SolveResult:
        """Parse the result block of the ``discopt-solver`` command, in the model's sense.

        A run without a ``status:`` line gave no answer: the command refused the model or
        a setting, or it crashed. The reason is on stderr.
        """
        m = re.search(r"^status: +(\S+)$", stdout, re.MULTILINE)
        if m is None:
            print(f"    !! {solver_name} on {instance}: no result: {stderr.strip()[-300:]}")
        return SolveResult(
            instance=instance,
            solver=solver_name,
            status=DISCOPT_STATUS_MAP.get(m[1], SolveStatus.UNKNOWN) if m else SolveStatus.ERROR,
            objective=self._first_float(r"^objective: +(\S+)$", stdout),
            bound=self._first_float(r"^bound: +(\S+)$", stdout),
            wall_time=elapsed,
            node_count=self._first_int(r"^nodes: +([0-9]+)$", stdout),
        )

    def _parse_highs(
        self, instance: str, solver_name: str, stdout: str, elapsed: float
    ) -> SolveResult:
        # ASL build prints e.g. "HiGHS 1.11.0: optimal solution; objective 6"
        status = SolveStatus.UNKNOWN
        low = stdout.lower()
        if "optimal" in low:
            status = SolveStatus.OPTIMAL
        elif "infeasible" in low:
            status = SolveStatus.INFEASIBLE
        elif "unbounded" in low:
            status = SolveStatus.UNBOUNDED
        elif "time limit" in low or "time_limit" in low:
            status = SolveStatus.TIME_LIMIT
        objective = self._first_float(r"objective\s+([+\-0-9.eE]+)", stdout)
        return SolveResult(
            instance=instance,
            solver=solver_name,
            status=status,
            objective=objective,
            wall_time=elapsed,
        )

    def _parse_ampl_solver(
        self, instance: str, solver_name: str, stdout: str, elapsed: float
    ) -> SolveResult:
        """Parse Couenne (and similar COIN AMPL solvers) stdout.

        Couenne prints a ``<solver>: <Status>`` summary plus ``Lower bound:`` /
        ``Upper bound:`` lines in *internal-minimization* sense; we un-negate
        them for maximization models so the reported objective is original-sense.
        """
        status = SolveStatus.UNKNOWN
        low = stdout.lower()
        m = re.search(
            r"^\s*\w+:\s*(optimal|infeasible|unbounded|\w+)",
            stdout,
            re.MULTILINE | re.IGNORECASE,
        )
        verdict = m.group(1).lower() if m else ""
        if verdict == "optimal" or "optimal" in low:
            status = SolveStatus.OPTIMAL
        elif "infeasible" in low:
            status = SolveStatus.INFEASIBLE
        elif "unbounded" in low:
            status = SolveStatus.UNBOUNDED
        elif verdict in {"stopped", "limit"} or "time limit" in low:
            status = SolveStatus.TIME_LIMIT

        upper = self._first_float(r"Upper bound:\s*([+\-0-9.eE]+)", stdout)
        lower = self._first_float(r"Lower bound:\s*([+\-0-9.eE]+)", stdout)
        nodes = self._first_int(r"Branch-and-bound nodes:\s*([0-9]+)", stdout)

        objective, bound = upper, lower
        nl = self._find_nl_file(instance)
        if nl and self._nl_is_maximize(nl):
            # internal min g = -f: f_best = -upper_internal, bound = -lower_internal
            objective = None if upper is None else -upper
            bound = None if lower is None else -lower
        return SolveResult(
            instance=instance,
            solver=solver_name,
            status=status,
            objective=objective,
            bound=bound,
            wall_time=elapsed,
            node_count=nodes,
        )

    def save_results(self, path: Path | None = None):
        """Save results to JSON."""
        if path is None:
            path = (
                self.config.output_dir
                / f"{self.config.suite_name}_{self.results.timestamp.replace(':', '-')}.json"
            )
        self.results.save(path)
        print(f"\nResults saved to: {path}")


def _coefficient_of_variation(values: list[float]) -> float:
    """CV for determinism checking."""
    if len(values) < 2:
        return 0.0
    import numpy as np

    arr = np.array(values)
    mean = np.mean(arr)
    if mean < 1e-6:
        return 0.0
    return float(np.std(arr) / mean)
