"""The MILP solver behind the IIS engine (highs-parity P3.2).

:class:`discopt._iis_milp._Engine` builds one model and toggles elements, solving after
each toggle. Everything solver-specific it needs is here, behind one small interface,
so the deletion filter, the #1634 cross-checks, the witness repair and the ladder are
the same code whichever solver answers:

* ``configure(rlo, rhi, lb, ub, integ)`` -- load one probe's rows, bounds, integrality;
* ``set_cols(idx, lo, hi, integer)`` -- edit a few columns (the witness repair);
* ``run(presolve, stop, max_nodes=None)`` -- solve from scratch, ``presolve`` being
  ``"choose"`` (on) or ``"off"``, ``stop`` an absolute ``time.perf_counter()`` budget;
  returns one of :data:`OPTIMAL` (a feasible point exists: the objective is zero),
  :data:`INFEASIBLE`, :data:`UNBOUNDED_OR_INFEASIBLE`, :data:`INTERRUPTED` (stopped by
  the budget) or :data:`OTHER` (any other non-proof status);
* ``presolve_only(stop)`` -- does presolve alone prove the set infeasible;
* ``point()``, ``last_nodes()`` -- the last run's point and node count;
* ``mip_tol()`` and ``lp_tolerance(tol)`` -- the witness repair's tolerances.

:class:`HighsBackend` is the code ``_Engine`` ran before P3.2, moved here unchanged.
:class:`RustBackend` is the in-house MILP driver through
:class:`discopt.solvers.milp_handle.MilpHandle`, selected by ``iis_engine="rust"``,
the default since P6.4; ``"highs"`` is the opt-in (the optional ``discopt[highs]`` extra).
"""

from __future__ import annotations

import contextlib
import math
import queue
import threading
import time
from typing import Any, Callable, Iterator, Optional

import numpy as np

from discopt._optional_highs import presolve_highs, run_checked, wrap_callback

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"
UNBOUNDED_OR_INFEASIBLE = "unbounded_or_infeasible"
INTERRUPTED = "interrupted"
OTHER = "other"

#: The sentinel the IIS arrays use for "no bound" (``discopt._iis_milp._INF``).
_INF = 1e20


#: Point reuse (``RustBackend._complete``): how many recent points are kept, how many
#: completion LPs one attempt may solve, and how many times the cost of an attempt a
#: feasible probe's search must take for an attempt to be worth it (an attempt also runs,
#: for nothing, on the infeasible probes). The count bounds an attempt; its only clock is
#: the probe's own limit.
_REUSE_POINTS = 6
_REUSE_LPS = 2
_REUSE_WORTH = 5.0


#: How near an integer an entry must be for :meth:`RustBackend._snap` to round it.
_SNAP_TOL = 1e-6


def _rust_reuse_enabled() -> bool:
    """``DISCOPT_IIS_RUST_REUSE`` (#2720): try the last probes' points on a new probe
    before searching for one (:meth:`RustBackend._complete`). Default ON; ``=0`` opts
    out. A reused point is held to the check every probe point gets, so this changes how
    a feasible probe is decided, never what may be claimed infeasible."""
    import os

    v = os.environ.get("DISCOPT_IIS_RUST_REUSE", "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"DISCOPT_IIS_RUST_REUSE must be 0 or 1, got {v!r}")
    return v == "1"


def _rust_proof_only_enabled() -> bool:
    """``DISCOPT_IIS_RUST_PROOF_ONLY`` (#2720): a confirmation that wants only a proof of
    infeasibility stops when the search can no longer give one
    (:attr:`RustBackend.proof_only`). Default ON; ``=0`` searches to the budget. Sound
    either way: a stopped search is undecided, never infeasible."""
    import os

    v = os.environ.get("DISCOPT_IIS_RUST_PROOF_ONLY", "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"DISCOPT_IIS_RUST_PROOF_ONLY must be 0 or 1, got {v!r}")
    return v == "1"


def _rust_compact_enabled() -> bool:
    """``DISCOPT_IIS_RUST_COMPACT``: solve each Rust probe on its own rows and columns
    (:meth:`RustBackend._compact`, #2225). Default on; ``=0`` solves the whole model,
    as before. Exact either way: the dropped rows are free and the dropped columns are
    met by a point of their box."""
    import os

    v = os.environ.get("DISCOPT_IIS_RUST_COMPACT", "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"DISCOPT_IIS_RUST_COMPACT must be 0 or 1, got {v!r}")
    return v == "1"


#: The engine's wall-clock guard lets a run overrun its budget by this much before
#: interrupting it (``discopt._iis_milp._GRACE_S``; kept in step by the import there).
GRACE_S = 0.5
#: HiGHS's default ``mip_feasibility_tolerance``. The witness repair's arithmetic
#: check (``_Engine._witness``) judges a rounded point by it; the Rust backend uses
#: the same number so a point is accepted or refused the same way on either engine.
MIP_FEASIBILITY_TOLERANCE = 1e-6

ENGINES = ("rust", "highs")


def pin_highs_threads(n: int) -> bool:
    """Size HiGHS's process-wide task scheduler to ``n`` threads; ``False`` if no HiGHS.

    HiGHS keeps one scheduler per process. The first ``run()`` sizes it from that
    run's ``threads`` option. ``0``, the default every discopt HiGHS instance keeps
    (see ``solvers/lp_milp_highs._new_highs``), means "automatic", about half the
    machine's cores. Later runs with ``threads=0`` reuse whatever size it has. The
    IIS portfolio's members are separate processes, so each one sized its own
    automatic scheduler, whatever thread budget the caller had. Running one trivial
    model with ``threads=n`` first fixes the size, and every later run in the
    process keeps ``threads=0`` and uses it.

    Call it before any other HiGHS run in the process. If the scheduler was already
    sized differently, HiGHS refuses the run, and this raises ``RuntimeError``
    rather than continuing at the wrong size.
    """
    from discopt._optional_highs import highs_available, require_highspy

    if n < 1:
        raise ValueError(f"pin_highs_threads needs n >= 1, got {n}")
    if not highs_available():
        return False
    highspy = require_highspy("pinning the HiGHS thread count")
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(n))
    lp = highspy.HighsLp()
    lp.num_col_ = 1
    lp.num_row_ = 0
    lp.col_cost_ = np.zeros(1)
    lp.col_lower_ = np.zeros(1)
    lp.col_upper_ = np.ones(1)
    h.passModel(lp)
    status = run_checked(h, mip=False)
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(
            f"could not size HiGHS's scheduler to {n} threads (run status {status}); "
            "a HiGHS run in this process had already sized it differently"
        )
    return True


class _CutWorker:
    """Runs Rust solves on a second thread, so a portfolio member can be cut while one
    is in flight (#2720).

    A Rust solve releases the GIL but not the thread it was called on, and Python runs
    signal handlers only on the main thread, between bytecodes: a member told to stop
    (SIGUSR1) used to finish its solve first, up to the parent's
    30 s collection wait, after which it was killed and its answer lost. HiGHS polls a
    Python guard during the solve. Here the main thread waits on a queue instead, which
    signals do interrupt; a cut abandons the solve in flight. Its thread keeps running,
    so a cut process must do no further solve on that model and end with
    ``os._exit`` (:func:`discopt._iis_milp._portfolio_child`).
    """

    def __init__(self) -> None:
        self.cut = False
        # SimpleQueue: its ``put`` is reentrant, so the signal handler may call it
        # while the main thread is inside ``get`` (an Event's lock could deadlock).
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._replies: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._loop, name="iis-solve", daemon=True).start()

    def _loop(self) -> None:
        while True:
            fn = self._jobs.get()
            try:
                out = ("ok", fn())
            except BaseException as e:  # re-raised on the main thread
                out = ("error", e)
            self._replies.put(out)

    def stop(self) -> None:
        """Cut now. Called from the signal handler."""
        self.cut = True
        self._replies.put(("cut", None))

    def call(self, fn: Callable[[], Any], on_cut: Any) -> Any:
        if self.cut:
            return on_cut
        self._jobs.put(fn)
        kind, value = self._replies.get()
        if kind == "cut":
            return on_cut
        if kind == "error":
            raise value
        return value


#: Set in a portfolio member that can be cut (:func:`arm_cut`); ``None`` elsewhere,
#: where a solve runs on the calling thread as always.
_cut_worker: Optional[_CutWorker] = None


def arm_cut() -> Callable[[], None]:
    """Make this process's Rust IIS solves interruptible; returns the function that
    cuts them, safe to call from a signal handler."""
    global _cut_worker
    _cut_worker = _CutWorker()
    return _cut_worker.stop


def was_cut() -> bool:
    """Whether this process was told to stop (a solve may still be in flight)."""
    return _cut_worker is not None and _cut_worker.cut


def interruptible(fn: Callable[[], Any], on_cut: Any) -> Any:
    """``fn()``, or ``on_cut`` (a non-proof answer) if this process is cut meanwhile."""
    return fn() if _cut_worker is None else _cut_worker.call(fn, on_cut)


def make_backend(engine: str, A: Any, row_lo, row_hi, col_lb, col_ub, is_int) -> Any:
    """The backend ``engine`` names, holding the model ``row_lo <= A x <= row_hi``,
    ``col_lb <= x <= col_ub``, ``x_j`` integer where ``is_int``."""
    if engine == "highs":
        return HighsBackend(A, row_lo, row_hi, col_lb, col_ub, is_int)
    if engine == "rust":
        return RustBackend(A, row_lo, row_hi, col_lb, col_ub, is_int)
    raise ValueError(f"iis_engine={engine!r}: expected one of {ENGINES}")


class HighsBackend:
    """One ``Highs`` object (the engine's pre-P3.2 code, unchanged in behaviour)."""

    name = "highs"
    #: As :attr:`RustBackend.proof_only`; HiGHS ignores it.
    proof_only = False

    def __init__(self, A, row_lo, row_hi, col_lb, col_ub, is_int) -> None:
        from discopt._optional_highs import require_highspy

        highspy = require_highspy("the HiGHS IIS backend (iis_engine='highs')")
        self.hs = highspy
        n, m = col_lb.size, row_lo.size
        inf = highspy.kHighsInf
        self.inf = inf
        h = highspy.Highs()
        h.silent()
        mn = h.getOptionValue("mip_max_nodes")
        self._default_max_nodes = int(mn[1] if isinstance(mn, tuple) else mn)
        h.setOptionValue("output_flag", False)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = np.zeros(n)
        lp.col_lower_ = np.where(col_lb <= -_INF, -inf, col_lb)
        lp.col_upper_ = np.where(col_ub >= _INF, inf, col_ub)
        lp.row_lower_ = np.where(row_lo <= -_INF, -inf, row_lo)
        lp.row_upper_ = np.where(row_hi >= _INF, inf, row_hi)
        csc = A.tocsc()
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = csc.indptr.astype(np.int32)
        lp.a_matrix_.index_ = csc.indices.astype(np.int32)
        lp.a_matrix_.value_ = csc.data.astype(np.float64)
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous for b in is_int
        ]
        # The MIPcc27 checker reads models with ``large_matrix_value=inf``; at
        # HiGHS's default (1e15) ``passModel`` refuses a model with a larger entry
        # (MIPLIB control30-5-10-4 has 1100, up to 6e23). The refusal used to go
        # unchecked: the backend kept an empty model and every probe's non-proof
        # status was reported as "could not prove the model infeasible within the
        # time limit" in under a second. Lift the cap and refuse loudly otherwise.
        h.setOptionValue("large_matrix_value", float("inf"))
        status = h.passModel(lp)
        if status == highspy.HighsStatus.kError:
            raise RuntimeError("HiGHS refused the IIS model (passModel returned kError)")
        self.h = h
        self.n, self.m = n, m
        self._stop = math.inf

        # Wall-clock guard on every run: HiGHS's own ``time_limit`` was measured
        # overrunning 7-10x on presolve-free re-solves, so a budget is enforced
        # here too. An interrupted run is a non-proof status (inconclusive).
        def _guard(event) -> None:
            # Set the flag both ways: HiGHS keeps a raised interrupt across runs.
            event.interrupt(time.perf_counter() > self._stop)

        # #2221: wrapped so an exception in the guard is re-raised after ``run``
        # (highspy >= 1.16 swallows it).
        guard = wrap_callback(h, _guard)
        h.cbMipInterrupt.subscribe(guard)
        h.cbSimplexInterrupt.subscribe(guard)
        h.cbIpmInterrupt.subscribe(guard)

    def configure(self, rlo, rhi, lb, ub, integ) -> None:
        h, n, m = self.h, self.n, self.m
        idx_m = np.arange(m, dtype=np.int32)
        idx_n = np.arange(n, dtype=np.int32)
        if m:
            h.changeRowsBounds(m, idx_m, rlo, rhi)
        if n:
            h.changeColsBounds(n, idx_n, lb, ub)
            vt = self.hs.HighsVarType
            h.changeColsIntegrality(
                n, idx_n, np.array([vt.kInteger if b else vt.kContinuous for b in integ])
            )

    def set_cols(self, idx: np.ndarray, lo, hi, integer: bool) -> None:
        h, vt = self.h, self.hs.HighsVarType
        idx = idx.astype(np.int32)
        h.changeColsBounds(idx.size, idx, lo, hi)
        kind = vt.kInteger if integer else vt.kContinuous
        h.changeColsIntegrality(idx.size, idx, np.array([kind] * idx.size))

    def run(self, presolve: str, stop: float, max_nodes: Optional[int] = None) -> str:
        h = self.h
        now = time.perf_counter()
        h.clearSolver()
        # HiGHS's run clock is cumulative over this object's lifetime and LP
        # solves compare it with ``time_limit``, so a relative budget made every
        # LP solve return "Time limit reached" (0 iterations) once the engine had
        # run longer than one budget. Offset by the clock; the wall guard
        # enforces the real budget whichever clock HiGHS consults.
        h.setOptionValue("time_limit", h.getRunTime() + (stop - now))
        h.setOptionValue("presolve", presolve)
        if max_nodes is not None:
            h.setOptionValue("mip_max_nodes", int(max_nodes))
        self._stop = stop + GRACE_S
        try:
            run_checked(h, mip=True)
        finally:
            self._stop = math.inf
            if max_nodes is not None:
                h.setOptionValue("mip_max_nodes", self._default_max_nodes)
        MS = self.hs.HighsModelStatus
        st = h.getModelStatus()
        if st == MS.kOptimal:
            return OPTIMAL
        if st == MS.kInfeasible:
            return INFEASIBLE
        if st == MS.kUnboundedOrInfeasible:
            return UNBOUNDED_OR_INFEASIBLE
        if st == MS.kInterrupt:
            return INTERRUPTED
        return OTHER

    def presolve_only(self, stop: float) -> bool:
        h = self.h
        now = time.perf_counter()
        h.clearSolver()
        h.setOptionValue("time_limit", h.getRunTime() + (stop - now))
        h.setOptionValue("presolve", "choose")
        presolve_highs(h)  # #2766: charged to the ``highs`` timing bucket
        return bool(h.getModelPresolveStatus() == self.hs.HighsPresolveStatus.kInfeasible)

    def point(self) -> np.ndarray:
        return np.array(self.h.getSolution().col_value, dtype=np.float64)

    def last_nodes(self) -> int:
        return int(getattr(self.h.getInfo(), "mip_node_count", 0) or 0)

    def mip_tol(self) -> float:
        v = self.h.getOptionValue("mip_feasibility_tolerance")
        return float(v[1] if isinstance(v, tuple) else v)

    @contextlib.contextmanager
    def lp_tolerance(self, tol: float) -> Iterator[None]:
        h = self.h
        old = h.getOptionValue("primal_feasibility_tolerance")
        # (status, value) tuples in some highspy versions
        old = old[1] if isinstance(old, tuple) else old
        h.setOptionValue("primal_feasibility_tolerance", tol)
        try:
            yield
        finally:
            h.setOptionValue("primal_feasibility_tolerance", old)


class RustBackend:
    """The in-house MILP driver through a persistent ``MilpHandle``.

    Status mapping. The probe's objective is zero, so a driver ``optimal`` or
    ``feasible`` (an incumbent exists) is a feasible point: :data:`OPTIMAL`. A driver
    ``infeasible`` is a proof: :data:`INFEASIBLE`. A ``node_limit`` stop is
    :data:`INTERRUPTED` when the budget was spent, else :data:`OTHER` (the ladder's
    node cap); ``unbounded`` cannot hold with a zero objective and is :data:`OTHER`.
    The driver honours ``time_limit`` itself (P0.7 bounded its per-node overrun), so
    there is no interrupt callback.

    Presolve. ``"choose"`` asks for the driver's MILP presolve verdict as a claim
    (``presolve_infeasible_claim``, #2225): when presolve or its reduced search proves
    the set infeasible, that is the answer, as HiGHS's presolve verdict is for
    :class:`HighsBackend`. Without it the driver re-decides every such verdict on the
    original, so a presolve-on probe cost the strict solve twice (once here, once in
    the presolve-free cross-check every presolve-on ``Infeasible`` gets). The engine
    never acts on a presolve-on ``Infeasible`` alone: ``_Engine._probe_plain``
    cross-checks it presolve-off, and ``confirm_infeasible`` and the block / lex
    routes need both configurations. ``"off"`` (``presolve=False``) is the strict
    route and is unchanged.
    """

    name = "rust"
    #: The caller wants a proof of infeasibility or nothing (#2720): a presolve-off
    #: search stops once a node it could not decide has ruled that proof out.
    #: ``DISCOPT_IIS_RUST_PROOF_ONLY=0`` ignores it.
    proof_only = False

    def __init__(self, A, row_lo, row_hi, col_lb, col_ub, is_int) -> None:
        from discopt.solvers.milp_handle import MilpHandle

        self.inf = math.inf
        self.n, self.m = col_lb.size, row_lo.size
        self.handle = MilpHandle(
            np.zeros(self.n), A, row_lo, row_hi, col_lb, col_ub, np.asarray(is_int, dtype=bool)
        )
        self._cfg = [
            np.asarray(row_lo, float).copy(),
            np.asarray(row_hi, float).copy(),
            np.asarray(col_lb, float).copy(),
            np.asarray(col_ub, float).copy(),
            np.asarray(is_int, dtype=bool).copy(),
        ]
        self._last: Any = None
        self._A = __import__("scipy.sparse").sparse.csc_matrix(A, dtype=np.float64)
        self._ladder_x: Optional[np.ndarray] = None
        self._compact_on = _rust_compact_enabled()
        self._Acsr: Any = None
        self._xc_key: Any = None
        self._xc: Any = None
        self._xc_map: Any = None
        self._reuse_on = _rust_reuse_enabled()
        self._proof_only_on = _rust_proof_only_enabled()
        self._points: list[np.ndarray] = []
        # Running costs: a feasible probe's search, and a reuse attempt.
        self._feas_s = 0.0
        self._try_s = 0.01
        self.n_reuse_tries = 0
        self.n_reuse_hits = 0

    def configure(self, rlo, rhi, lb, ub, integ) -> None:
        self._cfg = [
            np.asarray(rlo, float).copy(),
            np.asarray(rhi, float).copy(),
            np.asarray(lb, float).copy(),
            np.asarray(ub, float).copy(),
            np.asarray(integ, dtype=bool).copy(),
        ]
        self._load()

    def set_cols(self, idx: np.ndarray, lo, hi, integer: bool) -> None:
        idx = np.asarray(idx, dtype=np.int64)
        self._cfg[2][idx] = lo
        self._cfg[3][idx] = hi
        self._cfg[4][idx] = integer
        self._load()

    def _load(self) -> None:
        # An abandoned solve still borrows the handle; a cut process solves no more.
        if not was_cut():
            self.handle.configure(*self._cfg)

    def _compact(self) -> Any:
        """The probe's own model, or ``None`` when it is the whole one (#2225).

        A probe leaves the rows outside its set free and the columns outside it
        unbounded, and the driver solves the whole model with them: free slack columns
        make it refuse Farkas rays (``FarkasRejectOpen``) and its exact rescue scales
        with the model (measured on a ``karun`` probe with 12 of 932 rows active:
        presolve-off interrupted at 40 s, 18.7 s of it exact Farkas; 2.7 s compacted).
        Dropped, exactly: a row with both sides infinite constrains nothing, and a column
        with no entry in a kept row is met by any point of its box, which it keeps when
        the box holds one (an empty box stays, so the probe still sees it). Returns
        ``(handle, keep, value)``: the kept columns and the value of each dropped one.
        """
        from discopt.solvers.milp_handle import MilpHandle

        rlo, rhi, lb, ub, integ = self._cfg
        act = (rlo > -_INF) | (rhi < _INF)
        if self._Acsr is None:
            self._Acsr = self._A.tocsr()
        sub = self._Acsr[act]
        used = np.zeros(self.n, dtype=bool)
        used[sub.indices] = True
        lo = np.where(integ, np.ceil(lb - 1e-9), lb)
        hi = np.where(integ, np.floor(ub + 1e-9), ub)
        drop = ~used & (lo <= hi)
        if act.all() and not drop.any():
            return None
        if drop.all():
            drop[0] = False
        keep = ~drop
        val = np.where(drop, np.clip(0.0, lo, hi), 0.0)
        val = np.where(np.isfinite(val), val, 0.0)
        key = (
            act.tobytes(),
            keep.tobytes(),
            lb.tobytes(),
            ub.tobytes(),
            integ.tobytes(),
            rlo.tobytes(),
            rhi.tobytes(),
        )
        if key != self._xc_key:
            handle = MilpHandle(
                np.zeros(int(keep.sum())),
                sub.tocsc()[:, keep],
                rlo[act],
                rhi[act],
                lb[keep],
                ub[keep],
                integ[keep],
            )
            self._xc = (handle, keep, val)
            self._xc_key = key
        return self._xc

    def run(self, presolve: str, stop: float, max_nodes: Optional[int] = None) -> str:
        return str(interruptible(lambda: self._run(presolve, stop, max_nodes), INTERRUPTED))

    def _run(self, presolve: str, stop: float, max_nodes: Optional[int]) -> str:
        if not (self._reuse_on and presolve != "off" and self._cfg[4].any()):
            return self._search(presolve, stop, max_nodes)
        t0 = time.perf_counter()
        if self._points and self._feas_s > _REUSE_WORTH * self._try_s:
            self.n_reuse_tries += 1
            y = self._complete(self._points, stop)
            t1 = time.perf_counter()
            self._try_s += 0.2 * (t1 - t0 - self._try_s)
            t0 = t1
            if y is not None:
                self.n_reuse_hits += 1
                self._last, self._ladder_x = None, y
                self._remember(y)
                return OPTIMAL
        status = self._search(presolve, stop, max_nodes)
        if status == OPTIMAL:
            took = time.perf_counter() - t0
            self._feas_s += (0.2 if self._points else 1.0) * (took - self._feas_s)
            self._remember(self.point())
        return status

    def _remember(self, x: np.ndarray) -> None:
        self._points.append(x)
        del self._points[:-_REUSE_POINTS]

    def _complete(self, points: list[np.ndarray], stop: float) -> Optional[np.ndarray]:
        """A point of the configured set near one of ``points`` (the last one first), or
        ``None``.

        A deletion filter's consecutive sets differ by a few elements, so a point of one
        is close to a point of the next. Each point's integer columns are kept at their
        rounded values. A row the continuous columns cannot meet at those values, by its
        activity range, rejects the point; what is left is an LP in the continuous
        columns alone. The result is returned only when
        it meets every row and bound of the set to the MIP tolerance with exact integers,
        the test ``_Engine._witness`` applies to any point, so a miss decides nothing."""
        from discopt.solvers.milp_handle import MilpHandle

        rlo, rhi, lb, ub, integ = self._cfg
        if self._Acsr is None:
            self._Acsr = self._A.tocsr()
        tol = self.mip_tol()
        rows = np.flatnonzero((rlo > -_INF) | (rhi < _INF))
        A = self._Acsr[rows]
        lo, hi = rlo[rows], rhi[rows]
        cont = np.flatnonzero(~integ)
        lbc = np.where(lb[cont] <= -_INF, -np.inf, lb[cont])
        ubc = np.where(ub[cont] >= _INF, np.inf, ub[cont])
        Ac = A.tocsc()[:, cont]
        pos, neg = Ac.maximum(0), Ac.minimum(0)
        fl, fu = np.isfinite(lbc), np.isfinite(ubc)
        l0, u0 = np.where(fl, lbc, 0.0), np.where(fu, ubc, 0.0)
        open_lo = pos @ (~fl).astype(float) - neg @ (~fu).astype(float) > 0
        open_hi = pos @ (~fu).astype(float) - neg @ (~fl).astype(float) > 0
        # The integer part of each row must lie in [need_lo, need_hi].
        need_lo = np.where(open_hi, -np.inf, lo - (pos @ u0 + neg @ l0)) - tol
        need_hi = np.where(open_lo, np.inf, hi - (pos @ l0 + neg @ u0)) + tol
        lps = 0
        for x0 in reversed(points):
            y = np.where(integ, np.round(x0), np.clip(x0, lb, ub))
            if ((y < lb) | (y > ub))[integ].any():
                continue
            act = A @ y
            if ((act >= lo - tol) & (act <= hi + tol)).all():
                return np.asarray(y, float)
            base = act - Ac @ y[cont]
            if ((base < need_lo) | (base > need_hi)).any() or lps >= _REUSE_LPS:
                continue
            if cont.size:
                has = np.diff(Ac.tocsr().indptr) > 0
                left = stop - time.perf_counter()
                if left <= 0:
                    return None
                lps += 1
                h = MilpHandle(
                    np.zeros(cont.size),
                    Ac.tocsr()[has].tocsc(),
                    (lo - base)[has],
                    (hi - base)[has],
                    lbc,
                    ubc,
                    np.zeros(cont.size, dtype=bool),
                )
                r = h.solve(time_limit=left, presolve=True, presolve_infeasible_claim=True)
                if r.status not in ("optimal", "feasible") or r.x is None:
                    continue
                y[cont] = np.clip(np.asarray(r.x, float), lbc, ubc)
            act = A @ y
            if ((act >= lo - tol) & (act <= hi + tol)).all():
                return np.asarray(y, float)
        return None

    def _search(self, presolve: str, stop: float, max_nodes: Optional[int]) -> str:
        on = presolve != "off"
        xc = self._compact() if self._compact_on else None
        left = max(stop - time.perf_counter(), 1e-3)
        kw: dict[str, Any] = {
            "time_limit": left,
            "presolve": on,
            "presolve_infeasible_claim": on,
        }
        if max_nodes is not None:
            kw["max_nodes"] = int(max_nodes)
        if self.proof_only and not on and self._proof_only_on:
            kw["stop_when_unprovable"] = True
        if xc is None:
            r = self.handle.solve(**kw)
            self._xc_map = None
        else:
            r = xc[0].solve(**kw)
            self._xc_map = (xc[1], xc[2])
        self._last = r
        self._ladder_x = None
        if r.status in ("optimal", "feasible"):
            return OPTIMAL
        if r.status == "infeasible":
            return INFEASIBLE
        if r.status == "node_limit" and time.perf_counter() >= stop:
            return INTERRUPTED
        if not self._cfg[4].any():
            return self._lp_ladder(stop)
        return OTHER

    def _lp_ladder(self, stop: float) -> str:
        """An undecided pure-LP probe through the verified LP ladder (P3.2).

        The driver cannot certify an LP's infeasibility when its Farkas ray carries
        roundoff on a free column (``FarkasRejectOpen``, ``lp/simplex/primal.rs``);
        ``solve_lp_std(engine="rust")`` decides it through the phase-1 proof and the
        exact dual correction. Its verdicts are certificates (``gap_certified``) or
        a verified point, never a guess."""
        import scipy.sparse as sp

        from discopt.solvers import lp_milp_highs as H

        rlo, rhi, lb, ub, _ = self._cfg
        A = self._A
        m, n = A.shape
        full = sp.hstack([A, -sp.identity(m, format="csc")], format="csc")
        xl = np.concatenate([np.where(lb > -_INF, lb, -H.INF), np.where(rlo > -_INF, rlo, -H.INF)])
        xu = np.concatenate([np.where(ub < _INF, ub, H.INF), np.where(rhi < _INF, rhi, H.INF)])
        sf = H.StdForm.from_arrays(np.zeros(n + m), full, np.zeros(m), xl, xu, 0.0)
        left = max(stop - time.perf_counter(), 1e-3)
        out = H.solve_lp_std(sf, time_limit=left, engine="rust")
        if out.status == "infeasible" and out.gap_certified:
            return INFEASIBLE
        if out.status == "optimal" and out.x is not None:
            self._ladder_x = np.asarray(out.x, float)[:n]
            return OPTIMAL
        return OTHER

    def presolve_only(self, stop: float) -> bool:
        return bool(interruptible(self.handle.presolve_only, False))

    def point(self) -> np.ndarray:
        if self._ladder_x is not None:
            return self._ladder_x.copy()
        x = np.asarray(self._last.x, dtype=np.float64).copy()
        if self._xc_map is not None:
            keep, val = self._xc_map
            full = val.copy()
            full[keep] = x
            x = np.asarray(full, dtype=np.float64)
        return self._snap(x)

    def _snap(self, x: np.ndarray) -> np.ndarray:
        """``x`` with its nearly integral entries made integral, when no row or bound of
        the set is violated by more than before; else ``x`` (#2720).

        The simplex meets a bound to its tolerance, so a vertex on integral data comes
        back about 5e-10 off. The block swaps carry a certificate to another block's
        element only through a check at 1e-9 (``BlockMaster.verify``), which such a point
        fails by the sum over a row: on MIPcc27 ``hole9`` 64 of 360 carries passed
        against 344 with HiGHS's points, and each refusal is one more probe."""
        r = np.round(x)
        y = np.where(np.abs(x - r) <= _SNAP_TOL, r, x)
        if np.array_equal(x, y):
            return x
        rlo, rhi, lb, ub, _ = self._cfg

        def violation(v: np.ndarray) -> float:
            act = np.asarray(self._A @ v)
            return max(
                float(np.max(part, initial=0.0)) for part in (rlo - act, act - rhi, lb - v, v - ub)
            )

        return y if violation(y) <= violation(x) else x

    def last_nodes(self) -> int:
        return 0 if self._last is None else int(self._last.nodes)

    def mip_tol(self) -> float:
        return MIP_FEASIBILITY_TOLERANCE

    @contextlib.contextmanager
    def lp_tolerance(self, tol: float) -> Iterator[None]:
        # The Rust simplex's audit tolerance is fixed; the repair's verdict is still
        # judged by ``mip_tol`` arithmetic in ``_Engine._witness``.
        yield
