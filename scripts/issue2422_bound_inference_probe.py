"""#2422 entry experiment: can bound inference finitize the columns the native
kernel producer declines on?

For each ``.nl`` instance the script solves with ``time_limit=3`` and intercepts the
first ``build_spatial_kernel_spec`` call, capturing the model and the presolved box
the solver hands the producer (after root FBBT, nonlinear forward tightening, the
linear-subsystem bootstrap and root OBBT). It then runs one of three arms on that box:

``obbt``
    Up to ``--rounds`` rounds of OBBT over the root relaxation, open columns only:
    build the uniform relaxation at the current box (every envelope row its finite
    bounds allow, plus all linear rows), minimize and maximize each column with an
    infinite bound, adopt the finite optima on original columns (outward pad
    ``1e-6 * max(1, |v|)``), rebuild. This is the issue's step 1.
``cutoff``
    The same, with the objective row ``c'x <= z* + 1e-4 * max(1, |z*|)`` added,
    ``z*`` being the instance's reference optimum (``=opt=`` / ``=best=`` in
    ``minlplib.solu``). No seed incumbent can do better, so this is the best case
    for optimality-based tightening.
``ceiling``
    Replace every infinite original bound by an ARTIFICIAL ``+-C`` (``C = 1e2``, then
    ``1e3``) and ask the producer whether it would accept. Unsound, measurement only:
    it bounds what ANY bound inference could buy, because an instance the producer
    declines at an arbitrary finite box is declined for something other than its
    bounds (a term family, an aux pole, an objective with no envelope).

The LPs are scipy's HiGHS: this is an experiment, not a tightening the solver
adopts, so the exact-oracle and Neumaier-Shcherbina rules of ``_relax/obbt.py`` do not
apply. The script prints an executed-probe count and exits non-zero when it is 0.

Usage::

    python -u scripts/issue2422_bound_inference_probe.py --mode obbt  DIR/*.nl
    python -u scripts/issue2422_bound_inference_probe.py --mode cutoff \
        --solu DIR/minlplib.solu DIR/*.nl
    python -u scripts/issue2422_bound_inference_probe.py --mode ceiling DIR/*.nl
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import discopt
import discopt._relax.spatial_producer as spm
import numpy as np
import scipy.sparse as sp
from discopt.modeling.core import from_nl, objective_sense_sign
from scipy.optimize import linprog

_ORIG_BUILD = spm.build_spatial_kernel_spec


class _Captured(Exception):
    pass


def capture(path: str):
    """``(model, lb, ub)`` at the first producer call, or ``None`` if never called."""
    cap: dict = {}

    def _hook(model, bounds=None, deadline=None):
        cap["model"] = model
        cap["lb"] = np.asarray(bounds[0], dtype=np.float64).copy()
        cap["ub"] = np.asarray(bounds[1], dtype=np.float64).copy()
        raise _Captured()

    spm.build_spatial_kernel_spec = _hook
    try:
        from_nl(path).solve(time_limit=3)
    except _Captured:
        pass
    finally:
        spm.build_spatial_kernel_spec = _ORIG_BUILD
    if "model" not in cap:
        return None
    return cap["model"], cap["lb"], cap["ub"]


def relax(model, lb, ub):
    """The producer's own build (``spatial_producer._build``) at ``[lb, ub]``."""
    from discopt._relax.uniform_relax import build_uniform_relaxation

    return build_uniform_relaxation(
        model, box=(lb, ub), skip_separable_floor=True, skip_convex_lift=True
    )


def open_columns(rel) -> np.ndarray:
    bounds = np.asarray(rel.model._bounds, dtype=np.float64)
    return np.flatnonzero(~np.isfinite(bounds).all(axis=1))


def lp_range(rel, cols, cutoff):
    """``{col: (min, max)}`` over the relaxation LP; ``None`` = unbounded/failed."""
    m = rel.model
    n_col = len(m._bounds)
    b = None if m._b_ub is None else np.asarray(m._b_ub, dtype=np.float64).ravel()
    A = None
    if b is not None and b.size:
        A = m._A_ub if sp.issparse(m._A_ub) else np.asarray(m._A_ub, dtype=np.float64)
        A = sp.csr_matrix(A).reshape(b.size, n_col)
    else:
        b = None
    if cutoff is not None:
        row = sp.csr_matrix(np.asarray(m._c, dtype=np.float64).reshape(1, -1))
        rhs = np.array([cutoff - float(m._obj_offset)])
        A = row if A is None else sp.vstack([A, row], format="csr")
        b = rhs if b is None else np.concatenate([b, rhs])
    box = [
        (lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None) for lo, hi in m._bounds
    ]
    out = {}
    for j in cols:
        ends = []
        for sense in (1.0, -1.0):  # min x_j, then max x_j
            c = np.zeros(n_col)
            c[j] = sense
            r = linprog(c, A_ub=A, b_ub=b, bounds=box, method="highs")
            ends.append(sense * r.fun if r.status == 0 else None)
        out[int(j)] = tuple(ends)
    return out


def run_obbt(model, lb, ub, n_orig, rounds, cutoff):
    lb, ub = lb.copy(), ub.copy()
    n_probe = 0
    for rd in range(rounds + 1):
        rel = relax(model, lb, ub)
        bad = open_columns(rel)
        if bad.size == 0:
            return f"finite after {rd} round(s)", lb, ub, n_probe
        if rd == rounds:
            break
        rng = lp_range(rel, bad, cutoff)
        n_probe += len(rng)
        changed = 0
        for j, (lo, hi) in rng.items():
            if j >= n_orig:
                continue  # the producer reads aux bounds from the build, not from us
            if not np.isfinite(lb[j]) and lo is not None:
                lb[j] = lo - 1e-6 * max(1.0, abs(lo))
                changed += 1
            if not np.isfinite(ub[j]) and hi is not None:
                ub[j] = hi + 1e-6 * max(1.0, abs(hi))
                changed += 1
        if changed == 0:
            break
    n_o = int(np.sum(~(np.isfinite(lb) & np.isfinite(ub))))
    n_a = int(np.sum(bad >= n_orig))
    return f"open: {n_o} original, {n_a} aux", lb, ub, n_probe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("obbt", "cutoff", "ceiling"), required=True)
    ap.add_argument("--solu", default=None)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args()
    print("discopt", discopt.__file__, flush=True)

    solu: dict[str, float] = {}
    if args.mode == "cutoff":
        if not args.solu:
            ap.error("--mode cutoff needs --solu")
        for line in open(args.solu):
            t = line.split()
            if len(t) >= 3 and t[0] in ("=opt=", "=best="):
                solu[t[1]] = float(t[2])

    n_exec = 0
    accepted: list[str] = []
    reached = 0
    for path in args.paths:
        name = os.path.basename(path)[:-3]
        t0 = time.perf_counter()
        got = capture(path)
        if got is None:
            print(f"{name}: producer never called", flush=True)
            continue
        reached += 1
        model, lb, ub = got
        n_orig = len(lb)
        rel0 = relax(model, lb, ub)
        bad0 = open_columns(rel0)
        head = (
            f"{name}: n_orig={n_orig} open_orig={int(np.sum(bad0 < n_orig))} "
            f"open_aux={int(np.sum(bad0 >= n_orig))} "
            f"obj_bound_valid={rel0.model._objective_bound_valid}"
        )
        if args.mode == "ceiling":
            verdicts = []
            ok = False
            for big in (1e2, 1e3):
                lb2 = np.where(np.isfinite(lb), lb, np.minimum(-big, ub - big))
                ub2 = np.where(np.isfinite(ub), ub, np.maximum(big, lb2 + big))
                rel = relax(model, lb2, ub2)
                fams = [
                    k
                    for k, v in (
                        ("trilinear", rel.trilinear_map),
                        ("multilinear", rel.multilinear_map),
                        ("ratio", rel.ratio_map),
                        ("composite", rel.composite_multivar_specs),
                    )
                    if v
                ]
                fams += sorted({s[0] for s in rel.univariate_atom_specs if s[0] != "sqrt"})
                ok = _ORIG_BUILD(model, bounds=(lb2, ub2)) is not None
                n_exec += 1
                verdicts.append(
                    f"C={big:g}: aux finite={open_columns(rel).size == 0} "
                    f"obj_valid={rel.model._objective_bound_valid} families={fams} accept={ok}"
                )
                if ok:
                    break
            if ok:
                accepted.append(name)
            print(f"{head}\n   " + "\n   ".join(verdicts), flush=True)
            continue

        cutoff = None
        if args.mode == "cutoff":
            if name not in solu:
                print(f"{head}\n   no reference value; skipped", flush=True)
                continue
            z = objective_sense_sign(model) * solu[name]  # internal (min) space
            cutoff = z + 1e-4 * max(1.0, abs(z))
        status, lb2, ub2, n_probe = run_obbt(model, lb, ub, n_orig, args.rounds, cutoff)
        n_exec += n_probe
        ok = status.startswith("finite") and _ORIG_BUILD(model, bounds=(lb2, ub2)) is not None
        if ok:
            accepted.append(name)
        print(
            f"{head}\n   => {status}; producer accepts: {ok} ({time.perf_counter() - t0:.1f} s)",
            flush=True,
        )

    print(f"\nreached the producer: {reached}/{len(args.paths)}")
    print(f"producer accepts after the {args.mode} arm: {len(accepted)} {accepted}")
    print(f"executed probes: {n_exec}")
    return 0 if n_exec else 1


if __name__ == "__main__":
    sys.exit(main())
