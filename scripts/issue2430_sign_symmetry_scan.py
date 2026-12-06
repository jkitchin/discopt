"""#2430 generality gate: sign-flip (reflection) symmetries of native-kernel specs.

Entry experiment for performance-plan section 131, Task 1: does a reflection symmetry
with unbroken symmetric boxes occur in a class of kernel-admitted MINLPLib models, or
only in ``orth_d3m6``? Usage::

    python -u scripts/issue2430_sign_symmetry_scan.py NAMES.txt NL_DIR [--shard K/N]

For each instance it captures the MAIN ``solve_spatial_tree_py`` call (the solve is
aborted there, so nothing after it runs), applies the kernel presolve as the solver
does, and searches the spec for sign flips ``x_j -> -x_j`` over a set of columns:

* one sign bit per column over GF(2); ``w = x^p`` gives ``bit_w = p * bit_x``; a
  bilinear ``w = x y`` gives ``bit_w = bit_x + bit_y``; an affine-form product needs
  every column of one side to share a bit and a zero constant on a flipped side;
* a column with a cost, a box that is not ``lo == -hi`` (finite, nonzero), or one
  touched by an affine square / sqrt / power term, a univariate atom or a norm term,
  is pinned (bit 0);
* a linear row needs a mirrored partner (same support, same absolute coefficients,
  same rhs) or pins its columns; with partners, its sign-differing columns share a bit.

Every nullspace basis vector is then verified exactly and independently of the GF(2)
derivation: the flipped row multiset equals the row multiset, and every term maps to
itself. Prints one line per instance and ends with the executed-verification count;
exits non-zero when nothing was verified (CLAUDE.md section 6). Errors are not caught
(section 7) except the deliberate abort at the captured call.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np


class _Captured(BaseException):
    """Raised from the spy to stop the solve at the main kernel call."""


def _pin_sets(call: dict) -> set[int]:
    pinned: set[int] = set()
    up = np.asarray(call.get("uni_ptr") if call.get("uni_ptr") is not None else [0])
    if len(up) > 1:
        pinned.update(int(j) for j in np.asarray(call["uni_cols"]))
        pinned.update(int(w) for w in np.asarray(call["uni_meta"])[0::4])
    ns = call.get("norm_spec")
    if ns is not None and len(ns):
        a = [float(v) for v in np.asarray(ns)]
        pos = 1
        for _ in range(int(a[0])):
            pinned.add(int(a[pos]))
            d = int(a[pos + 1])
            pos += 2
            for _ in range(d):
                k = int(a[pos])
                pinned.update(int(v) for v in a[pos + 1 : pos + 1 + k])
                pos += 1 + 2 * k + 1
        assert pos == len(a), "norm_spec parse"
    return pinned


def detect(call: dict):
    """Return (generators, n_free, n_checks); each generator is
    ``(verified, flipped_nonfixed_original_cols, any_integer, private_col)``, where
    ``private_col`` is the free column of the echelon form, flipped by this generator
    and by no other."""
    n = int(call["n_cols"])
    n_orig = int(call["n_orig"])
    lo = np.asarray(call["global_lo"], dtype=float)
    hi = np.asarray(call["global_hi"], dtype=float)
    c = np.asarray(call["c"], dtype=float)
    integ = np.asarray(call.get("integrality", np.zeros(n)))
    eqs: list[set[int]] = []

    def zero(j):
        eqs.append({int(j)})

    def same(i, j):
        if int(i) != int(j):
            eqs.append({int(i), int(j)})

    for j in range(n):
        if c[j] != 0.0 or not (np.isfinite(lo[j]) and abs(lo[j]) < 1e19 and lo[j] == -hi[j]):
            zero(j)
    for j in _pin_sets(call):
        zero(j)
    kinds = np.asarray(call["term_kind"])
    ti, tj, to, tp = call["term_i"], call["term_j"], call["term_out"], call["term_p"]
    tk = call["term_cst"]
    for k in range(len(kinds)):
        i, out, p = int(ti[k]), int(to[k]), int(tp[k])
        if kinds[k] == 0:
            eqs.append({out} ^ {i} ^ {int(tj[k])} if i != int(tj[k]) else {out})
        elif kinds[k] == 1:
            if p % 2 == 0:
                zero(out)
            else:
                same(out, i)
        elif kinds[k] == 2 and tk[k] == 0.0:
            zero(out)
        else:
            zero(out)
            zero(i)
            if int(tj[k]) >= 0:
                zero(tj[k])
    ap, bp = call["blf_a_ptr"], call["blf_b_ptr"]
    for k, w in enumerate(call["blf_w"]):
        a = [int(x) for x in call["blf_a_cols"][ap[k] : ap[k + 1]]]
        b = [int(x) for x in call["blf_b_cols"][bp[k] : bp[k + 1]]]
        for grp, g0 in ((a, call["blf_a_const"][k]), (b, call["blf_b_const"][k])):
            for x in grp[1:]:
                same(grp[0], x)
            if g0 != 0.0 and grp:
                zero(grp[0])
        s = {int(w)}
        if a:
            s ^= {a[0]}
        if b:
            s ^= {b[0]}
        eqs.append(s)
    rp = call["fixed_row_ptr"]
    rows = []
    for r in range(len(rp) - 1):
        cols = np.asarray(call["fixed_cols"][rp[r] : rp[r + 1]])
        co = np.asarray(call["fixed_coeffs"][rp[r] : rp[r + 1]])
        o = np.argsort(cols)
        rows.append(
            (
                tuple(int(x) for x in cols[o]),
                tuple(float(x) for x in co[o]),
                float(call["fixed_rhs"][r]),
            )
        )
    by_key = defaultdict(list)
    for r, (cols, co, rhs) in enumerate(rows):
        by_key[(cols, tuple(abs(x) for x in co), rhs)].append(r)
    for r, (cols, co, rhs) in enumerate(rows):
        partners = [
            q for q in by_key[(cols, tuple(abs(x) for x in co), rhs)] if q != r and rows[q][1] != co
        ]
        if not partners:
            for j in cols:
                zero(j)
            continue
        dset = None
        for q in partners:
            d = {cols[t] for t in range(len(cols)) if rows[q][1][t] != co[t]}
            dset = d if dset is None else (dset & d)
        for j in cols:
            if j not in dset:
                zero(j)
        dl = sorted(dset)
        for j in dl[1:]:
            same(dl[0], j)
    m = np.zeros((len(eqs), n), dtype=np.uint8)
    for r, s in enumerate(eqs):
        for j in s:
            m[r, j] ^= 1
    piv = []
    row = 0
    for col in range(n - 1, -1, -1):
        if row >= len(m):
            break
        nz = np.nonzero(m[row:, col])[0]
        if len(nz) == 0:
            continue
        pr = row + nz[0]
        m[[row, pr]] = m[[pr, row]]
        others = np.nonzero(m[:, col])[0]
        others = others[others != row]
        m[others] ^= m[row]
        piv.append(col)
        row += 1
    pset = set(piv)
    free = [j for j in range(n) if j not in pset]
    row_set = defaultdict(int)
    for key in rows:
        row_set[key] += 1
    out = []
    n_checks = 0
    for f in free:
        g = np.zeros(n, dtype=np.uint8)
        g[f] = 1
        for r, pc in enumerate(piv):
            if m[r, f]:
                g[pc] = 1
        if lo[f] == hi[f]:
            continue
        s = 1.0 - 2.0 * g
        img = defaultdict(int)
        for cols, co, rhs in rows:
            img[(cols, tuple(float(co[t] * s[cols[t]]) for t in range(len(cols))), rhs)] += 1
            n_checks += 1
        good = img == row_set and all(lo[j] == -hi[j] and c[j] == 0 for j in np.nonzero(g)[0])
        good = good and not any(g[j] for j in _pin_sets(call))
        for k in range(len(kinds)):
            i, o_, p = int(ti[k]), int(to[k]), int(tp[k])
            n_checks += 1
            if kinds[k] == 0:
                good &= s[o_] == s[i] * s[int(tj[k])]
            elif kinds[k] == 1:
                good &= s[o_] == s[i] ** p
            elif kinds[k] == 2 and tk[k] == 0.0:
                good &= s[o_] == 1
            else:
                good &= s[o_] == 1 and s[i] == 1 and (int(tj[k]) < 0 or s[int(tj[k])] == 1)
        for k, w in enumerate(call["blf_w"]):
            a = call["blf_a_cols"][ap[k] : ap[k + 1]]
            b = call["blf_b_cols"][bp[k] : bp[k + 1]]
            n_checks += 1
            sa = {s[int(x)] for x in a} or {1.0}
            sb = {s[int(x)] for x in b} or {1.0}
            good &= len(sa) == 1 and len(sb) == 1 and s[int(w)] == min(sa) * min(sb)
            good &= not (min(sa) < 0 and call["blf_a_const"][k] != 0)
            good &= not (min(sb) < 0 and call["blf_b_const"][k] != 0)
        nonfixed = [int(j) for j in np.nonzero(g[:n_orig])[0] if hi[j] > lo[j]]
        out.append((bool(good), nonfixed, bool(any(integ[j] for j in nonfixed)), int(f)))
    return out, len(free), n_checks


def capture(path: str, time_limit: float = 60.0) -> dict | None:
    """The MAIN kernel call of ``path``'s default solve, kernel-presolved as the solver
    would; ``None`` when the solve never reaches the native kernel tree."""
    import discopt._rust as R
    from discopt.modeling.core import from_nl

    orig = R.solve_spatial_tree_py
    got: dict = {}

    def spy(*a, **k):
        if (k.get("max_nodes") or 0) > 1:
            got.update({kk: vv for kk, vv in k.items() if not callable(vv)})
            raise _Captured
        return orig(*a, **k)

    R.solve_spatial_tree_py = spy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_nl(path).solve(time_limit=time_limit)
    except _Captured:
        pass
    finally:
        R.solve_spatial_tree_py = orig
    return got or None


def main() -> int:
    import discopt._rust as R

    names = [ln.strip() for ln in open(sys.argv[1]) if ln.strip()]
    nl_dir = sys.argv[2]
    if len(sys.argv) > 4 and sys.argv[3] == "--shard":
        k, n = (int(v) for v in sys.argv[4].split("/"))
        names = names[k::n]
    print("discopt._rust:", R.__file__, flush=True)
    n_scanned = n_checks_total = n_hits = 0
    for nm in names:
        t = time.time()
        call = capture(os.path.join(nl_dir, nm + ".nl"))
        if call is None:
            print(f"{nm} not_kernel {time.time() - t:.1f}s", flush=True)
            continue
        gens, n_free, n_checks = detect(call)
        n_scanned += 1
        n_checks_total += n_checks
        ok = [g for g in gens if g[0] and g[1]]
        n_hits += bool(ok)
        print(
            f"{nm} cols={call['n_cols']} n_orig={call['n_orig']} free={n_free} "
            f"checks={n_checks} verified={len(ok)} "
            f"unverified={sum(1 for g in gens if not g[0])} "
            f"gens={[(g[1], 'int' if g[2] else 'cont') for g in ok]} {time.time() - t:.1f}s",
            flush=True,
        )
    print(f"scanned {n_scanned} hits {n_hits} checks {n_checks_total}", flush=True)
    return 0 if n_checks_total else 1


if __name__ == "__main__":
    sys.exit(main())
