"""Sign-flip (reflection) symmetry of a native spatial-kernel spec, and its breaking (#2430).

A *sign flip* negates a set ``S`` of kernel columns, ``x_j -> -x_j`` for ``j`` in ``S``.
When it maps the spec's feasible set onto itself and leaves the objective unchanged,
every feasible point has a mirror image of equal value, and the tree explores both
halves of each orbit. Kissing-number models (MINLPLib ``knp*``) and frames of unit
vectors (``orth_d3m6``) carry several such flips that their symmetry-breaking rows do
not remove; breaking them shrinks the tree by a large factor (performance-plan
section 132).

**Detection.** One sign bit per column, solved over GF(2):

* a column with a nonzero cost, a box that is not ``lo == -hi`` (finite), or one
  touched by an affine square with a constant, a sqrt, an affine power, a univariate
  atom or a norm term, is pinned (bit 0);
* a monomial ``w = x^p`` gives ``bit_w = p * bit_x``; an affine square ``(c x)^2`` pins
  ``w``; a bilinear ``w = x y`` gives ``bit_w = bit_x + bit_y``; an affine-form product
  ``w = (A x + a0)(B x + b0)`` needs every column of a side to share one bit, a zero
  constant on a side that may flip, and ``bit_w = bit_A + bit_B``;
* a linear row needs a mirrored partner (same support, same absolute coefficients,
  same right-hand side) or pins its columns; with partners, the columns where they
  differ share one bit and the others are pinned.

The free columns of the echelon form index a basis ``g_1..g_k`` of the solution space;
``g_i`` flips its free column ``f_i`` and no other basis vector does. Each ``g_i`` is
then **verified exactly**, independently of the GF(2) derivation: the flipped multiset
of rows equals the multiset of rows, every term maps to itself, and every flipped
column has ``lo == -hi`` and no cost. A generator that fails is dropped and counted.

**Breaking.** ``global_lo[f_i] = 0`` for every verified generator. Sound: let ``G`` be
the group the verified generators generate (commuting involutions). For a feasible
``x``, let ``h`` be the product of the ``g_i`` with ``x_{f_i} < 0``. Since ``g_j`` leaves
``f_i`` alone for ``j != i``, ``h(x)_{f_i} = |x_{f_i}|`` for every ``i``, so ``h(x)`` lies
in the restricted box; it is feasible because each ``g_i`` maps the feasible set onto
itself, and it has the same objective because no flipped column has a cost. So the
restricted problem has the same optimal value, and a lower bound on it is a lower
bound on the original. This holds for the spec's own feasible set whether or not the
spec is an exact lift of the model: incumbents are still verified on the model, and a
model point outside the half space (from the primal hook) is only ever used for its
value.

Integer columns may flip: with ``lo == -hi`` the mirror of an integer is an integer.
"""

from __future__ import annotations

import collections
from collections import defaultdict

import numpy as np

#: Probe counters (CLAUDE.md section 6): calls, applied, generators, verified,
#: dropped (failed the exact verification), declined reasons.
SIGN_SYMMETRY_STATS: "collections.Counter[str]" = collections.Counter()


def _pinned_by_atoms(spec: dict) -> set[int]:
    """Columns a univariate atom or a norm term touches."""
    pinned: set[int] = set()
    up = spec.get("uni_ptr")
    if up is not None and len(up) > 1:
        pinned.update(int(j) for j in np.asarray(spec["uni_cols"]).tolist())
        pinned.update(int(w) for w in np.asarray(spec["uni_meta"])[0::4].tolist())
    ns = spec.get("norm_spec")
    if ns is not None and len(ns):
        a = [float(v) for v in np.asarray(ns, dtype=np.float64)]
        pos = 1
        for _ in range(int(a[0])):
            pinned.add(int(a[pos]))
            d = int(a[pos + 1])
            pos += 2
            for _ in range(d):
                k = int(a[pos])
                pinned.update(int(v) for v in a[pos + 1 : pos + 1 + k])
                pos += 1 + 2 * k + 1
        if pos != len(a):
            raise ValueError(f"norm_spec has {len(a)} entries, parsed {pos}")
    return pinned


def _rows(spec: dict) -> list[tuple[tuple[int, ...], tuple[float, ...], float]]:
    rp = np.asarray(spec["fixed_row_ptr"])
    cols_all = np.asarray(spec["fixed_cols"])
    co_all = np.asarray(spec["fixed_coeffs"], dtype=np.float64)
    rhs = np.asarray(spec["fixed_rhs"], dtype=np.float64)
    rows = []
    for r in range(len(rp) - 1):
        cols = cols_all[rp[r] : rp[r + 1]]
        co = co_all[rp[r] : rp[r + 1]]
        o = np.argsort(cols, kind="stable")
        rows.append((tuple(int(x) for x in cols[o]), tuple(float(x) for x in co[o]), float(rhs[r])))
    return rows


def _verify(spec: dict, s: np.ndarray, rows, row_set, pinned: set[int]) -> tuple[bool, int]:
    """Exact check that the sign vector ``s`` (entries +-1) maps the spec onto itself.
    Returns ``(ok, n_checks)``."""
    lo = np.asarray(spec["global_lo"], dtype=np.float64)
    hi = np.asarray(spec["global_hi"], dtype=np.float64)
    c = np.asarray(spec["c"], dtype=np.float64)
    flipped = np.nonzero(s < 0)[0]
    n_checks = len(flipped)
    ok = all(lo[j] == -hi[j] and np.isfinite(lo[j]) and c[j] == 0.0 for j in flipped)
    ok = ok and not any(int(j) in pinned for j in flipped)
    img: dict = defaultdict(int)
    for cols, co, rhs in rows:
        img[(cols, tuple(co[t] * s[cols[t]] for t in range(len(cols))), rhs)] += 1
        n_checks += 1
    ok = ok and img == row_set
    kinds = np.asarray(spec["term_kind"])
    ti, tj, to, tp = spec["term_i"], spec["term_j"], spec["term_out"], spec["term_p"]
    tk = spec["term_cst"]
    for k in range(len(kinds)):
        i, o_, p = int(ti[k]), int(to[k]), int(tp[k])
        n_checks += 1
        if kinds[k] == 0:
            ok = ok and s[o_] == s[i] * s[int(tj[k])]
        elif kinds[k] == 1:
            ok = ok and p >= 0 and s[o_] == s[i] ** p
        elif kinds[k] == 2 and float(tk[k]) == 0.0:
            ok = ok and s[o_] == 1
        else:
            ok = ok and s[o_] == 1 and s[i] == 1 and (int(tj[k]) < 0 or s[int(tj[k])] == 1)
    ap, bp = spec["blf_a_ptr"], spec["blf_b_ptr"]
    for k, w in enumerate(spec["blf_w"]):
        a = spec["blf_a_cols"][ap[k] : ap[k + 1]]
        b = spec["blf_b_cols"][bp[k] : bp[k + 1]]
        n_checks += 1
        sa = {float(s[int(x)]) for x in a} or {1.0}
        sb = {float(s[int(x)]) for x in b} or {1.0}
        ok = ok and len(sa) == 1 and len(sb) == 1 and s[int(w)] == min(sa) * min(sb)
        ok = ok and not (min(sa) < 0 and float(spec["blf_a_const"][k]) != 0.0)
        ok = ok and not (min(sb) < 0 and float(spec["blf_b_const"][k]) != 0.0)
    return bool(ok), n_checks


def detect_sign_symmetries(spec: dict) -> tuple[list[tuple[int, np.ndarray]], dict]:
    """Verified sign-flip generators of ``spec``: a list of ``(private_col, flipped)``
    with ``flipped`` the sorted flipped columns; ``private_col`` is flipped by this
    generator and by no other in the list. Returns ``([], info)`` when the spec cannot
    be read (``info["declined"]`` names why)."""
    from discopt._relax.spatial_presolve import _KNOWN_KEYS

    info: dict = {"declined": None, "n_free": 0, "n_dropped": 0, "n_checks": 0}
    unknown = sorted(k for k in spec if k not in _KNOWN_KEYS)
    if unknown:
        info["declined"] = "unknown_key"
        return [], info
    n = int(spec["n_cols"])
    lo = np.asarray(spec["global_lo"], dtype=np.float64)
    hi = np.asarray(spec["global_hi"], dtype=np.float64)
    c = np.asarray(spec["c"], dtype=np.float64)
    pinned = _pinned_by_atoms(spec)
    eqs: list[set[int]] = []

    def zero(j):
        eqs.append({int(j)})

    def same(i, j):
        if int(i) != int(j):
            eqs.append({int(i), int(j)})

    for j in range(n):
        if c[j] != 0.0 or not (np.isfinite(lo[j]) and lo[j] == -hi[j]) or j in pinned:
            zero(j)
    kinds = np.asarray(spec["term_kind"])
    ti, tj, to, tp = spec["term_i"], spec["term_j"], spec["term_out"], spec["term_p"]
    tk = spec["term_cst"]
    for k in range(len(kinds)):
        i, out, p = int(ti[k]), int(to[k]), int(tp[k])
        if kinds[k] == 0:
            j2 = int(tj[k])
            eqs.append({out} ^ {i} ^ {j2} if i != j2 else {out})
        elif kinds[k] == 1 and p >= 0:
            if p % 2 == 0:
                zero(out)
            else:
                same(out, i)
        elif kinds[k] == 2 and float(tk[k]) == 0.0:
            zero(out)
        else:
            zero(out)
            zero(i)
            if int(tj[k]) >= 0:
                zero(tj[k])
    ap, bp = spec["blf_a_ptr"], spec["blf_b_ptr"]
    for k, w in enumerate(spec["blf_w"]):
        a = [int(x) for x in spec["blf_a_cols"][ap[k] : ap[k + 1]]]
        b = [int(x) for x in spec["blf_b_cols"][bp[k] : bp[k + 1]]]
        for grp, g0 in ((a, spec["blf_a_const"][k]), (b, spec["blf_b_const"][k])):
            for x in grp[1:]:
                same(grp[0], x)
            if float(g0) != 0.0 and grp:
                zero(grp[0])
        e = {int(w)}
        if a:
            e ^= {a[0]}
        if b:
            e ^= {b[0]}
        eqs.append(e)
    rows = _rows(spec)
    by_key: dict = defaultdict(list)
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
        dset: set[int] | None = None
        for q in partners:
            d = {cols[t] for t in range(len(cols)) if rows[q][1][t] != co[t]}
            dset = d if dset is None else (dset & d)
        assert dset is not None
        for j in cols:
            if j not in dset:
                zero(j)
        dl = sorted(dset)
        for j in dl[1:]:
            same(dl[0], j)
    # GF(2) elimination, pivoting from the last column so the private (free) columns
    # are the lowest-indexed ones of each class (original columns come first).
    m = np.zeros((len(eqs), n), dtype=np.uint8)
    for r, e in enumerate(eqs):
        for j in e:
            m[r, j] ^= 1
    piv: list[int] = []
    row = 0
    for col in range(n - 1, -1, -1):
        if row >= len(m):
            break
        nz = np.nonzero(m[row:, col])[0]
        if len(nz) == 0:
            continue
        pr = row + int(nz[0])
        m[[row, pr]] = m[[pr, row]]
        others = np.nonzero(m[:, col])[0]
        others = others[others != row]
        m[others] ^= m[row]
        piv.append(col)
        row += 1
    pset = set(piv)
    free = [j for j in range(n) if j not in pset]
    info["n_free"] = len(free)
    row_set: dict = defaultdict(int)
    for key in rows:
        row_set[key] += 1
    gens: list[tuple[int, np.ndarray]] = []
    for f in free:
        if lo[f] == hi[f]:
            continue  # flipping a column fixed at 0 changes nothing
        g = np.zeros(n, dtype=np.uint8)
        g[f] = 1
        for r, pc in enumerate(piv):
            if m[r, f]:
                g[pc] = 1
        ok, n_checks = _verify(spec, 1.0 - 2.0 * g.astype(np.float64), rows, row_set, pinned)
        info["n_checks"] += n_checks
        if ok:
            gens.append((int(f), np.nonzero(g)[0].astype(np.int64)))
        else:
            info["n_dropped"] += 1
    return gens, info


def break_sign_symmetries(spec: dict) -> tuple[dict, dict]:
    """``(spec', info)``: ``spec`` with ``global_lo[f] = 0`` on the private column of
    every verified sign-flip generator (module docstring). ``spec`` is not modified;
    when nothing is found ``spec'`` is ``spec`` itself."""
    SIGN_SYMMETRY_STATS["calls"] += 1
    gens, info = detect_sign_symmetries(spec)
    SIGN_SYMMETRY_STATS["checks"] += int(info["n_checks"])
    SIGN_SYMMETRY_STATS["dropped"] += int(info["n_dropped"])
    if info["declined"] is not None:
        SIGN_SYMMETRY_STATS["declined_" + info["declined"]] += 1
    info["generators"] = gens
    if not gens:
        return spec, info
    out = dict(spec)
    lo = np.array(spec["global_lo"], dtype=np.float64, copy=True)
    for f, _flipped in gens:
        lo[f] = 0.0
    out["global_lo"] = lo
    SIGN_SYMMETRY_STATS["applied"] += 1
    SIGN_SYMMETRY_STATS["generators"] += len(gens)
    return out, info
