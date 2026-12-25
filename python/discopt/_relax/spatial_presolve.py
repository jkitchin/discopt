"""Column-eliminating presolve of a native spatial-kernel spec (#2168, reopened by #2430).

The native spatial kernel (``discopt._rust.solve_spatial_tree_py``) receives a
:func:`~discopt._relax.spatial_producer.build_spatial_kernel_spec` spec: linear
``<=`` rows, lifted terms (``term_kind`` 0=bilinear, 1=monomial, 2=affine square,
3=sqrt, 4=affine power) and affine-form products (BLF, ``w = (A x + a0)(B x + b0)``).
:func:`presolve_spec` rewrites that spec into an equivalent one with fewer free
columns, the reductions SCIP's presolve applies and the kernel otherwise never
sees (#2142 / performance-plan sections 115-116: discopt's own tree certifies GDPlib
``cstr`` under the homogenized hull on SCIP's presolved model and not on its own).

Reductions, iterated to closure:

1. **Fixings.** The kernel's own root propagation (``propagate_spec_py``) on the
   global box; a column with ``lo == hi`` exactly is fixed. A pair of opposite
   support-1 rows fixes its column too.
2. **Fixed-column substitution.** A fixed column is moved into the right-hand side
   of every row and into the constant of every BLF side and term input:

   * a bilinear term (kind 0) with a fixed factor becomes the linear equality
     ``w = v * x`` (two rows); a BLF with a constant side likewise;
   * a kind 1-4 term with a fixed input fixes its output to ``f(v)``.

   A fixed column keeps its index, its box ``[v, v]`` and its objective
   coefficient, so nothing has to be reconstructed for it.
3. **Doubleton aggregation.** A pair of opposite parallel rows of support 2 is the
   equality ``a_p x_p + a_q x_q = b``; one column is eliminated as
   ``x_p := a x_q + c`` and substituted everywhere:

   * an affine input of a monomial becomes an affine square / affine power, an
     affine input of a kind 2/3/4 term composes into its affine map, a bilinear
     factor turns the term into a BLF, a BLF side absorbs it directly;
   * only a unit multiplier ``a = +-1`` is used (a rename; #2430 measured a scaled
     elimination degrading the node LP, see ``_elim_cost``);
   * a term or BLF *output* is eliminated only when ``c == 0`` (a BLF / bilinear
     output with ``a = -1`` by negating one side; a kind 1-4 output only when
     ``a == 1``); the representative then carries the product;
   * the representative is chosen so that outputs, integers and objective columns
     survive; an integer column is eliminated only with integral ``c``, and its
     representative inherits the integrality (``x_q = (x_p - c) / a`` is then
     integral);
   * the eliminated column's box is intersected into its representative's
     (rounded outward).
4. **Row cleanup.** Empty rows are checked and dropped, parallel duplicates keep the
   minimum right-hand side.

**Not done: multi-aggregation** (the issue's optional stage 4). SCIP's eight
multi-aggregations on cstr eliminate a BLF *output* into its linear context
(``w := x62 - x67 - 0.99``), which the kernel cannot express: a BLF needs one output
column. The two expressible variants were built and measured on cstr (10k-node
bound, seeded kernel harness, stages 1-3 alone 2.28): eliminating a non-output
column into rows AND BLF sides 0.17 (a side's interval becomes a sum of column
intervals, loosening its envelopes); into rows only 1.74; restricted to implied-free
columns, as SCIP does, nothing qualifies. Removed in the PR that built it;
performance-plan section 119.

5. **Compaction (#2430).** Eliminated columns, and fixed columns that no longer
   occur anywhere and carry no objective coefficient, are removed from the index
   space: the kept columns are renumbered in order (originals stay below the new
   ``n_orig``). The #2168 version kept them at box ``[0, 0]``, so the node LP still
   carried them; on orth_d3m6 324 of 489 columns were such dead weight, and dropping
   them is what turns the reductions into faster pivots (performance-plan section 127).
   A fixed column with a nonzero objective coefficient is kept, so the kernel's
   internal objective ``c'x`` stays the caller's, with no offset to carry.

``expand`` maps a reduced point back to the original index space: it scatters the
kept columns, restores the fixed values, and replays the eliminations in reverse.

**Spec fields.** ``term_pexp`` (a real AffinePow exponent) and ``blf_square`` (a BLF
``w = A^2``, kept with ``A == B``) are carried. Univariate atoms (``uni_*``,
``w = atom(sum c_k x_k + cst)``) are carried unchanged apart from compaction's
renumbering: every column one references is frozen (never eliminated; a fixing
leaves it in the atom, pinned by its box, and compaction keeps it). A spec with norm
terms, or any key this module does not know, declines the presolve: it cannot
rewrite what it does not model.

**Soundness.** Every substitution is an equality implied by globally valid rows or
by an exact fixing of the global box (an equality is a pair of rows whose normalised
coefficients and right-hand sides are exact negatives, compared as floats with no
tolerance), so the reduced problem equals the original
on that box: the reduced optimum is the original optimum, and the reduced spec's
relaxation at a box is a relaxation of the original's restricted to the same
equalities. The caller re-verifies every expanded point against the model
(``_native_kernel_verify_point``). Anything this module cannot express exactly is
left alone; an inconsistency (an empty row with a negative right-hand side, an
empty intersected box) declines the presolve (``None``) so the kernel sees the
original spec and proves it itself.
"""

from __future__ import annotations

import collections
import math
import time
from fractions import Fraction
from typing import Callable, Optional

import numpy as np

#: The kernel's infinite-bound sentinel (``INF`` in the Rust LP layer).
_INF = 1e20
#: Closure iterations (each one propagates, substitutes and aggregates).
_MAX_ROUNDS = 25

#: Counters of the last :func:`presolve_spec` calls (CLAUDE.md section 6 probe).
PRESOLVE_STATS: "collections.Counter[str]" = collections.Counter()

_SPEC_ARRAY_KEYS = (
    "c",
    "integrality",
    "global_lo",
    "global_hi",
    "fixed_row_ptr",
    "fixed_cols",
    "fixed_coeffs",
    "fixed_rhs",
    "term_kind",
    "term_i",
    "term_j",
    "term_out",
    "term_p",
    "term_coeff",
    "term_cst",
    "blf_w",
    "blf_a_ptr",
    "blf_a_cols",
    "blf_a_coeffs",
    "blf_a_const",
    "blf_b_ptr",
    "blf_b_cols",
    "blf_b_coeffs",
    "blf_b_const",
    "obbt_candidates",
)


class _Infeasible(Exception):
    """The reduction found an inconsistency; the presolve declines."""


class _DeadlineExpired(Exception):
    """The presolve's deadline passed; it declines (#2462)."""


def _down(v: float) -> float:
    return v if abs(v) >= _INF else float(np.nextafter(v, -np.inf))


def _up(v: float) -> float:
    return v if abs(v) >= _INF else float(np.nextafter(v, np.inf))


def _rounding_err(exact: Fraction, v: float) -> float:
    """An upper bound on ``|exact - v|`` as a float (rounded up)."""
    d = abs(exact - Fraction(v))
    if d == 0:
        return 0.0
    e = float(d)
    return e if Fraction(e) >= d else float(np.nextafter(e, np.inf))


def _rhs_minus(rhs: float, a: float, b: float, err_b: float) -> float:
    """``rhs - a*b`` rounded up, widened by ``|a| * err_b`` (``b``'s error bound).

    A ``<=`` row's rhs after substituting ``x = b`` must stay at or above the exact
    value for every ``x`` within ``err_b`` of ``b``, or the row cuts model points by
    rounding (#2446 review). Returns the correctly rounded value when everything is
    exact, so exact substitutions (and the exact equality detection that relies on
    them) are unchanged."""
    exact = Fraction(rhs) - Fraction(a) * Fraction(b)
    if err_b > 0.0:
        exact += abs(Fraction(a)) * Fraction(err_b)
    r = float(exact)
    if Fraction(r) < exact:
        r = float(np.nextafter(r, np.inf))
    return r


def _term_value_err(
    kind: int, v: float, p: int, coeff: float, cst: float, pexp: float
) -> tuple[float, float]:
    """``(w, err)``: the term output at the fixed input ``v`` and a bound on ``|w -
    f(v)|`` for the exact ``f(v)``. Kinds 1, 2 and 5 (and kind 4 with an integer
    exponent) are evaluated exactly in rationals; ``sqrt`` is correctly rounded and
    ``pow`` with a real exponent is given a 4-ulp libm margin, both over the exact
    argument's enclosing floats."""
    w = _term_value(kind, v, p, coeff, cst, pexp)
    if kind == 1:
        return w, _rounding_err(Fraction(v) ** p, w)
    u = Fraction(coeff) * Fraction(v) + Fraction(cst)
    if kind == 2:
        return w, _rounding_err(u * u, w)
    if kind == 5:
        return w, _rounding_err(abs(u), w)
    e = pexp if math.isfinite(pexp) else float(p)
    if kind == 4 and e == round(e) and abs(e) <= 64 and u != 0:
        return w, _rounding_err(u ** int(round(e)), w)
    # sqrt / a real power: enclose u in floats, evaluate f at both, widen by ulps.
    u_lo, u_hi = float(u), float(u)
    if Fraction(u_lo) > u:
        u_lo = float(np.nextafter(u_lo, -np.inf))
    if Fraction(u_hi) < u:
        u_hi = float(np.nextafter(u_hi, np.inf))
    vals = []
    for uu in (u_lo, u_hi):
        if uu < 0.0 and (kind == 3 or e != round(e)):
            uu = 0.0  # the exact u is >= 0 here (``_term_value`` checked it)
        if uu == 0.0 and kind == 4 and e < 0:
            return w, math.inf
        vals.append(math.sqrt(uu) if kind == 3 else float(uu**e))
    ulps = 1 if kind == 3 else 4
    err = max(abs(x - w) for x in vals) + ulps * max(math.ulp(x) for x in vals + [w])
    return w, float(np.nextafter(err, np.inf))


def _term_value(kind: int, v: float, p: int, coeff: float, cst: float, pexp: float) -> float:
    """Value of a kind 1-5 term's output at the input value ``v``."""
    if kind == 1:
        return float(v**p)
    u = coeff * v + cst
    if kind == 2:
        return float(u * u)
    if kind == 3:
        if u < 0.0:
            raise _Infeasible("sqrt of a negative fixed argument")
        return math.sqrt(u)
    if kind == 4:
        e = pexp if math.isfinite(pexp) else float(p)
        if u == 0.0 and e < 0:
            raise _Infeasible("negative power of a zero fixed argument")
        if u < 0.0 and e != round(e):
            raise _Infeasible("non-integer power of a negative fixed argument")
        return float(u**e)
    if kind == 5:
        return abs(u)
    raise ValueError(f"term kind {kind} has no single input")


def _counter_discard(c: "collections.Counter[float]", v: float) -> None:
    n = c[v] - 1
    if n:
        c[v] = n
    else:
        del c[v]


class _Problem:
    """A mutable, dictionary-form copy of a kernel spec."""

    def __init__(self, spec: dict, deadline: Optional[float] = None):
        #: ``time.perf_counter()`` value past which ``check_deadline`` raises (#2462).
        self.deadline = deadline
        self.n = int(spec["n_cols"])
        self.n_orig = int(spec["n_orig"])
        self.c = np.array(spec["c"], dtype=np.float64)
        self.integ = np.array(spec["integrality"]).astype(bool)
        self.lo = np.array(spec["global_lo"], dtype=np.float64)
        self.hi = np.array(spec["global_hi"], dtype=np.float64)
        ptr = np.asarray(spec["fixed_row_ptr"]).astype(np.int64)
        cols = np.asarray(spec["fixed_cols"]).astype(np.int64)
        coefs = np.asarray(spec["fixed_coeffs"], dtype=np.float64)
        rhs = np.asarray(spec["fixed_rhs"], dtype=np.float64)
        self.rows: dict[int, list] = {}
        # #2462: row -> multiset of its |coefficients|, kept in step with every
        # change to the row, so ``_clean_row`` reads the row's largest and smallest
        # magnitude without scanning it (a row over thousands of columns is rewritten
        # by every substitution on autocorr_bern*; the scan made the presolve
        # quadratic).
        self.row_abs: dict[int, "collections.Counter[float]"] = {}
        self._next_row = 0
        self.col_rows: dict[int, set] = collections.defaultdict(set)
        for r in range(len(rhs)):
            row: dict[int, float] = {}
            for q in range(int(ptr[r]), int(ptr[r + 1])):
                row[int(cols[q])] = row.get(int(cols[q]), 0.0) + float(coefs[q])
            self._add_row(row, float(rhs[r]))
        self.terms: dict[int, dict] = {}
        self._next_term = 0
        # #2462: column -> ids of the terms / BLFs that may reference it. A superset
        # (an entry is added whenever a column enters a term or BLF and pruned lazily
        # by ``_uses``), so ``_uses`` costs the column's degree, not a scan of every
        # term and BLF: on autocorr_bern55-28 that scan, repeated per doubleton
        # candidate and per substitution, kept the presolve running past 85 s.
        self._col_terms: dict[int, set] = collections.defaultdict(set)
        self._col_blfs: dict[int, set] = collections.defaultdict(set)
        self._has_pexp = spec.get("term_pexp") is not None
        pexp = (
            np.asarray(spec["term_pexp"], dtype=np.float64)
            if self._has_pexp
            else np.full(len(spec["term_kind"]), np.nan)
        )
        for t in range(len(spec["term_kind"])):
            self.terms[self._next_term] = dict(
                kind=int(spec["term_kind"][t]),
                i=int(spec["term_i"][t]),
                j=int(spec["term_j"][t]),
                out=int(spec["term_out"][t]),
                p=int(spec["term_p"][t]),
                coeff=float(spec["term_coeff"][t]),
                cst=float(spec["term_cst"][t]),
                pexp=(
                    float(spec["term_p"][t])
                    if int(spec["term_kind"][t]) == 4 and not np.isfinite(pexp[t])
                    else float(pexp[t])
                ),
            )
            self._note_term(self._next_term)
            self._next_term += 1
        self.blfs: dict[int, dict] = {}
        self._next_blf = 0
        self._has_square = spec.get("blf_square") is not None
        square = (
            np.asarray(spec["blf_square"]).astype(bool)
            if self._has_square
            else np.zeros(len(spec["blf_w"]), dtype=bool)
        )
        for t in range(len(spec["blf_w"])):
            sides = []
            for s in ("a", "b"):
                p0 = int(spec[f"blf_{s}_ptr"][t])
                p1 = int(spec[f"blf_{s}_ptr"][t + 1])
                form: dict[int, float] = {}
                for q in range(p0, p1):
                    k = int(spec[f"blf_{s}_cols"][q])
                    form[k] = form.get(k, 0.0) + float(spec[f"blf_{s}_coeffs"][q])
                sides.append([form, float(spec[f"blf_{s}_const"][t])])
            self._add_blf(sides[0], sides[1], int(spec["blf_w"][t]), square=bool(square[t]))
        # Univariate atoms (#2421) ``w = atom(sum c_k x_k + cst)`` are carried
        # unchanged: every column they reference (argument and output) is frozen.
        # It is never eliminated, and a fixing substitutes it out of rows and other
        # terms but leaves it in the atom, pinned by its box (#2430).
        self.uni: Optional[dict] = None
        self.uni_ref: set[int] = set()
        uni_ptr = spec.get("uni_ptr")
        if uni_ptr is not None and len(uni_ptr) > 1:
            self.uni = {
                k: np.array(spec[k], dtype=np.asarray(spec[k]).dtype)
                for k in ("uni_ptr", "uni_cols", "uni_coeffs", "uni_meta")
            }
            self.uni_ref.update(int(j) for j in np.asarray(spec["uni_cols"]).tolist())
            self.uni_ref.update(int(w) for w in np.asarray(spec["uni_meta"])[0::4].tolist())
        # #1869 (c): the separable objective floor reads its original columns' node
        # box. They are frozen like an atom's: never eliminated, kept by compaction,
        # and only renumbered (``_floor_col_slots``).
        floor = spec.get("obj_floor")
        self.obj_floor: Optional[np.ndarray] = None
        if floor is not None:
            self.obj_floor = np.array(floor, dtype=np.float64)
            self.uni_ref.update(int(self.obj_floor[q]) for q in _floor_col_slots(self.obj_floor))
        self.obbt = [int(j) for j in np.asarray(spec["obbt_candidates"]).tolist()]
        self._obbt_set = set(self.obbt)
        self._pending: list[tuple[int, float, float]] = []  # queued fixings (``fix``)
        # #2446 review: a bound on |fixed value - exact value| per fixed column, for
        # fixings computed in floating point (a term output, a constant product, a
        # singleton equality); ``_subst_rows`` widens each rhs by it.
        self.fix_err: dict[int, float] = {}
        self._depth = 0  # substitution nesting; fixings drain at depth 0
        self.fixed: set[int] = set()  # columns with lo == hi, substituted out
        self.dead: set[int] = set()  # eliminated columns
        self.elim: list[tuple[int, dict[int, float], float]] = []
        self.stats: "collections.Counter[str]" = collections.Counter()
        #: Deterministic work counts of the bookkeeping (#2462), kept apart from
        #: ``stats`` (the reductions made): ``uses_visits`` (index entries ``_uses``
        #: read) and ``clean_row_entries_scanned`` (row entries ``_clean_row`` read).
        self.work: "collections.Counter[str]" = collections.Counter()
        self._dtypes = {k: np.asarray(spec[k]).dtype for k in _SPEC_ARRAY_KEYS}
        self._dtypes["term_pexp"] = np.dtype(np.float64)
        self._dtypes["blf_square"] = (
            np.asarray(spec["blf_square"]).dtype if self._has_square else np.dtype(np.int64)
        )

    # -- bookkeeping -----------------------------------------------------------

    def check_deadline(self) -> None:
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise _DeadlineExpired()

    def _add_row(self, row: dict, rhs: float) -> None:
        row = {k: a for k, a in row.items() if a != 0.0}
        r = self._next_row
        self._next_row += 1
        self.rows[r] = [row, rhs]
        self.row_abs[r] = collections.Counter(abs(a) for a in row.values())
        for k in row:
            self.col_rows[k].add(r)

    def _drop_row(self, r: int) -> None:
        row, _ = self.rows.pop(r)
        del self.row_abs[r]
        for k in row:
            self.col_rows[k].discard(r)

    def _add_eq(self, row: dict, rhs: float) -> None:
        self._add_row(dict(row), rhs)
        self._add_row({k: -a for k, a in row.items()}, -rhs)

    def _add_blf(self, a_side: list, b_side: list, w: int, *, square: bool = False) -> None:
        # A square keeps two separate but equal sides: every substitution is applied
        # to both, so they stay equal (``w = A * A``), and its output is eliminated
        # only with a unit multiplier (``_elim_cost``), which rescales neither.
        self.blfs[self._next_blf] = dict(A=a_side, B=b_side, w=w, square=square)
        self._note_blf(self._next_blf)
        self._next_blf += 1

    def _note_term(self, t: int) -> None:
        """Index every column term ``t`` references (call after any change to it)."""
        d = self.terms[t]
        self._col_terms[d["i"]].add(t)
        self._col_terms[d["out"]].add(t)
        if d["kind"] == 0:
            self._col_terms[d["j"]].add(t)

    def _note_blf(self, t: int) -> None:
        """Index every column BLF ``t`` references (call after any change to it)."""
        d = self.blfs[t]
        for k in d["A"][0]:
            self._col_blfs[k].add(t)
        for k in d["B"][0]:
            self._col_blfs[k].add(t)
        self._col_blfs[d["w"]].add(t)

    def _uses(self, j: int) -> dict:
        """Where column ``j`` occurs: term/BLF inputs and outputs.

        Read from the column index (#2462) and listed in id order, which is the
        terms' and BLFs' insertion order: the same lists, in the same order, as a
        scan of ``self.terms`` and ``self.blfs``. Stale index entries are pruned."""
        out: dict[str, list[int]] = dict(t_in=[], t_out=[], b_in=[], b_out=[])
        cand = self._col_terms.get(j)
        if cand:
            self.work["uses_visits"] += len(cand)
            for t in sorted(cand):
                d = self.terms.get(t)
                hit = False
                if d is not None:
                    if d["i"] == j or (d["kind"] == 0 and d["j"] == j):
                        out["t_in"].append(t)
                        hit = True
                    if d["out"] == j:
                        out["t_out"].append(t)
                        hit = True
                if not hit:
                    cand.discard(t)
        cand = self._col_blfs.get(j)
        if cand:
            self.work["uses_visits"] += len(cand)
            for t in sorted(cand):
                d = self.blfs.get(t)
                hit = False
                if d is not None:
                    if j in d["A"][0] or j in d["B"][0]:
                        out["b_in"].append(t)
                        hit = True
                    if d["w"] == j:
                        out["b_out"].append(t)
                        hit = True
                if not hit:
                    cand.discard(t)
        return out

    # -- substitution ----------------------------------------------------------

    def _subst_rows(self, j: int, form: dict, b: float) -> None:
        err_b = self.fix_err.get(j, 0.0) if not form else 0.0
        for r in list(self.col_rows.get(j, ())):
            row, rhs = self.rows[r]
            ra = self.row_abs[r]
            a = row.pop(j)
            _counter_discard(ra, abs(a))
            self.col_rows[j].discard(r)
            new_rhs = _rhs_minus(rhs, a, b, err_b)
            if new_rhs != rhs - a * b:
                self.stats["rhs_rounded_out"] += 1
            rhs = new_rhs
            for k, s in form.items():
                old = row.get(k)
                v = (0.0 if old is None else old) + a * s
                if old is not None:
                    _counter_discard(ra, abs(old))
                if v == 0.0:
                    if old is not None:
                        del row[k]
                        self.col_rows[k].discard(r)
                else:
                    row[k] = v
                    ra[abs(v)] += 1
                    self.col_rows[k].add(r)
            self.rows[r][1] = rhs
            self._clean_row(r)

    def _clean_row(self, r: int) -> None:
        """Drop cancellation residue a x with |a| max|x| <= 1e-12, relaxing the rhs."""
        row, rhs = self.rows[r]
        ra = self.row_abs[r]
        if not ra:
            return
        scale = max(ra)
        if min(ra) > 1e-12 * scale:
            return  # no entry is small enough to be residue: the scan finds nothing
        self.work["clean_row_entries_scanned"] += len(row)
        relaxed = False
        for k in [k for k, a in row.items() if abs(a) <= 1e-12 * scale]:
            a = row[k]
            bnd = max(abs(self.lo[k]), abs(self.hi[k]))
            if bnd >= _INF or abs(a) * bnd > 1e-12 * (1.0 + abs(rhs)):
                continue
            # a x + rest <= rhs implies rest <= rhs + max(-a x) over the box.
            rhs += max(-a * self.lo[k], -a * self.hi[k])
            relaxed = True
            del row[k]
            _counter_discard(ra, abs(a))
            self.col_rows[k].discard(r)
            self.stats["residue_dropped"] += 1
        if relaxed:
            self.rows[r][1] = _up(rhs)

    @staticmethod
    def _subst_form(side: list, j: int, form: dict, b: float) -> None:
        f, c0 = side
        a = f.pop(j)
        side[1] = c0 + a * b
        for k, s in form.items():
            v = f.get(k, 0.0) + a * s
            if v == 0.0:
                f.pop(k, None)
            else:
                f[k] = v

    def substitute(self, j: int, form: dict, b: float, *, eliminate: bool) -> None:
        """Replace ``x_j`` by ``sum(form) + b`` in every row, form and term input.

        With ``eliminate`` the column is also removed from term/BLF outputs (the
        caller checked that this is expressible), from the objective and the box.

        A fixing this exposes (a term whose input became constant fixes its output)
        is queued and applied after this substitution finishes, never recursively
        from inside it: a recursive fixing pops terms and BLFs this loop still holds,
        and can add rows over ``x_j`` after its rows were rewritten (#2171 review,
        ``x * x**2`` with ``x`` fixed raised ``KeyError``). So the inputs are
        re-read until ``x_j`` is in none, and the rows go last.
        """
        self._depth += 1
        try:
            self._substitute(j, form, b, eliminate=eliminate)
        finally:
            self._depth -= 1
        if self._depth == 0:
            self._drain()

    def _substitute(self, j: int, form: dict, b: float, *, eliminate: bool) -> None:
        while True:
            uses = self._uses(j)
            if not uses["b_in"] and not uses["t_in"]:
                break
            for t in uses["b_in"]:
                d = self.blfs[t]
                for side in (d["A"], d["B"]):
                    if j in side[0]:
                        self._subst_form(side, j, form, b)
                if not d["A"][0] or not d["B"][0]:
                    # a constant side: w = const * (affine form) is linear
                    self.blfs.pop(t)
                    self._linearise_product(d["A"], d["B"], d["w"])
                else:
                    self._note_blf(t)
            for t in uses["t_in"]:
                self._subst_term_input(t, j, form, b)
                if t in self.terms:
                    self._note_term(t)
        # last: the linearisations above may have added rows over x_j
        self._subst_rows(j, form, b)
        if eliminate:
            ((k, a),) = form.items()  # aggregation is into one representative
            for t in self._uses(j)["t_out"]:
                d = self.terms[t]
                if d["kind"] == 0:
                    # x_j = x_i x_m and x_j = a x_k  ->  x_k = (x_i / a) x_m
                    self.terms.pop(t)
                    self._add_blf([{d["i"]: 1.0 / a}, 0.0], [{d["j"]: 1.0}, 0.0], k)
                else:
                    assert a == 1.0 and b == 0.0
                    d["out"] = k
                    self._note_term(t)
            for t in self._uses(j)["b_out"]:
                d = self.blfs[t]
                d["A"] = [{c: s / a for c, s in d["A"][0].items()}, d["A"][1] / a]
                d["w"] = k
                self._note_blf(t)
            if self.c[j] != 0.0:
                assert b == 0.0 or not form
                for k2, s in form.items():
                    self.c[k2] += self.c[j] * s
                self.c[j] = 0.0
            self._intersect_box(j, form, b)
            self._clamp_sqrt_domain(k)
            if self.integ[j]:
                for k2 in form:
                    self.integ[k2] = True
            if j in self._obbt_set:
                # the representative inherits the eliminated column's OBBT candidacy
                for k2 in form:
                    if k2 not in self._obbt_set:
                        self._obbt_set.add(k2)
                        self.obbt.append(k2)
            self.lo[j] = self.hi[j] = 0.0
            self.integ[j] = False
            self.dead.add(j)
            self.elim.append((j, dict(form), b))
            assert not any(self._uses(j).values()) and not self.col_rows.get(j)

    @staticmethod
    def _input_err_bound(kind: int, b: float, d: dict, e: float) -> float:
        """How far a term's output can move when its fixed input is ``b`` up to
        ``e`` away from the exact value: ``max |f(x) - f(b)|`` over the ends of
        ``[b - e, b + e]`` and the argument's zero if it lies inside (the only
        interior extremum of the kind 1-5 functions), widened by one ulp."""
        if e <= 0.0:
            return 0.0
        args = (d["p"], d["coeff"], d["cst"], d["pexp"])
        try:
            f0 = _term_value(kind, b, *args)
            pts = [b - e, b + e]
            if kind != 1 and d["coeff"] != 0.0:
                z = -d["cst"] / d["coeff"]
                if b - e < z < b + e:
                    pts.append(z)
            elif kind == 1 and b - e < 0.0 < b + e:
                pts.append(0.0)
            dev = max(abs(_term_value(kind, x, *args) - f0) for x in pts)
        except (_Infeasible, OverflowError, ZeroDivisionError):
            return math.inf
        return float(np.nextafter(dev + math.ulp(dev + abs(f0)), np.inf))

    def _subst_term_input(self, t: int, j: int, form: dict, b: float) -> None:
        d = self.terms[t]
        kind = d["kind"]
        if kind == 0:
            self.terms.pop(t)
            sides = []
            for x in (d["i"], d["j"]):
                sides.append([dict(form), b] if x == j else [{x: 1.0}, 0.0])
            if not sides[0][0] or not sides[1][0]:
                self._linearise_product(sides[0], sides[1], d["out"])
            else:
                self._add_blf(sides[0], sides[1], d["out"])
                self.stats["bilinear_to_blf"] += 1
            return
        if not form:
            self.terms.pop(t)
            w, err = _term_value_err(kind, b, d["p"], d["coeff"], d["cst"], d["pexp"])
            err += self._input_err_bound(kind, b, d, self.fix_err.get(j, 0.0))
            self.fix(d["out"], w, err=err)
            self.stats["term_output_fixed"] += 1
            return
        ((k, a),) = form.items()
        if kind == 1:
            if a == 1.0 and b == 0.0:
                d["i"] = k
            else:
                d.update(kind=2 if d["p"] == 2 else 4, i=k, coeff=a, cst=b, pexp=float(d["p"]))
                self.stats["monomial_to_affine"] += 1
        else:
            d.update(i=k, coeff=d["coeff"] * a, cst=d["coeff"] * b + d["cst"])

    def _linearise_product(self, a_side: list, b_side: list, w: int) -> None:
        """``w = A * B`` with a constant side becomes a linear equality (or a fixing)."""
        if not a_side[0] and not b_side[0]:
            prod = a_side[1] * b_side[1]
            self.fix(w, prod, err=_rounding_err(Fraction(a_side[1]) * Fraction(b_side[1]), prod))
            return
        if not a_side[0]:
            a_side, b_side = b_side, a_side
        v = b_side[1]
        row = {k: -v * s for k, s in a_side[0].items()}
        row[w] = row.get(w, 0.0) + 1.0
        self._add_eq(row, v * a_side[1])
        self.stats["product_linearised"] += 1

    def _intersect_box(self, j: int, form: dict, b: float) -> None:
        lo, hi = self.lo[j], self.hi[j]
        if not form:
            if b < lo - 1e-9 * (1 + abs(lo)) or b > hi + 1e-9 * (1 + abs(hi)):
                raise _Infeasible(f"column {j} fixed outside its box")
            return
        if len(form) > 1:
            row = dict(form)
            if hi < _INF:
                self._add_row(dict(row), hi - b)
            if lo > -_INF:
                self._add_row({k: -s for k, s in row.items()}, b - lo)
            return
        ((k, a),) = form.items()
        lo_k = (
            -_INF
            if (lo <= -_INF if a > 0 else hi >= _INF)
            else _down(((lo if a > 0 else hi) - b) / a)
        )
        hi_k = (
            _INF if (hi >= _INF if a > 0 else lo <= -_INF) else _up(((hi if a > 0 else lo) - b) / a)
        )
        nlo, nhi = max(self.lo[k], lo_k), min(self.hi[k], hi_k)
        if self.integ[k] or self.integ[j]:
            nlo = math.ceil(nlo - 1e-9) if nlo > -_INF else nlo
            nhi = math.floor(nhi + 1e-9) if nhi < _INF else nhi
        if nlo > nhi:
            if nlo - nhi > 1e-9 * (1.0 + abs(nhi)):
                raise _Infeasible(f"aggregating column {j} empties the box of {k}")
            nlo = nhi = 0.5 * (nlo + nhi)
        self.lo[k], self.hi[k] = float(nlo), float(nhi)

    def _clamp_sqrt_domain(self, k: int) -> None:
        """Keep every sqrt argument on ``k``'s box nonnegative.

        ``_intersect_box`` rounds the representative's box outward, so a sqrt input
        ``u = coeff * x_k + cst`` that was ``>= 0`` on the eliminated column's box can
        dip below 0 by rounding at an end of ``k``'s. The kernel then emits no sqrt
        envelope rows at all for that box (``EnvTerm::push_rows``: an undefined base
        box gives the aux floor only) -- sound, but the envelope is silently lost.
        Any feasible point has ``u >= 0`` (the term's domain), so moving such an end
        inward until ``u >= 0`` holds exactly is valid. Only rounding-level dips are
        moved; a genuine one is the kernel's to handle as before (#2171 review).
        """
        for t in self._uses(k)["t_in"]:  # id order, as a scan of self.terms
            d = self.terms[t]
            if d["kind"] != 3 or d["i"] != k or d["coeff"] == 0.0:
                continue
            a, c = d["coeff"], d["cst"]
            end = "lo" if a > 0 else "hi"  # the end where u is smallest
            x = self.lo[k] if end == "lo" else self.hi[k]
            if abs(x) >= _INF:
                continue
            u = a * x + c
            if u >= 0.0 or u < -1e-12 * (1.0 + abs(c) + abs(a * x)):
                continue
            step = np.inf if end == "lo" else -np.inf
            for _ in range(64):
                x = float(np.nextafter(x, step))
                if a * x + c >= 0.0:
                    break
            else:
                continue
            if end == "lo":
                self.lo[k] = min(x, self.hi[k])
            else:
                self.hi[k] = max(x, self.lo[k])
            self.stats["sqrt_domain_clamped"] += 1

    def fix(self, j: int, v: float, *, err: float = 0.0) -> None:
        """Fix column ``j`` to ``v`` and substitute it into rows, forms and inputs.

        ``err`` bounds ``|v - exact|`` when ``v`` was computed in floating point.
        Inside a substitution the fixing is queued (see :meth:`substitute`)."""
        self._pending.append((j, v, err))
        if self._depth == 0:
            self._drain()

    def _drain(self) -> None:
        while self._pending:
            j, v, err = self._pending.pop(0)
            self._fix_now(j, v, err)

    def _fix_now(self, j: int, v: float, err: float = 0.0) -> None:
        if j in self.dead:
            raise _Infeasible(f"a fixing reached the eliminated column {j}")
        if j in self.fixed:
            if abs(self.lo[j] - v) > 1e-9 * (1.0 + abs(v)):
                raise _Infeasible(f"column {j} fixed to two values")
            return
        lo, hi = self.lo[j], self.hi[j]
        tol = 1e-9 * (1.0 + abs(v))
        if v < lo - tol or v > hi + tol:
            raise _Infeasible(f"column {j} fixed to {v} outside [{lo}, {hi}]")
        if self.integ[j]:
            if abs(v - round(v)) > 1e-9:
                raise _Infeasible(f"integer column {j} fixed to {v}")
            v = float(round(v))
            err = 0.0  # integral: the exact value is the rounded one
        clamped = min(max(v, lo), hi)
        if clamped != v:
            err += abs(clamped - v)
        v = clamped
        self.lo[j] = self.hi[j] = v
        if err > 0.0:
            self.fix_err[j] = float(np.nextafter(err, np.inf))
        self.fixed.add(j)
        self.stats["fixed"] += 1
        self.substitute(j, {}, v, eliminate=False)

    # -- detection -------------------------------------------------------------

    @staticmethod
    def _key(row: dict, sign: float) -> tuple:
        """The row's coefficients scaled by ``sign / |a_k0|`` (``k0`` its first
        column), exactly: no rounding, so two rows match only when their normalised
        coefficients are the same floats (#2171 review)."""
        k0 = min(row)
        s = sign / abs(row[k0])
        return tuple((k, a * s) for k, a in sorted(row.items()))

    def equalities(self, max_support: int) -> list:
        """Pairs of opposite parallel rows of support <= ``max_support``: equalities."""
        index: dict[tuple, int] = {}
        for r, (row, _) in self.rows.items():
            if 0 < len(row) <= max_support:
                index.setdefault(self._key(row, 1.0), r)
        out: list[tuple] = []
        seen: set[int] = set()
        for key, r in index.items():
            if r in seen:
                continue
            row, rhs = self.rows[r]
            r2 = index.get(self._key(row, -1.0))
            if r2 is None or r2 in seen or r2 == r:
                continue
            row2, rhs2 = self.rows[r2]
            k0 = min(row)
            s = abs(row2[k0]) / abs(row[k0])  # row2 == -s * row
            # exact: every coefficient and the rhs are -s times row's, so the pair is
            # the equality row.x == rhs, not a thin range
            if any(row2[k] != -s * a for k, a in row.items()) or rhs2 != -s * rhs:
                continue
            seen.update((r, r2))
            out.append((r, r2, dict(row), dict(row2), rhs))
        return out

    def cleanup_rows(self) -> None:
        """Drop empty rows (checking them) and parallel duplicates (min rhs kept)."""
        best: dict[tuple, tuple] = {}
        for r in list(self.rows):
            row, rhs = self.rows[r]
            if not row:
                if rhs < -1e-9 * (1.0 + abs(rhs)):
                    raise _Infeasible(f"row {r} reduced to 0 <= {rhs}")
                self._drop_row(r)
                self.stats["rows_empty_dropped"] += 1
                continue
            key = self._key(row, 1.0)
            scale = abs(row[min(row)])
            norm_rhs = rhs / scale
            prev = best.get(key)
            if prev is None:
                best[key] = (r, norm_rhs)
            elif norm_rhs < prev[1]:
                self._drop_row(prev[0])
                best[key] = (r, norm_rhs)
                self.stats["rows_duplicate_dropped"] += 1
            else:
                self._drop_row(r)
                self.stats["rows_duplicate_dropped"] += 1

    # -- aggregation -------------------------------------------------------------

    def _elim_cost(self, p: int, q: int, a: float, b: float) -> Optional[tuple]:
        """Cost of eliminating ``x_p := a x_q + b``, or ``None`` if not expressible."""
        if p in self.fixed or p in self.dead or q in self.dead:
            return None
        if p in self.uni_ref:
            return None  # a univariate atom references it; atoms are never rewritten
        if abs(a) != 1.0:
            # #2430: only a unit multiplier (a rename, ``x_p = +-x_q + b``). A scaled
            # elimination rescales the representative's box and every row, product
            # side and envelope that held x_p; measured on ex1252a (1,500 nodes), its
            # three 1/350 eliminations plus the unit merges took the node LP from
            # 1.6 s to 4.3 s with slack/propagation retries, and the default solve
            # lost its certificate (16 s OFF; not certified at 120 s). Unit merges
            # alone: 1.3 s.
            self.stats["doubleton_skipped_scaled"] += 1
            return None
        if self.integ[p] and not (abs(a) == 1.0 and b == round(b)):
            return None
        if self.c[p] != 0.0 and b != 0.0:
            return None
        uses = self._uses(p)
        if set(uses["t_out"]) & set(uses["t_in"]) or set(uses["b_out"]) & set(uses["b_in"]):
            return None  # a term whose output is its own input
        for t in uses["t_out"]:
            d = self.terms[t]
            if b != 0.0 or (d["kind"] != 0 and a != 1.0):
                return None
            if q in (d["i"], d["j"] if d["kind"] == 0 else -1):
                return None
        for t in uses["b_out"]:
            d = self.blfs[t]
            if b != 0.0 or q in d["A"][0] or q in d["B"][0]:
                return None
            if d["square"] and a != 1.0:
                return None  # rescaling one side would break A == B
        for t in uses["t_in"]:
            d = self.terms[t]
            if d["out"] == q:
                return None
        for t in uses["b_in"]:
            if self.blfs[t]["w"] == q:
                return None
        is_out = bool(uses["t_out"] or uses["b_out"])
        return (int(is_out), int(self.integ[p]), int(self.c[p] != 0.0), -p)

    def aggregate(self) -> int:
        n_new = 0
        for count, (r1, r2, row, row2, rhs) in enumerate(self.equalities(2)):
            if count % 64 == 0:
                self.check_deadline()
            if r1 not in self.rows or r2 not in self.rows:
                continue
            if self.rows[r1][0] != row or self.rows[r2][0] != row2:
                continue  # an earlier reduction in this pass touched it
            if len(row) == 1:
                ((k, a),) = row.items()
                self._drop_row(r1)
                self._drop_row(r2)
                self.fix(k, rhs / a, err=_rounding_err(Fraction(rhs) / Fraction(a), rhs / a))
                self.stats["fixed_by_singleton_eq"] += 1
                n_new += 1
                continue
            (x1, a1), (x2, a2) = sorted(row.items())
            cands = []
            for p, ap, q, aq in ((x1, a1, x2, a2), (x2, a2, x1, a1)):
                a, b = -aq / ap, rhs / ap
                cost = self._elim_cost(p, q, a, b)
                if cost is not None:
                    cands.append((cost, p, q, a, b))
            if not cands:
                self.stats["doubleton_skipped"] += 1
                continue
            _, p, q, a, b = min(cands)
            self._drop_row(r1)
            self._drop_row(r2)
            self.substitute(p, {q: a}, b, eliminate=True)
            self.stats["aggregated"] += 1
            n_new += 1
        return n_new

    def merge_duplicates(self) -> int:
        """Merge terms that state the same function of the same input (#2595).

        Two terms with equal kind, inputs and parameters have equal outputs
        (``w_d = f(x) = w_r``), so the duplicate is dropped and its output
        eliminated as ``w_d := w_r``: an exact reduction, common-subexpression
        merging as SCIP's nonlinear presolve does it. Doubleton aggregation
        renames columns (``x_p := x_q``), which turns ``x_p**2`` and ``x_q**2``
        into two copies of one term; on a gastrans582_cool12 assignment 472 of
        the 1194 terms left by aggregation were such copies. A bilinear term's
        key sorts its two factors. A duplicate whose output cannot be eliminated
        (``_elim_cost`` declines: an atom references it, it is fixed, or it
        feeds its representative) is kept.
        """
        groups: dict[tuple, int] = {}
        n_new = 0
        for count, t in enumerate(sorted(self.terms)):
            if count % 256 == 0:
                self.check_deadline()
            d = self.terms.get(t)
            if d is None:
                continue
            if d["kind"] == 0:
                ins: tuple = tuple(sorted((d["i"], d["j"])))
            else:
                ins = (d["i"],)
            pexp = d["pexp"] if d["kind"] == 4 else None
            key = (d["kind"], ins, d["p"], d["coeff"], d["cst"], pexp)
            r = groups.get(key)
            if r is None or r not in self.terms:
                groups[key] = t
                continue
            w_d, w_r = d["out"], self.terms[r]["out"]
            if w_d == w_r:
                self.terms.pop(t)
                self.stats["duplicate_term_dropped"] += 1
                n_new += 1
                continue
            if w_r in self.dead or w_r in self.fixed or w_d in self.fixed:
                continue
            if self._elim_cost(w_d, w_r, 1.0, 0.0) is None:
                continue
            self.terms.pop(t)
            self.substitute(w_d, {w_r: 1.0}, 0.0, eliminate=True)
            self.stats["duplicate_term_merged"] += 1
            n_new += 1
        # The same for products of affine forms, keyed on the unordered pair of
        # sides (each side its sorted coefficients and constant): 132 of 809 on the
        # same cool12 assignment.
        blf_groups: dict[tuple, int] = {}
        for count, t in enumerate(sorted(self.blfs)):
            if count % 256 == 0:
                self.check_deadline()
            d = self.blfs.get(t)
            if d is None:
                continue
            sides = sorted((tuple(sorted(side[0].items())), side[1]) for side in (d["A"], d["B"]))
            bkey = (d["square"], tuple(sides))
            r = blf_groups.get(bkey)
            if r is None or r not in self.blfs:
                blf_groups[bkey] = t
                continue
            w_d, w_r = d["w"], self.blfs[r]["w"]
            if w_d == w_r:
                self.blfs.pop(t)
                self.stats["duplicate_blf_dropped"] += 1
                n_new += 1
                continue
            if w_r in self.dead or w_r in self.fixed or w_d in self.fixed:
                continue
            if self._elim_cost(w_d, w_r, 1.0, 0.0) is None:
                continue
            self.blfs.pop(t)
            self.substitute(w_d, {w_r: 1.0}, 0.0, eliminate=True)
            self.stats["duplicate_blf_merged"] += 1
            n_new += 1
        return n_new

    def drop_implied_rows(self) -> int:
        """Drop each row the box already implies: ``max over the box of a x`` below
        ``rhs`` by a margin of ``1e-9 (1 + |rhs|)`` (#2595).

        Valid for the box and for every box inside it, so for the global box of a
        spec and every node of a tree over it; a row with an infinite bound on a
        column it needs is kept. On a gastrans582_cool12 assignment's box 707 of the
        1453 linear rows left after aggregation are implied.
        """
        n_new = 0
        for r in list(self.rows):
            row, rhs = self.rows[r]
            if not row:
                continue
            terms = []
            for k, a in row.items():
                v = self.hi[k] if a > 0.0 else self.lo[k]
                if not np.isfinite(v) or abs(v) >= 1e19:
                    break
                terms.append(a * v)
            else:
                if math.fsum(terms) <= rhs - 1e-9 * (1.0 + abs(rhs)):
                    self._drop_row(r)
                    self.stats["rows_implied_dropped"] += 1
                    n_new += 1
        return n_new

    # -- spec I/O ----------------------------------------------------------------

    def to_spec(self) -> dict:
        n = self.n
        for j in self.dead:
            assert not self.col_rows.get(j), j
        rows = list(self.rows.values())
        ptr, cols, coefs, rhs = [0], [], [], []
        for row, b in rows:
            for k in sorted(row):
                cols.append(k)
                coefs.append(row[k])
            rhs.append(b)
            ptr.append(len(cols))
        terms = list(self.terms.values())
        blfs = list(self.blfs.values())
        spec: dict = {"n_cols": n, "n_orig": self.n_orig}
        arr = {
            "c": self.c,
            "integrality": self.integ.astype(np.int64),
            "global_lo": self.lo,
            "global_hi": self.hi,
            "fixed_row_ptr": ptr,
            "fixed_cols": cols,
            "fixed_coeffs": coefs,
            "fixed_rhs": rhs,
            "term_kind": [d["kind"] for d in terms],
            "term_i": [d["i"] for d in terms],
            "term_j": [d["j"] if d["kind"] == 0 else -1 for d in terms],
            "term_out": [d["out"] for d in terms],
            "term_p": [d["p"] for d in terms],
            "term_coeff": [d["coeff"] for d in terms],
            "term_cst": [d["cst"] for d in terms],
            "blf_w": [d["w"] for d in blfs],
            "term_pexp": [d["pexp"] if d["kind"] == 4 else np.nan for d in terms],
            "blf_square": [int(d["square"]) for d in blfs],
            "obbt_candidates": [j for j in self.obbt if j not in self.dead],
        }
        for s, key in (("a", "A"), ("b", "B")):
            p_, c_, co_, cst_ = [0], [], [], []
            for d in blfs:
                form, c0 = d[key]
                for k in sorted(form):
                    c_.append(k)
                    co_.append(form[k])
                cst_.append(c0)
                p_.append(len(c_))
            arr.update(
                {
                    f"blf_{s}_ptr": p_,
                    f"blf_{s}_cols": c_,
                    f"blf_{s}_coeffs": co_,
                    f"blf_{s}_const": cst_,
                }
            )
        if not self._has_pexp:
            if any(d["kind"] == 4 and d["pexp"] != d["p"] for d in terms):
                raise _Infeasible("a real exponent needs term_pexp")  # cannot occur
            del arr["term_pexp"]
        if not self._has_square:
            if any(d["square"] for d in blfs):
                raise _Infeasible("a square BLF needs blf_square")  # cannot occur
            del arr["blf_square"]
        for k, v in arr.items():
            spec[k] = np.asarray(v, dtype=self._dtypes[k])
        if self.uni is not None:
            for j in self.uni_ref:
                assert j not in self.dead, j
            spec.update({k: v.copy() for k, v in self.uni.items()})
        if self.obj_floor is not None:
            spec["obj_floor"] = self.obj_floor.copy()
        for t in terms:
            assert t["i"] not in self.dead and t["out"] not in self.dead
            assert t["kind"] != 0 or t["j"] not in self.dead
        for d in blfs:
            assert d["w"] not in self.dead
            assert not (set(d["A"][0]) | set(d["B"][0])) & self.dead
        return spec


def _propagate(spec: dict) -> Optional[tuple[np.ndarray, np.ndarray]]:
    from discopt import _rust, _timing

    kw = dict(spec)
    lo = np.array(spec["global_lo"], dtype=np.float64)
    hi = np.array(spec["global_hi"], dtype=np.float64)
    with _timing.charge("rust"):
        live, plo, phi = _rust.propagate_spec_py(**kw, lo=lo, hi=hi, cutoff=None, rounds=15)
    if not live:
        return None
    return np.asarray(plo, dtype=np.float64), np.asarray(phi, dtype=np.float64)


#: Every spec key this module models; any other key declines the presolve.
_KNOWN_KEYS = frozenset(_SPEC_ARRAY_KEYS) | {
    "n_cols",
    "n_orig",
    "term_pexp",
    "blf_square",
    "uni_ptr",
    "uni_cols",
    "uni_coeffs",
    "uni_meta",
    "uni_branch_through",
    # ``EnvTerm::Monomial::hold_big`` (``DISCOPT_KERNEL_BLF_HOLD``): one bool, no
    # column index, so it passes through every reduction unchanged.
    "monomial_hold_big",
    "norm_spec",
    "obj_floor",
}


def _floor_col_slots(flat: np.ndarray) -> list[int]:
    """Positions of the column indices in an ``obj_floor`` array (layout
    ``[d, off, n, (col, len, coeffs...)*]``, ``ObjFloor::decode``)."""
    slots: list[int] = []
    q = 3
    for _ in range(int(flat[2])):
        slots.append(q)
        q += 2 + int(flat[q + 1])
    if q != len(flat):
        raise ValueError(f"obj_floor layout: parsed {q} of {len(flat)} entries")
    return slots


def _decline_reason(spec: dict) -> Optional[str]:
    """Why this module cannot rewrite ``spec`` exactly, or ``None``."""
    unknown = sorted(k for k in spec if k not in _KNOWN_KEYS)
    if unknown:
        return "unknown_key"
    if spec.get("norm_spec") is not None:
        return "norm_terms"
    return None


def _compact(prob: "_Problem", spec: dict) -> tuple[dict, np.ndarray, dict]:
    """Remove dead and unreferenced objective-free fixed columns from ``spec``.

    Returns ``(compact_spec, keep, fixed_values)``: ``keep[k]`` is the original index
    of compact column ``k``; ``fixed_values`` the removed fixed columns' values.
    """
    n = prob.n
    referenced: set[int] = set()
    for d in prob.terms.values():
        referenced.update((d["i"], d["out"]))
        if d["kind"] == 0:
            referenced.add(d["j"])
    for d in prob.blfs.values():
        referenced.add(d["w"])
        referenced.update(d["A"][0])
        referenced.update(d["B"][0])
    referenced |= prob.uni_ref
    drop = set(prob.dead)
    fixed_values: dict[int, float] = {}
    for j in prob.fixed:
        if j in referenced or prob.col_rows.get(j) or prob.c[j] != 0.0:
            continue
        drop.add(j)
        fixed_values[j] = float(prob.lo[j])
    keep = np.asarray([j for j in range(n) if j not in drop], dtype=np.int64)
    new = np.full(n, -1, dtype=np.int64)
    new[keep] = np.arange(len(keep))
    out = dict(spec)
    out["n_cols"] = int(len(keep))
    out["n_orig"] = int(np.count_nonzero(keep < prob.n_orig))
    for k in ("c", "integrality", "global_lo", "global_hi"):
        out[k] = np.asarray(spec[k])[keep]
    for k in ("fixed_cols", "term_i", "term_out", "blf_w", "blf_a_cols", "blf_b_cols"):
        arr = np.asarray(spec[k])
        mapped = new[arr.astype(np.int64)] if arr.size else arr.astype(np.int64)
        assert not np.any(mapped < 0), k  # a removed column still occurs
        out[k] = mapped.astype(arr.dtype)
    if prob.uni is not None:
        uc = np.asarray(spec["uni_cols"]).astype(np.int64)
        out["uni_cols"] = new[uc].astype(np.asarray(spec["uni_cols"]).dtype)
        meta = np.array(spec["uni_meta"], dtype=np.float64)
        w = meta[0::4].astype(np.int64)
        assert not np.any(out["uni_cols"] < 0) and not np.any(new[w] < 0), "uni"
        meta[0::4] = new[w].astype(np.float64)
        out["uni_meta"] = meta
    if spec.get("obj_floor") is not None:
        flat = np.array(spec["obj_floor"], dtype=np.float64)
        for q in _floor_col_slots(flat):
            col = int(new[int(flat[q])])
            assert col >= 0, "obj_floor"  # frozen in ``uni_ref``, so never removed
            flat[q] = float(col)
        out["obj_floor"] = flat
    tj = np.asarray(spec["term_j"])
    out["term_j"] = np.where(tj >= 0, new[np.maximum(tj, 0).astype(np.int64)], tj).astype(tj.dtype)
    ob = np.asarray(spec["obbt_candidates"]).astype(np.int64)
    ob = ob[new[ob] >= 0]
    out["obbt_candidates"] = new[ob].astype(np.asarray(spec["obbt_candidates"]).dtype)
    return out, keep, fixed_values


def presolve_spec(
    spec: dict,
    deadline: Optional[float] = None,
    *,
    merge_duplicates: bool = False,
    drop_implied_rows: bool = False,
    why: Optional[list] = None,
) -> Optional[tuple[dict, Callable[[np.ndarray], np.ndarray], dict]]:
    """Reduce a kernel spec; ``(reduced_spec, expand, info)`` or ``None``.

    ``spec`` holds the kernel arrays only (no ``meta_*`` keys). ``None`` means the
    presolve eliminated nothing, found an inconsistency, met a spec it does not
    model (``_decline_reason``), or ran past ``deadline`` (a ``time.perf_counter()``
    value, #2462: it is checked between reductions, and an expired presolve declines
    rather than returning a partial reduction, so its output never depends on the
    clock); the caller then hands the kernel the original spec.

    The reduced spec is compacted (module docstring, item 5): its ``n_cols`` and
    ``n_orig`` are at most the original's. ``expand(x)`` maps a reduced-space point
    (length ``>= reduced n_cols``; columns past it are the LP's envelope columns and
    are appended after the original ``n_cols`` untouched) to the original space.
    ``info`` holds the counters, the eliminated columns, ``keep`` (original index of
    each reduced column) and ``compress`` (original point -> reduced point).

    ``merge_duplicates`` also merges terms that state the same function of the same
    input (:meth:`_Problem.merge_duplicates`) and ``drop_implied_rows`` drops rows the
    box implies (:meth:`_Problem.drop_implied_rows`); both off by default, so the main
    kernel path is unchanged. The LP dive's per-assignment refuter turns them on
    (#2595). ``why``, when given, receives the reason for a ``None``: ``"declined"``,
    ``"deadline"``, ``"nothing"`` (no column fixed or eliminated), or
    ``"infeasible"`` (the root propagation or a reduction found the box holds no
    point of the spec's relaxation, which proves the box empty).
    """
    reason = _decline_reason(spec)
    if reason is not None:
        PRESOLVE_STATS[f"declined_{reason}"] += 1
        if why is not None:
            why.append("declined")
        return None
    prob = _Problem(spec, deadline)
    try:
        for _ in range(_MAX_ROUNDS):
            prob.check_deadline()
            before = (len(prob.fixed), len(prob.dead), len(prob.rows))
            box = _propagate(prob.to_spec())
            if box is None:
                prob.stats["declined_root_infeasible"] += 1
                PRESOLVE_STATS.update(prob.stats)
                if why is not None:
                    why.append("infeasible")
                return None
            plo, phi = box
            for j in range(prob.n):
                if j % 1024 == 0:
                    prob.check_deadline()
                if j in prob.fixed or j in prob.dead:
                    continue
                # A box that has shrunk onto the 1e20 sentinel says "at least 1e20",
                # not "equal to 1e20" (#2610): nothing is fixed there.
                if plo[j] == phi[j] and abs(plo[j]) < _INF:
                    prob.stats["fixed_by_fbbt"] += 1
                    prob.fix(j, float(plo[j]))
            while prob.aggregate():
                pass
            if merge_duplicates:
                prob.merge_duplicates()
            prob.cleanup_rows()
            if drop_implied_rows:
                prob.drop_implied_rows()
            if (len(prob.fixed), len(prob.dead), len(prob.rows)) == before:
                break
        reduced = prob.to_spec()
    except _DeadlineExpired:
        PRESOLVE_STATS["declined_deadline"] += 1
        if why is not None:
            why.append("deadline")
        return None
    except _Infeasible:
        prob.stats["declined_inconsistent"] += 1
        PRESOLVE_STATS.update(prob.stats)
        if why is not None:
            why.append("infeasible")
        return None
    PRESOLVE_STATS.update(prob.stats)
    PRESOLVE_STATS["calls"] += 1
    if not prob.dead and not prob.fixed:
        if why is not None:
            why.append("nothing")
        return None
    # Pass through the (empty) univariate/norm arrays exactly as given.
    for k in spec:
        if k not in reduced:
            reduced[k] = spec[k]
    reduced, keep, fixed_values = _compact(prob, reduced)
    n = prob.n
    n_red = int(reduced["n_cols"])
    elim = list(prob.elim)
    dead = sorted(prob.dead)
    fixed_idx = np.asarray(sorted(fixed_values), dtype=np.int64)
    fixed_val = np.asarray([fixed_values[j] for j in fixed_idx.tolist()], dtype=np.float64)

    def expand(x) -> np.ndarray:
        xr = np.asarray(x, dtype=np.float64)
        if xr.shape[0] < n_red:
            raise ValueError(f"expand needs a point of length >= n_cols={n_red}, got {xr.shape[0]}")
        y = np.zeros(n + (xr.shape[0] - n_red), dtype=np.float64)
        y[keep] = xr[:n_red]
        y[n:] = xr[n_red:]
        y[fixed_idx] = fixed_val
        for j, form, b in reversed(elim):
            y[j] = b + sum(a * y[k] for k, a in form.items())
        return y

    def expand_box(lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """A full-space box enclosing ``expand`` of every point of the reduced box
        ``[lo, hi]`` (#2773). Kept and fixed columns copy exactly; an aggregated
        column's range is enclosed in exact rational arithmetic and rounded outward,
        so the box never under-covers the reduced region (an emptiness proof over it
        is a proof over the region)."""
        import math
        from fractions import Fraction

        lr = np.asarray(lo, dtype=np.float64)
        hr = np.asarray(hi, dtype=np.float64)
        if lr.shape[0] < n_red or hr.shape[0] != lr.shape[0]:
            raise ValueError(f"expand_box needs a box of length >= n_cols={n_red}")
        extra = lr.shape[0] - n_red
        L = np.zeros(n + extra, dtype=np.float64)
        H = np.zeros(n + extra, dtype=np.float64)
        L[keep] = lr[:n_red]
        H[keep] = hr[:n_red]
        L[n:] = lr[n_red:]
        H[n:] = hr[n_red:]
        L[fixed_idx] = fixed_val
        H[fixed_idx] = fixed_val
        for j, form, b in reversed(elim):
            terms = [(a, L[k], H[k]) for k, a in form.items() if a != 0.0]
            if not math.isfinite(b) or any(
                not (math.isfinite(a) and math.isfinite(lk) and math.isfinite(hk))
                for a, lk, hk in terms
            ):
                L[j], H[j] = -np.inf, np.inf
                continue
            s_lo = s_hi = Fraction(b)
            for a, lk, hk in terms:
                fa = Fraction(a)
                p, q = fa * Fraction(lk), fa * Fraction(hk)
                s_lo += min(p, q)
                s_hi += max(p, q)
            lo_f, hi_f = float(s_lo), float(s_hi)
            L[j] = lo_f if Fraction(lo_f) <= s_lo else math.nextafter(lo_f, -math.inf)
            H[j] = hi_f if Fraction(hi_f) >= s_hi else math.nextafter(hi_f, math.inf)
        return L, H

    def compress(x) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        return np.concatenate([y[keep], y[n:]])

    info = dict(
        stats=dict(prob.stats),
        work=dict(prob.work),
        n_eliminated=len(prob.dead),
        n_fixed=len(prob.fixed),
        n_removed=n - n_red,
        eliminated=dead,
        keep=keep,
        compress=compress,
        expand_box=expand_box,
        n_cols_before=n,
        n_cols_after=n_red,
        n_rows_before=len(spec["fixed_rhs"]),
        n_rows_after=len(reduced["fixed_rhs"]),
    )
    return reduced, expand, info
