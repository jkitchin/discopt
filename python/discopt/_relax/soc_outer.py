"""Polyhedral outer approximation of convex norm-ball rows (#2059).

A convex quadratic row ``x'Qx + c'x + k <= 0`` reaches an outer-approximation (OA)
master as tangent cuts, one dense row per separation. That approximation is only
accurate where a tangent was taken, and the HiGHS ``lp_nlp_bb`` master can add
rows only between trees, so a branch that moves the quadratic part away from the
separated points sees a loose relaxation. On portfol_classical050_1 that left the
master 2.2% from the optimum after 18-30 rebuilt trees (performance-plan 103.13).

When the linear part lives on the quadratic support, completing the square turns
the row into a *norm ball* ``||L x + v||_2 <= rho`` (``Q ~ L'L``), a second-order
cone. :cite:t:`BenTalNemirovski2001soc` give a lifted polyhedral approximation of
such a cone that is uniformly accurate *everywhere*, with size logarithmic in the
accuracy: a binary tower of 2-D cones ``r >= ||(a, b)||``, each replaced by ``nu``
rotation levels,

    xi_0 >= |a|,  eta_0 >= |b|,
    xi_j  = cos(t_j) xi_{j-1} + sin(t_j) eta_{j-1},
    eta_j >= |-sin(t_j) xi_{j-1} + cos(t_j) eta_{j-1}|,     t_j = pi / 2**(j+1),
    eta_nu <= tan(t_nu) xi_nu,      r := xi_nu,

with ``||(a, b)|| <= xi_nu <= ||(a, b)|| / cos(t_nu)`` on the projection
:cite:p:`Vielma2017` (who use it in exactly this role, for MI-SOCP).

**Validity (it is an OUTER approximation).** Every point of the ball extends to a
point of the polyhedron: put each leaf at its value, ``xi_0 = |a|``,
``eta_0 = |b|``, apply the rotations exactly (they preserve the norm), and every
internal node at the exact norm of its children; the root is then the exact
``||L x + v||``. The polyhedron therefore contains the feasible set of the row:
adding it to a master that is a relaxation keeps it a relaxation, so the master's
dual bound stays valid.

What makes ``||L x + v|| <= rho`` hold at every feasible ``x``:

* ``L'L <= Q + shift*I`` in the PSD order, proved by a residual bound rather than
  assumed (:func:`_factor`), with ``shift * max_box ||x_S||**2`` charged to
  ``rho**2``: a diagonal ``Q`` with any negative entry is declined (shift 0), a
  well-conditioned PD ``Q`` needs no shift, a singular or near-singular PSD ``Q``
  needs a bounded support, and a clearly indefinite ``Q`` is declined;
* ``v`` solves ``2 L'v = c_S`` in least squares; its residual ``delta`` is
  charged to ``rho**2`` as ``sum_j |delta_j| max(|lb_j|, |ub_j|)``, and a row with a
  nonzero residual on an unbounded column is declined;
* a linear part OFF the quadratic support is not a ball: declined.

Declined as well: equalities, non-scalar rows, rows the exact extractor will not
read, supports with fewer than two terms or more than :data:`MAX_SUPPORT`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Rotation levels per 2-D cone. Measured on portfol_classical050_1 (one HiGHS
#: solve of the approximated MILP, performance-plan 103.13): 6 -> bound 1.0e-3 from
#: the optimum, 7 -> 2.1e-4, 8 -> 5.0e-5 (14.3 s), 10 -> 2e-6 (41.8 s).
LEVELS = 8

#: Supports wider than this are not factored (O(m^3) eigendecomposition).
MAX_SUPPORT = 500

#: Cap on leaves (terms) over all rows of one master; a ball that does not fit is
#: skipped. The block adds about ``20`` rows and ``10`` columns per leaf, and the
#: master's LP cost grows faster than that. Measured on the MINLPLib portfol family
#: at 120 s (performance-plan 103.13): 50 leaves -- classical050_1 certified
#: (uncertified OFF), robust050_34 40.0 -> 9.5 s; 100 leaves -- robust100_09
#: unchanged; 200 leaves -- robust200_03 unchanged, classical200_2 spent 102 s in
#: its first root (4,388 x 2,590 LP) and lost its dual bound.
MAX_LEAVES = 128


def soc_outer_enabled() -> bool:
    """``DISCOPT_OA_SOC_OUTER``: add the Ben-Tal--Nemirovski outer approximation of
    every convex norm-ball row to the ``lp_nlp_bb`` HiGHS master (#2059).

    **Graduated (default ON, #2059); ``=0`` restores the tangent-only master.**
    Bound-changing, so CLAUDE.md section 5 regime 2. Evidence as re-taken on main
    with #2060's ``DISCOPT_PERSPECTIVE_ROW_DISAGG`` (performance-plan 103.15),
    which this block supersedes on the rows it covers:

    * panel over the 102 routed instances, 30 s, interleaved, every incumbent
      verified: 612 checks, 0 problems, certified unchanged (none gained or lost),
      total wall 434.1 -> 436.8 s; the block is built on 6 (ball_mk2_10/30,
      nvs10/11/12, portfol_classical050_1), with the same result on all but the
      last, whose bound at 30 s is looser (-0.097110 -> -0.097498: the #1066 guard
      hands over before its single tree ends);
    * the MINLPLib portfol family at the issue's 120 s, interleaved, incumbents
      verified, no bound past its reference: portfol_classical050_1 feasible ->
      **optimal, 52.3 s**; portfol_robust050_34 optimal 17.1 -> **8.4 s**;
      robust100_09 uncertified in both, bound 1.6e-5 looser; the 200-asset rows
      are past :data:`MAX_LEAVES`; the shortfall rows are not balls.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_OA_SOC_OUTER", default=True)


def soc_outer_route_highs_enabled() -> bool:
    """``DISCOPT_CONVEX_ROUTE_SOC_HIGHS``: on the convex-MINLP route, run the
    ``lp_nlp_bb`` master on HiGHS when the #2059 block is built, and on the in-house
    lazy master otherwise (#2237).

    **Graduated (default ON, #2237); ``=0`` keeps every routed model on the in-house
    master, where the block is not built.** The route's default master is the
    in-house one (highs-parity D3): #2237 measured a HiGHS default failing bar 2 on
    syn/rsyn, none of which has a norm-ball row. The block is built on the HiGHS
    master only; on the in-house master it was measured harmful (its batched search
    finds integer points late or never on the denser master; performance-plan
    section 135), so the master follows the model's structure, never its name. Acts
    only when the route picked its master itself (``DISCOPT_CONVEX_ROUTE_OA_MASTER``
    unset, no caller ``milp_solver``) and ``highspy`` imports. Evidence, flag OFF ->
    ON, every incumbent verified, no bound past its reference:

    * the 102 routed MINLPLib instances, 30 s, interleaved: 612 checks, 0 problems;
      switched on the 6 with a ball (ball_mk2_10/30, nvs10/11/12,
      portfol_classical050_1), certified unchanged, total wall 392.4 -> 386.2 s;
    * the portfol family at 120 s, 2 reps: classical050_1 uncertified (fallback) ->
      **certified on the route, 52.6 s**; robust050_34 4.4 -> 8.3 s; robust100_09
      uncertified in both, the optimum found in both;
    * the 47 routed syn/rsyn instances: no norm-ball row, the master never switches.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_CONVEX_ROUTE_SOC_HIGHS", default=True)


@dataclass
class NormBallRow:
    """``||L x + v|| <= rho``: leaves ``u_k = L_idx[k] . x + v[k]``."""

    row: int
    L_idx: list[np.ndarray]
    L_val: list[np.ndarray]
    v: np.ndarray
    rho: float


def _factor(
    Q: np.ndarray, margin: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float] | None:
    """``(rows, shift)`` with ``L'L <= Q + shift*I`` in the PSD order, or ``None``.

    ``rows`` are the ``L_k`` (support-local ``(idx, val)``). The caller charges
    ``shift * max_{x in box} ||x_S||**2`` to ``rho**2``, so a positive shift needs a
    bounded support. The guarantee is proved, not "PSD to within roundoff"
    (#1679/#1682). Review of #2064: the first version dropped eigenvalues in
    ``[-margin, 0)`` uncharged, and on ``x1**2 + x2**2 - 1e-10 x3**2 <= 1`` the ball
    cut off the feasible point ``(0.9, 0.9, 1e5)``.

    * **Diagonal ``Q``.** Any negative entry declines the row; ``shift = 0``. A
      kept term is ``fl(sqrt(fl(q - margin)))**2 <= (q - margin)(1 + 4u) <= q``
      because ``margin >= 4u q``; an entry ``q <= margin`` is dropped, contributing
      ``q x**2 >= 0``.
    * **Otherwise.** A computed ``lambda_min(Q) < -margin`` declines the row (it is
      not convex as far as this code can tell). Else ``shift = max(0, 2 margin -
      lambda_min)`` -- zero for a well-conditioned PD ``Q``, positive for a singular
      or near-singular PSD one (a factor-model covariance ``F F'``) -- and ``L`` is
      taken from ``fl(Q + shift I) - margin I``. **The proof is the residual bound
      alone**: ``T = (Q + shift I) - margin I - L'L`` is bounded in the 2-norm by
      the computed Frobenius norms of the residual and of the entrywise error bound
      ``gamma_{k+3}(|L'||L| + |Q| + (shift + margin) I)`` (Higham 2002, eq. 3.13,
      which covers forming ``Q + shift I``, the subtraction and the product), each
      inflated by ``1/(1 - gamma_{N+2})`` for its own rounding and the sum by a
      further ``8u``. ``||T||_2 <= margin / 2`` gives ``Q + shift I - L'L = T +
      margin I >= 0``. The computed spectrum only *chooses* ``shift``; it carries
      no part of the proof.
    """
    m = Q.shape[0]
    u = np.finfo(np.float64).eps / 2.0
    if not np.any(Q - np.diag(np.diag(Q))):
        q = np.diag(Q)
        if float(q.min()) < 0.0:
            return None
        rows = [
            (np.array([j], dtype=np.intp), np.array([math.sqrt(float(q[j]) - margin)]))
            for j in range(m)
            if float(q[j]) - margin > 0.0
        ]
        return rows, 0.0
    lam_min = float(np.linalg.eigvalsh(Q).min())
    if lam_min < -margin:
        return None
    shift = max(0.0, 2.0 * margin - lam_min)
    evals, vecs = np.linalg.eigh(Q + (shift - margin) * np.eye(m))
    if float(evals.min()) <= 0.0:
        return None
    L = (vecs * np.sqrt(evals)).T  # rows L_k; L'L ~ Q + shift I - margin I
    k = L.shape[0]
    gamma = (k + 3) * u / (1.0 - (k + 3) * u)
    resid = (Q + (shift - margin) * np.eye(m)) - L.T @ L
    err = gamma * (np.abs(L.T) @ np.abs(L) + np.abs(Q) + (shift + margin) * np.eye(m))
    n_sq = m * m + 2
    inflate = 1.0 / (1.0 - n_sq * u / (1.0 - n_sq * u))
    bound = (float(np.linalg.norm(resid)) + float(np.linalg.norm(err))) * inflate * (1.0 + 8.0 * u)
    if not np.isfinite(bound) or bound > 0.5 * margin:
        return None
    rows = []
    for t in range(k):
        keep = np.flatnonzero(L[t] != 0.0)
        rows.append((keep.astype(np.intp), L[t, keep]))
    return rows, shift


def norm_ball_rows(model, row_map, lb, ub) -> list[NormBallRow]:
    """Every scalar convex quadratic row of ``model`` that is a norm ball."""
    from .problem_classifier import _EXTRACTION_DECLINES, _extract_quadratic_terms

    n = sum(v.size for v in model._variables)
    lo = np.asarray(lb, dtype=np.float64)
    hi = np.asarray(ub, dtype=np.float64)
    out: list[NormBallRow] = []
    leaves = 0
    for start, stop, con in row_map:
        if stop - start != 1 or con.sense not in ("<=", ">="):
            continue
        try:
            hterms, c, k = _extract_quadratic_terms(con.body, model, n)
        except _EXTRACTION_DECLINES:
            continue
        nz = {(i, j): v for (i, j), v in hterms.items() if v != 0.0}
        if not nz:
            continue
        sign = 1.0 if con.sense == "<=" else -1.0
        S = np.array(sorted({i for i, _ in nz} | {j for _, j in nz}), dtype=np.intp)
        if S.size < 2 or S.size > MAX_SUPPORT:
            continue
        c_full = sign * np.asarray(c, dtype=np.float64)
        off = np.ones(n, dtype=bool)
        off[S] = False
        if np.any(c_full[off] != 0.0):
            continue  # a linear part off the support: not a ball
        pos = {int(j): a for a, j in enumerate(S)}
        H = np.zeros((S.size, S.size))
        for (i, j), v in nz.items():
            H[pos[i], pos[j]] = v
        scale = max(1.0, float(np.abs(H).max()))
        if not np.allclose(H, H.T, rtol=0.0, atol=1e-12 * scale):
            continue
        Q = 0.25 * sign * (H + H.T)  # body = 0.5 x'Hx + c'x + k  =>  Q = H / 2
        factored = _factor(Q, 1e-9 * max(1.0, float(np.abs(Q).max())))
        if factored is None or len(factored[0]) < 2:
            continue
        factor, shift = factored
        reach = np.maximum(np.abs(lo[S]), np.abs(hi[S]))
        bounded = np.isfinite(reach) & (reach < 1e20)
        # ``L'L <= Q + shift I``: a positive shift is paid for over the box.
        if shift > 0.0 and not np.all(bounded):
            continue
        charge = shift * float(reach @ reach) * (1.0 + 1e-12) if shift > 0.0 else 0.0
        L = np.zeros((len(factor), S.size))
        for t, (idx, val) in enumerate(factor):
            L[t, idx] = val
        c_S = c_full[S]
        if np.any(c_S != 0.0):
            v, *_ = np.linalg.lstsq(2.0 * L.T, c_S, rcond=None)
            delta = c_S - 2.0 * L.T @ v
            if np.any(np.abs(delta) > 1e-9 * max(1.0, float(np.abs(c_S).max()))):
                continue  # c_S is not in the range of Q: not a ball
            hit = delta != 0.0
            if np.any(hit & ~bounded):
                continue
            charge += float(np.sum(np.abs(delta[hit]) * reach[hit]))
        else:
            v = np.zeros(len(factor))
        rho2 = -sign * float(k) + float(v @ v) + charge
        if not np.isfinite(rho2) or rho2 <= 0.0:
            continue
        if leaves + len(factor) > MAX_LEAVES:
            continue
        leaves += len(factor)
        out.append(
            NormBallRow(
                row=int(start),
                L_idx=[S[idx] for idx, _ in factor],
                L_val=[val for _, val in factor],
                v=np.asarray(v, dtype=np.float64),
                rho=math.sqrt(rho2) * (1.0 + 1e-12),
            )
        )
    return out


@dataclass
class SocOuterBlock:
    """The lifted rows of every :class:`NormBallRow`, in block-local columns.

    ``ub_rows`` are ``(x_terms, block_terms, rhs)`` with ``x_terms`` and
    ``block_terms`` as ``{column: coefficient}``, meaning ``x . a + block . b <=
    rhs``; every block column is ``>= 0``. There are no equality rows: each
    ``xi_j`` is written out as its combination of ``xi_0, eta_0 .. eta_{j-1}``
    (at most ``levels + 1`` terms), and a cone's output is one column
    ``r >= xi_nu``, which the parent cone uses as its ``xi_0``/``eta_0``. That is
    still an outer approximation -- the extension of a true point puts ``r`` at
    ``xi_nu`` exactly, and a larger ``r`` only tightens the cones above it -- and
    it is as accurate, since the rotations never shrink ``||(xi_j, eta_j)||``.
    Measured on portfol_classical050_1 with HiGHS presolve off (which the #1634
    cross-solve uses): the equality form took 42.8 s where presolve on took
    14.3 s.
    """

    rows: list[NormBallRow]
    levels: int = LEVELS
    n_cols: int = 0
    ub_rows: list[tuple[dict[int, float], dict[int, float], float]] = field(default_factory=list)
    #: Per 2-D cone, for :meth:`start_values`: ``(a, b, xi0, eta_cols, r)`` with
    #: ``a``/``b`` operands (``("leaf", row, k)`` or ``("col", c)``), ``xi0`` the
    #: column standing for ``xi_0`` (the child's ``r`` or a new leaf column, and
    #: likewise ``eta_cols[0]`` for ``eta_0``), ``eta_cols`` the ``eta_0..eta_nu``
    #: columns and ``r`` the output column.
    _cones: list[tuple[tuple, tuple, int, list[int], int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for j, r in enumerate(self.rows):
            level: list[tuple] = [("leaf", j, k) for k in range(len(r.L_idx))]
            while len(level) > 1:
                nxt = []
                for i in range(0, len(level) - 1, 2):
                    nxt.append(("col", self._cone(level[i], level[i + 1])))
                if len(level) % 2:
                    nxt.append(level[-1])
                level = nxt
            root = level[0]
            assert root[0] == "col"
            self.ub_rows.append(({}, {root[1]: 1.0}, r.rho))

    def _new(self) -> int:
        self.n_cols += 1
        return self.n_cols - 1

    def _magnitude(self, op) -> int:
        """A column ``>= |op|``: the operand itself when it is a (nonnegative) column."""
        if op[0] == "col":
            return int(op[1])
        r = self.rows[op[1]]
        k = op[2]
        col = self._new()
        x_terms = dict(zip(r.L_idx[k].tolist(), r.L_val[k].tolist()))
        const = float(r.v[k])
        for sgn in (1.0, -1.0):
            self.ub_rows.append(
                ({c: sgn * v for c, v in x_terms.items()}, {col: -1.0}, -sgn * const)
            )
        return col

    def _cone(self, a, b) -> int:
        """New column ``r >= ||(a, b)||`` (outer approximation); returns it."""
        xi0 = self._magnitude(a)
        eta_cols = [self._magnitude(b)]
        xi: dict[int, float] = {xi0: 1.0}
        for j in range(1, self.levels + 1):
            th = math.pi / 2 ** (j + 1)
            cs, sn = math.cos(th), math.sin(th)
            eta_prev = eta_cols[-1]
            eta = self._new()
            # eta_j >= |-sin * xi_{j-1} + cos * eta_{j-1}|
            for sgn in (1.0, -1.0):
                row = {c: -sgn * sn * v for c, v in xi.items()}
                row[eta_prev] = row.get(eta_prev, 0.0) + sgn * cs
                row[eta] = row.get(eta, 0.0) - 1.0
                self.ub_rows.append(({}, row, 0.0))
            # xi_j = cos * xi_{j-1} + sin * eta_{j-1}
            nxt = {c: cs * v for c, v in xi.items()}
            nxt[eta_prev] = nxt.get(eta_prev, 0.0) + sn
            xi = nxt
            eta_cols.append(eta)
        tan_nu = math.tan(math.pi / 2 ** (self.levels + 1))
        # eta_nu <= tan * xi_nu
        row = {c: -tan_nu * v for c, v in xi.items()}
        row[eta_cols[-1]] = row.get(eta_cols[-1], 0.0) + 1.0
        self.ub_rows.append(({}, row, 0.0))
        # r >= xi_nu
        out = self._new()
        row = dict(xi)
        row[out] = row.get(out, 0.0) - 1.0
        self.ub_rows.append(({}, row, 0.0))
        self._cones.append((a, b, xi0, eta_cols, out))
        return out

    def start_values(self, x) -> np.ndarray:
        """The block's columns at ``x`` by the exact construction (module docstring)."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        vals = np.zeros(self.n_cols, dtype=np.float64)

        def value(op) -> float:
            if op[0] == "col":
                return float(vals[op[1]])
            r = self.rows[op[1]]
            return float(r.L_val[op[2]] @ xv[r.L_idx[op[2]]] + r.v[op[2]])

        for a, b, xi0, eta_cols, out in self._cones:  # bottom-up: children first
            xi, eta = abs(value(a)), abs(value(b))
            vals[xi0], vals[eta_cols[0]] = xi, eta
            for j in range(1, self.levels + 1):
                th = math.pi / 2 ** (j + 1)
                cs, sn = math.cos(th), math.sin(th)
                xi, eta = cs * xi + sn * eta, abs(-sn * xi + cs * eta)
                vals[eta_cols[j]] = eta
            vals[out] = xi
        return vals
