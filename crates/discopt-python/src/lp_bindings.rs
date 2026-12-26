//! PyO3 bindings for the LP crossover + basis recovery (`discopt_core::lp`).
//!
//! The LP is passed in standard form `min cᵀx s.t. A x = b, l ≤ x ≤ u` with `A`
//! a C-contiguous `m × n` array (the Python side builds this via
//! `_decompose_eq_slack_form`). These let the Python B&B cut loop push an
//! interior POUNCE optimum to a vertex and recover a simplex basis for
//! basis-derived cuts.
//!
// PyO3 entry points are necessarily flat (one parameter per Python argument)
// and return Python-owned array tuples, so the argument-count and
// type-complexity lints don't meaningfully apply to these binding shims.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use discopt_core::bnb::milp_driver::{
    solve_milp_node_hooked as core_solve_milp_node_hooked, MilpBoundHook, MilpCheckpoint,
    MilpDebugControl, MilpDebugHook, MilpDebugState, MilpLazyHook, MilpLazyVerdict, MilpNodeHook,
    MilpNodeVerdict, MilpOptions, MilpStatus,
};
use discopt_core::bnb::relu_ideal::ReluIdealSeparator;
use discopt_core::lp::basis::{recover_basis, Basis, AT_UPPER, BASIC};
use discopt_core::lp::crossover::{crossover_to_vertex, LpView};
use discopt_core::lp::gomory::{separate_gomory, GomoryCut};
use discopt_core::lp::mir::separate_mir;
use discopt_core::lp::simplex::lp_presolve;
use discopt_core::lp::simplex::refine::ns_safe_bound_csc;
use discopt_core::lp::simplex::scaled_problem::cold_dual_csc;
use discopt_core::lp::simplex::{
    solve_lp as simplex_solve_lp, solve_lp_batch, solve_lp_warm, solve_lp_warm_csc, LpInstance,
    LpStatus, SimplexOptions, SparseCols,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Turn an optional per-solve wall-clock budget (seconds from now) into the absolute
/// [`SimplexOptions::deadline`] the simplex loops poll.
///
/// `None` and `+inf` both mean "no limit" — `+inf` is the natural way for a caller
/// with an uncapped budget to spell it, and rejecting it would push a `ValueError`
/// into a defensive `except` and silently disable the caller's fast path. `Some(0.0)`
/// is an already-elapsed deadline, i.e. "my budget is spent, return immediately",
/// which is exactly what a caller whose outer deadline has passed means. Mirrors the
/// validation in `spatial_bindings.rs`.
pub(crate) fn parse_deadline(
    time_limit_s: Option<f64>,
) -> PyResult<Option<discopt_core::clock::Instant>> {
    match time_limit_s {
        None => Ok(None),
        Some(seconds) if seconds == f64::INFINITY => Ok(None),
        Some(seconds) if seconds.is_nan() || seconds < 0.0 => Err(PyValueError::new_err(
            "time_limit_s must be non-negative and not NaN (use None or +inf for no limit)",
        )),
        Some(seconds) => {
            let duration = std::time::Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("time_limit_s is too large"))?;
            Ok(Some(
                discopt_core::clock::Instant::now()
                    .checked_add(duration)
                    .ok_or_else(|| PyValueError::new_err("time_limit_s is too large"))?,
            ))
        }
    }
}

/// The [`parse_deadline`] contract in *seconds*, for callees that build their own
/// deadline from a duration ([`MilpOptions::time_limit_s`] is relative to the driver's
/// own `t_start`, so it cannot take an absolute `Instant`).
///
/// The distinction this exists to preserve is between an **expired** budget and **no**
/// budget. Both MILP entries used to take a bare `f64` and map it with
/// `if time_limit_s > 0.0 { Some(t) } else { None }`, which collapses `0.0` — "my budget
/// is spent" — onto the same wire value as "run forever". That is the sentinel-collapse
/// class documented for `INF` in the LP layer, one level up: a caller that had *already*
/// exhausted a shared budget across earlier attempts launched an **unbounded** MILP
/// B&B at exactly the moment it should not have started at all. Measured on issue #928:
/// AMP's `solve(time_limit=3.0)` ran past 350 s. `Some(0.0)` now reaches the driver
/// intact, where it is an already-elapsed deadline that stops at the first poll with
/// `gap_certified = false` — the same well-trodden path as a deadline that expires at
/// node 1, so the bound it reports stays sound.
fn parse_budget_secs(time_limit_s: Option<f64>) -> PyResult<Option<f64>> {
    match time_limit_s {
        None => Ok(None),
        Some(seconds) if seconds == f64::INFINITY => Ok(None),
        Some(seconds) if seconds.is_nan() || seconds < 0.0 => Err(PyValueError::new_err(
            "time_limit_s must be non-negative and not NaN (use None or +inf for no limit)",
        )),
        // Reject what the driver's `Duration::from_secs_f64` would panic on.
        Some(seconds) => match std::time::Duration::try_from_secs_f64(seconds) {
            Ok(_) => Ok(Some(seconds)),
            Err(_) => Err(PyValueError::new_err("time_limit_s is too large")),
        },
    }
}

/// Refuse a NaN entry in an LP's variable box.
///
/// A NaN bound has no meaning in an LP, and — worse — it reads *differently
/// depending on which way the comparison is written*, because every comparison
/// against NaN is false. The simplex asks "is this side open?" both ways:
/// `ub < INF` (the ratio test's blocking check) calls a NaN upper bound **open**,
/// while `ub >= INF` (the unbounded-ray box-recession check) calls the same bound
/// **closed**. On issue #1008 that split produced an LP the ratio test walked to
/// `t = INF` on and reported `unbounded`, over a box it could not certify as
/// recessive. This is the `INF`-is-`1e20` hazard from CLAUDE.md in its other
/// guise: there the sentinel silently survived a multiplication, here it is
/// silently absent.
///
/// The modeling layer spells "no bound" as NaN (`Model.continuous(ub=None)` →
/// `array(nan)`); the LP layer spells it as the sentinel `±1e20`. Translating
/// between the two is the caller's job — `lp_simplex._finite_box` does it — and
/// this refuses loudly rather than let an untranslated box reach the simplex and
/// be read two ways. `±inf` is *not* rejected: it satisfies `>= INF` and fails
/// `< INF`, so both readings agree it is open.
pub(crate) fn check_box_not_nan(lb: &[f64], ub: &[f64]) -> PyResult<()> {
    for (name, v) in [("lb", lb), ("ub", ub)] {
        if let Some(j) = v.iter().position(|x| x.is_nan()) {
            return Err(PyValueError::new_err(format!(
                "{name}[{j}] is NaN; an LP bound must be finite or the ±1e20 \
                 unbounded sentinel (NaN is read as both open and closed by \
                 different guards — see issue #1008)"
            )));
        }
    }
    Ok(())
}

/// Push an interior LP optimum `x` to a vertex of the optimal face.
///
/// `a` is the C-contiguous `m × n` equality-constraint matrix; `c`, `lb`, `ub`
/// are length `n`. Returns the vertex as a new length-`n` array (same objective
/// and feasibility as `x`). `max_iter = 0` selects the `n + 1` default.
#[pyfunction]
#[pyo3(signature = (x, a, c, lb, ub, tol=1e-7, max_iter=0))]
pub fn crossover_to_vertex_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let dims = a.shape();
    let (m, n) = (dims[0], dims[1]);
    let a_flat = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?;
    let lp = LpView {
        a: a_flat,
        m,
        n,
        c: c.as_slice()?,
        l: lb.as_slice()?,
        u: ub.as_slice()?,
    };
    let xv = crossover_to_vertex(x.as_slice()?, &lp, tol, max_iter);
    Ok(PyArray1::from_vec(py, xv))
}

/// Recover a simplex basis at the vertex `x` of the standard-form LP.
///
/// Returns `(col_status, basic_vars)` — `col_status` is a length-`n` `int8`
/// array of HiGHS `HighsBasisStatus` codes (`0`=AtLower, `1`=Basic,
/// `2`=AtUpper) and `basic_vars` the `m` basic column indices — or `None` when
/// `x` is not a basic feasible solution (see `recover_basis`).
#[pyfunction]
#[pyo3(signature = (x, a, c, lb, ub, tol=1e-7))]
pub fn recover_basis_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    tol: f64,
) -> PyResult<Option<(Bound<'py, PyArray1<i8>>, Bound<'py, PyArray1<i64>>)>> {
    let dims = a.shape();
    let (m, n) = (dims[0], dims[1]);
    let a_flat = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?;
    let lp = LpView {
        a: a_flat,
        m,
        n,
        c: c.as_slice()?,
        l: lb.as_slice()?,
        u: ub.as_slice()?,
    };
    match recover_basis(x.as_slice()?, &lp, tol) {
        Some(b) => {
            let status = PyArray1::from_vec(py, b.col_status);
            let basic: Vec<i64> = b.basic_vars.iter().map(|&v| v as i64).collect();
            Ok(Some((status, PyArray1::from_vec(py, basic))))
        }
        None => Ok(None),
    }
}

/// Separate Gomory mixed-integer cuts at the vertex `x` of the standard-form LP.
///
/// Recovers a basis at `x`, reconstructs the vertex from the exact basis +
/// bounds + `b` (the length-`m` rhs of `A x = b`), and derives one GMI cut per
/// fractional integer basic variable. `integrality` is a length-`n` bool array.
/// Returns `(coeffs, rhs)` — `coeffs` is a `k × n` array and `rhs` length `k`,
/// the cuts `coeffs[i] · x ≥ rhs[i]` over the standard-form variables — or
/// `None` when `x` is not a basic feasible solution (basis recovery declined).
///
/// `basic_vars`/`col_status` (#2303), when given, are the basis the simplex that
/// produced `x` ended on (`solve_lp_warm*_py`'s 5th/6th returns), used instead of a
/// recovered one. At a degenerate vertex many bases exist, and recovery picks one by
/// column order, not the optimal (dual-feasible) basis whose tableau GMI is defined
/// from; a GMI row is valid from any basis, so only cut strength differs. Both or
/// neither must be given; a malformed basis raises. A well-formed basis that does not
/// describe `x` with finite bounds (a nonbasic column off its named bound, or at a
/// `>= 1e20` sentinel bound) is ignored and recovery is used instead.
#[pyfunction]
#[pyo3(signature = (x, a, b, c, lb, ub, integrality, tol=1e-7, max_dynamism=1e7,
                    basic_vars=None, col_status=None))]
#[allow(clippy::too_many_arguments)]
pub fn gomory_cuts_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integrality: PyReadonlyArray1<'py, bool>,
    tol: f64,
    max_dynamism: f64,
    basic_vars: Option<PyReadonlyArray1<'py, i64>>,
    col_status: Option<PyReadonlyArray1<'py, i8>>,
) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)>> {
    let dims = a.shape();
    let (m, n) = (dims[0], dims[1]);
    let given = match (basic_vars, col_status) {
        (None, None) => None,
        (Some(bv), Some(cs)) => {
            let bv: Vec<i64> = bv.as_slice()?.to_vec();
            let cs: Vec<i8> = cs.as_slice()?.to_vec();
            // A basis short of `m` columns (a degenerate phase-2 exit) is passed on:
            // `separate_gomory` completes it or declines, as for a recovered one.
            if bv.len() > m || cs.len() != n {
                return Err(PyValueError::new_err(format!(
                    "basis has {} basic variables and {} statuses for an {m} x {n} LP",
                    bv.len(),
                    cs.len()
                )));
            }
            let mut seen = vec![false; n];
            let mut basic = Vec::with_capacity(m);
            for &j in &bv {
                if j < 0 || (j as usize) >= n || seen[j as usize] || cs[j as usize] != BASIC {
                    return Err(PyValueError::new_err(format!(
                        "basic variable {j} is out of range, repeated, or not marked BASIC"
                    )));
                }
                seen[j as usize] = true;
                basic.push(j as usize);
            }
            if cs.iter().filter(|&&st| st == BASIC).count() != basic.len() {
                return Err(PyValueError::new_err(
                    "col_status marks a different number of columns BASIC than basic_vars",
                ));
            }
            Some(Basis {
                dse: None,
                col_status: cs,
                basic_vars: basic,
            })
        }
        _ => {
            return Err(PyValueError::new_err(
                "pass both basic_vars and col_status, or neither",
            ))
        }
    };
    let a_flat = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?;
    let lp = LpView {
        a: a_flat,
        m,
        n,
        c: c.as_slice()?,
        l: lb.as_slice()?,
        u: ub.as_slice()?,
    };
    let xs = x.as_slice()?;
    // A supplied basis is used only where it describes THIS vertex with finite bounds:
    // every nonbasic column must sit at the bound its status names, and that bound must
    // be finite (below the `1e20` sentinel). The separator places a nonbasic column at
    // `u[j]` when AT_UPPER and at `l[j]` otherwise, so a nonbasic FREE column (which the
    // in-house simplex can produce, and which arrives as AT_LOWER) would put `-1e20`
    // into the reconstructed vertex. Otherwise fall back to recovery, which never makes
    // an interior column nonbasic.
    let given = given.filter(|bs| {
        (0..n).all(|j| {
            let st = bs.col_status[j];
            if st == BASIC {
                return true;
            }
            let bound = if st == AT_UPPER { lp.u[j] } else { lp.l[j] };
            bound.is_finite()
                && bound.abs() < 1e20
                && xs
                    .get(j)
                    .is_some_and(|&v| (v - bound).abs() <= tol * (1.0 + bound.abs()))
        })
    });
    let basis = match given {
        Some(bs) => bs,
        None => match recover_basis(xs, &lp, tol) {
            Some(bs) => bs,
            None => return Ok(None),
        },
    };
    let cuts = separate_gomory(
        &lp,
        b.as_slice()?,
        &basis,
        integrality.as_slice()?,
        tol,
        max_dynamism,
    );

    let k = cuts.len();
    let mut flat = Vec::with_capacity(k * n);
    let mut rhs = Vec::with_capacity(k);
    for cut in &cuts {
        flat.extend_from_slice(&cut.coeffs);
        rhs.push(cut.rhs);
    }
    let coeffs = PyArray1::from_vec(py, flat).reshape([k, n])?;
    Ok(Some((coeffs, PyArray1::from_vec(py, rhs))))
}

/// Separate MIR cuts from the `≤` rows `a_ub · x ≤ b_ub` at point `x`.
///
/// `a_ub` is C-contiguous `m × n`; `lb`/`ub` the length-`n` lower/upper bounds
/// (used for the lower-shift / upper-complement bound substitution — pass `+inf`
/// in `ub[j]` to disable complementation for column `j`); `integrality` a
/// length-`n` bool array. Returns `(coeffs, rhs)` — a `k × n` array and length-`k`
/// rhs, the cuts `coeffs[i] · x ≤ rhs[i]` over the structural variables — or
/// `None` when no cut is produced.
#[pyfunction]
#[pyo3(signature = (a_ub, b_ub, lb, ub, integrality, x, tol=1e-7, max_dynamism=1e7))]
pub fn mir_cuts_py<'py>(
    py: Python<'py>,
    a_ub: PyReadonlyArray2<'py, f64>,
    b_ub: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integrality: PyReadonlyArray1<'py, bool>,
    x: PyReadonlyArray1<'py, f64>,
    tol: f64,
    max_dynamism: f64,
) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)>> {
    let dims = a_ub.shape();
    let n = dims[1];
    let a_flat = a_ub
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a_ub` must be C-contiguous"))?;
    let cuts = separate_mir(
        a_flat,
        b_ub.as_slice()?,
        lb.as_slice()?,
        ub.as_slice()?,
        integrality.as_slice()?,
        x.as_slice()?,
        tol,
        max_dynamism,
    );
    let k = cuts.len();
    if k == 0 {
        return Ok(None);
    }
    let mut flat = Vec::with_capacity(k * n);
    let mut rhs = Vec::with_capacity(k);
    for cut in &cuts {
        flat.extend_from_slice(&cut.coeffs);
        rhs.push(cut.rhs);
    }
    let coeffs = PyArray1::from_vec(py, flat).reshape([k, n])?;
    Ok(Some((coeffs, PyArray1::from_vec(py, rhs))))
}

/// Solve a standard-form LP `min cᵀx s.t. A x = b, lb ≤ x ≤ ub` with the
/// warm-startable revised simplex (cold start). `a` is C-contiguous `m × n`.
/// Returns `(status, x, obj, iters)` where status is one of `optimal`,
/// `infeasible`, `unbounded`, `iter_limit`, `numerical`. For validation against
/// HiGHS / Netlib.
#[pyfunction]
#[pyo3(signature = (c, a, b, lb, ub, tol=1e-9, max_iter=100_000))]
pub fn solve_lp_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(String, Bound<'py, PyArray1<f64>>, f64, usize)> {
    let dims = a.shape();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let (m, n) = (dims[0], dims[1]);
    let a_flat = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?;
    let lp = LpView {
        a: a_flat,
        m,
        n,
        c: c.as_slice()?,
        l: lb.as_slice()?,
        u: ub.as_slice()?,
    };
    let opts = SimplexOptions {
        tol,
        max_iter,
        deadline: None,
        // F2: warm dual-simplex stall guard on by default (size-derived cap →
        // cold fallback on trip; bound-neutral). Cold-only entry points ignore it.
        warm_stall_guard: true,
        warm_stall_cap_override: None,
        node_fallback_factor: None,
        expel_zero_artificials: false,
        subtol_repair: true,
        bank_deadline_duals: false,
        recover_unstable_pivot: false,
        skip_uncertified_retry: false,
        dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
        perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
        dual_dse: SimplexOptions::default().dual_dse,
        dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
        dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
        dual_dse_carry: SimplexOptions::default().dual_dse_carry,
        dual_lu_carry: false,
        dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
        // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
        // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
        dual_stall_patience: SimplexOptions::default().dual_stall_patience,
        dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
        dual_noise_rows: SimplexOptions::default().dual_noise_rows,
        dual_perturb_first: SimplexOptions::default().dual_perturb_first,
        subtol_ladder: SimplexOptions::default().subtol_ladder,
        cold_dual_start: false,
        warm_flip_boxed: false,
        dual_phase1: false,
        dual_iter_limit_exit: false,
        objective_bound: None,
    };
    let sol = simplex_solve_lp(&lp, b.as_slice()?, &opts);
    let status = match sol.status {
        LpStatus::Optimal => "optimal",
        LpStatus::Infeasible => "infeasible",
        LpStatus::Unbounded => "unbounded",
        LpStatus::IterLimit => "iter_limit",
        LpStatus::Numerical => "numerical",
    };
    Ok((
        status.to_string(),
        PyArray1::from_vec(py, sol.x),
        sol.obj,
        sol.iters,
    ))
}

/// Build a dual-simplex warm-start basis from a previous solve's
/// `(col_status, basic_vars)`, extending it for rows/columns appended since.
///
/// The cutting-plane loop re-solves the SAME structural columns with only rows
/// (cuts) appended, and the standard form is `[A_ub | I]` — one slack column per
/// row — so each appended row adds exactly one trailing slack column. A starting
/// basis with `n_old` columns / `m_old` rows is therefore valid for the current
/// `n`/`m` iff `n - n_old == m - m_old >= 0`: the new columns are the appended
/// slacks, which we make basic (the previous vertex stays a basis of the larger
/// system, dual-feasible, so the dual simplex re-optimizes). Any inconsistency
/// returns `None`, and the caller cold-starts — so this only affects speed.
pub(crate) fn build_extended_basis(cs: &[i8], bv: &[i64], n: usize, m: usize) -> Option<Basis> {
    let n_old = cs.len();
    let m_old = bv.len();
    if n_old > n || m_old > m {
        return None;
    }
    let dn = n - n_old;
    let dm = m - m_old;
    if dn != dm {
        return None; // not a clean one-slack-per-appended-row growth
    }
    let mut col_status: Vec<i8> = Vec::with_capacity(n);
    col_status.extend_from_slice(cs);
    col_status.resize(n, BASIC); // appended slacks (cols n_old..n) enter the basis
    let mut basic_vars: Vec<usize> = Vec::with_capacity(m);
    for &v in bv {
        if v < 0 || (v as usize) >= n_old {
            return None;
        }
        basic_vars.push(v as usize);
    }
    for j in n_old..n {
        basic_vars.push(j);
    }
    // Enforce col_status/basic_vars consistency in case the incoming pair was
    // slightly stale; `PreparedDual::prepare` validates further and the warm
    // solver cold-falls-back on any residual inconsistency.
    for &v in &basic_vars {
        col_status[v] = BASIC;
    }
    Some(Basis {
        dse: None,
        col_status,
        basic_vars,
    })
}

/// Warm-startable standard-form LP solve: same problem as [`solve_lp_py`]
/// (`min cᵀx s.t. A x = b, lb ≤ x ≤ ub`), but it accepts an optional starting
/// basis (`start_col_status` length `n'`, `start_basic_vars` length `m'`) and
/// returns the final basis alongside the solution. When the starting basis has
/// fewer rows/columns than the current LP (rows appended since — the
/// cutting-plane case), it is extended by making the appended slack columns
/// basic so the dual simplex re-optimizes from the previous vertex.
///
/// Soundness: a missing/mismatched/singular basis is silently ignored
/// (`solve_lp_warm` cold-falls-back internally), and the dual simplex converges
/// to the LP optimum just like a cold solve — so the returned objective (hence
/// any relaxation bound built on it) is unchanged; the basis only changes speed.
/// Returns `(status, x, obj, iters, col_status, basic_vars, dual, ray)`.
///
/// `dual` (length `m`) and `ray` (length `n`) are *certificate candidates* a
/// caller verifies before trusting (see [`LpSolve::dual`]/[`LpSolve::ray`]): at
/// `optimal` `dual` is the row duals (feed to a Neumaier–Shcherbina safe bound),
/// at `infeasible` `dual` is a Farkas ray, at `unbounded` `ray` is a primal ray.
/// They are mapped back from any internal equilibration, so they are consistent
/// with the `a`/`b`/`lb`/`ub` passed in. Each is empty when not applicable.
#[pyfunction]
#[pyo3(signature = (c, a, b, lb, ub, start_col_status=None, start_basic_vars=None,
                    tol=1e-9, max_iter=100_000))]
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_warm_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    start_col_status: Option<PyReadonlyArray1<'py, i8>>,
    start_basic_vars: Option<PyReadonlyArray1<'py, i64>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let dims = a.shape();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let (m, n) = (dims[0], dims[1]);
    let a_flat = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?;
    let lp = LpView {
        a: a_flat,
        m,
        n,
        c: c.as_slice()?,
        l: lb.as_slice()?,
        u: ub.as_slice()?,
    };
    let opts = SimplexOptions {
        tol,
        max_iter,
        deadline: None,
        // F2: warm dual-simplex stall guard on by default (size-derived cap →
        // cold fallback on trip; bound-neutral). Cold-only entry points ignore it.
        warm_stall_guard: true,
        warm_stall_cap_override: None,
        node_fallback_factor: None,
        expel_zero_artificials: false,
        subtol_repair: true,
        bank_deadline_duals: false,
        recover_unstable_pivot: false,
        skip_uncertified_retry: false,
        dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
        perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
        dual_dse: SimplexOptions::default().dual_dse,
        dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
        dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
        dual_dse_carry: SimplexOptions::default().dual_dse_carry,
        dual_lu_carry: false,
        dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
        // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
        // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
        dual_stall_patience: SimplexOptions::default().dual_stall_patience,
        dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
        dual_noise_rows: SimplexOptions::default().dual_noise_rows,
        dual_perturb_first: SimplexOptions::default().dual_perturb_first,
        subtol_ladder: SimplexOptions::default().subtol_ladder,
        cold_dual_start: false,
        warm_flip_boxed: false,
        dual_phase1: false,
        dual_iter_limit_exit: false,
        objective_bound: None,
    };
    let b_slice = b.as_slice()?;

    let start = match (start_col_status, start_basic_vars) {
        (Some(cs), Some(bv)) => build_extended_basis(cs.as_slice()?, bv.as_slice()?, n, m),
        _ => None,
    };
    let sol = match start {
        Some(basis) => solve_lp_warm(&lp, b_slice, &basis, &opts),
        None => simplex_solve_lp(&lp, b_slice, &opts),
    };
    let status = match sol.status {
        LpStatus::Optimal => "optimal",
        LpStatus::Infeasible => "infeasible",
        LpStatus::Unbounded => "unbounded",
        LpStatus::IterLimit => "iter_limit",
        LpStatus::Numerical => "numerical",
    };
    let basic_vars_i64: Vec<i64> = sol.basis.basic_vars.iter().map(|&v| v as i64).collect();
    Ok((
        status.to_string(),
        PyArray1::from_vec(py, sol.x),
        sol.obj,
        sol.iters,
        PyArray1::from_vec(py, sol.basis.col_status),
        PyArray1::from_vec(py, basic_vars_i64),
        PyArray1::from_vec(py, sol.dual),
        PyArray1::from_vec(py, sol.ray),
    ))
}

/// The simplex options of the warm LP entry points ([`solve_lp_warm_csc_py`] and
/// `PersistentLp`).
pub(crate) fn warm_lp_options(
    tol: f64,
    max_iter: usize,
    deadline: Option<discopt_core::clock::Instant>,
    warm_flip_boxed: bool,
) -> SimplexOptions {
    SimplexOptions {
        tol,
        max_iter,
        deadline,
        // F2: warm dual-simplex stall guard on by default (size-derived cap →
        // cold fallback on trip; bound-neutral). Cold-only entry points ignore it.
        warm_stall_guard: true,
        warm_stall_cap_override: None,
        node_fallback_factor: None,
        expel_zero_artificials: false,
        subtol_repair: true,
        // #928: this is the one entry point whose deadline-cut solves bank the
        // dual loop's anytime floor (see `SimplexOptions::bank_deadline_duals`).
        // Engaged exactly when the caller bounded this LP in time; the MILP
        // driver's own deadline route keeps the default `false`, so the default
        // B&B pivot path is untouched.
        bank_deadline_duals: deadline.is_some(),
        // #1008 R1: the near-zero-pivot recovery used to ride on the line above,
        // so a caller who passed no `time_limit` lost it — measured on
        // QPLIB_2170, that is the difference between `optimal 0` and no bound at
        // all. It now has its own gate. `deadline.is_some()` keeps the deadline
        // path bit-identical to what its own graduation panel judged. The env
        // opt-in that extended it to deadline-free callers
        // (`DISCOPT_LP_UNSTABLE_PIVOT_RECOVERY`) was retired by #2211 on its §5
        // panel: cert-clean, 0 bounds recovered (performance-plan §18e).
        recover_unstable_pivot: deadline.is_some(),
        skip_uncertified_retry: false,
        dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
        perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
        dual_dse: SimplexOptions::default().dual_dse,
        dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
        dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
        dual_dse_carry: SimplexOptions::default().dual_dse_carry,
        dual_lu_carry: false,
        dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
        // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
        // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
        dual_stall_patience: SimplexOptions::default().dual_stall_patience,
        dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
        dual_noise_rows: SimplexOptions::default().dual_noise_rows,
        dual_perturb_first: SimplexOptions::default().dual_perturb_first,
        subtol_ladder: SimplexOptions::default().subtol_ladder,
        cold_dual_start: false,
        // #1935: see `SimplexOptions::warm_flip_boxed` (default off).
        warm_flip_boxed,
        dual_phase1: false,
        dual_iter_limit_exit: false,
        objective_bound: None,
    }
}

/// Sparse-native counterpart of [`solve_lp_warm_py`]: the constraint matrix is
/// passed as CSC (`col_ptr`/`row_idx`/`vals`, column-major) instead of a dense
/// `m × n` array, so the ~0.3%-dense lifted relaxations are never materialized
/// dense on either side of the boundary. `n` is the total column count (structural
/// + slacks, matching the CSC). Returns the same
/// `(status, x, obj, iters, col_status, basic_vars, dual, ray)` 8-tuple as
/// [`solve_lp_warm_py`], with the certificates mapped back from any equilibration.
///
/// `time_limit_s` is an optional wall-clock budget for this one LP, in seconds:
/// `None` (the default) means no limit, and the simplex runs to convergence. It maps
/// straight onto [`SimplexOptions::deadline`], which the dual pivot loop polls every
/// 256 pivots and the primal likewise, so a stalling LP yields instead of running
/// unbounded. Note this is `Option`-typed on purpose and does NOT share
/// [`solve_milp_csc_py`]'s convention, where a bare `0.0` spells "no limit": here
/// `Some(0.0)` is an already-elapsed deadline that returns immediately, which is
/// what a caller with a spent budget means. Without this parameter every caller that
/// computed a per-LP budget had it silently dropped — on nvs24 one node LP ran 47 s
/// against the 0.2 s its caller passed, 59 494 degenerate dual pivots deep, turning
/// a 3.9 s solve budget into 53 s.
///
/// `cold_dual`: with no start basis, solve by the dual simplex from HiGHS's
/// slack/logical start ([`cold_dual_csc`], with the MILP engine's HiGHS LP members,
/// dual phase 1 among them) before the cold route; that route still runs when the
/// dual attempt is not certified. An empty `basic_vars` on an optimal return means
/// the solve has no usable basis (a logical ended basic).
///
/// `milp_members`: solve with the MILP engine's LP options (`milp_lp_members`), so an LP
/// its search dumped (`DISCOPT_LP_DUMP_WARM`) replays as it was solved there.
#[pyfunction]
#[pyo3(signature = (c, m, n, col_ptr, row_idx, vals, b, lb, ub,
                    start_col_status=None, start_basic_vars=None, tol=1e-9, max_iter=100_000,
                    time_limit_s=None, warm_flip_boxed=false, cold_dual=false,
                    milp_members=false))]
#[allow(clippy::too_many_arguments)]
pub fn solve_lp_warm_csc_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    m: usize,
    n: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    vals: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    start_col_status: Option<PyReadonlyArray1<'py, i8>>,
    start_basic_vars: Option<PyReadonlyArray1<'py, i64>>,
    tol: f64,
    max_iter: usize,
    time_limit_s: Option<f64>,
    warm_flip_boxed: bool,
    cold_dual: bool,
    milp_members: bool,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    // THRU-5: honor DISCOPT_PROFILE on the pure-LP node-bound path too. Instances
    // that never call solve_milp_py (their node bound is a pure warm LP) would
    // otherwise leave profiling uninitialized and dump() a no-op. Cheap; first call
    // per process fixes the flag.
    discopt_core::profile::init_from_env();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let col_ptr: Vec<usize> = col_ptr.as_slice()?.iter().map(|&x| x as usize).collect();
    let row_idx: Vec<usize> = row_idx.as_slice()?.iter().map(|&x| x as usize).collect();
    let vals_v: Vec<f64> = vals.as_slice()?.to_vec();
    let sp = SparseCols::from_csc(col_ptr, row_idx, vals_v);
    let deadline = parse_deadline(time_limit_s)?;
    let mut opts = warm_lp_options(tol, max_iter, deadline, warm_flip_boxed);
    if milp_members {
        discopt_core::lp::simplex::dual::milp_lp_members(&mut opts);
    }
    let start = match (start_col_status, start_basic_vars) {
        (Some(cs), Some(bv)) => build_extended_basis(cs.as_slice()?, bv.as_slice()?, n, m),
        _ => None,
    };
    let (c_s, lb_s, ub_s, b_s) = (c.as_slice()?, lb.as_slice()?, ub.as_slice()?, b.as_slice()?);
    // #2676: the solve touches no Python object, so it runs with the GIL released.
    // The LP dive (`discopt._lp_dive`) runs this LP beside the heuristics-first phase
    // in a background thread and its OBBT on several threads; holding the GIL there
    // stalled the phase and serialized the OBBT threads. Same thread, same inputs:
    // the result is unchanged.
    let sol = py.allow_threads(move || {
        // DISCOPT_LP_PRESOLVE (default on since 2026-12-03, `=0` opts out): presolve, solve the reduced LP like the cold
        // dual below, postsolve its basis, and finish with the warm route's own solve of
        // this exact LP from it. Declined (None) falls through to the usual route.
        let presolved = if cold_dual && start.is_none() && lp_presolve::lp_presolve_enabled() {
            let mut o = opts.clone();
            discopt_core::lp::simplex::dual::milp_lp_members(&mut o);
            let r = lp_presolve::solve_equality_presolved(&sp, m, n, c_s, lb_s, ub_s, b_s, &o, &o);
            discopt_core::profile::incr(if r.is_some() {
                discopt_core::profile::Ctr::LpPresolveTaken
            } else {
                discopt_core::profile::Ctr::LpPresolveDeclined
            });
            r.map(|(sol, _)| sol)
        } else {
            None
        };
        let dual_first = if presolved.is_some() {
            presolved
        } else if cold_dual && start.is_none() {
            let mut o = opts.clone();
            discopt_core::lp::simplex::dual::milp_lp_members(&mut o);
            cold_dual_csc(&sp, m, n, c_s, lb_s, ub_s, b_s, &o)
        } else {
            None
        };
        match dual_first {
            Some(sol) => sol,
            None => solve_lp_warm_csc(sp, m, n, c_s, lb_s, ub_s, b_s, start.as_ref(), &opts),
        }
    });
    // THRU-5: emit the per-node warm-dual phase profile to stderr when
    // DISCOPT_PROFILE is set (no-op otherwise), so the pure-LP node-bound path
    // (the dominant per-node cost) is visible alongside the solve_milp_py driver.
    discopt_core::profile::dump();
    let status = match sol.status {
        LpStatus::Optimal => "optimal",
        LpStatus::Infeasible => "infeasible",
        LpStatus::Unbounded => "unbounded",
        LpStatus::IterLimit => "iter_limit",
        LpStatus::Numerical => "numerical",
    };
    let basic_vars_i64: Vec<i64> = sol.basis.basic_vars.iter().map(|&v| v as i64).collect();
    Ok((
        status.to_string(),
        PyArray1::from_vec(py, sol.x),
        sol.obj,
        sol.iters,
        PyArray1::from_vec(py, sol.basis.col_status),
        PyArray1::from_vec(py, basic_vars_i64),
        PyArray1::from_vec(py, sol.dual),
        PyArray1::from_vec(py, sol.ray),
    ))
}

/// Solve a batch of LPs that share the constraint matrix `a` (C-contiguous
/// `m × n`) and objective `c`, each with its own right-hand side and bounds. The
/// per-instance data are stacked: `b` is `k × m`, `lb`/`ub` are `k × n`. The
/// equilibration scaling and scaled matrix are computed once and reused across
/// the batch, and the instances are solved in parallel.
///
/// Returns `(statuses, x, objs)` where `statuses` is a length-`k` list of
/// Read every profiling counter as a dict, without printing or resetting.
///
/// `profile::dump()` writes to stderr and zeroes the accumulators, so it cannot
/// serve as a measurement instrument for a caller that wants the numbers back. The
/// #956 follow-through needs the simplex's terminal-verdict histogram in Python to
/// tell an uncertified infeasibility apart from a drifted optimum or a
/// factorization breakdown. Counters only accumulate while `DISCOPT_PROFILE` is
/// set, so this returns zeros otherwise.
#[pyfunction]
pub fn profile_counters_py(py: Python<'_>) -> PyResult<PyObject> {
    discopt_core::profile::init_from_env();
    let out = PyDict::new(py);
    for (name, value) in discopt_core::profile::counter_snapshot() {
        out.set_item(name, value)?;
    }
    Ok(out.into())
}

/// Zero every profiling counter, so a caller can bracket one measurement.
#[pyfunction]
pub fn profile_reset_py() {
    discopt_core::profile::init_from_env();
    discopt_core::profile::reset_totals();
}

/// strings (`optimal`/`infeasible`/`unbounded`/`iter_limit`/`numerical`), `x` is
/// a `k × n` array of solutions, and `objs` is length `k`.
#[pyfunction]
#[pyo3(signature = (c, a, b, lb, ub, tol=1e-9, max_iter=100_000))]
pub fn solve_lp_batch_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
    lb: PyReadonlyArray2<'py, f64>,
    ub: PyReadonlyArray2<'py, f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(
    Vec<String>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let dims = a.shape();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let (m, n) = (dims[0], dims[1]);
    let k = b.shape()[0];
    if b.shape()[1] != m {
        return Err(PyValueError::new_err("`b` must be k × m"));
    }
    if lb.shape() != [k, n] || ub.shape() != [k, n] {
        return Err(PyValueError::new_err("`lb`/`ub` must be k × n"));
    }
    let a_owned: Vec<f64> = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?
        .to_vec();
    let c_owned: Vec<f64> = c.as_slice()?.to_vec();
    let b_flat = b
        .as_slice()
        .map_err(|_| PyValueError::new_err("`b` must be C-contiguous"))?;
    let lb_flat = lb
        .as_slice()
        .map_err(|_| PyValueError::new_err("`lb` must be C-contiguous"))?;
    let ub_flat = ub
        .as_slice()
        .map_err(|_| PyValueError::new_err("`ub` must be C-contiguous"))?;
    let instances: Vec<LpInstance> = (0..k)
        .map(|t| LpInstance {
            b: b_flat[t * m..(t + 1) * m].to_vec(),
            l: lb_flat[t * n..(t + 1) * n].to_vec(),
            u: ub_flat[t * n..(t + 1) * n].to_vec(),
        })
        .collect();
    let opts = SimplexOptions {
        tol,
        max_iter,
        deadline: None,
        // F2: warm dual-simplex stall guard on by default (size-derived cap →
        // cold fallback on trip; bound-neutral). Cold-only entry points ignore it.
        warm_stall_guard: true,
        warm_stall_cap_override: None,
        node_fallback_factor: None,
        expel_zero_artificials: false,
        subtol_repair: true,
        bank_deadline_duals: false,
        recover_unstable_pivot: false,
        skip_uncertified_retry: false,
        dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
        perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
        dual_dse: SimplexOptions::default().dual_dse,
        dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
        dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
        dual_dse_carry: SimplexOptions::default().dual_dse_carry,
        dual_lu_carry: false,
        dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
        // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
        // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
        dual_stall_patience: SimplexOptions::default().dual_stall_patience,
        dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
        dual_noise_rows: SimplexOptions::default().dual_noise_rows,
        dual_perturb_first: SimplexOptions::default().dual_perturb_first,
        subtol_ladder: SimplexOptions::default().subtol_ladder,
        cold_dual_start: false,
        warm_flip_boxed: false,
        dual_phase1: false,
        dual_iter_limit_exit: false,
        objective_bound: None,
    };
    // The solve touches no Python objects, so release the GIL to let the core's
    // rayon workers run the batch concurrently without contending on it.
    let sols = py.allow_threads(|| solve_lp_batch(&a_owned, m, n, &c_owned, &instances, &opts));

    let mut statuses = Vec::with_capacity(k);
    let mut x_flat = vec![0.0f64; k * n];
    let mut objs = vec![0.0f64; k];
    for (t, sol) in sols.iter().enumerate() {
        statuses.push(
            match sol.status {
                LpStatus::Optimal => "optimal",
                LpStatus::Infeasible => "infeasible",
                LpStatus::Unbounded => "unbounded",
                LpStatus::IterLimit => "iter_limit",
                LpStatus::Numerical => "numerical",
            }
            .to_string(),
        );
        x_flat[t * n..(t + 1) * n].copy_from_slice(&sol.x[..n.min(sol.x.len())]);
        objs[t] = sol.obj;
    }
    let x_arr = PyArray1::from_vec(py, x_flat).reshape([k, n])?;
    Ok((statuses, x_arr, PyArray1::from_vec(py, objs)))
}

/// Solve a pure MILP `min cᵀx + obj_const s.t. A x = b, lb ≤ x ≤ ub`, with the
/// columns in `integer_cols` integer-constrained, by the Rust-internal
/// warm-started-simplex branch and bound. `a` is C-contiguous `m × n` standard
/// form (structural columns `[0, n_struct)`, slacks after). Returns
/// `(status, x[n_struct], obj, bound, nodes, lp_iters)` where status is one of
/// `optimal`, `feasible`, `infeasible`, `unbounded`, `node_limit`.
/// Adapter that lets an attached Python debugger drive the Rust MILP search.
///
/// Holds a GIL-independent handle (`Py<PyAny>`, which is `Send + Sync`) to a
/// Python callable. `checkpoint` re-acquires the GIL — the solve runs under
/// `py.allow_threads`, so the search thread does not hold it — builds a plain
/// state dict, calls the callable, and maps a truthy return to `Stop`. A hook
/// that raises is reported and treated as `Continue`, so a buggy debugger can
/// never corrupt the solve — EXCEPT `KeyboardInterrupt`, which stops the
/// search and is stashed in `pending` so `solve_milp_py` re-raises it after
/// the solve returns (Ctrl-C must abort the solve, not be swallowed).
struct PyMilpHook {
    callback: Py<PyAny>,
    pending: std::sync::Mutex<Option<PyErr>>,
}

impl MilpDebugHook for PyMilpHook {
    fn checkpoint(&self, state: &MilpDebugState<'_>) -> MilpDebugControl {
        Python::with_gil(|py| {
            let cp = match state.checkpoint {
                MilpCheckpoint::IterStart => "iter_start",
                MilpCheckpoint::AfterSelect => "after_select",
                MilpCheckpoint::AfterProcess => "after_process",
                MilpCheckpoint::IncumbentFound => "incumbent_found",
                MilpCheckpoint::Terminated => "terminated",
            };
            let d = PyDict::new(py);
            let _ = d.set_item("checkpoint", cp);
            let _ = d.set_item("iteration", state.iteration);
            let _ = d.set_item("nodes", state.total_nodes);
            let _ = d.set_item("open_nodes", state.open_nodes);
            let _ = d.set_item("incumbent", state.incumbent);
            let _ = d.set_item("bound", state.bound);
            let _ = d.set_item("gap", state.gap);
            let _ = d.set_item("elapsed", state.elapsed);
            // Node-box inspection at AfterSelect: marshal the batch's boxes/ids
            // as plain nested lists (best-effort; skipped on any conversion
            // error since inspection is non-critical).
            if let (Some(lbs), Some(ubs), Some(ids)) =
                (state.batch_lb, state.batch_ub, state.batch_ids)
            {
                let rows = |boxes: &[Vec<f64>]| -> Option<Bound<'_, PyList>> {
                    let r: Vec<Bound<'_, PyList>> = boxes
                        .iter()
                        .map(|row| PyList::new(py, row.iter().copied()).ok())
                        .collect::<Option<Vec<_>>>()?;
                    PyList::new(py, r).ok()
                };
                if let (Some(py_lb), Some(py_ub)) = (rows(lbs), rows(ubs)) {
                    let _ = d.set_item("batch_lb", py_lb);
                    let _ = d.set_item("batch_ub", py_ub);
                    let id_vec: Vec<usize> = ids.iter().map(|n| n.0).collect();
                    if let Ok(id_list) = PyList::new(py, id_vec) {
                        let _ = d.set_item("batch_ids", id_list);
                    }
                    let _ = d.set_item("n_vars", state.n_vars);
                }
            }
            // #2043: parent/depth/branch/status of the batch, and the children it
            // created. A marshaling error is printed, like a callback error below:
            // inspection never stops the search.
            if let Some(rows) = state.batch_lineage {
                match crate::bnb_bindings::lineage_to_dict(py, rows) {
                    Ok(v) => {
                        let _ = d.set_item("batch_lineage", v);
                    }
                    Err(e) => e.print(py),
                }
            }
            // Python-MILP-tree retirement: the batch's best relaxation, for
            // `node_callback` (`node_bound` / `x_relaxation`).
            if let Some(nb) = state.batch_best_bound {
                let _ = d.set_item("node_bound", nb);
            }
            if let Some(x) = state.batch_best_x {
                if let Ok(lst) = PyList::new(py, x.iter().copied()) {
                    let _ = d.set_item("x_relaxation", lst);
                }
            }
            if let Some(rows) = state.created {
                match crate::bnb_bindings::lineage_to_dict(py, rows) {
                    Ok(v) => {
                        let _ = d.set_item("created", v);
                    }
                    Err(e) => e.print(py),
                }
            }
            match self.callback.bind(py).call1((d,)) {
                Ok(ret) => {
                    if ret.is_truthy().unwrap_or(false) {
                        MilpDebugControl::Stop
                    } else {
                        MilpDebugControl::Continue
                    }
                }
                Err(e) => {
                    if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                        *self.pending.lock().unwrap() = Some(e);
                        MilpDebugControl::Stop
                    } else {
                        e.print(py);
                        MilpDebugControl::Continue
                    }
                }
            }
        })
    }
}

/// Python-side lazy-constraint separator for the MILP driver (#1060).
///
/// This is what makes single-tree LP/NLP branch-and-bound possible without a
/// commercial MILP backend: the driver offers every integer-feasible point to
/// `callback` before it can become the incumbent, and folds the rows a veto
/// returns into the shared matrix.
///
/// **Callback contract.** `callback(x: np.ndarray) -> list[(coeffs, rhs)]`,
/// where `x` has length `n_struct` and each returned row means
/// `coeffs · x <= rhs` and must be **globally valid** — it is added to the
/// shared relaxation, not to one node. An empty list accepts the point.
///
/// The driver's internal cut form is `coeffs · x >= rhs`, so each row is
/// negated on the way in.
///
/// A callback that raises, or returns something that does not match the
/// contract, yields [`MilpLazyVerdict::Failed`]: the search stops uncertified
/// and the error is stashed in `pending` for `run_milp_hooked` to re-raise.
/// Constraints the caller asked for but that were never enforced must not be
/// silently dropped (CLAUDE.md §7) — unlike the debug hook, which is
/// inspection-only and can safely continue after an error.
struct PyMilpLazyHook {
    callback: Py<PyAny>,
    /// #2302: optional `f() -> ndarray | None`, asked after a veto for a point the
    /// caller has verified (`MilpLazyHook::incumbent_candidate`).
    candidate: Option<Py<PyAny>>,
    /// #2470: also ask `candidate` at every batch boundary
    /// (`MilpLazyHook::offers_at_checkin`).
    checkin_offers: bool,
    /// #2494: optional `f(x) -> None`, called when the driver overrules an Accept
    /// `callback` returned for `x` (`MilpLazyHook::overruled`): `x` breaks a row the
    /// driver holds (one `callback` returned earlier, or a node-callback row, folded
    /// or staged), so it is not adopted, and a caller that recorded it as its
    /// incumbent must forget it.
    overruled: Option<Py<PyAny>>,
    /// Structural width; a returned row may not be longer (a longer row would
    /// spill into the driver's slack columns and mean something else entirely).
    n_struct: usize,
    pending: std::sync::Mutex<Option<PyErr>>,
}

impl PyMilpLazyHook {
    /// Record the first failure only — later ones are consequences of it.
    fn fail(&self, e: PyErr) -> MilpLazyVerdict {
        let mut slot = self.pending.lock().unwrap();
        if slot.is_none() {
            *slot = Some(e);
        }
        MilpLazyVerdict::Failed
    }
}

impl MilpLazyHook for PyMilpLazyHook {
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
        Python::with_gil(|py| {
            let arr = PyArray1::from_slice(py, x);
            let ret = match self.callback.bind(py).call1((arr,)) {
                Ok(r) => r,
                Err(e) => return self.fail(e),
            };
            // `list[(coeffs, rhs)]`; a numpy row extracts through the sequence
            // protocol, so both plain lists and arrays are accepted.
            let rows: Vec<(Vec<f64>, f64)> = match ret.extract() {
                Ok(r) => r,
                Err(e) => {
                    return self.fail(PyValueError::new_err(format!(
                        "lazy_callback must return a sequence of (coeffs, rhs) pairs \
                         meaning `coeffs @ x <= rhs`; got {ret:?} ({e})"
                    )))
                }
            };
            if rows.is_empty() {
                return MilpLazyVerdict::Accept;
            }
            let mut cuts = Vec::with_capacity(rows.len());
            for (coeffs, rhs) in rows {
                if coeffs.len() > self.n_struct {
                    return self.fail(PyValueError::new_err(format!(
                        "lazy_callback returned a row of length {} over {} structural \
                         columns; a longer row would address the driver's slack columns",
                        coeffs.len(),
                        self.n_struct
                    )));
                }
                if !rhs.is_finite() || coeffs.iter().any(|v| !v.is_finite()) {
                    return self.fail(PyValueError::new_err(
                        "lazy_callback returned a row with a non-finite entry; such a \
                         row cannot be added to the relaxation soundly",
                    ));
                }
                // `coeffs @ x <= rhs`  ==>  `(-coeffs) @ x >= -rhs`.
                cuts.push(GomoryCut {
                    coeffs: coeffs.iter().map(|v| -v).collect(),
                    rhs: -rhs,
                });
            }
            MilpLazyVerdict::Reject(cuts)
        })
    }

    fn offers_at_checkin(&self) -> bool {
        self.checkin_offers && self.candidate.is_some()
    }

    fn overruled(&self, x: &[f64]) {
        let Some(cb) = self.overruled.as_ref() else {
            return;
        };
        Python::with_gil(|py| {
            let arr = PyArray1::from_slice(py, x);
            if let Err(e) = cb.bind(py).call1((arr,)) {
                // Re-raised after the search like a separator failure: a caller
                // that could not forget an overruled point may report it.
                let _ = self.fail(e);
            }
        });
    }

    fn incumbent_candidate(&self) -> Option<Vec<f64>> {
        let cb = self.candidate.as_ref()?;
        Python::with_gil(|py| {
            let ret = match cb.bind(py).call0() {
                Ok(r) => r,
                Err(e) => {
                    // Recorded and re-raised after the search, like a separator
                    // failure; the offer itself is simply not made.
                    let _ = self.fail(e);
                    return None;
                }
            };
            if ret.is_none() {
                return None;
            }
            match ret.extract::<Vec<f64>>() {
                Ok(v) if v.len() == self.n_struct => Some(v),
                Ok(v) => {
                    let _ = self.fail(PyValueError::new_err(format!(
                        "lazy_incumbent_callback returned {} entries for {} structural \
                         columns",
                        v.len(),
                        self.n_struct
                    )));
                    None
                }
                Err(e) => {
                    let _ = self.fail(PyValueError::new_err(format!(
                        "lazy_incumbent_callback must return None or a 1-D float \
                         sequence ({e})"
                    )));
                    None
                }
            }
        })
    }
}

/// Python-side **fractional**-node cut separator for the MILP driver (#1141).
///
/// The MIPNODE counterpart of [`PyMilpLazyHook`]: the driver offers every
/// *fractional* node relaxation solution to `callback`, and folds the rows it
/// returns into the shared matrix. For a convex MINLP the caller returns the
/// gradient (outer-approximation) cut of each violated nonlinear constraint, so
/// a node costs one LP and one gradient evaluation instead of a full NLP — the
/// capability gap measured in #1141.
///
/// **Callback contract.** `callback(x: np.ndarray) -> list[(coeffs, rhs)]`,
/// where `x` has length `n_struct` and each returned row means
/// `coeffs · x <= rhs` and must be **globally valid** — it is added to the
/// shared relaxation, not to one node. An empty list means "nothing separated".
///
/// The driver's internal cut form is `coeffs · x >= rhs`, so each row is
/// negated on the way in — identical marshaling to the lazy hook.
///
/// A callback that raises, or returns something that does not match the
/// contract, yields [`MilpNodeVerdict::Failed`]: the search stops uncertified
/// and the error is stashed in `pending` for `run_milp_hooked` to re-raise. A
/// separator the caller believes is running must never fail silently into
/// "found nothing" (CLAUDE.md §7).
struct PyMilpNodeHook {
    callback: Py<PyAny>,
    /// Structural width; a returned row may not be longer (a longer row would
    /// spill into the driver's slack columns and mean something else entirely).
    n_struct: usize,
    pending: std::sync::Mutex<Option<PyErr>>,
}

/// A Python per-node lower-bound callable `f(lb, ub) -> float | None` as a core
/// [`MilpBoundHook`] (`Model.solve(lagrangian_bound=True)` on the Rust engine). A
/// raising callable contributes nothing to the node (sound) and its first error is
/// re-raised after the search (CLAUDE.md §7: never swallowed).
struct PyBoundHook {
    callback: Py<PyAny>,
    pending: std::sync::Mutex<Option<PyErr>>,
}

impl MilpBoundHook for PyBoundHook {
    fn node_bound(&self, lb: &[f64], ub: &[f64]) -> Option<f64> {
        if self.pending.lock().unwrap().is_some() {
            return None;
        }
        Python::with_gil(|py| {
            let r = self
                .callback
                .bind(py)
                .call1((PyArray1::from_slice(py, lb), PyArray1::from_slice(py, ub)))
                .and_then(|v| v.extract::<Option<f64>>())
                .and_then(|v| match v {
                    // A NaN bound is a bug in the hook, not "no bound": report it like a
                    // raise (the driver also ignores non-finite values).
                    Some(x) if x.is_nan() => Err(pyo3::exceptions::PyValueError::new_err(
                        "node bound hook returned NaN",
                    )),
                    other => Ok(other),
                });
            match r {
                Ok(v) => v,
                Err(e) => {
                    let mut slot = self.pending.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    None
                }
            }
        })
    }
}

impl PyMilpNodeHook {
    /// Record the first failure only — later ones are consequences of it.
    fn fail(&self, e: PyErr) -> MilpNodeVerdict {
        let mut slot = self.pending.lock().unwrap();
        if slot.is_none() {
            *slot = Some(e);
        }
        MilpNodeVerdict::Failed
    }
}

impl MilpNodeHook for PyMilpNodeHook {
    fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict {
        Python::with_gil(|py| {
            let arr = PyArray1::from_slice(py, x);
            let ret = match self.callback.bind(py).call1((arr,)) {
                Ok(r) => r,
                Err(e) => return self.fail(e),
            };
            let rows: Vec<(Vec<f64>, f64)> = match ret.extract() {
                Ok(r) => r,
                Err(e) => {
                    return self.fail(PyValueError::new_err(format!(
                        "node_callback must return a sequence of (coeffs, rhs) pairs \
                         meaning `coeffs @ x <= rhs`; got {ret:?} ({e})"
                    )))
                }
            };
            if rows.is_empty() {
                return MilpNodeVerdict::None;
            }
            let mut cuts = Vec::with_capacity(rows.len());
            for (coeffs, rhs) in rows {
                if coeffs.len() > self.n_struct {
                    return self.fail(PyValueError::new_err(format!(
                        "node_callback returned a row of length {} over {} structural \
                         columns; a longer row would address the driver's slack columns",
                        coeffs.len(),
                        self.n_struct
                    )));
                }
                if !rhs.is_finite() || coeffs.iter().any(|v| !v.is_finite()) {
                    return self.fail(PyValueError::new_err(
                        "node_callback returned a row with a non-finite entry; such a \
                         row cannot be added to the relaxation soundly",
                    ));
                }
                // `coeffs @ x <= rhs`  ==>  `(-coeffs) @ x >= -rhs`.
                cuts.push(GomoryCut {
                    coeffs: coeffs.iter().map(|v| -v).collect(),
                    rhs: -rhs,
                });
            }
            MilpNodeVerdict::Cuts(cuts)
        })
    }
}

#[pyfunction]
#[pyo3(signature = (c, a, b, lb, ub, integer_cols, n_struct, obj_const=0.0,
                    max_nodes=1_000_000, gap_tol=1e-6, tol=1e-9, root_cuts=16,
                    cut_rounds=1, gmi_cuts=true, cmir_cuts=false, cut_select=false, node_cuts=false,
                    max_pool_cuts=128, heuristics=true, presolve=true, strong_branch=true,
                    node_propagation=true, reduced_cost_fixing=true,
                    sb_max_cands=6, sb_node_budget=48,
                    initial_incumbent=None, time_limit_s=None, root_cut_time_s=None,
                    root_cut_prune=true,
                    debug_hook=None, abs_gap_tol=None))]
pub fn solve_milp_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integer_cols: PyReadonlyArray1<'py, i64>,
    n_struct: usize,
    obj_const: f64,
    max_nodes: usize,
    gap_tol: f64,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    initial_incumbent: Option<PyReadonlyArray1<'py, f64>>,
    time_limit_s: Option<f64>,
    root_cut_time_s: Option<f64>,
    root_cut_prune: bool,
    debug_hook: Option<Py<PyAny>>,
    abs_gap_tol: Option<f64>,
) -> PyResult<(String, Bound<'py, PyArray1<f64>>, f64, f64, usize, usize)> {
    let dims = a.shape();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let (m, n) = (dims[0], dims[1]);
    // Materialize owned copies of the borrowed numpy inputs. `PyReadonlyArray`
    // borrows are only valid while the GIL is held, so we copy before releasing
    // it; the copies (not the numpy buffers) feed the solve. The solve is long
    // and touches no Python objects, so it runs under `py.allow_threads` — this
    // unblocks the interpreter and lets the core's rayon workers (when built with
    // `parallel`) run without contending on the GIL.
    let a_owned: Vec<f64> = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("`a` must be C-contiguous"))?
        .to_vec();
    let c_owned: Vec<f64> = c.as_slice()?.to_vec();
    let b_owned: Vec<f64> = b.as_slice()?.to_vec();
    let l_owned: Vec<f64> = lb.as_slice()?.to_vec();
    let u_owned: Vec<f64> = ub.as_slice()?.to_vec();
    let int_cols: Vec<usize> = integer_cols
        .as_slice()?
        .iter()
        .map(|&v| v as usize)
        .collect();
    // Fully sparse driver (T3b5): build the working CSC from the dense numpy matrix
    // once and delegate. The CSC entry `solve_milp_csc_py` skips this densify.
    let csc = SparseCols::from_dense(&a_owned, m, n);
    let (
        status,
        x,
        obj,
        bound,
        nodes,
        lp_iters,
        _lazy_calls,
        _lazy_requeues,
        _node_calls,
        _node_cuts,
    ) = run_milp_hooked(
        py,
        csc,
        m,
        n,
        c_owned,
        l_owned,
        u_owned,
        b_owned,
        int_cols,
        n_struct,
        obj_const,
        max_nodes,
        gap_tol,
        tol,
        root_cuts,
        cut_rounds,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        initial_incumbent,
        time_limit_s,
        root_cut_time_s,
        root_cut_prune,
        debug_hook,
        // No lazy separator on this entry point: it keeps the historical
        // 6-tuple return and the driver's untouched path. `solve_milp_lazy_csc_py`
        // is the entry that takes one.
        None,
        // Nor a fractional-node separator, for the same reason (#1141).
        None,
        0,
        0,
        abs_gap_tol,
        None,
        None,
        MilpExtra::default(),
    )?;
    Ok((status, x, obj, bound, nodes, lp_iters))
}

/// Neumaier–Shcherbina safe lower bound for `min cᵀx s.t. A x = b, l ≤ x ≤ u` from
/// an arbitrary dual `y`, with `A` as raw CSC (`col_ptr` length `n+1`).
///
/// Thin shim over `refine::ns_safe_bound_csc`, which computes `bᵀy` and every
/// `(Aᵀy)_j` in double-double, so the value is a valid lower bound whatever solver
/// produced `y` (the HiGHS LP route, plan §3.1.6). Open bounds use the `1e20`
/// sentinel. Returns `None` when the bound is `−∞`. The core function only
/// `debug_assert`s its shapes, so they are validated here: a release build handed
/// a short `col_ptr` would otherwise index out of bounds or read a wrong bound.
#[pyfunction]
pub fn ns_safe_bound_csc_py(
    y: PyReadonlyArray1<'_, f64>,
    c: PyReadonlyArray1<'_, f64>,
    m: usize,
    n: usize,
    col_ptr: PyReadonlyArray1<'_, i64>,
    row_idx: PyReadonlyArray1<'_, i64>,
    vals: PyReadonlyArray1<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    lb: PyReadonlyArray1<'_, f64>,
    ub: PyReadonlyArray1<'_, f64>,
) -> PyResult<Option<f64>> {
    let (y, c, vals, b) = (
        y.as_slice()?,
        c.as_slice()?,
        vals.as_slice()?,
        b.as_slice()?,
    );
    let (l, u) = (lb.as_slice()?, ub.as_slice()?);
    if y.len() != m || b.len() != m || c.len() != n || l.len() != n || u.len() != n {
        return Err(PyValueError::new_err(format!(
            "ns_safe_bound_csc_py: shape mismatch (m={m}, n={n}, y={}, b={}, c={}, lb={}, ub={})",
            y.len(),
            b.len(),
            c.len(),
            l.len(),
            u.len()
        )));
    }
    let cp_raw = col_ptr.as_slice()?;
    let ri_raw = row_idx.as_slice()?;
    if cp_raw.len() != n + 1 || cp_raw[0] != 0 || ri_raw.len() != vals.len() {
        return Err(PyValueError::new_err(
            "ns_safe_bound_csc_py: col_ptr must have length n+1 starting at 0, \
             and row_idx/vals must have equal length",
        ));
    }
    if cp_raw.windows(2).any(|w| w[1] < w[0]) || cp_raw[n] as usize != vals.len() {
        return Err(PyValueError::new_err(
            "ns_safe_bound_csc_py: col_ptr must be non-decreasing and end at nnz",
        ));
    }
    if ri_raw.iter().any(|&r| r < 0 || r as usize >= m) {
        return Err(PyValueError::new_err(
            "ns_safe_bound_csc_py: row index out of range",
        ));
    }
    let cp: Vec<usize> = cp_raw.iter().map(|&v| v as usize).collect();
    let ri: Vec<usize> = ri_raw.iter().map(|&v| v as usize).collect();
    Ok(ns_safe_bound_csc(y, c, &cp, &ri, vals, m, n, b, l, u))
}

/// CSC-input MILP entry (docs/dev/sparse-milp-plan.md T4): the constraint matrix is
/// passed column-major (`col_ptr`/`row_idx`/`vals`, `m` rows × `n` cols) so a large
/// sparse relaxation is NEVER densified — not on the Python side (no `A.toarray()`)
/// and not in Rust (the driver is fully sparse). Same options and return tuple as
/// [`solve_milp_py`].
#[pyfunction]
#[pyo3(signature = (c, m, n, col_ptr, row_idx, vals, b, lb, ub, integer_cols, n_struct,
                    obj_const=0.0, max_nodes=1_000_000, gap_tol=1e-6, tol=1e-9, root_cuts=16,
                    cut_rounds=1, gmi_cuts=true, cmir_cuts=false, cut_select=false, node_cuts=false,
                    max_pool_cuts=128, heuristics=true, presolve=true, strong_branch=true,
                    node_propagation=true, reduced_cost_fixing=true,
                    sb_max_cands=6, sb_node_budget=48,
                    initial_incumbent=None, time_limit_s=None, root_cut_time_s=None,
                    root_cut_noinc_time_s=None, root_cut_prune=true,
                    debug_hook=None, abs_gap_tol=None, max_open_nodes=None,
                    stall_time_s=None, node_selection=None,
                    extend_no_incumbent_s=None, branching_rule=None,
                    rel_gap_max_abs=false, node_bound_hook=None, node_bound_every=1,
                    batched_search=false, max_improving_sols=0, incumbent_pool=0,
                    objective_cutoff=None, relaxable_rows=None,
                    tree_threads=1, convex_terms=None))]
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_csc_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    m: usize,
    n: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    vals: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integer_cols: PyReadonlyArray1<'py, i64>,
    n_struct: usize,
    obj_const: f64,
    max_nodes: usize,
    gap_tol: f64,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    initial_incumbent: Option<PyReadonlyArray1<'py, f64>>,
    time_limit_s: Option<f64>,
    root_cut_time_s: Option<f64>,
    root_cut_noinc_time_s: Option<f64>,
    root_cut_prune: bool,
    debug_hook: Option<Py<PyAny>>,
    abs_gap_tol: Option<f64>,
    max_open_nodes: Option<usize>,
    stall_time_s: Option<f64>,
    node_selection: Option<String>,
    extend_no_incumbent_s: Option<f64>,
    branching_rule: Option<String>,
    rel_gap_max_abs: bool,
    node_bound_hook: Option<Py<PyAny>>,
    node_bound_every: usize,
    batched_search: bool,
    max_improving_sols: usize,
    incumbent_pool: usize,
    objective_cutoff: Option<f64>,
    relaxable_rows: Option<Vec<bool>>,
    tree_threads: usize,
    convex_terms: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let convex_terms = convex_terms
        .map(|d| parse_convex_terms(d, n_struct))
        .transpose()?
        .map(std::sync::Arc::new);
    // #2895: the caller of this entry re-validates the returned points itself (see
    // `solve_milp`'s `relaxable_ub_rows` in `milp_simplex.py`).
    if let Some(mask) = relaxable_rows.as_ref().filter(|mask| mask.len() != m) {
        return Err(PyValueError::new_err(format!(
            "relaxable_rows has {} flags for {m} rows",
            mask.len()
        )));
    }
    let selection = parse_node_selection(node_selection.as_deref())?;
    // #2770: asked for, the solve's adopted incumbents come back as a 7th element.
    let pool_out = (incumbent_pool > 0).then(|| std::rc::Rc::new(std::cell::RefCell::new(None)));
    let branch_rule = parse_branching_rule(branching_rule.as_deref())?;
    let col_ptr_v: Vec<usize> = col_ptr.as_slice()?.iter().map(|&x| x as usize).collect();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let row_idx_v: Vec<usize> = row_idx.as_slice()?.iter().map(|&x| x as usize).collect();
    let vals_v: Vec<f64> = vals.as_slice()?.to_vec();
    let c_owned: Vec<f64> = c.as_slice()?.to_vec();
    let b_owned: Vec<f64> = b.as_slice()?.to_vec();
    let l_owned: Vec<f64> = lb.as_slice()?.to_vec();
    let u_owned: Vec<f64> = ub.as_slice()?.to_vec();
    let int_cols: Vec<usize> = integer_cols
        .as_slice()?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let csc = SparseCols::from_csc(col_ptr_v, row_idx_v, vals_v);
    let (
        status,
        x,
        obj,
        bound,
        nodes,
        lp_iters,
        _lazy_calls,
        _lazy_requeues,
        _node_calls,
        _node_cuts,
    ) = run_milp_hooked(
        py,
        csc,
        m,
        n,
        c_owned,
        l_owned,
        u_owned,
        b_owned,
        int_cols,
        n_struct,
        obj_const,
        max_nodes,
        gap_tol,
        tol,
        root_cuts,
        cut_rounds,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        initial_incumbent,
        time_limit_s,
        root_cut_time_s,
        root_cut_prune,
        debug_hook,
        // No lazy separator on this entry point: it keeps the historical
        // 6-tuple return and the driver's untouched path. `solve_milp_lazy_csc_py`
        // is the entry that takes one.
        None,
        // Nor a fractional-node separator, for the same reason (#1141).
        None,
        0,
        0,
        abs_gap_tol,
        max_open_nodes,
        None,
        MilpExtra {
            root_cut_noinc_time_s,
            stall_time_s,
            extend_no_incumbent_s,
            selection,
            branch_rule,
            rel_gap_max_abs,
            bound_hook: node_bound_hook,
            bound_hook_every: node_bound_every,
            relaxable_rows,
            caller_rechecks_points: true,
            batched_search,
            lazy_candidate: None,
            lazy_checkin_offers: false,
            lazy_overruled: None,
            dual_dse: None,
            tree_threads,
            max_improving_sols,
            incumbent_pool,
            objective_cutoff,
            convex_terms,
            pool_out: pool_out.clone(),
            gap_obj_offset: 0.0,
        },
    )?;
    let Some(pool_out) = pool_out else {
        // The historical 6-tuple, unchanged.
        return (status, x, obj, bound, nodes, lp_iters).into_pyobject(py);
    };
    let (entries, dropped) = pool_out
        .borrow_mut()
        .take()
        .expect("run_milp_hooked returned without filling the incumbent pool");
    let pool: Vec<(Bound<'py, PyArray1<f64>>, f64)> = entries
        .into_iter()
        .map(|(xp, v)| (PyArray1::from_vec(py, xp), v))
        .collect();
    (status, x, obj, bound, nodes, lp_iters, (pool, dropped)).into_pyobject(py)
}

/// `solve_milp_csc_py`'s `convex_terms` (#2895), the arrays
/// `SeparableEpigraph.engine_terms` writes: per term `kind` (0 power, 1 exp, 2 log),
/// `power`, `sign`, `const`, `lo`, `hi`, `mag`, `col` (its column, or -1 when folded) and
/// its argument's CSR row (`arg_ptr`, `arg_col`, `arg_val`); per sum `rhs` (`None` for the
/// objective), `(term_ptr, term, weight)` and `(lin_ptr, lin_col, lin_val)`.
fn parse_convex_terms(
    d: &Bound<'_, pyo3::types::PyDict>,
    n: usize,
) -> PyResult<discopt_core::bnb::convex_terms::ConvexTerms> {
    use discopt_core::bnb::convex_terms::{ColMap, ConvexTerms, Sum, Term, TermKind};
    let get = |k: &str| {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("convex_terms has no {k:?}")))
    };
    let fl = |k: &str| get(k)?.extract::<Vec<f64>>();
    let ix = |k: &str| get(k)?.extract::<Vec<i64>>();
    let bad = |what: String| PyValueError::new_err(format!("convex_terms: {what}"));
    let col = |j: i64| match usize::try_from(j) {
        Ok(j) if j < n => Ok(j),
        _ => Err(bad(format!("column {j} of {n}"))),
    };
    let rows = |ptr: Vec<i64>, idx: Vec<i64>, val: Vec<f64>| -> PyResult<Vec<Vec<(i64, f64)>>> {
        if idx.len() != val.len()
            || ptr.first() != Some(&0)
            || ptr.last() != Some(&(idx.len() as i64))
            || ptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err(bad("a sparse row list is inconsistent".into()));
        }
        Ok(ptr
            .windows(2)
            .map(|w| {
                (w[0] as usize..w[1] as usize)
                    .map(|p| (idx[p], val[p]))
                    .collect()
            })
            .collect())
    };
    let columns = |r: Vec<(i64, f64)>| -> PyResult<Vec<(usize, f64)>> {
        r.into_iter().map(|(j, v)| Ok((col(j)?, v))).collect()
    };
    let (kind, tcol) = (ix("kind")?, ix("col")?);
    let (power, sign, cons) = (fl("power")?, fl("sign")?, fl("const")?);
    let (lo, hi, mag) = (fl("lo")?, fl("hi")?, fl("mag")?);
    let args = rows(ix("arg_ptr")?, ix("arg_col")?, fl("arg_val")?)?;
    let k = kind.len();
    if [
        tcol.len(),
        power.len(),
        sign.len(),
        cons.len(),
        lo.len(),
        hi.len(),
        mag.len(),
        args.len(),
    ]
    .iter()
    .any(|&m| m != k)
    {
        return Err(bad(format!("arrays of different lengths for {k} terms")));
    }
    let mut terms = Vec::with_capacity(k);
    for (i, arg) in args.into_iter().enumerate() {
        terms.push(Term {
            kind: match kind[i] {
                0 => TermKind::Power,
                1 => TermKind::Exp,
                2 => TermKind::Log,
                other => return Err(bad(format!("kind {other}"))),
            },
            power: power[i],
            sign: sign[i],
            cons: cons[i],
            arg: columns(arg)?,
            lo: lo[i],
            hi: hi[i],
            mag: mag[i],
            t: if tcol[i] < 0 {
                None
            } else {
                Some(ColMap {
                    col: col(tcol[i])?,
                    scale: 1.0,
                    off: 0.0,
                })
            },
        });
    }
    let rhs = get("rhs")?.extract::<Vec<Option<f64>>>()?;
    let of = rows(ix("term_ptr")?, ix("term")?, fl("weight")?)?;
    let lin = rows(ix("lin_ptr")?, ix("lin_col")?, fl("lin_val")?)?;
    if of.len() != rhs.len() || lin.len() != rhs.len() {
        return Err(bad(format!(
            "row lists of different lengths for {} sums",
            rhs.len()
        )));
    }
    let mut sums = Vec::with_capacity(rhs.len());
    for ((t, l), rhs) in of.into_iter().zip(lin).zip(rhs) {
        let t = t
            .into_iter()
            .map(|(i, w)| match usize::try_from(i) {
                Ok(i) if i < k => Ok((i, w)),
                _ => Err(bad(format!("term {i} of {k}"))),
            })
            .collect::<PyResult<Vec<_>>>()?;
        sums.push(Sum {
            terms: t,
            lin: columns(l)?,
            rhs,
        });
    }
    let out = ConvexTerms { n, terms, sums };
    out.check().map_err(bad)?;
    Ok(out)
}

thread_local! {
    /// Per-solve counters of the last MILP-driver solve on this thread
    /// (`run_milp_hooked`): `(root_cut_rows, strong_probe_lps)`.
    #[allow(clippy::type_complexity)]
    static LAST_MILP_STATS: std::cell::Cell<Option<(usize, usize, usize, usize, &'static str, usize, usize, usize, Option<&'static str>, Option<&'static str>, Option<f64>)>> =
        const { std::cell::Cell::new(None) };
}

/// Record `res`'s counters as the calling thread's last MILP-driver solve, for
/// [`milp_last_solve_stats_py`]. Every binding that runs the driver calls this
/// after its solve (`solve_milp_*_csc_py` and `MilpHandle.solve`, #2225).
pub(crate) fn record_last_milp_stats(res: &discopt_core::bnb::milp_driver::MilpResult) {
    LAST_MILP_STATS.with(|c| {
        c.set(Some((
            res.root_cut_rows,
            res.strong_probe_lps,
            res.bound_hook_calls,
            res.bound_hook_raised,
            res.stop.as_str(),
            res.lazy_bound_pruned,
            res.lazy_heur_skipped,
            res.lazy_early_incumbents,
            res.decert.map(|d| d.as_str()),
            res.infeasible_provenance(),
            res.proved_root_bound(),
        )));
    });
}

/// Counters of the last MILP-driver solve made on the calling thread
/// (`solve_milp_csc_py` / `solve_milp_relu_csc_py`), as a dict
/// `{"root_cut_rows", "strong_probe_lps"}`, or `None` before any solve. The solve
/// runs on the calling thread, so a caller reading this right after its own call
/// gets that call's numbers (Python-MILP-tree retirement: the stats the Python tree
/// reported as ``cuts/*`` and ``branching/strong_probe_lps``).
#[pyfunction]
///
/// `take=True` also clears them, so a caller can clear before its call and be sure
/// what it reads afterwards came from that call (a stubbed driver leaves `None`).
#[pyo3(name = "milp_last_solve_stats", signature = (take=false))]
pub fn milp_last_solve_stats_py(
    py: Python<'_>,
    take: bool,
) -> PyResult<Option<Bound<'_, pyo3::types::PyDict>>> {
    let got = LAST_MILP_STATS.with(|c| if take { c.take() } else { c.get() });
    let Some((
        rows,
        probes,
        bh_calls,
        bh_raised,
        stop,
        lazy_pruned,
        heur_skipped,
        early_inc,
        decert,
        infeasible_by,
        root_bound,
    )) = got
    else {
        return Ok(None);
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("root_cut_rows", rows)?;
    d.set_item("strong_probe_lps", probes)?;
    d.set_item("bound_hook_calls", bh_calls)?;
    d.set_item("bound_hook_raised", bh_raised)?;
    // #2239: which budget, if any, stopped the search ("none", "nodes", "open_nodes",
    // "time", "stall", "work", "interrupted", "hook_failed"). The status string
    // "node_limit" is returned for every budget alike; this names the one.
    d.set_item("stop_reason", stop)?;
    // #2669: integral nodes the lazy route pruned by bound without separating.
    d.set_item("lazy_bound_pruned", lazy_pruned)?;
    d.set_item("lazy_heur_skipped", heur_skipped)?;
    d.set_item("lazy_early_incumbents", early_inc)?;
    // #2897: why the certificate was withdrawn ("unscalable_entry",
    // "bound_contradicted", "incumbent_misvalued", "cutoff_unconfirmed",
    // "convex_terms_unmet"), or None.
    d.set_item("decertified", decert)?;
    // #2900: how an infeasible verdict was reached ("presolve", "root",
    // "tree_exhausted"), or None for any other status.
    d.set_item("infeasible_provenance", infeasible_by)?;
    // #2903: the bound proved before the root was branched, in the driver's minimize
    // sense, or None.
    d.set_item("root_bound", root_bound)?;
    Ok(Some(d))
}

/// The native Anderson ideal-ReLU separator as a Python object (#2157).
///
/// Same CSR neuron layout as [`solve_milp_relu_csc_py`]. `separate(x)` returns the
/// most violated ideal inequality of every neuron that has one at `x` (length
/// `n_struct`), each as `(cols, vals, rhs)` meaning `vals @ x[cols] <= rhs`. Used by
/// the HiGHS route's root cut loop, which adds the rows to the MILP it hands
/// HiGHS; the cuts are global (the box is each input column's own bounds).
#[pyclass(name = "ReluIdealSeparator", module = "discopt._rust")]
pub struct PyReluIdealSeparator {
    inner: ReluIdealSeparator,
}

#[pymethods]
impl PyReluIdealSeparator {
    #[new]
    #[pyo3(signature = (n_struct, relu_y, relu_q, relu_bias, relu_ptr, relu_x, relu_w,
                        relu_x_lb, relu_x_ub, tol=1e-6))]
    fn new<'py>(
        n_struct: usize,
        relu_y: PyReadonlyArray1<'py, i64>,
        relu_q: PyReadonlyArray1<'py, i64>,
        relu_bias: PyReadonlyArray1<'py, f64>,
        relu_ptr: PyReadonlyArray1<'py, i64>,
        relu_x: PyReadonlyArray1<'py, i64>,
        relu_w: PyReadonlyArray1<'py, f64>,
        relu_x_lb: PyReadonlyArray1<'py, f64>,
        relu_x_ub: PyReadonlyArray1<'py, f64>,
        tol: f64,
    ) -> PyResult<Self> {
        let to_usize = |a: &PyReadonlyArray1<'py, i64>, what: &str| -> PyResult<Vec<usize>> {
            a.as_slice()?
                .iter()
                .map(|&v| {
                    usize::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!("ReluIdealSeparator: negative {what}"))
                    })
                })
                .collect()
        };
        let inner = ReluIdealSeparator::new(
            n_struct,
            &to_usize(&relu_y, "relu_y")?,
            &to_usize(&relu_q, "relu_q")?,
            relu_bias.as_slice()?,
            &to_usize(&relu_ptr, "relu_ptr")?,
            &to_usize(&relu_x, "relu_x")?,
            relu_w.as_slice()?,
            relu_x_lb.as_slice()?,
            relu_x_ub.as_slice()?,
            tol,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Number of neurons held.
    #[getter]
    fn n_neurons(&self) -> usize {
        self.inner.n_neurons()
    }

    /// Executed separation calls (0 means "never ran", CLAUDE.md §6).
    #[getter]
    fn calls(&self) -> usize {
        self.inner.calls()
    }

    /// Cuts returned over all calls.
    #[getter]
    fn cuts_returned(&self) -> usize {
        self.inner.cuts_returned()
    }

    /// Separate `x`; returns a list of `(cols, vals, rhs)` with `vals @ x[cols] <= rhs`.
    fn separate<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Vec<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, f64)>> {
        let xs = x.as_slice()?;
        if xs.len() < self.inner.n_struct() {
            return Err(PyValueError::new_err(format!(
                "ReluIdealSeparator.separate: x has {} entries for {} structural columns",
                xs.len(),
                self.inner.n_struct()
            )));
        }
        let verdict = self.inner.separate_node(xs);
        let cuts = match verdict {
            MilpNodeVerdict::Cuts(c) => c,
            _ => Vec::new(),
        };
        Ok(cuts
            .into_iter()
            .map(|cut| {
                // Driver form `coeffs @ x >= rhs`  ==>  `(-coeffs) @ x <= -rhs`.
                let (cols, vals): (Vec<i64>, Vec<f64>) = cut
                    .coeffs
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(j, v)| (j as i64, -v))
                    .unzip();
                (
                    PyArray1::from_vec(py, cols),
                    PyArray1::from_vec(py, vals),
                    -cut.rhs,
                )
            })
            .collect())
    }
}

/// [`solve_milp_csc_py`] with the native Anderson ideal-ReLU separator attached
/// as the driver's fractional-node hook (#2157).
///
/// The neuron list is CSR-shaped: neuron `k` has output column `relu_y[k]`,
/// indicator column `relu_q[k]`, bias `relu_bias[k]` and inputs
/// `relu_ptr[k]..relu_ptr[k+1]` of `relu_x` / `relu_w` / `relu_x_lb` /
/// `relu_x_ub` (each input column's own box -- the cuts are global, so this must
/// be the column bounds, never a node's). `relu_rounds` caps the separation
/// rounds one node may run and `relu_cut_cap` the rows added over the whole
/// solve; both must be positive (a zero budget would silently disable the
/// separator).
///
/// Returns [`solve_milp_csc_py`]'s 6-tuple plus `(node_calls, node_cuts_added)`
/// -- the anti-vacuity counters (CLAUDE.md §6): `node_calls == 0` means the
/// separator never saw a fractional point, not that it found nothing to cut.
#[pyfunction]
#[pyo3(signature = (c, m, n, col_ptr, row_idx, vals, b, lb, ub, integer_cols, n_struct,
                    relu_y, relu_q, relu_bias, relu_ptr, relu_x, relu_w, relu_x_lb, relu_x_ub,
                    relu_rounds, relu_cut_cap, relu_tol=1e-6,
                    obj_const=0.0, max_nodes=1_000_000, gap_tol=1e-6, tol=1e-9, root_cuts=16,
                    cut_rounds=1, gmi_cuts=true, cmir_cuts=false, cut_select=false, node_cuts=false,
                    max_pool_cuts=128, heuristics=true, presolve=true, strong_branch=true,
                    node_propagation=true, reduced_cost_fixing=true,
                    sb_max_cands=6, sb_node_budget=48,
                    initial_incumbent=None, time_limit_s=None, root_cut_time_s=None,
                    root_cut_noinc_time_s=None, root_cut_prune=true,
                    debug_hook=None, abs_gap_tol=None, max_open_nodes=None,
                    stall_time_s=None, node_selection=None, extend_no_incumbent_s=None,
                    branching_rule=None, rel_gap_max_abs=false))]
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_relu_csc_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    m: usize,
    n: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    vals: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integer_cols: PyReadonlyArray1<'py, i64>,
    n_struct: usize,
    relu_y: PyReadonlyArray1<'py, i64>,
    relu_q: PyReadonlyArray1<'py, i64>,
    relu_bias: PyReadonlyArray1<'py, f64>,
    relu_ptr: PyReadonlyArray1<'py, i64>,
    relu_x: PyReadonlyArray1<'py, i64>,
    relu_w: PyReadonlyArray1<'py, f64>,
    relu_x_lb: PyReadonlyArray1<'py, f64>,
    relu_x_ub: PyReadonlyArray1<'py, f64>,
    relu_rounds: usize,
    relu_cut_cap: usize,
    relu_tol: f64,
    obj_const: f64,
    max_nodes: usize,
    gap_tol: f64,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    initial_incumbent: Option<PyReadonlyArray1<'py, f64>>,
    time_limit_s: Option<f64>,
    root_cut_time_s: Option<f64>,
    root_cut_noinc_time_s: Option<f64>,
    root_cut_prune: bool,
    debug_hook: Option<Py<PyAny>>,
    abs_gap_tol: Option<f64>,
    max_open_nodes: Option<usize>,
    stall_time_s: Option<f64>,
    node_selection: Option<String>,
    extend_no_incumbent_s: Option<f64>,
    branching_rule: Option<String>,
    rel_gap_max_abs: bool,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
)> {
    if relu_rounds == 0 || relu_cut_cap == 0 {
        return Err(PyValueError::new_err(format!(
            "solve_milp_relu_csc_py: relu_rounds={relu_rounds}/relu_cut_cap={relu_cut_cap}; a \
             zero budget means the separator can never fire, which would be \
             indistinguishable from one that found nothing"
        )));
    }
    let to_usize = |a: &PyReadonlyArray1<'py, i64>, what: &str| -> PyResult<Vec<usize>> {
        a.as_slice()?
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("solve_milp_relu_csc_py: negative {what}"))
                })
            })
            .collect()
    };
    let sep = ReluIdealSeparator::new(
        n_struct,
        &to_usize(&relu_y, "relu_y")?,
        &to_usize(&relu_q, "relu_q")?,
        relu_bias.as_slice()?,
        &to_usize(&relu_ptr, "relu_ptr")?,
        &to_usize(&relu_x, "relu_x")?,
        relu_w.as_slice()?,
        relu_x_lb.as_slice()?,
        relu_x_ub.as_slice()?,
        relu_tol,
    )
    .map_err(PyValueError::new_err)?;
    let col_ptr_v: Vec<usize> = col_ptr.as_slice()?.iter().map(|&x| x as usize).collect();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let row_idx_v: Vec<usize> = row_idx.as_slice()?.iter().map(|&x| x as usize).collect();
    let vals_v: Vec<f64> = vals.as_slice()?.to_vec();
    let c_owned: Vec<f64> = c.as_slice()?.to_vec();
    let b_owned: Vec<f64> = b.as_slice()?.to_vec();
    let l_owned: Vec<f64> = lb.as_slice()?.to_vec();
    let u_owned: Vec<f64> = ub.as_slice()?.to_vec();
    let int_cols: Vec<usize> = integer_cols
        .as_slice()?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let csc = SparseCols::from_csc(col_ptr_v, row_idx_v, vals_v);
    let (
        status,
        x,
        obj,
        bound,
        nodes,
        lp_iters,
        _lazy_calls,
        _lazy_requeues,
        node_calls,
        node_cuts_added,
    ) = run_milp_hooked(
        py,
        csc,
        m,
        n,
        c_owned,
        l_owned,
        u_owned,
        b_owned,
        int_cols,
        n_struct,
        obj_const,
        max_nodes,
        gap_tol,
        tol,
        root_cuts,
        cut_rounds,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        initial_incumbent,
        time_limit_s,
        root_cut_time_s,
        root_cut_prune,
        debug_hook,
        None,
        None,
        relu_rounds,
        relu_cut_cap,
        abs_gap_tol,
        max_open_nodes,
        Some(&sep),
        MilpExtra {
            root_cut_noinc_time_s,
            stall_time_s,
            extend_no_incumbent_s,
            selection: parse_node_selection(node_selection.as_deref())?,
            branch_rule: parse_branching_rule(branching_rule.as_deref())?,
            rel_gap_max_abs,
            bound_hook: None,
            bound_hook_every: 1,
            relaxable_rows: None,
            caller_rechecks_points: false,
            batched_search: false,
            lazy_candidate: None,
            lazy_checkin_offers: false,
            lazy_overruled: None,
            dual_dse: None,
            tree_threads: 1,
            max_improving_sols: 0,
            incumbent_pool: 0,
            objective_cutoff: None,
            convex_terms: None,
            pool_out: None,
            gap_obj_offset: 0.0,
        },
    )?;
    Ok((
        status,
        x,
        obj,
        bound,
        nodes,
        lp_iters,
        node_calls,
        node_cuts_added,
    ))
}

/// CSC-input MILP entry **with a lazy-constraint separator** (#1060).
///
/// Identical to [`solve_milp_csc_py`] except that `lazy_callback` is called with
/// every integer-feasible point the search finds, before that point can become
/// the incumbent:
///
/// ```text
/// lazy_callback(x: np.ndarray) -> list[(coeffs, rhs)]      # coeffs @ x <= rhs
/// ```
///
/// An empty return accepts the point. A non-empty return **rejects** it: the
/// rows are added to the shared relaxation (they must be globally valid) and the
/// node is put back in the search — not fathomed, since a veto is not a proof
/// that the box is empty. This is what lets the Python OA layer run a
/// Quesada-Grossmann single tree on the in-house simplex instead of requiring a
/// commercial backend's lazy-constraint callbacks.
///
/// A callback that raises propagates out of this function, and the search stops
/// without a certificate rather than returning a result built against
/// constraints that were never enforced.
///
/// `node_callback`, when given, is the **fractional**-node counterpart (#1141):
///
/// ```text
/// node_callback(x: np.ndarray) -> list[(coeffs, rhs)]      # coeffs @ x <= rhs
/// ```
///
/// It is called at fractional node relaxation solutions, and its rows — which
/// must be globally valid, e.g. gradient cuts of convex constraints — are folded
/// into the shared matrix; the node then re-solves against them. `node_hook_rounds`
/// caps the separation rounds one node may run (0 disables the hook entirely) and
/// `node_hook_cut_cap` caps the rows it may add over the whole solve. A node
/// separation is never a veto — a fractional point cannot become an incumbent —
/// so exhausting either budget is benign and leaves certification untouched.
///
/// `lazy_overruled_callback(x)`, when given, is called when the driver overrules
/// an empty (accepting) return of `lazy_callback` for `x` (#2494): `x` breaks a
/// globally valid row the driver holds -- one `lazy_callback` returned earlier, or
/// a `node_callback` row (folded or still staged) that `lazy_callback` may never
/// have returned -- so the point is rejected and never adopted. A caller that recorded `x` as its incumbent on the
/// accepting return must forget it here. A raise is re-raised after the search.
///
/// Returns [`solve_milp_csc_py`]'s tuple plus
/// `(lazy_calls, lazy_requeues, node_calls, node_cuts_added)` — the anti-vacuity
/// counters (CLAUDE.md §6). `lazy_calls == 0` means the separator never saw a
/// point, which is NOT the same as it having accepted everything and must not be
/// reported as convergence; likewise `node_calls == 0` means the fractional
/// separator never ran, not that it found nothing to cut.
#[pyfunction]
#[pyo3(signature = (c, m, n, col_ptr, row_idx, vals, b, lb, ub, integer_cols, n_struct,
                    lazy_callback,
                    obj_const=0.0, max_nodes=1_000_000, gap_tol=1e-6, tol=1e-9, root_cuts=16,
                    cut_rounds=1, gmi_cuts=true, cmir_cuts=false, cut_select=false, node_cuts=false,
                    max_pool_cuts=128, heuristics=true, presolve=true, strong_branch=true,
                    node_propagation=true, reduced_cost_fixing=true,
                    sb_max_cands=6, sb_node_budget=48,
                    initial_incumbent=None, time_limit_s=None, root_cut_time_s=None,
                    root_cut_noinc_time_s=None, root_cut_prune=true,
                    debug_hook=None,
                    node_callback=None, node_hook_rounds=0, node_hook_cut_cap=0,
                    abs_gap_tol=None, rel_gap_max_abs=false, relaxable_rows=None,
                    lazy_incumbent_callback=None, dual_pricing=None,
                    lazy_checkin_offers=false, lazy_overruled_callback=None,
                    gap_obj_offset=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn solve_milp_lazy_csc_py<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    m: usize,
    n: usize,
    col_ptr: PyReadonlyArray1<'py, i64>,
    row_idx: PyReadonlyArray1<'py, i64>,
    vals: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    integer_cols: PyReadonlyArray1<'py, i64>,
    n_struct: usize,
    lazy_callback: Py<PyAny>,
    obj_const: f64,
    max_nodes: usize,
    gap_tol: f64,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    initial_incumbent: Option<PyReadonlyArray1<'py, f64>>,
    time_limit_s: Option<f64>,
    root_cut_time_s: Option<f64>,
    root_cut_noinc_time_s: Option<f64>,
    root_cut_prune: bool,
    debug_hook: Option<Py<PyAny>>,
    node_callback: Option<Py<PyAny>>,
    node_hook_rounds: usize,
    node_hook_cut_cap: usize,
    abs_gap_tol: Option<f64>,
    rel_gap_max_abs: bool,
    relaxable_rows: Option<Vec<bool>>,
    lazy_incumbent_callback: Option<Py<PyAny>>,
    dual_pricing: Option<&str>,
    lazy_checkin_offers: bool,
    lazy_overruled_callback: Option<Py<PyAny>>,
    gap_obj_offset: f64,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    let dual_dse = parse_dual_pricing(dual_pricing)?;
    if !lazy_callback.bind(py).is_callable() {
        return Err(PyValueError::new_err("lazy_callback must be callable"));
    }
    if !gap_obj_offset.is_finite() {
        return Err(PyValueError::new_err(format!(
            "gap_obj_offset must be finite, got {gap_obj_offset}"
        )));
    }
    if let Some(cb) = lazy_incumbent_callback.as_ref() {
        if !cb.bind(py).is_callable() {
            return Err(PyValueError::new_err(
                "lazy_incumbent_callback must be callable",
            ));
        }
    }
    if let Some(cb) = lazy_overruled_callback.as_ref() {
        if !cb.bind(py).is_callable() {
            return Err(PyValueError::new_err(
                "lazy_overruled_callback must be callable",
            ));
        }
    }
    if let Some(mask) = relaxable_rows.as_ref() {
        // #2223: one flag per standard-form row; the driver asserts the same.
        if mask.len() != m {
            return Err(PyValueError::new_err(format!(
                "relaxable_rows has {} flags for {m} rows",
                mask.len()
            )));
        }
    }
    if let Some(cb) = node_callback.as_ref() {
        if !cb.bind(py).is_callable() {
            return Err(PyValueError::new_err("node_callback must be callable"));
        }
        // A callback wired in with a zero budget can never fire, and would report
        // `node_calls == 0` — indistinguishable from a separator that found
        // nothing. Refuse instead of silently running the untouched path
        // (CLAUDE.md §3/§6).
        if node_hook_rounds == 0 || node_hook_cut_cap == 0 {
            return Err(PyValueError::new_err(
                "node_callback was supplied with node_hook_rounds=\
                 {rounds}/node_hook_cut_cap={cap}: a zero budget means the callback \
                 can never fire, which would be indistinguishable from a separator \
                 that found nothing. Pass positive budgets, or omit node_callback."
                    .replace("{rounds}", &node_hook_rounds.to_string())
                    .replace("{cap}", &node_hook_cut_cap.to_string()),
            ));
        }
    }
    let col_ptr_v: Vec<usize> = col_ptr.as_slice()?.iter().map(|&x| x as usize).collect();
    check_box_not_nan(lb.as_slice()?, ub.as_slice()?)?;
    let row_idx_v: Vec<usize> = row_idx.as_slice()?.iter().map(|&x| x as usize).collect();
    let vals_v: Vec<f64> = vals.as_slice()?.to_vec();
    let c_owned: Vec<f64> = c.as_slice()?.to_vec();
    let b_owned: Vec<f64> = b.as_slice()?.to_vec();
    let l_owned: Vec<f64> = lb.as_slice()?.to_vec();
    let u_owned: Vec<f64> = ub.as_slice()?.to_vec();
    let int_cols: Vec<usize> = integer_cols
        .as_slice()?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let csc = SparseCols::from_csc(col_ptr_v, row_idx_v, vals_v);
    run_milp_hooked(
        py,
        csc,
        m,
        n,
        c_owned,
        l_owned,
        u_owned,
        b_owned,
        int_cols,
        n_struct,
        obj_const,
        max_nodes,
        gap_tol,
        tol,
        root_cuts,
        cut_rounds,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        initial_incumbent,
        time_limit_s,
        root_cut_time_s,
        root_cut_prune,
        debug_hook,
        Some(lazy_callback),
        node_callback,
        node_hook_rounds,
        node_hook_cut_cap,
        abs_gap_tol,
        None,
        None,
        MilpExtra {
            root_cut_noinc_time_s,
            rel_gap_max_abs,
            relaxable_rows,
            caller_rechecks_points: false,
            lazy_candidate: lazy_incumbent_callback,
            lazy_checkin_offers,
            lazy_overruled: lazy_overruled_callback,
            dual_dse,
            gap_obj_offset,
            ..MilpExtra::default()
        },
    )
}

/// Driver options a Python entry passes beyond [`milp_options`]'s arguments.
struct MilpExtra {
    stall_time_s: Option<f64>,
    /// `MilpOptions::root_cut_noinc_time_s` (`solve_milp_csc_py`, `solve_milp_relu_csc_py`, `solve_milp_lazy_csc_py`).
    root_cut_noinc_time_s: Option<f64>,
    extend_no_incumbent_s: Option<f64>,
    selection: Option<discopt_core::bnb::pool::SelectionStrategy>,
    branch_rule: Option<discopt_core::bnb::branching::BranchRule>,
    rel_gap_max_abs: bool,
    /// Python `f(lb, ub) -> float | None` node lower-bound source.
    bound_hook: Option<Py<PyAny>>,
    bound_hook_every: usize,
    /// #2895: `MilpOptions::caller_rechecks_points` (plain CSC entry only).
    caller_rechecks_points: bool,
    /// #2223: `MilpOptions::relaxable_rows` (the CSC entries).
    relaxable_rows: Option<Vec<bool>>,
    /// #2235: `MilpOptions::batched_search`.
    batched_search: bool,
    /// #2302: the lazy separator's incumbent offer (lazy entry only).
    lazy_candidate: Option<Py<PyAny>>,
    /// #2470: offer `lazy_candidate` at every batch boundary too (lazy entry only).
    lazy_checkin_offers: bool,
    /// #2494: told when the driver overrules the separator's Accept (lazy entry only).
    lazy_overruled: Option<Py<PyAny>>,
    /// #2415: the engine's dual pricing for this call (`Some(false)` = Devex), overriding
    /// `DISCOPT_LP_DUAL_DSE`'s process-wide default; `None` keeps the default.
    dual_dse: Option<bool>,
    /// #2868: `MilpOptions::tree_threads` (plain CSC entry only).
    tree_threads: usize,
    /// #2487: `MilpOptions::max_improving_sols` (plain CSC entry only; 0 = no limit).
    max_improving_sols: usize,
    /// #2770: `MilpOptions::incumbent_pool` (plain CSC entry only; 0 = off).
    incumbent_pool: usize,
    /// #2895: `MilpOptions::objective_cutoff` (plain CSC entry only; `None` = none).
    objective_cutoff: Option<f64>,
    /// #2895: `MilpOptions::convex_terms` (plain CSC entry only; `None` = none).
    convex_terms: Option<std::sync::Arc<discopt_core::bnb::convex_terms::ConvexTerms>>,
    /// #2770: where [`run_milp_hooked`] leaves the solve's `(incumbent_pool,
    /// incumbent_pool_dropped)` for an entry that asked for them (`None`: not asked).
    pool_out: Option<std::rc::Rc<std::cell::RefCell<Option<IncumbentPoolOut>>>>,
    /// #2733: `MilpOptions::gap_obj_offset` (lazy entry only; 0.0 = none).
    gap_obj_offset: f64,
}

impl Default for MilpExtra {
    /// Every field "not requested", and the bound-hook cadence 1 (every batch) -- a
    /// derived `Default` gave 0, which the cadence check rightly refuses.
    fn default() -> Self {
        MilpExtra {
            root_cut_noinc_time_s: None,
            stall_time_s: None,
            extend_no_incumbent_s: None,
            selection: None,
            branch_rule: None,
            rel_gap_max_abs: false,
            gap_obj_offset: 0.0,
            bound_hook: None,
            bound_hook_every: 1,
            relaxable_rows: None,
            caller_rechecks_points: false,
            batched_search: false,
            lazy_candidate: None,
            lazy_checkin_offers: false,
            lazy_overruled: None,
            dual_dse: None,
            tree_threads: 1,
            max_improving_sols: 0,
            incumbent_pool: 0,
            objective_cutoff: None,
            convex_terms: None,
            pool_out: None,
        }
    }
}

/// #2770: a solve's adopted incumbents `(x, objective)`, oldest first, and the count
/// its verification dropped ([`discopt_core::bnb::milp_driver::MilpResult::incumbent_pool`]).
type IncumbentPoolOut = (Vec<(Vec<f64>, f64)>, usize);

/// `dual_pricing=` on the lazy MILP entry (#2415): `"devex"` or `"dse"` pins the
/// engine's dual pricing for that call; `None` keeps `DISCOPT_LP_DUAL_DSE`'s default.
/// It sets `SimplexOptions::dual_dse` only: under `"dse"` the DSE-to-Devex switch,
/// exact start weights and weight carry still follow their own process-wide flags
/// (`DISCOPT_LP_DUAL_DSE=choose`, `_EXACT_START`, `_CARRY`), so `"dse"` is the engine
/// default only when those are at their defaults. Unknown names are refused, never
/// defaulted.
fn parse_dual_pricing(raw: Option<&str>) -> PyResult<Option<bool>> {
    Ok(match raw {
        None => None,
        Some("devex") => Some(false),
        Some("dse") => Some(true),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "dual_pricing={other:?}: expected 'devex' or 'dse'"
            )))
        }
    })
}

/// `Model.solve(branching_rule=...)`'s names, refused when unknown (never defaulted).
/// `"pseudocost"` is the driver's reliability branching.
fn parse_branching_rule(
    raw: Option<&str>,
) -> PyResult<Option<discopt_core::bnb::branching::BranchRule>> {
    use discopt_core::bnb::branching::BranchRule as R;
    Ok(match raw {
        None => None,
        Some("pseudocost") => Some(R::Reliability),
        Some("most_fractional") => Some(R::MostFractional),
        Some("least_fractional") => Some(R::LeastFractional),
        Some("strong") => Some(R::Strong),
        Some(other) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "branching_rule={other:?}: expected 'pseudocost', 'most_fractional', \
                 'least_fractional' or 'strong'"
            )))
        }
    })
}

/// `Model.solve(strategy=...)`'s names, refused when unknown (never defaulted).
fn parse_node_selection(
    raw: Option<&str>,
) -> PyResult<Option<discopt_core::bnb::pool::SelectionStrategy>> {
    use discopt_core::bnb::pool::SelectionStrategy as S;
    Ok(match raw {
        None => None,
        Some("best_first") => Some(S::BestFirst),
        Some("depth_first") => Some(S::DepthFirst),
        Some("best_estimate") => Some(S::BestEstimate),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "node_selection={other:?}: expected 'best_first', 'depth_first' or \
                 'best_estimate'"
            )))
        }
    })
}

/// Shared MILP solve: builds `MilpOptions`, wraps an optional debug hook, runs the
/// fully sparse driver under `allow_threads`, and marshals the result back. Both the
/// dense entry (`solve_milp_py`) and the CSC entry (`solve_milp_csc_py`) funnel here
/// after producing the working `SparseCols`.
/// The [`MilpOptions`] every Python MILP entry point builds from its keyword
/// arguments: `solve_milp_csc_py` (through [`run_milp_hooked`]) and the
/// `MilpHandle` pyclass (highs-parity P3.1), so a handle solve and a fresh solve
/// with the same arguments run under the same options by construction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn milp_options(
    n_struct: usize,
    int_cols: Vec<usize>,
    max_nodes: usize,
    max_open_nodes: Option<usize>,
    time_limit_s: Option<f64>,
    gap_tol: f64,
    abs_gap_tol: Option<f64>,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    node_hook_rounds: usize,
    node_hook_cut_cap: usize,
    initial_incumbent: Option<Vec<f64>>,
    root_cut_time_s: Option<f64>,
    root_cut_prune: bool,
) -> PyResult<MilpOptions> {
    Ok(MilpOptions {
        n_struct,
        integer_cols: int_cols,
        implied_int_cols: Vec::new(),
        max_stall_nodes: 0,
        max_leaves: 0,
        max_improving_sols: 0,
        incumbent_pool: 0,
        max_work: None,
        max_nodes,
        max_open_nodes,
        time_limit_s: parse_budget_secs(time_limit_s)?,
        stall_time_s: None,
        selection: discopt_core::bnb::pool::SelectionStrategy::BestFirst,
        branch_rule: discopt_core::bnb::branching::BranchRule::Reliability,
        rel_gap_max_abs: false,
        gap_obj_offset: 0.0,
        bound_hook: None,
        bound_hook_every: 1,
        orbitopes: None,
        symmetry: None,
        convex_terms: None,
        extend_no_incumbent_s: None,
        gap_tol,
        // #1315: `None` -- what a caller who named no absolute tolerance sends --
        // keeps the engine's historical behaviour exactly: no absolute arm.
        abs_gap_tol,
        root_cuts,
        cut_rounds,
        restart_rounds: None,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        node_hook_rounds,
        node_hook_cut_cap,
        initial_incumbent,
        root_cut_time_s: parse_budget_secs(root_cut_time_s)?,
        root_cut_noinc_time_s: None,
        root_cut_prune,
        relaxable_rows: None,
        caller_rechecks_points: false,
        presolve_infeasible_claim: false,
        batched_search: false,
        tree_threads: 1,
        objective_cutoff: None,
        simplex: SimplexOptions {
            tol,
            max_iter: 100_000,
            // The MILP driver clones this and injects its own wall-clock deadline
            // from `time_limit_s`, so the base options leave it unset.
            deadline: None,
            // F2: warm dual-simplex stall guard (size-derived cap → cold fallback).
            warm_stall_guard: true,
            warm_stall_cap_override: None,
            node_fallback_factor: None,
            // P1.0 (measured OFF, deliberately): turning this on makes the primal
            // emit a FULL length-`m` basis of real columns instead of dropping the
            // slot a degenerate basic artificial occupies, which stops
            // `PreparedDual::prepare` rejecting the node basis on shape (measured
            // 619/620 rejections on the rsyn0840m OA master). But once the root cut
            // loop stopped cold-solving every round, flipping it was *exactly*
            // neutral on node count and wall — so per CLAUDE.md §5 it stays OFF
            // (sound but not net-positive is not a graduation).
            expel_zero_artificials: false,
            subtol_repair: true,
            bank_deadline_duals: false,
            recover_unstable_pivot: false,
            skip_uncertified_retry: false,
            dual_sparse_solves: SimplexOptions::default().dual_sparse_solves,
            perturb_primal_cleanup: SimplexOptions::default().perturb_primal_cleanup,
            dual_dse: SimplexOptions::default().dual_dse,
            dual_dse_devex_switch: SimplexOptions::default().dual_dse_devex_switch,
            dual_dse_exact_start: SimplexOptions::default().dual_dse_exact_start,
            dual_dse_carry: SimplexOptions::default().dual_dse_carry,
            dual_lu_carry: false,
            dual_refresh_at_refactor: SimplexOptions::default().dual_refresh_at_refactor,
            // #1013: hand a STALLED warm dual re-solve to the cold solve (default from
            // `DISCOPT_LP_DUAL_STALL_BAIL`). Inert on the cold-only entry points.
            dual_stall_patience: SimplexOptions::default().dual_stall_patience,
            dual_cost_perturb: SimplexOptions::default().dual_cost_perturb,
            dual_noise_rows: SimplexOptions::default().dual_noise_rows,
            dual_perturb_first: SimplexOptions::default().dual_perturb_first,
            subtol_ladder: SimplexOptions::default().subtol_ladder,
            cold_dual_start: false,
            warm_flip_boxed: SimplexOptions::default().warm_flip_boxed,
            dual_phase1: SimplexOptions::default().dual_phase1,
            dual_iter_limit_exit: SimplexOptions::default().dual_iter_limit_exit,
            objective_bound: None,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn run_milp_hooked<'py>(
    py: Python<'py>,
    csc: SparseCols,
    m: usize,
    n: usize,
    c_owned: Vec<f64>,
    l_owned: Vec<f64>,
    u_owned: Vec<f64>,
    b_owned: Vec<f64>,
    int_cols: Vec<usize>,
    n_struct: usize,
    obj_const: f64,
    max_nodes: usize,
    gap_tol: f64,
    tol: f64,
    root_cuts: usize,
    cut_rounds: usize,
    gmi_cuts: bool,
    cmir_cuts: bool,
    cut_select: bool,
    node_cuts: bool,
    max_pool_cuts: usize,
    heuristics: bool,
    presolve: bool,
    strong_branch: bool,
    node_propagation: bool,
    reduced_cost_fixing: bool,
    sb_max_cands: usize,
    sb_node_budget: usize,
    initial_incumbent: Option<PyReadonlyArray1<'py, f64>>,
    time_limit_s: Option<f64>,
    root_cut_time_s: Option<f64>,
    root_cut_prune: bool,
    debug_hook: Option<Py<PyAny>>,
    lazy_callback: Option<Py<PyAny>>,
    node_callback: Option<Py<PyAny>>,
    node_hook_rounds: usize,
    node_hook_cut_cap: usize,
    abs_gap_tol: Option<f64>,
    max_open_nodes: Option<usize>,
    relu_separator: Option<&ReluIdealSeparator>,
    extra: MilpExtra,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
)> {
    if relu_separator.is_some() && node_callback.is_some() {
        return Err(PyValueError::new_err(
            "a native ReLU separator and a Python node_callback cannot share the one \
             fractional-node hook; pass one of them",
        ));
    }
    let opts = milp_options(
        n_struct,
        int_cols,
        max_nodes,
        max_open_nodes,
        time_limit_s,
        gap_tol,
        abs_gap_tol,
        tol,
        root_cuts,
        cut_rounds,
        gmi_cuts,
        cmir_cuts,
        cut_select,
        node_cuts,
        max_pool_cuts,
        heuristics,
        presolve,
        strong_branch,
        node_propagation,
        reduced_cost_fixing,
        sb_max_cands,
        sb_node_budget,
        node_hook_rounds,
        node_hook_cut_cap,
        initial_incumbent
            .map(|arr| arr.as_slice().map(|s| s.to_vec()))
            .transpose()?,
        root_cut_time_s,
        root_cut_prune,
    )?;
    let opts = MilpOptions {
        stall_time_s: parse_budget_secs(extra.stall_time_s)?,
        root_cut_noinc_time_s: parse_budget_secs(extra.root_cut_noinc_time_s)?,
        extend_no_incumbent_s: parse_budget_secs(extra.extend_no_incumbent_s)?,
        selection: extra.selection.unwrap_or(opts.selection),
        branch_rule: extra.branch_rule.unwrap_or(opts.branch_rule),
        rel_gap_max_abs: extra.rel_gap_max_abs || opts.rel_gap_max_abs,
        relaxable_rows: extra.relaxable_rows,
        caller_rechecks_points: extra.caller_rechecks_points,
        presolve_infeasible_claim: false,
        batched_search: extra.batched_search,
        tree_threads: extra.tree_threads,
        max_improving_sols: extra.max_improving_sols,
        incumbent_pool: extra.incumbent_pool,
        objective_cutoff: extra.objective_cutoff,
        convex_terms: extra.convex_terms,
        gap_obj_offset: extra.gap_obj_offset,
        ..opts
    };
    let mut opts = opts;
    if let Some(dse) = extra.dual_dse {
        opts.simplex.dual_dse = dse;
    }
    if extra.bound_hook_every == 0 {
        return Err(PyValueError::new_err("node_bound_every must be >= 1"));
    }
    let bound_hook: Option<std::sync::Arc<PyBoundHook>> = extra.bound_hook.map(|cb| {
        std::sync::Arc::new(PyBoundHook {
            callback: cb,
            pending: std::sync::Mutex::new(None),
        })
    });
    let opts = MilpOptions {
        bound_hook: bound_hook
            .clone()
            .map(|h| h as std::sync::Arc<dyn MilpBoundHook>),
        bound_hook_every: extra.bound_hook_every,
        orbitopes: None,
        symmetry: None,
        ..opts
    };
    // Wrap an attached Python debugger (if any) as a core hook. It is created
    // before releasing the GIL and re-acquires it per checkpoint; when absent,
    // the search runs the untouched (bound-neutral) path.
    let hook = debug_hook.map(|cb| PyMilpHook {
        callback: cb,
        pending: std::sync::Mutex::new(None),
    });
    let hook_ref: Option<&dyn MilpDebugHook> = hook.as_ref().map(|h| h as &dyn MilpDebugHook);
    // Same shape for the lazy separator (#1060): absent means the driver runs
    // its untouched, bound-neutral path.
    let lazy_candidate = extra.lazy_candidate;
    let checkin_offers = extra.lazy_checkin_offers;
    let lazy_overruled = extra.lazy_overruled;
    let lazy = lazy_callback.map(|cb| PyMilpLazyHook {
        callback: cb,
        candidate: lazy_candidate,
        checkin_offers,
        overruled: lazy_overruled,
        n_struct,
        pending: std::sync::Mutex::new(None),
    });
    let lazy_ref: Option<&dyn MilpLazyHook> = lazy.as_ref().map(|h| h as &dyn MilpLazyHook);
    // And for the fractional-node separator (#1141): absent (or present with a
    // zero round/cut budget, which the driver treats as absent) means the search
    // runs its untouched, bound-neutral path.
    let node = node_callback.map(|cb| PyMilpNodeHook {
        callback: cb,
        n_struct,
        pending: std::sync::Mutex::new(None),
    });
    let node_ref: Option<&dyn MilpNodeHook> = match relu_separator {
        // #2157: the native Anderson separator is pure Rust -- no GIL round trip.
        Some(r) => Some(r as &dyn MilpNodeHook),
        None => node.as_ref().map(|h| h as &dyn MilpNodeHook),
    };
    let res = py.allow_threads(|| {
        let r = core_solve_milp_node_hooked(
            csc, m, n, &c_owned, &l_owned, &u_owned, &b_owned, obj_const, &opts, hook_ref,
            lazy_ref, node_ref,
        );
        // Emit the per-phase / pivot profile to stderr when DISCOPT_PROFILE is set
        // (no-op otherwise). solve_milp has returned, so its function-scoped phase
        // timers have recorded. Engine perf work (issue #332) reads this.
        discopt_core::profile::dump();
        r
    });
    // Re-raise a KeyboardInterrupt captured by the debug hook: Ctrl-C during an
    // attached debug session aborts the solve (graceful search stop above) and
    // then propagates as the exception the caller expects, instead of being
    // silently converted into a normal-looking partial result.
    if let Some(h) = hook.as_ref() {
        if let Some(err) = h.pending.lock().unwrap().take() {
            return Err(err);
        }
    }
    // A separator that raised (or broke its contract) propagates: the search
    // already stopped uncertified, and returning its partial result as a normal
    // one would hide constraints that were never enforced (CLAUDE.md §7).
    if let Some(h) = lazy.as_ref() {
        if let Some(err) = h.pending.lock().unwrap().take() {
            return Err(err);
        }
    }
    // Same for the fractional separator: its rows were the caller's cut strategy,
    // and a run whose separator raised must not be reported as one that simply
    // found nothing to cut.
    if let Some(h) = node.as_ref() {
        if let Some(err) = h.pending.lock().unwrap().take() {
            return Err(err);
        }
    }
    if let Some(h) = bound_hook.as_ref() {
        if let Some(err) = h.pending.lock().unwrap().take() {
            return Err(err);
        }
    }
    let status = match res.status {
        MilpStatus::Optimal => "optimal",
        MilpStatus::Feasible => "feasible",
        MilpStatus::Infeasible => "infeasible",
        MilpStatus::Unbounded => "unbounded",
        MilpStatus::NodeLimit => "node_limit",
    };
    record_last_milp_stats(&res);
    if let Some(out) = extra.pool_out.as_ref() {
        *out.borrow_mut() = Some((res.incumbent_pool, res.incumbent_pool_dropped));
    }
    Ok((
        status.to_string(),
        PyArray1::from_vec(py, res.x),
        res.obj,
        res.bound,
        res.nodes,
        res.lp_iters,
        res.lazy_calls,
        res.lazy_requeues,
        res.node_calls,
        res.node_cuts_added,
    ))
}

/// Single-row complemented MIR over a batch of rows (#2303): the per-row step of
/// `discopt._relax.cmir_cuts.separate_cmir`, translated in
/// [`discopt_core::lp::cmir_row`] so that it returns the same bits as the Python
/// reference `_cmir_row`.
///
/// `rows` is a C-contiguous `R x n` array of `a` rows with right-hand sides `b`; `xstar`,
/// `lb`, `ub` and `is_int` are length `n` (integer columns' bounds already rounded to
/// integers). Returns a length-`R` list, each entry `None` or `(coeffs, rhs, violation)`
/// for the cut `coeffs . x <= rhs`. Rows are evaluated in order, and the first row on
/// which the reference raises raises here: `OverflowError` for an infinite value
/// reaching `math.floor`, `ValueError` for NaN or a zero-column row.
#[pyfunction]
pub fn cmir_rows_py<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    xstar: PyReadonlyArray1<'py, f64>,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    is_int: PyReadonlyArray1<'py, bool>,
) -> PyResult<Vec<Option<(Bound<'py, PyArray1<f64>>, f64, f64)>>> {
    use discopt_core::lp::cmir_row::{cmir_row, CmirRowError};
    let dims = rows.shape();
    let (r, n) = (dims[0], dims[1]);
    let a = rows
        .as_slice()
        .map_err(|_| PyValueError::new_err("`rows` must be C-contiguous"))?;
    let (b, xs, lb, ub, ii) = (
        b.as_slice()?,
        xstar.as_slice()?,
        lb.as_slice()?,
        ub.as_slice()?,
        is_int.as_slice()?,
    );
    if b.len() != r || xs.len() != n || lb.len() != n || ub.len() != n || ii.len() != n {
        return Err(PyValueError::new_err(format!(
            "cmir_rows_py: {r} x {n} rows with b of {}, xstar {}, lb {}, ub {}, is_int {}",
            b.len(),
            xs.len(),
            lb.len(),
            ub.len(),
            ii.len()
        )));
    }
    let mut out = Vec::with_capacity(r);
    for i in 0..r {
        match cmir_row(&a[i * n..(i + 1) * n], b[i], xs, lb, ub, ii) {
            Ok(None) => out.push(None),
            Ok(Some(cut)) => out.push(Some((
                PyArray1::from_vec(py, cut.coeffs),
                cut.rhs,
                cut.viol,
            ))),
            Err(CmirRowError::Overflow) => {
                return Err(pyo3::exceptions::PyOverflowError::new_err(
                    "cannot convert float infinity to integer",
                ))
            }
            Err(CmirRowError::Value) => {
                return Err(PyValueError::new_err(
                    "c-MIR row: NaN reached floor(), or a row with no columns",
                ))
            }
        }
    }
    Ok(out)
}
