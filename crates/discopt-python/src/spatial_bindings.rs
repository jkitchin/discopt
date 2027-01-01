//! PyO3 bindings for the native spatial B&B kernel (`discopt_core::bnb::spatial_*`,
//! issue #764). The Python producer extracts the box-independent relaxation
//! structure (`python/discopt/_relax/spatial_producer.py`, numpy) once and hands
//! it over as flat arrays; Rust regenerates every box-dependent envelope row per
//! node and runs the whole spatial B&B with no Python boundary crossing.
//!
//! Term encoding (parallel arrays, one entry per lifted term):
//! * `term_kind`: 0=Bilinear, 1=Monomial, 2=AffineSquare, 3=Sqrt, 4=AffinePow,
//!   5=AffineAbs (#2421)
//! * `term_i`  : operand column (`i` / `x` / `j`)
//! * `term_j`  : second operand for Bilinear, else ignored (pass -1)
//! * `term_out`: auxiliary output column (`w` / `s`)
//! * `term_p`  : integer power for Monomial / AffinePow, else ignored (pass 0)
//! * `term_pexp` (optional, #2421): real exponent per term; when given, AffinePow
//!   reads its exponent here instead of `term_p` (other kinds ignore it)
//! * `term_coeff`, `term_cst`: affine `coeff*x+cst` for AffineSquare/Sqrt/AffinePow,
//!   else 0
//!
//! Univariate atoms of an affine form (#2421, optional): `uni_ptr` (len `n_uni+1`)
//! into `uni_cols`/`uni_coeffs` (the base form `t`), and `uni_meta`, 4 floats per
//! term: `[w, atom, p, cst]` with `atom` 0=Pow(p), 1=Exp, 2=Log, 3=Log10, 4=Log2,
//! 5=Sqrt, 6=ScaledExp(p) (`p * exp(t)`), 7=Sin, 8=Cos, 9=XLogX, 10=Abs, 11=Tanh,
//! 12=Expm1, 13=Erf;
//! `p` is read for Pow and ScaledExp only. `uni_branch_through` (#2420) sets every
//! term's `UniTerm::branch_through`.
//! Omitted means no such terms.
//!
//! Fixed linear rows are passed CSR-style: `fixed_row_ptr` (len `n_fixed+1`) into
//! `fixed_cols`/`fixed_coeffs`, plus `fixed_rhs` (each row is `<= rhs`).
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use discopt_core::bnb::mccormick_patch::Univariate;
use discopt_core::bnb::spatial_kernel::{
    assemble_node_lp, solve_spatial_node_with_cuts, BlfTerm, EnvTerm, FixedRow, NormTerm,
    SpatialKernelSpec, UniTerm,
};
use discopt_core::bnb::spatial_propagate::propagate_spec_fixpoint;
use discopt_core::bnb::spatial_tree::{
    solve_spatial_tree_floored, spatial_branch_pick, BoxProofFn, FloorHook, FloorHookReply,
    IncumbentPrice, IncumbentValueFn, LnsHook, LnsHookCall, NodeObservation, NodeObserver,
    PlungeRule, PrimalHook, SpatialTreeConfig, TreeStatus,
};
use discopt_core::clock::Instant;
use discopt_core::lp::simplex::LpStatus;
use discopt_core::lp::simplex::SimplexOptions;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::Duration;

/// Solve a spatial-B&B problem with the native Rust kernel.
///
/// Returns a dict: `status` ("optimal"|"node_limit"|"time_limit"|"infeasible"), `incumbent`
/// (float or None), `incumbent_x` (length-`n_cols` array or empty), `bound`
/// (global lower bound), `node_count`, `n_lp_solves`, `n_uncertified`,
/// `n_undecided`, `incumbent_extension_s`, `bound_extension_s`, and (#1236)
/// `root_bound` / `root_time_s` for the root region.
#[pyfunction]
#[pyo3(signature = (
    n_cols, n_orig, c, integrality, global_lo, global_hi,
    fixed_row_ptr, fixed_cols, fixed_coeffs, fixed_rhs,
    term_kind, term_i, term_j, term_out, term_p, term_coeff, term_cst,
    blf_w, blf_a_ptr, blf_a_cols, blf_a_coeffs, blf_a_const,
    blf_b_ptr, blf_b_cols, blf_b_coeffs, blf_b_const,
    obbt_candidates,
    max_nodes=100_000, gap_tol=1e-6, rel_gap_tol=f64::INFINITY, abs_gap_tol=0.0, obj_offset=0.0, int_tol=1e-5, mccormick_tol=1e-6,
    min_box_width=1e-9, run_obbt=false, run_propagation=true,
    propagation_rounds=15, initial_incumbent=None, time_limit_s=None,
    incumbent_time_extension_s=None, bound_time_extension_s=None, stall_time_s=None,
    cold_dual_start=false, primal_hook=None, incumbent_value=None,
    scale_free_branching=false, pseudocost_branching=false,
    pseudocost_reliability=0, inference_weight=0.0, strong_branch_warm=false, deterministic=false, warm_start_children=false, warm_flip_boxed=false,
    node_observer=None, cut_rounds_root=0, cut_rounds_node=0, max_cuts_per_round=50, cut_split_forms=false, norm_cut_rounds=0,
    uni_cut_rounds_root=0, uni_cut_rounds_node=0,
    int_fix_probe=false, spatial_score=false, spatial_pscost_weight=0.0,
    spatial_midpull=0.0, undecided_unpropagated_retry=false, max_open_nodes=None,
    dual_proof_propagation=false, node_lp_slack_retry=false, held_width_share=false, blf_width_share=false, form_row_range=false, term_pexp=None, uni_ptr=None, uni_cols=None, uni_coeffs=None,
    uni_meta=None, norm_spec=None, obj_floor=None, uni_branch_through=false, blf_square=None, monomial_hold_big=true,
    lns_hook=None, lns_hook_every=0, box_proof=None, minor_cut_rounds_root=0, mip_cut_rounds_root=0,
    hook_near_tol=0.0, floor_hook=None, floor_hook_after_s=0.0,
    plunge="off", plunge_min_gap=f64::INFINITY, plunge_max_quot=0.25,
))]
pub fn solve_spatial_tree_py<'py>(
    py: Python<'py>,
    n_cols: usize,
    n_orig: usize,
    c: PyReadonlyArray1<'py, f64>,
    integrality: PyReadonlyArray1<'py, i64>,
    global_lo: PyReadonlyArray1<'py, f64>,
    global_hi: PyReadonlyArray1<'py, f64>,
    fixed_row_ptr: PyReadonlyArray1<'py, i64>,
    fixed_cols: PyReadonlyArray1<'py, i64>,
    fixed_coeffs: PyReadonlyArray1<'py, f64>,
    fixed_rhs: PyReadonlyArray1<'py, f64>,
    term_kind: PyReadonlyArray1<'py, i64>,
    term_i: PyReadonlyArray1<'py, i64>,
    term_j: PyReadonlyArray1<'py, i64>,
    term_out: PyReadonlyArray1<'py, i64>,
    term_p: PyReadonlyArray1<'py, i64>,
    term_coeff: PyReadonlyArray1<'py, f64>,
    term_cst: PyReadonlyArray1<'py, f64>,
    blf_w: PyReadonlyArray1<'py, i64>,
    blf_a_ptr: PyReadonlyArray1<'py, i64>,
    blf_a_cols: PyReadonlyArray1<'py, i64>,
    blf_a_coeffs: PyReadonlyArray1<'py, f64>,
    blf_a_const: PyReadonlyArray1<'py, f64>,
    blf_b_ptr: PyReadonlyArray1<'py, i64>,
    blf_b_cols: PyReadonlyArray1<'py, i64>,
    blf_b_coeffs: PyReadonlyArray1<'py, f64>,
    blf_b_const: PyReadonlyArray1<'py, f64>,
    obbt_candidates: PyReadonlyArray1<'py, i64>,
    max_nodes: usize,
    gap_tol: f64,
    rel_gap_tol: f64,
    abs_gap_tol: f64,
    obj_offset: f64,
    int_tol: f64,
    mccormick_tol: f64,
    min_box_width: f64,
    // Dormant (default `false`, and no Python caller sets it). Before anyone enables
    // it: `discopt-core/src/bnb/obbt_sweep.rs` tightens to the raw LP vertex
    // `sol.obj` with no margin, which is the #1917 defect the Python
    // `DISCOPT_OBBT_NS_STRICT` path fixes (a vertex ~1e-7 above the true LP minimum
    // cut the optimum on the lifted clay0203 hull). It must first be clamped to a
    // Neumaier-Shcherbina safe bound `min(raw, g)`, refusing to tighten without `g`.
    run_obbt: bool,
    run_propagation: bool,
    propagation_rounds: usize,
    initial_incumbent: Option<f64>,
    time_limit_s: Option<f64>,
    incumbent_time_extension_s: Option<f64>,
    bound_time_extension_s: Option<f64>,
    // #2610: `SpatialTreeConfig::stall_time`.
    stall_time_s: Option<f64>,
    cold_dual_start: bool,
    primal_hook: Option<PyObject>,
    incumbent_value: Option<PyObject>,
    scale_free_branching: bool,
    pseudocost_branching: bool,
    pseudocost_reliability: usize,
    // #2847: `SpatialTreeConfig::inference_weight`.
    inference_weight: f64,
    strong_branch_warm: bool,
    // `SpatialTreeConfig::deterministic`: no clock-read decision but the deadline.
    deterministic: bool,
    warm_start_children: bool,
    warm_flip_boxed: bool,
    node_observer: Option<PyObject>,
    cut_rounds_root: usize,
    cut_rounds_node: usize,
    max_cuts_per_round: usize,
    // #2651: split convex forms into separable blocks (`SpatialTreeConfig::cut_split_forms`).
    cut_split_forms: bool,
    // #2421: separation rounds for the norm terms (`SpatialTreeConfig::norm_cut_rounds`).
    norm_cut_rounds: usize,
    // `DISCOPT_KERNEL_UNI_TANGENT_CUTS` (`SpatialTreeConfig::uni_cut_rounds_*`).
    uni_cut_rounds_root: usize,
    uni_cut_rounds_node: usize,
    int_fix_probe: bool,
    spatial_score: bool,
    spatial_pscost_weight: f64,
    spatial_midpull: f64,
    undecided_unpropagated_retry: bool,
    // #2092: the frontier memory budget in open nodes; `None` never binds.
    max_open_nodes: Option<usize>,
    // #2142: learned dual-proof rows (`SpatialTreeConfig::dual_proof_propagation`).
    dual_proof_propagation: bool,
    // #2202: re-solve an undecided node LP from the slack basis
    // (`SpatialTreeConfig::node_lp_slack_retry`).
    node_lp_slack_retry: bool,
    // #2472: `SpatialTreeConfig::held_width_share` / `blf_width_share` /
    // `form_row_range`.
    held_width_share: bool,
    blf_width_share: bool,
    form_row_range: bool,
    // #2421: real exponents for `term_kind == 4` (`AffinePow`), aligned with
    // `term_kind`; `None` reads the integer `term_p`.
    term_pexp: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: univariate atoms of an affine form (see the module docs).
    uni_ptr: Option<PyReadonlyArray1<'py, i64>>,
    uni_cols: Option<PyReadonlyArray1<'py, i64>>,
    uni_coeffs: Option<PyReadonlyArray1<'py, f64>>,
    uni_meta: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: Euclidean norms of affine forms, packed (see `build_norm_terms`).
    norm_spec: Option<PyReadonlyArray1<'py, f64>>,
    obj_floor: Option<PyReadonlyArray1<'py, f64>>,
    // #2420: branch a `UniTerm` output column through its argument
    // (`UniTerm::branch_through`), every term.
    uni_branch_through: bool,
    // `BlfTerm::square` per blf term (nonzero = `w = A^2`); `None` = all products.
    blf_square: Option<PyReadonlyArray1<'py, i64>>,
    // `EnvTerm::Monomial::hold_big` for every monomial term (`DISCOPT_KERNEL_BLF_HOLD`,
    // decided by the producer and carried in its spec; never read from the env here).
    monomial_hold_big: bool,
    // #2441 item 7: `lns_hook(node_count, x, incumbent, incumbent_x, global_bound)
    // -> None | (value, point_list)`, called at node 1 (`incumbent` may be None) and
    // every `lns_hook_every` nodes once an incumbent exists
    // (`SpatialTreeConfig::lns_hook_every`; 0 = never).
    lns_hook: Option<PyObject>,
    lns_hook_every: usize,
    // #2773: `box_proof(lo, hi) -> bool` over every spec column, asked at an
    // undecided node with every integer column fixed; `True` only on an exact proof
    // that no model point lies in the box (`BoxProofFn`).
    box_proof: Option<PyObject>,
    // #2896: `SpatialTreeConfig::minor_cut_rounds_root`.
    minor_cut_rounds_root: usize,
    // #2904: `SpatialTreeConfig::mip_cut_rounds_root`.
    mip_cut_rounds_root: usize,
    // #2894: `SpatialTreeConfig::hook_near_tol`; 0 = off.
    hook_near_tol: f64,
    // #2894: `floor_hook(incumbent, global_bound) -> (floor | None, None | (value,
    // point), next_after_s | None)`, first called after `floor_hook_after_s` seconds of
    // tree search (`FloorHook`).
    floor_hook: Option<PyObject>,
    floor_hook_after_s: f64,
    // #2892: `SpatialTreeConfig::plunge` -- off | wider | narrower | down | up.
    plunge: &str,
    plunge_min_gap: f64,
    plunge_max_quot: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut spec = build_spec(
        n_cols,
        n_orig,
        &c,
        &integrality,
        &global_lo,
        &global_hi,
        &fixed_row_ptr,
        &fixed_cols,
        &fixed_coeffs,
        &fixed_rhs,
        &term_kind,
        &term_i,
        &term_j,
        &term_out,
        &term_p,
        &term_coeff,
        &term_cst,
        &blf_w,
        &blf_a_ptr,
        &blf_a_cols,
        &blf_a_coeffs,
        &blf_a_const,
        &blf_b_ptr,
        &blf_b_cols,
        &blf_b_coeffs,
        &blf_b_const,
        blf_square.as_ref(),
        &obbt_candidates,
        term_pexp.as_ref(),
        UniArrays {
            ptr: uni_ptr.as_ref(),
            cols: uni_cols.as_ref(),
            coeffs: uni_coeffs.as_ref(),
            meta: uni_meta.as_ref(),
            norm: norm_spec.as_ref(),
            obj_floor: obj_floor.as_ref(),
            branch_through: uni_branch_through,
            monomial_hold_big,
        },
    )?;
    // #2472: ranges fixed rows place on the affine-form operands (default OFF).
    if form_row_range {
        discopt_core::bnb::spatial_kernel::attach_form_row_ranges(&mut spec);
    }

    // Budget semantics, deliberately explicit at the boundary rather than left to
    // the caller. Two spellings mean "no wall-clock cap" (`None` and `+inf`); a
    // NaN or negative budget is a caller bug and is refused loudly; and `0.0`
    // means an EXHAUSTED budget -- stop before node 0. Mapping `0.0` to "no
    // deadline" would turn a spent budget into an unbounded search, exactly the
    // runaway this parameter exists to prevent, so it is handled as an ordinary
    // (already-elapsed) deadline below rather than special-cased away.
    let deadline = match time_limit_s {
        None => None,
        // `+inf` is the natural way to spell "no limit". Rejecting it would push a
        // ValueError into the driver's defensive `except`, silently disabling the
        // kernel for every uncapped solve rather than running it unbounded.
        Some(seconds) if seconds == f64::INFINITY => None,
        Some(seconds) if seconds.is_nan() || seconds < 0.0 => {
            return Err(PyValueError::new_err(
                "time_limit_s must be non-negative and not NaN (use None or +inf for no limit)",
            ));
        }
        Some(seconds) => {
            let duration = Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("time_limit_s is too large"))?;
            Some(
                Instant::now()
                    .checked_add(duration)
                    .ok_or_else(|| PyValueError::new_err("time_limit_s is too large"))?,
            )
        }
    };
    // #917: the caller's withheld #844 reserve, which the tree may reclaim once — and
    // only while it already holds an incumbent. Validated with the same rule as
    // `time_limit_s` (None/+inf = none); a negative or NaN budget is rejected rather
    // than silently becoming a nonsense `Duration`.
    let incumbent_time_extension = match incumbent_time_extension_s {
        None => None,
        Some(seconds) if seconds == f64::INFINITY => None,
        Some(seconds) if seconds.is_nan() || seconds < 0.0 => {
            return Err(PyValueError::new_err(
                "incumbent_time_extension_s must be non-negative and not NaN \
                 (use None for no extension)",
            ));
        }
        Some(seconds) => Some(
            Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("incumbent_time_extension_s is too large"))?,
        ),
    };
    // #933: the caller's withheld bound-fallback reserve, which the tree may
    // reclaim once — and only while its dual bound is already finite. Same
    // validation rule as `incumbent_time_extension_s`.
    let bound_time_extension = match bound_time_extension_s {
        None => None,
        Some(seconds) if seconds == f64::INFINITY => None,
        Some(seconds) if seconds.is_nan() || seconds < 0.0 => {
            return Err(PyValueError::new_err(
                "bound_time_extension_s must be non-negative and not NaN \
                 (use None for no extension)",
            ));
        }
        Some(seconds) => Some(
            Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("bound_time_extension_s is too large"))?,
        ),
    };
    let stall_time = match stall_time_s {
        None => None,
        Some(seconds) if seconds == f64::INFINITY => None,
        Some(seconds) => Some(Duration::try_from_secs_f64(seconds).map_err(|_| {
            PyValueError::new_err("stall_time_s must be non-negative, not NaN, not too large")
        })?),
    };
    // #1970: the spatial branching knobs. A NaN weight would make every score NaN
    // and the pick silently the first candidate, so refuse it.
    if !(spatial_pscost_weight >= 0.0 && spatial_pscost_weight.is_finite()) {
        return Err(PyValueError::new_err(
            "spatial_pscost_weight must be finite and non-negative",
        ));
    }
    if !(0.0..=1.0).contains(&spatial_midpull) {
        return Err(PyValueError::new_err("spatial_midpull must be in [0, 1]"));
    }
    if !(plunge_min_gap >= 0.0 && plunge_max_quot >= 0.0) {
        return Err(PyValueError::new_err(
            "plunge_min_gap and plunge_max_quot must be non-negative and not NaN",
        ));
    }
    let plunge = match plunge {
        "off" => PlungeRule::Off,
        "wider" => PlungeRule::Wider,
        "narrower" => PlungeRule::Narrower,
        "down" => PlungeRule::Down,
        "up" => PlungeRule::Up,
        other => {
            return Err(PyValueError::new_err(format!(
                "plunge must be off, wider, narrower, down or up, got {other:?}"
            )))
        }
    };
    let cfg = SpatialTreeConfig {
        max_nodes,
        deadline,
        gap_tol,
        rel_gap_tol,
        abs_gap_tol,
        obj_offset,
        int_tol,
        mccormick_tol,
        min_box_width,
        run_obbt,
        run_propagation,
        propagation_rounds,
        initial_incumbent,
        hook_fractional_points: false,
        incumbent_time_extension,
        bound_time_extension,
        stall_time,
        scale_free_branching,
        pseudocost_branching,
        pseudocost_reliability,
        inference_weight,
        strong_branch_warm,
        deterministic,
        warm_start_children,
        cut_rounds_root,
        cut_rounds_node,
        max_cuts_per_round,
        cut_split_forms,
        norm_cut_rounds,
        uni_cut_rounds_root,
        uni_cut_rounds_node,
        minor_cut_rounds_root,
        mip_cut_rounds_root,
        int_fix_probe,
        spatial_score,
        spatial_pscost_weight,
        spatial_reliability: 0,
        spatial_midpull,
        no_side: f64::INFINITY,
        undecided_unpropagated_retry,
        max_open_nodes: max_open_nodes.unwrap_or(usize::MAX),
        dual_proof_propagation,
        node_lp_slack_retry,
        hook_near_tol,
        lns_hook_every: if lns_hook.is_some() {
            lns_hook_every
        } else {
            0
        },
        held_width_share,
        blf_width_share,
        form_row_range,
        plunge,
        plunge_min_gap,
        plunge_max_quot,
        uni_width_share: false, // measured on the crate's own trees only
    };
    // The node LP's start basis (`SimplexOptions::cold_dual_start`, default OFF,
    // set from `DISCOPT_LP_COLD_DUAL_START`). Everything else is the default.
    //
    // `deadline` stays `None` here on purpose, but no longer because node LPs are
    // uninterruptible (#1009 — they were, and `time_limit` was silently advisory
    // on this path): the tree owns the budget and now stamps its LIVE deadline,
    // post-extension, onto the options each node LP runs under. Setting
    // `cfg.deadline` here as well would freeze the pre-extension value into every
    // node and defeat the #917/#933 extensions. See `spatial_tree::node_lp_opts`.
    // #1935: `warm_flip_boxed` repairs a dual-infeasible inherited basis by bound
    // flips (see `SimplexOptions::warm_flip_boxed`); it only matters when a node LP
    // is warm-started, i.e. with `warm_start_children`.
    // #2430: the node LPs' cost perturbation from the first pivot
    // (`dual::kernel_perturb_first_default`, `DISCOPT_KERNEL_PERTURB_FIRST`).
    let opts = SimplexOptions {
        cold_dual_start,
        warm_flip_boxed,
        dual_perturb_first: discopt_core::lp::simplex::dual::kernel_perturb_first_default(),
        // #2430: Devex weights at a warm start by default (`dual::kernel_dse_exact_start`;
        // `DISCOPT_KERNEL_DEVEX_WARM=0` restores the exact start).
        dual_dse_exact_start: discopt_core::lp::simplex::dual::kernel_dse_exact_start(),
        ..SimplexOptions::default()
    };

    // #1522: the optional primal hook, `primal_hook(x, incumbent) -> None |
    // (value, point_list)`. `x` is the node's LP point (all `n_cols` columns),
    // `incumbent` the current value or None; a returned `value` must be the
    // internal-units objective of a point the caller has VERIFIED feasible. The
    // tree runs with the GIL released, so each call re-acquires it. A Python
    // exception is not a "no improvement": the first one is kept, the hook is not
    // called again, and the error is raised once the tree returns (CLAUDE.md §7).
    let mut hook_err: Option<PyErr> = None;
    // #1656: the optional `incumbent_value(x) -> float | None`, the caller's
    // internal-units objective at a McCormick-tight LP point (see
    // `IncumbentValueFn`). Same GIL and error rule as the primal hook: the first
    // exception rejects that point and every later one, and is raised on return.
    let mut value_err: Option<PyErr> = None;
    // #1935: the optional `node_observer(record)` sees every solved node LP -- the
    // assembled LP (CSC + b/l/u/c), the basis it started from, and the simplex's
    // result -- so the node-LP sequence can be replayed through another engine.
    // It observes only; same GIL and first-error rule as the hooks above.
    let mut observer_err: Option<PyErr> = None;
    // #2441 item 7: the LNS hook; same GIL and first-error rule as the primal hook.
    let mut lns_err: Option<PyErr> = None;
    let mut proof_err: Option<PyErr> = None;
    let mut floor_err: Option<PyErr> = None;
    // Release the GIL for the (potentially long) solve.
    let (res, floor, n_floor_calls) = py.allow_threads(|| {
        let mut call = |x: &[f64], inc: Option<f64>| -> Option<(f64, Vec<f64>)> {
            if hook_err.is_some() {
                return None;
            }
            let cb = primal_hook.as_ref()?;
            Python::with_gil(|py| {
                let arr = PyArray1::from_slice(py, x);
                match cb
                    .call1(py, (arr, inc))
                    .and_then(|r| r.extract::<Option<(f64, Vec<f64>)>>(py))
                {
                    Ok(v) => v,
                    Err(e) => {
                        hook_err = Some(e);
                        None
                    }
                }
            })
        };
        // `incumbent_value(x, lp_obj)` returns a float (the value), None (reject
        // the point) or the string "decline" (stop: `TreeStatus::Declined`).
        let mut price = |x: &[f64], lp_obj: f64| -> IncumbentPrice {
            if value_err.is_some() {
                return IncumbentPrice::Reject;
            }
            let Some(cb) = incumbent_value.as_ref() else {
                return IncumbentPrice::Value(lp_obj);
            };
            Python::with_gil(|py| {
                let arr = PyArray1::from_slice(py, x);
                let answer = cb.call1(py, (arr, lp_obj)).and_then(|r| {
                    let r = r.bind(py);
                    if r.is_none() {
                        Ok(IncumbentPrice::Reject)
                    } else if let Ok(word) = r.extract::<String>() {
                        if word == "decline" {
                            Ok(IncumbentPrice::Decline)
                        } else {
                            Err(PyValueError::new_err(format!(
                                "incumbent_value returned {word:?}; expected a float, \
                                 None or \"decline\""
                            )))
                        }
                    } else {
                        r.extract::<f64>().map(IncumbentPrice::Value)
                    }
                });
                match answer {
                    Ok(v) => v,
                    Err(e) => {
                        value_err = Some(e);
                        IncumbentPrice::Reject
                    }
                }
            })
        };
        let hook: Option<&mut PrimalHook<'_>> = if primal_hook.is_some() {
            Some(&mut call)
        } else {
            None
        };
        let value_fn: Option<&mut IncumbentValueFn<'_>> = if incumbent_value.is_some() {
            Some(&mut price)
        } else {
            None
        };
        let spec_ref = &spec;
        let mut observe = |o: &NodeObservation<'_>| {
            if observer_err.is_some() {
                return;
            }
            let Some(cb) = node_observer.as_ref() else {
                return;
            };
            let lp = assemble_node_lp(spec_ref, o.lo, o.hi);
            let mut c = spec_ref.c.clone();
            c.resize(lp.n_total, 0.0);
            let (col_ptr, row_idx, vals) = lp.sp.raw();
            let r = o.result;
            let status = match r.status {
                LpStatus::Optimal => "optimal",
                LpStatus::Infeasible => "infeasible",
                LpStatus::Unbounded => "unbounded",
                LpStatus::IterLimit => "iter_limit",
                LpStatus::Numerical => "numerical",
            };
            let res: PyResult<()> = Python::with_gil(|py| {
                let d = PyDict::new(py);
                d.set_item("id", o.id)?;
                d.set_item("parent", o.parent)?;
                d.set_item("m", lp.m)?;
                d.set_item("n", lp.n_total)?;
                d.set_item("col_ptr", PyArray1::from_slice(py, col_ptr))?;
                d.set_item("row_idx", PyArray1::from_slice(py, row_idx))?;
                d.set_item("vals", PyArray1::from_slice(py, vals))?;
                d.set_item("b", PyArray1::from_slice(py, &lp.b))?;
                d.set_item("l", PyArray1::from_slice(py, &lp.l))?;
                d.set_item("u", PyArray1::from_slice(py, &lp.u))?;
                d.set_item("c", PyArray1::from_vec(py, c))?;
                // #2142: the node box itself (post-propagation), the box as popped
                // (pre-propagation; absent when propagation is off) and the cutoff
                // propagation ran under -- so a box can be re-propagated offline.
                d.set_item("lo", PyArray1::from_slice(py, o.lo))?;
                d.set_item("hi", PyArray1::from_slice(py, o.hi))?;
                if let (Some(pl), Some(ph)) = (o.pre_lo, o.pre_hi) {
                    d.set_item("pre_lo", PyArray1::from_slice(py, pl))?;
                    d.set_item("pre_hi", PyArray1::from_slice(py, ph))?;
                }
                d.set_item("cutoff", o.cutoff)?;
                d.set_item("status", status)?;
                d.set_item("n_pivots", r.n_pivots)?;
                d.set_item("lp_s", r.lp_s)?;
                d.set_item("obj", r.obj)?;
                d.set_item("bound", r.bound)?;
                d.set_item("warm_started", r.warm_started)?;
                if let Some(b) = o.start {
                    d.set_item("start_col_status", PyArray1::from_slice(py, &b.col_status))?;
                    let bv: Vec<i64> = b.basic_vars.iter().map(|&v| v as i64).collect();
                    d.set_item("start_basic_vars", PyArray1::from_vec(py, bv))?;
                }
                d.set_item(
                    "end_col_status",
                    PyArray1::from_slice(py, &r.basis.col_status),
                )?;
                cb.call1(py, (d,))?;
                Ok(())
            });
            if let Err(e) = res {
                observer_err = Some(e);
            }
        };
        let observer: Option<&mut NodeObserver<'_>> = if node_observer.is_some() {
            Some(&mut observe)
        } else {
            None
        };
        let mut lns_call = |c: &LnsHookCall<'_>| -> Option<(f64, Vec<f64>)> {
            if lns_err.is_some() {
                return None;
            }
            let cb = lns_hook.as_ref()?;
            Python::with_gil(|py| {
                let x = PyArray1::from_slice(py, c.x);
                let xi = PyArray1::from_slice(py, c.incumbent_x);
                match cb
                    .call1(py, (c.node_count, x, c.incumbent, xi, (c.global_bound)()))
                    .and_then(|r| r.extract::<Option<(f64, Vec<f64>)>>(py))
                {
                    Ok(v) => v,
                    Err(e) => {
                        lns_err = Some(e);
                        None
                    }
                }
            })
        };
        let lns: Option<&mut LnsHook<'_>> = if lns_hook.is_some() {
            Some(&mut lns_call)
        } else {
            None
        };
        let mut proof_call = |lo: &[f64], hi: &[f64]| -> bool {
            if proof_err.is_some() {
                return false;
            }
            let Some(cb) = box_proof.as_ref() else {
                return false;
            };
            Python::with_gil(|py| {
                let l = PyArray1::from_slice(py, lo);
                let h = PyArray1::from_slice(py, hi);
                match cb.call1(py, (l, h)).and_then(|r| r.extract::<bool>(py)) {
                    Ok(v) => v,
                    Err(e) => {
                        proof_err = Some(e);
                        false
                    }
                }
            })
        };
        let proof: Option<&mut BoxProofFn<'_>> = if box_proof.is_some() {
            Some(&mut proof_call)
        } else {
            None
        };
        let mut floor_call = |inc: Option<f64>, gb: f64| -> FloorHookReply {
            let none = FloorHookReply::default();
            let (None, Some(cb)) = (&floor_err, floor_hook.as_ref()) else {
                return none;
            };
            type Reply = (Option<f64>, Option<(f64, Vec<f64>)>, Option<f64>);
            Python::with_gil(|py| {
                match cb.call1(py, (inc, gb)).and_then(|r| r.extract::<Reply>(py)) {
                    Ok((floor, point, next_after_s)) => FloorHookReply {
                        floor,
                        point,
                        next_after_s,
                    },
                    Err(e) => {
                        floor_err = Some(e);
                        none
                    }
                }
            })
        };
        let fhook: Option<&mut FloorHook<'_>> = if floor_hook.is_some() {
            Some(&mut floor_call)
        } else {
            None
        };
        solve_spatial_tree_floored(
            &spec,
            &cfg,
            &opts,
            hook,
            value_fn,
            observer,
            lns,
            proof,
            fhook,
            floor_hook_after_s,
        )
    });
    if let Some(e) = lns_err {
        return Err(e);
    }
    if let Some(e) = floor_err {
        return Err(e);
    }
    if let Some(e) = proof_err {
        return Err(e);
    }
    if let Some(e) = hook_err {
        return Err(e);
    }
    if let Some(e) = value_err {
        return Err(e);
    }
    if let Some(e) = observer_err {
        return Err(e);
    }

    let status = match res.status {
        TreeStatus::Optimal => "optimal",
        TreeStatus::NodeLimit => "node_limit",
        TreeStatus::TimeLimit => "time_limit",
        TreeStatus::Exhausted => "exhausted",
        TreeStatus::Infeasible => "infeasible",
        TreeStatus::Declined => "declined",
    };
    let out = PyDict::new(py);
    out.set_item("status", status)?;
    out.set_item("incumbent", res.incumbent)?;
    out.set_item("incumbent_x", PyArray1::from_vec(py, res.incumbent_x))?;
    out.set_item("bound", res.bound)?;
    out.set_item("node_count", res.node_count)?;
    out.set_item("n_lp_solves", res.n_lp_solves)?;
    out.set_item("n_uncertified", res.n_uncertified)?;
    out.set_item("n_undecided", res.n_undecided)?;
    out.set_item("n_obj_floor_prunes", res.n_obj_floor_prunes)?;
    out.set_item("n_obj_floor_tighter", res.n_obj_floor_tighter)?;
    // #917: seconds of the caller's withheld reserve the tree actually reclaimed.
    out.set_item("incumbent_extension_s", res.incumbent_extension_s)?;
    // #933: seconds of the bound-fallback reserve reclaimed (bound already finite).
    out.set_item("bound_extension_s", res.bound_extension_s)?;
    // #1236: the root region's proven lower bound and when it was proven, so a
    // kernel-routed `SolveResult` can report `root_bound` / `root_gap` / `root_time`
    // like every other driver instead of three `None`s.
    out.set_item("root_bound", res.root_bound)?;
    out.set_item("root_time_s", res.root_time_s)?;
    // #1236 review finding 8: which arm node 1 left by. Three outcomes carry a
    // non-finite bound -- root region certified empty, root LP undecided, and the
    // search never reaching node 1 -- and all three map to `root_bound=None`.
    out.set_item("root_status", res.root_status)?;
    // #1522: whether the primal hook fired and how often it replaced the incumbent.
    out.set_item("n_primal_hook_calls", res.n_primal_hook_calls)?;
    out.set_item("n_primal_hook_improvements", res.n_primal_hook_improvements)?;
    out.set_item("n_primal_hook_near_calls", res.n_primal_hook_near_calls)?;
    // #2441 item 7: LNS hook calls and the incumbents it supplied.
    out.set_item("n_floor_hook_calls", n_floor_calls)?;
    out.set_item("floor", floor.is_finite().then_some(floor))?;
    out.set_item("n_lns_hook_calls", res.n_lns_hook_calls)?;
    out.set_item("n_lns_hook_improvements", res.n_lns_hook_improvements)?;
    out.set_item("n_incumbent_value_calls", res.n_incumbent_value_calls)?;
    out.set_item("n_incumbent_value_raised", res.n_incumbent_value_raised)?;
    out.set_item("n_pseudocost_picks", res.n_pseudocost_picks)?;
    out.set_item("n_spatial_score_picks", res.n_spatial_score_picks)?;
    // #1935 warm-start experiment: whether the parent basis was used, and the
    // node-LP effort it is meant to cut.
    out.set_item("n_warm_starts", res.n_warm_starts)?;
    out.set_item("n_warm_shape_mismatch", res.n_warm_shape_mismatch)?;
    out.set_item("n_node_pivots", res.n_node_pivots)?;
    out.set_item("node_lp_s", res.node_lp_s)?;
    out.set_item("n_cut_forms", res.n_cut_forms)?;
    out.set_item("n_cut_rounds", res.n_cut_rounds)?;
    out.set_item("n_uni_cut_rounds", res.n_uni_cut_rounds)?;
    out.set_item("n_uni_cuts_added", res.n_uni_cuts_added)?;
    out.set_item("n_minor_cuts_kept", res.n_minor_cuts_kept)?;
    out.set_item("n_mip_cuts_kept", res.n_mip_cuts_kept)?;
    out.set_item("n_uni_rounds_undone", res.n_uni_rounds_undone)?;
    out.set_item("uni_below_root", res.uni_below_root)?;
    out.set_item("n_cuts_added", res.n_cuts_added)?;
    out.set_item("n_int_probes", res.n_int_probes)?;
    out.set_item("n_int_probe_improvements", res.n_int_probe_improvements)?;
    out.set_item("n_prop_retries", res.n_prop_retries)?;
    out.set_item("n_prop_retry_decided", res.n_prop_retry_decided)?;
    out.set_item("n_slack_retries", res.n_slack_retries)?;
    out.set_item("n_slack_retry_decided", res.n_slack_retry_decided)?;
    // #2092: the search stopped on the frontier memory budget.
    out.set_item("frontier_capped", res.frontier_capped)?;
    out.set_item("bound_contradicted", res.bound_contradicted)?;
    // #2142: learned dual-proof counters (all zero with the flag off).
    let dp = &res.dual_proof;
    let dpd = PyDict::new(py);
    for (k, v) in [
        ("rays", dp.n_rays),
        ("global_lps", dp.n_global_lps),
        ("learned", dp.n_learned),
        ("tightened_rhs", dp.n_tightened_rhs),
        ("duplicates", dp.n_duplicates),
        ("reject_no_support", dp.n_reject_no_support),
        ("reject_unbounded", dp.n_reject_unbounded),
        ("reject_not_violated", dp.n_reject_not_violated),
        ("reject_too_dense", dp.n_reject_too_dense),
        ("propagations", dp.n_propagations),
        ("tightenings", dp.n_tightenings),
        ("fathoms", dp.n_fathoms),
        ("evicted", dp.n_evicted),
        ("pool_size", dp.pool_size),
    ] {
        dpd.set_item(k, v)?;
    }
    out.set_item("dual_proof", dpd)?;
    Ok(out)
}

/// Run the kernel's per-node FBBT fixpoint (`propagate_spec_fixpoint`) on one box,
/// exactly as the tree runs it before a node LP (#2142 instrumentation). Takes the
/// spec in the [`solve_spatial_tree_py`] encoding plus a box `(lo, hi)` (length
/// `n_cols`, the `1e20` sentinel for an infinite bound), an optional objective
/// cutoff and the round cap. Returns `(live, lo, hi)`: `live = False` means the box
/// was proven empty under the cutoff (the returned box is then whatever the
/// propagator left). Observes only -- no solve path calls it.
#[pyfunction]
#[pyo3(signature = (
    n_cols, n_orig, c, integrality, global_lo, global_hi,
    fixed_row_ptr, fixed_cols, fixed_coeffs, fixed_rhs,
    term_kind, term_i, term_j, term_out, term_p, term_coeff, term_cst,
    blf_w, blf_a_ptr, blf_a_cols, blf_a_coeffs, blf_a_const,
    blf_b_ptr, blf_b_cols, blf_b_coeffs, blf_b_const,
    obbt_candidates, lo, hi, cutoff=None, rounds=15, term_pexp=None, uni_ptr=None, uni_cols=None, uni_coeffs=None,
    uni_meta=None, norm_spec=None, obj_floor=None, uni_branch_through=false, blf_square=None, monomial_hold_big=true,
))]
pub fn propagate_spec_py<'py>(
    py: Python<'py>,
    n_cols: usize,
    n_orig: usize,
    c: PyReadonlyArray1<'py, f64>,
    integrality: PyReadonlyArray1<'py, i64>,
    global_lo: PyReadonlyArray1<'py, f64>,
    global_hi: PyReadonlyArray1<'py, f64>,
    fixed_row_ptr: PyReadonlyArray1<'py, i64>,
    fixed_cols: PyReadonlyArray1<'py, i64>,
    fixed_coeffs: PyReadonlyArray1<'py, f64>,
    fixed_rhs: PyReadonlyArray1<'py, f64>,
    term_kind: PyReadonlyArray1<'py, i64>,
    term_i: PyReadonlyArray1<'py, i64>,
    term_j: PyReadonlyArray1<'py, i64>,
    term_out: PyReadonlyArray1<'py, i64>,
    term_p: PyReadonlyArray1<'py, i64>,
    term_coeff: PyReadonlyArray1<'py, f64>,
    term_cst: PyReadonlyArray1<'py, f64>,
    blf_w: PyReadonlyArray1<'py, i64>,
    blf_a_ptr: PyReadonlyArray1<'py, i64>,
    blf_a_cols: PyReadonlyArray1<'py, i64>,
    blf_a_coeffs: PyReadonlyArray1<'py, f64>,
    blf_a_const: PyReadonlyArray1<'py, f64>,
    blf_b_ptr: PyReadonlyArray1<'py, i64>,
    blf_b_cols: PyReadonlyArray1<'py, i64>,
    blf_b_coeffs: PyReadonlyArray1<'py, f64>,
    blf_b_const: PyReadonlyArray1<'py, f64>,
    obbt_candidates: PyReadonlyArray1<'py, i64>,
    lo: PyReadonlyArray1<'py, f64>,
    hi: PyReadonlyArray1<'py, f64>,
    cutoff: Option<f64>,
    rounds: usize,
    // #2421: real exponents for `term_kind == 4` (`AffinePow`), aligned with
    // `term_kind`; `None` reads the integer `term_p`.
    term_pexp: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: univariate atoms of an affine form (see the module docs).
    uni_ptr: Option<PyReadonlyArray1<'py, i64>>,
    uni_cols: Option<PyReadonlyArray1<'py, i64>>,
    uni_coeffs: Option<PyReadonlyArray1<'py, f64>>,
    uni_meta: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: Euclidean norms of affine forms, packed (see `build_norm_terms`).
    norm_spec: Option<PyReadonlyArray1<'py, f64>>,
    obj_floor: Option<PyReadonlyArray1<'py, f64>>,
    // #2420: branch a `UniTerm` output column through its argument
    // (`UniTerm::branch_through`), every term.
    uni_branch_through: bool,
    // `BlfTerm::square` per blf term (nonzero = `w = A^2`); `None` = all products.
    blf_square: Option<PyReadonlyArray1<'py, i64>>,
    // `EnvTerm::Monomial::hold_big` for every monomial term (`DISCOPT_KERNEL_BLF_HOLD`,
    // decided by the producer and carried in its spec; never read from the env here).
    monomial_hold_big: bool,
) -> PyResult<(bool, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let spec = build_spec(
        n_cols,
        n_orig,
        &c,
        &integrality,
        &global_lo,
        &global_hi,
        &fixed_row_ptr,
        &fixed_cols,
        &fixed_coeffs,
        &fixed_rhs,
        &term_kind,
        &term_i,
        &term_j,
        &term_out,
        &term_p,
        &term_coeff,
        &term_cst,
        &blf_w,
        &blf_a_ptr,
        &blf_a_cols,
        &blf_a_coeffs,
        &blf_a_const,
        &blf_b_ptr,
        &blf_b_cols,
        &blf_b_coeffs,
        &blf_b_const,
        blf_square.as_ref(),
        &obbt_candidates,
        term_pexp.as_ref(),
        UniArrays {
            ptr: uni_ptr.as_ref(),
            cols: uni_cols.as_ref(),
            coeffs: uni_coeffs.as_ref(),
            meta: uni_meta.as_ref(),
            norm: norm_spec.as_ref(),
            obj_floor: obj_floor.as_ref(),
            branch_through: uni_branch_through,
            monomial_hold_big,
        },
    )?;
    let mut lo = lo.as_slice()?.to_vec();
    let mut hi = hi.as_slice()?.to_vec();
    if lo.len() != n_cols || hi.len() != n_cols {
        return Err(PyValueError::new_err("lo / hi must have length n_cols"));
    }
    if cutoff.is_some_and(|v| v.is_nan()) {
        return Err(PyValueError::new_err("cutoff must not be NaN"));
    }
    let live = propagate_spec_fixpoint(&spec, &mut lo, &mut hi, cutoff, rounds);
    Ok((live, PyArray1::from_vec(py, lo), PyArray1::from_vec(py, hi)))
}

/// Solve ONE node LP of the kernel on a fixed box, exactly as the tree does for a
/// node with no warm start (`solve_spatial_node_with_cuts`, OBBT off), optionally
/// with extra globally valid `<=` rows appended as the cut block (#2142 item 3
/// instrumentation: the fixed-box tangent experiment re-solves the kernel's own LP
/// with LP-point tangents added). Cuts are CSR-style (`cut_ptr` into
/// `cut_cols`/`cut_coeffs`, plus `cut_rhs`). Returns a dict with `status`, `bound`
/// (the Neumaier-Shcherbina safe bound the tree would use), `obj`, `x` (structural
/// + slacks) and `n_pivots`. Observes only -- no solve path calls it.
#[pyfunction]
#[pyo3(signature = (
    n_cols, n_orig, c, integrality, global_lo, global_hi,
    fixed_row_ptr, fixed_cols, fixed_coeffs, fixed_rhs,
    term_kind, term_i, term_j, term_out, term_p, term_coeff, term_cst,
    blf_w, blf_a_ptr, blf_a_cols, blf_a_coeffs, blf_a_const,
    blf_b_ptr, blf_b_cols, blf_b_coeffs, blf_b_const,
    obbt_candidates, lo, hi, cut_ptr, cut_cols, cut_coeffs, cut_rhs,
    cold_dual_start=false, term_pexp=None, uni_ptr=None, uni_cols=None, uni_coeffs=None,
    uni_meta=None, norm_spec=None, obj_floor=None, uni_branch_through=false, blf_square=None, monomial_hold_big=true,
))]
pub fn solve_spatial_node_py<'py>(
    py: Python<'py>,
    n_cols: usize,
    n_orig: usize,
    c: PyReadonlyArray1<'py, f64>,
    integrality: PyReadonlyArray1<'py, i64>,
    global_lo: PyReadonlyArray1<'py, f64>,
    global_hi: PyReadonlyArray1<'py, f64>,
    fixed_row_ptr: PyReadonlyArray1<'py, i64>,
    fixed_cols: PyReadonlyArray1<'py, i64>,
    fixed_coeffs: PyReadonlyArray1<'py, f64>,
    fixed_rhs: PyReadonlyArray1<'py, f64>,
    term_kind: PyReadonlyArray1<'py, i64>,
    term_i: PyReadonlyArray1<'py, i64>,
    term_j: PyReadonlyArray1<'py, i64>,
    term_out: PyReadonlyArray1<'py, i64>,
    term_p: PyReadonlyArray1<'py, i64>,
    term_coeff: PyReadonlyArray1<'py, f64>,
    term_cst: PyReadonlyArray1<'py, f64>,
    blf_w: PyReadonlyArray1<'py, i64>,
    blf_a_ptr: PyReadonlyArray1<'py, i64>,
    blf_a_cols: PyReadonlyArray1<'py, i64>,
    blf_a_coeffs: PyReadonlyArray1<'py, f64>,
    blf_a_const: PyReadonlyArray1<'py, f64>,
    blf_b_ptr: PyReadonlyArray1<'py, i64>,
    blf_b_cols: PyReadonlyArray1<'py, i64>,
    blf_b_coeffs: PyReadonlyArray1<'py, f64>,
    blf_b_const: PyReadonlyArray1<'py, f64>,
    obbt_candidates: PyReadonlyArray1<'py, i64>,
    lo: PyReadonlyArray1<'py, f64>,
    hi: PyReadonlyArray1<'py, f64>,
    cut_ptr: PyReadonlyArray1<'py, i64>,
    cut_cols: PyReadonlyArray1<'py, i64>,
    cut_coeffs: PyReadonlyArray1<'py, f64>,
    cut_rhs: PyReadonlyArray1<'py, f64>,
    cold_dual_start: bool,
    // #2421: real exponents for `term_kind == 4` (`AffinePow`), aligned with
    // `term_kind`; `None` reads the integer `term_p`.
    term_pexp: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: univariate atoms of an affine form (see the module docs).
    uni_ptr: Option<PyReadonlyArray1<'py, i64>>,
    uni_cols: Option<PyReadonlyArray1<'py, i64>>,
    uni_coeffs: Option<PyReadonlyArray1<'py, f64>>,
    uni_meta: Option<PyReadonlyArray1<'py, f64>>,
    // #2421: Euclidean norms of affine forms, packed (see `build_norm_terms`).
    norm_spec: Option<PyReadonlyArray1<'py, f64>>,
    obj_floor: Option<PyReadonlyArray1<'py, f64>>,
    // #2420: branch a `UniTerm` output column through its argument
    // (`UniTerm::branch_through`), every term.
    uni_branch_through: bool,
    // `BlfTerm::square` per blf term (nonzero = `w = A^2`); `None` = all products.
    blf_square: Option<PyReadonlyArray1<'py, i64>>,
    // `EnvTerm::Monomial::hold_big` for every monomial term (`DISCOPT_KERNEL_BLF_HOLD`,
    // decided by the producer and carried in its spec; never read from the env here).
    monomial_hold_big: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = build_spec(
        n_cols,
        n_orig,
        &c,
        &integrality,
        &global_lo,
        &global_hi,
        &fixed_row_ptr,
        &fixed_cols,
        &fixed_coeffs,
        &fixed_rhs,
        &term_kind,
        &term_i,
        &term_j,
        &term_out,
        &term_p,
        &term_coeff,
        &term_cst,
        &blf_w,
        &blf_a_ptr,
        &blf_a_cols,
        &blf_a_coeffs,
        &blf_a_const,
        &blf_b_ptr,
        &blf_b_cols,
        &blf_b_coeffs,
        &blf_b_const,
        blf_square.as_ref(),
        &obbt_candidates,
        term_pexp.as_ref(),
        UniArrays {
            ptr: uni_ptr.as_ref(),
            cols: uni_cols.as_ref(),
            coeffs: uni_coeffs.as_ref(),
            meta: uni_meta.as_ref(),
            norm: norm_spec.as_ref(),
            obj_floor: obj_floor.as_ref(),
            branch_through: uni_branch_through,
            monomial_hold_big,
        },
    )?;
    let lo = lo.as_slice()?;
    let hi = hi.as_slice()?;
    if lo.len() != n_cols || hi.len() != n_cols {
        return Err(PyValueError::new_err("lo / hi must have length n_cols"));
    }
    let (cp, cc, cv, cr) = (
        cut_ptr.as_slice()?,
        cut_cols.as_slice()?,
        cut_coeffs.as_slice()?,
        cut_rhs.as_slice()?,
    );
    if cp.len() != cr.len() + 1 || cp.first() != Some(&0) || cc.len() != cv.len() {
        return Err(PyValueError::new_err(
            "cut_ptr must have length len(cut_rhs)+1 starting at 0; cut_cols/cut_coeffs equal length",
        ));
    }
    let mut cuts = Vec::with_capacity(cr.len());
    for r in 0..cr.len() {
        let (a, b) = (cp[r] as usize, cp[r + 1] as usize);
        if b < a || b > cc.len() || cc[a..b].iter().any(|&j| j < 0 || j as usize >= n_cols) {
            return Err(PyValueError::new_err(format!(
                "cut row {r}: bad ptr or column"
            )));
        }
        cuts.push(FixedRow {
            cols: cc[a..b].iter().map(|&j| j as usize).collect(),
            coeffs: cv[a..b].to_vec(),
            rhs: cr[r],
        });
    }
    let opts = SimplexOptions {
        cold_dual_start,
        ..SimplexOptions::default()
    };
    let r = solve_spatial_node_with_cuts(&spec, lo, hi, false, &opts, None, &cuts, false);
    let status = match r.status {
        LpStatus::Optimal => "optimal",
        LpStatus::Infeasible => "infeasible",
        LpStatus::Unbounded => "unbounded",
        LpStatus::IterLimit => "iter_limit",
        LpStatus::Numerical => "numerical",
    };
    let d = PyDict::new(py);
    d.set_item("status", status)?;
    d.set_item("bound", r.bound)?;
    d.set_item("obj", r.obj)?;
    d.set_item("x", PyArray1::from_vec(py, r.x))?;
    d.set_item("n_pivots", r.n_pivots)?;
    Ok(d)
}

/// Decode the flat-array spec encoding (module docs) into a [`SpatialKernelSpec`].
/// Shared by [`solve_spatial_tree_py`] and [`propagate_spec_py`] so both read the
/// same structure from the same arrays.
/// #2421: the optional `uni_*` arrays, borrowed together.
struct UniArrays<'a, 'py> {
    ptr: Option<&'a PyReadonlyArray1<'py, i64>>,
    cols: Option<&'a PyReadonlyArray1<'py, i64>>,
    coeffs: Option<&'a PyReadonlyArray1<'py, f64>>,
    meta: Option<&'a PyReadonlyArray1<'py, f64>>,
    norm: Option<&'a PyReadonlyArray1<'py, f64>>,
    /// #1869 (c): flat separable objective floor (`ObjFloor::decode` layout).
    obj_floor: Option<&'a PyReadonlyArray1<'py, f64>>,
    branch_through: bool,
    /// `EnvTerm::Monomial::hold_big` for every monomial term.
    monomial_hold_big: bool,
}

fn build_uni_terms(uni: &UniArrays<'_, '_>, n_cols: usize) -> PyResult<Vec<UniTerm>> {
    let (ptr, cols, coeffs, meta) = match (uni.ptr, uni.cols, uni.coeffs, uni.meta) {
        (None, None, None, None) => return Ok(Vec::new()),
        (Some(p), Some(c), Some(k), Some(m)) => {
            (p.as_slice()?, c.as_slice()?, k.as_slice()?, m.as_slice()?)
        }
        _ => {
            return Err(PyValueError::new_err(
                "uni_ptr, uni_cols, uni_coeffs and uni_meta are given together or not at all",
            ))
        }
    };
    if ptr.is_empty() || meta.len() != 4 * (ptr.len() - 1) || cols.len() != coeffs.len() {
        return Err(PyValueError::new_err(
            "uni_ptr must have length n_uni+1, uni_meta 4*n_uni, uni_cols that of uni_coeffs",
        ));
    }
    let n_uni = ptr.len() - 1;
    let mut out = Vec::with_capacity(n_uni);
    for t in 0..n_uni {
        let (a, b) = (ptr[t], ptr[t + 1]);
        if a < 0 || b < a || b as usize > cols.len() {
            return Err(PyValueError::new_err("uni_ptr out of range"));
        }
        let (a, b) = (a as usize, b as usize);
        let m = &meta[4 * t..4 * t + 4];
        let w = m[0];
        if !(w >= 0.0 && w.fract() == 0.0 && (w as usize) < n_cols) {
            return Err(PyValueError::new_err(format!(
                "bad uni output column at {t}"
            )));
        }
        if !m[3].is_finite() {
            return Err(PyValueError::new_err(format!(
                "non-finite uni constant at {t}"
            )));
        }
        let atom = match m[1] as i64 {
            0 if m[2].is_finite() => Univariate::Pow(m[2]),
            1 => Univariate::Exp,
            2 => Univariate::Log,
            3 => Univariate::Log10,
            4 => Univariate::Log2,
            5 => Univariate::Sqrt,
            6 if m[2].is_finite() && m[2] != 0.0 => Univariate::ScaledExp(m[2]),
            7 => Univariate::Sin,
            8 => Univariate::Cos,
            9 => Univariate::XLogX,
            10 => Univariate::Abs,
            11 => Univariate::Tanh,
            12 => Univariate::Expm1,
            13 => Univariate::Erf,
            _ => return Err(PyValueError::new_err(format!("bad uni atom at {t}"))),
        };
        let tc: Vec<usize> = cols[a..b].iter().map(|&v| v as usize).collect();
        if cols[a..b].iter().any(|&v| v < 0 || v as usize >= n_cols) {
            return Err(PyValueError::new_err(format!(
                "uni column out of range at {t}"
            )));
        }
        out.push(UniTerm {
            cols: tc,
            coeffs: coeffs[a..b].to_vec(),
            cst: m[3],
            w: w as usize,
            atom,
            branch_through: uni.branch_through,
        });
    }
    Ok(out)
}

/// #2421: decode the packed norm terms: `[n, then per term: w, d, then per form:
/// k, k columns, k coefficients, constant]`. `None` means no such terms.
fn build_norm_terms(
    spec: Option<&PyReadonlyArray1<'_, f64>>,
    n_cols: usize,
) -> PyResult<Vec<NormTerm>> {
    let Some(a) = spec else { return Ok(Vec::new()) };
    let a = a.as_slice()?;
    let bad = |m: &str| PyValueError::new_err(format!("norm_spec: {m}"));
    let mut pos = 0usize;
    let mut next = |what: &str| -> PyResult<f64> {
        let v = *a
            .get(pos)
            .ok_or_else(|| bad(&format!("truncated at {what}")))?;
        pos += 1;
        Ok(v)
    };
    let idx = |v: f64, lim: usize, what: &str| -> PyResult<usize> {
        if v >= 0.0 && v.fract() == 0.0 && (v as usize) < lim {
            Ok(v as usize)
        } else {
            Err(bad(&format!("bad {what} {v}")))
        }
    };
    let n = idx(next("count")?, usize::MAX, "count")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let w = idx(next("w")?, n_cols, "column")?;
        let d = idx(next("d")?, 1 << 16, "dimension")?;
        if d == 0 {
            return Err(bad("empty norm"));
        }
        let mut forms = Vec::with_capacity(d);
        for _ in 0..d {
            let k = idx(next("k")?, n_cols + 1, "form length")?;
            let mut cols = Vec::with_capacity(k);
            for _ in 0..k {
                cols.push(idx(next("col")?, n_cols, "column")?);
            }
            let mut coeffs = Vec::with_capacity(k);
            for _ in 0..k {
                let c = next("coeff")?;
                if !c.is_finite() {
                    return Err(bad("non-finite coefficient"));
                }
                coeffs.push(c);
            }
            let cst = next("cst")?;
            if !cst.is_finite() {
                return Err(bad("non-finite constant"));
            }
            forms.push((cols, coeffs, cst));
        }
        out.push(NormTerm { w, forms });
    }
    if pos != a.len() {
        return Err(bad("trailing entries"));
    }
    Ok(out)
}

fn build_spec(
    n_cols: usize,
    n_orig: usize,
    c: &PyReadonlyArray1<'_, f64>,
    integrality: &PyReadonlyArray1<'_, i64>,
    global_lo: &PyReadonlyArray1<'_, f64>,
    global_hi: &PyReadonlyArray1<'_, f64>,
    fixed_row_ptr: &PyReadonlyArray1<'_, i64>,
    fixed_cols: &PyReadonlyArray1<'_, i64>,
    fixed_coeffs: &PyReadonlyArray1<'_, f64>,
    fixed_rhs: &PyReadonlyArray1<'_, f64>,
    term_kind: &PyReadonlyArray1<'_, i64>,
    term_i: &PyReadonlyArray1<'_, i64>,
    term_j: &PyReadonlyArray1<'_, i64>,
    term_out: &PyReadonlyArray1<'_, i64>,
    term_p: &PyReadonlyArray1<'_, i64>,
    term_coeff: &PyReadonlyArray1<'_, f64>,
    term_cst: &PyReadonlyArray1<'_, f64>,
    blf_w: &PyReadonlyArray1<'_, i64>,
    blf_a_ptr: &PyReadonlyArray1<'_, i64>,
    blf_a_cols: &PyReadonlyArray1<'_, i64>,
    blf_a_coeffs: &PyReadonlyArray1<'_, f64>,
    blf_a_const: &PyReadonlyArray1<'_, f64>,
    blf_b_ptr: &PyReadonlyArray1<'_, i64>,
    blf_b_cols: &PyReadonlyArray1<'_, i64>,
    blf_b_coeffs: &PyReadonlyArray1<'_, f64>,
    blf_b_const: &PyReadonlyArray1<'_, f64>,
    blf_square: Option<&PyReadonlyArray1<'_, i64>>,
    obbt_candidates: &PyReadonlyArray1<'_, i64>,
    term_pexp: Option<&PyReadonlyArray1<'_, f64>>,
    uni: UniArrays<'_, '_>,
) -> PyResult<SpatialKernelSpec> {
    let c = c.as_slice()?;
    let integrality = integrality.as_slice()?;
    let global_lo = global_lo.as_slice()?;
    let global_hi = global_hi.as_slice()?;
    if c.len() != n_cols
        || integrality.len() != n_cols
        || global_lo.len() != n_cols
        || global_hi.len() != n_cols
    {
        return Err(PyValueError::new_err(
            "c / integrality / global_lo / global_hi must all have length n_cols",
        ));
    }

    // Fixed rows (CSR-style).
    let row_ptr = fixed_row_ptr.as_slice()?;
    let fcols = fixed_cols.as_slice()?;
    let fcoef = fixed_coeffs.as_slice()?;
    let frhs = fixed_rhs.as_slice()?;
    if row_ptr.is_empty() || row_ptr.len() != frhs.len() + 1 {
        return Err(PyValueError::new_err(
            "fixed_row_ptr must have length n_fixed+1",
        ));
    }
    let mut fixed_rows = Vec::with_capacity(frhs.len());
    for r in 0..frhs.len() {
        let (s, e) = (row_ptr[r] as usize, row_ptr[r + 1] as usize);
        if e > fcols.len() || e > fcoef.len() || s > e {
            return Err(PyValueError::new_err("fixed_row_ptr out of range"));
        }
        fixed_rows.push(FixedRow {
            cols: fcols[s..e].iter().map(|&v| v as usize).collect(),
            coeffs: fcoef[s..e].to_vec(),
            rhs: frhs[r],
        });
    }

    // Terms.
    let kind = term_kind.as_slice()?;
    let ti = term_i.as_slice()?;
    let tj = term_j.as_slice()?;
    let tout = term_out.as_slice()?;
    let tp = term_p.as_slice()?;
    let tcoeff = term_coeff.as_slice()?;
    let tcst = term_cst.as_slice()?;
    let tpexp = match term_pexp {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let nt = kind.len();
    if let Some(pe) = tpexp {
        if pe.len() != nt {
            return Err(PyValueError::new_err(
                "term_pexp must have the same length as term_kind",
            ));
        }
    }
    if [
        ti.len(),
        tj.len(),
        tout.len(),
        tp.len(),
        tcoeff.len(),
        tcst.len(),
    ]
    .iter()
    .any(|&l| l != nt)
    {
        return Err(PyValueError::new_err(
            "all term_* arrays must have the same length",
        ));
    }
    let mut terms = Vec::with_capacity(nt);
    for k in 0..nt {
        let term = match kind[k] {
            0 => EnvTerm::Bilinear {
                i: ti[k] as usize,
                j: tj[k] as usize,
                w: tout[k] as usize,
            },
            1 => EnvTerm::Monomial {
                i: ti[k] as usize,
                s: tout[k] as usize,
                // Refused, not truncated: `x^(2^32 + 2)` would become `x^2`, whose
                // envelope rows are not valid for it.
                p: i32::try_from(tp[k]).map_err(|_| {
                    PyValueError::new_err(format!("term_p[{k}] = {} exceeds i32", tp[k]))
                })?,
                hold_big: uni.monomial_hold_big,
            },
            2 => EnvTerm::AffineSquare {
                j: ti[k] as usize,
                w: tout[k] as usize,
                coeff: tcoeff[k],
                cst: tcst[k],
            },
            3 => EnvTerm::Sqrt {
                x: ti[k] as usize,
                w: tout[k] as usize,
                coeff: tcoeff[k],
                cst: tcst[k],
            },
            4 => {
                let p = match tpexp {
                    Some(pe) => pe[k],
                    None => tp[k] as f64,
                };
                if !p.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "non-finite AffinePow exponent at index {k}"
                    )));
                }
                EnvTerm::AffinePow {
                    x: ti[k] as usize,
                    w: tout[k] as usize,
                    coeff: tcoeff[k],
                    cst: tcst[k],
                    p,
                }
            }
            // #2421: `|coeff*x + cst|` (secant regenerated per box).
            5 => EnvTerm::AffineAbs {
                x: ti[k] as usize,
                w: tout[k] as usize,
                coeff: tcoeff[k],
                cst: tcst[k],
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown term_kind {other} at index {k}"
                )))
            }
        };
        terms.push(term);
    }

    // Affine-form product terms (CSR-encoded forms A, B).
    let blf_w = blf_w.as_slice()?;
    let a_ptr = blf_a_ptr.as_slice()?;
    let a_cols = blf_a_cols.as_slice()?;
    let a_coeffs = blf_a_coeffs.as_slice()?;
    let a_const = blf_a_const.as_slice()?;
    let b_ptr = blf_b_ptr.as_slice()?;
    let b_cols = blf_b_cols.as_slice()?;
    let b_coeffs = blf_b_coeffs.as_slice()?;
    let b_const = blf_b_const.as_slice()?;
    let n_blf = blf_w.len();
    let square = match blf_square {
        Some(a) => {
            let sq = a.as_slice()?;
            if sq.len() != n_blf {
                return Err(PyValueError::new_err(format!(
                    "blf_square has {} entries for {n_blf} blf terms",
                    sq.len()
                )));
            }
            Some(sq)
        }
        None => None,
    };
    if a_ptr.len() != n_blf + 1
        || b_ptr.len() != n_blf + 1
        || a_const.len() != n_blf
        || b_const.len() != n_blf
    {
        return Err(PyValueError::new_err(
            "blf_*_ptr must have length n_blf+1 and blf_*_const length n_blf",
        ));
    }
    let mut blf_terms = Vec::with_capacity(n_blf);
    for t in 0..n_blf {
        let (as_, ae) = (a_ptr[t] as usize, a_ptr[t + 1] as usize);
        let (bs, be) = (b_ptr[t] as usize, b_ptr[t + 1] as usize);
        if ae > a_cols.len() || ae > a_coeffs.len() || be > b_cols.len() || be > b_coeffs.len() {
            return Err(PyValueError::new_err("blf form pointer out of range"));
        }
        blf_terms.push(BlfTerm {
            a_cols: a_cols[as_..ae].iter().map(|&v| v as usize).collect(),
            a_coeffs: a_coeffs[as_..ae].to_vec(),
            a_const: a_const[t],
            b_cols: b_cols[bs..be].iter().map(|&v| v as usize).collect(),
            b_coeffs: b_coeffs[bs..be].to_vec(),
            b_const: b_const[t],
            w: blf_w[t] as usize,
            square: square.is_some_and(|sq| sq[t] != 0),
            form_ranges: [discopt_core::bnb::mccormick_patch::NO_FORM_RANGE; 2],
            clip_by_aux: false,
        });
    }

    Ok(SpatialKernelSpec {
        n_cols,
        n_orig,
        c: c.to_vec(),
        integrality: integrality.iter().map(|&v| v != 0).collect(),
        global_lo: global_lo.to_vec(),
        global_hi: global_hi.to_vec(),
        fixed_rows,
        terms,
        blf_terms,
        norm_terms: build_norm_terms(uni.norm, n_cols)?,
        complements: Vec::new(),
        zeros: Vec::new(),
        uni_terms: build_uni_terms(&uni, n_cols)?,
        obbt_candidates: obbt_candidates
            .as_slice()?
            .iter()
            .map(|&v| v as usize)
            .collect(),
        obj_floor: match uni.obj_floor {
            None => None,
            Some(a) => Some(
                discopt_core::bnb::obj_floor::ObjFloor::decode(a.as_slice()?, n_orig)
                    .map_err(PyValueError::new_err)?,
            ),
        },
    })
}

/// The native kernel's node relaxation as a reusable object (#2491): the spec is
/// decoded once, then each call regenerates the box-dependent envelope rows and aux
/// bounds in closed form (`assemble_node_lp`) or runs the kernel's lifted FBBT
/// fixpoint (`propagate_spec_fixpoint`), with no relaxation rebuild in Python.
///
/// Built from the same arrays as [`solve_spatial_tree_py`] (the producer's spec).
/// `assemble` returns the LP exactly as the kernel's node solve sees it, so a
/// caller solving it with another engine relaxes the same polytope. Read-only on
/// the spec; holds no solver state.
#[pyclass(name = "SpatialNodeLp", module = "discopt._rust")]
pub struct PySpatialNodeLp {
    spec: SpatialKernelSpec,
}

/// `(block, position in block)` of each of `m` rows as one increasing integer.
fn row_keys(block_start: &[usize], m: usize) -> Vec<i64> {
    let ends = block_start.iter().skip(1).copied().chain([m]);
    let mut keys = Vec::with_capacity(m);
    for (k, (&start, end)) in block_start.iter().zip(ends).enumerate() {
        keys.extend((0..end - start).map(|i| ((k as i64) << 32) | i as i64));
    }
    keys
}

#[pymethods]
impl PySpatialNodeLp {
    #[new]
    #[pyo3(signature = (
        n_cols, n_orig, c, integrality, global_lo, global_hi,
        fixed_row_ptr, fixed_cols, fixed_coeffs, fixed_rhs,
        term_kind, term_i, term_j, term_out, term_p, term_coeff, term_cst,
        blf_w, blf_a_ptr, blf_a_cols, blf_a_coeffs, blf_a_const,
        blf_b_ptr, blf_b_cols, blf_b_coeffs, blf_b_const,
        obbt_candidates, term_pexp=None, uni_ptr=None, uni_cols=None, uni_coeffs=None,
        uni_meta=None, norm_spec=None, uni_branch_through=false, blf_square=None, monomial_hold_big=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new<'py>(
        n_cols: usize,
        n_orig: usize,
        c: PyReadonlyArray1<'py, f64>,
        integrality: PyReadonlyArray1<'py, i64>,
        global_lo: PyReadonlyArray1<'py, f64>,
        global_hi: PyReadonlyArray1<'py, f64>,
        fixed_row_ptr: PyReadonlyArray1<'py, i64>,
        fixed_cols: PyReadonlyArray1<'py, i64>,
        fixed_coeffs: PyReadonlyArray1<'py, f64>,
        fixed_rhs: PyReadonlyArray1<'py, f64>,
        term_kind: PyReadonlyArray1<'py, i64>,
        term_i: PyReadonlyArray1<'py, i64>,
        term_j: PyReadonlyArray1<'py, i64>,
        term_out: PyReadonlyArray1<'py, i64>,
        term_p: PyReadonlyArray1<'py, i64>,
        term_coeff: PyReadonlyArray1<'py, f64>,
        term_cst: PyReadonlyArray1<'py, f64>,
        blf_w: PyReadonlyArray1<'py, i64>,
        blf_a_ptr: PyReadonlyArray1<'py, i64>,
        blf_a_cols: PyReadonlyArray1<'py, i64>,
        blf_a_coeffs: PyReadonlyArray1<'py, f64>,
        blf_a_const: PyReadonlyArray1<'py, f64>,
        blf_b_ptr: PyReadonlyArray1<'py, i64>,
        blf_b_cols: PyReadonlyArray1<'py, i64>,
        blf_b_coeffs: PyReadonlyArray1<'py, f64>,
        blf_b_const: PyReadonlyArray1<'py, f64>,
        obbt_candidates: PyReadonlyArray1<'py, i64>,
        term_pexp: Option<PyReadonlyArray1<'py, f64>>,
        uni_ptr: Option<PyReadonlyArray1<'py, i64>>,
        uni_cols: Option<PyReadonlyArray1<'py, i64>>,
        uni_coeffs: Option<PyReadonlyArray1<'py, f64>>,
        uni_meta: Option<PyReadonlyArray1<'py, f64>>,
        norm_spec: Option<PyReadonlyArray1<'py, f64>>,
        uni_branch_through: bool,
        blf_square: Option<PyReadonlyArray1<'py, i64>>,
        monomial_hold_big: bool,
    ) -> PyResult<Self> {
        let spec = build_spec(
            n_cols,
            n_orig,
            &c,
            &integrality,
            &global_lo,
            &global_hi,
            &fixed_row_ptr,
            &fixed_cols,
            &fixed_coeffs,
            &fixed_rhs,
            &term_kind,
            &term_i,
            &term_j,
            &term_out,
            &term_p,
            &term_coeff,
            &term_cst,
            &blf_w,
            &blf_a_ptr,
            &blf_a_cols,
            &blf_a_coeffs,
            &blf_a_const,
            &blf_b_ptr,
            &blf_b_cols,
            &blf_b_coeffs,
            &blf_b_const,
            blf_square.as_ref(),
            &obbt_candidates,
            term_pexp.as_ref(),
            UniArrays {
                ptr: uni_ptr.as_ref(),
                cols: uni_cols.as_ref(),
                coeffs: uni_coeffs.as_ref(),
                meta: uni_meta.as_ref(),
                norm: norm_spec.as_ref(),
                // The node-LP inspector builds no tree, so it carries no floor.
                obj_floor: None,
                branch_through: uni_branch_through,
                monomial_hold_big,
            },
        )?;
        Ok(Self { spec })
    }

    /// Columns of the lifted LP (original then auxiliary).
    #[getter]
    fn n_cols(&self) -> usize {
        self.spec.n_cols
    }

    /// The node LP over the box `(lo, hi)` (length `n_cols`, `1e20` sentinel for an
    /// open bound): `(col_ptr, row_idx, vals, b, l, u, keys)`. The matrix is the CSC of the
    /// structural columns only (`n_cols` columns, `m` rows); every row reads
    /// `A[r, :] @ x <= b[r]`; `l`/`u` are the structural column bounds, with the aux
    /// columns already tightened to their box-derived range. The kernel's slack
    /// block is omitted: its bounds restate `-inf <= A x <= b`.
    ///
    /// `keys` is one key per row, strictly increasing: its term and its position among
    /// that term's rows. A term emits a different number of rows on different boxes, so a
    /// row's key, not its index, identifies it from one box to another (#2796). Returned
    /// with the LP, not kept here: the dive's workers assemble from several threads.
    #[allow(clippy::type_complexity)]
    fn assemble<'py>(
        &self,
        py: Python<'py>,
        lo: PyReadonlyArray1<'py, f64>,
        hi: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let n = self.spec.n_cols;
        let (lo, hi) = (lo.as_slice()?, hi.as_slice()?);
        if lo.len() != n || hi.len() != n {
            return Err(PyValueError::new_err("lo / hi must have length n_cols"));
        }
        let lp = py.allow_threads(|| assemble_node_lp(&self.spec, lo, hi));
        let keys = row_keys(&lp.block_start, lp.m);
        let (cp, ri, vv) = lp.sp.raw();
        let nnz = cp[n];
        Ok((
            PyArray1::from_vec(py, cp[..=n].iter().map(|&v| v as i64).collect()),
            PyArray1::from_vec(py, ri[..nnz].iter().map(|&v| v as i64).collect()),
            PyArray1::from_vec(py, vv[..nnz].to_vec()),
            PyArray1::from_vec(py, lp.b),
            PyArray1::from_vec(py, lp.l[..n].to_vec()),
            PyArray1::from_vec(py, lp.u[..n].to_vec()),
            PyArray1::from_vec(py, keys),
        ))
    }

    /// The tree's default spatial branch at the lifted LP point `x` over `(lo, hi)`
    /// (`spatial_branch_pick` with the default tree config): `(worst_gap, col,
    /// split)`, `col = -1` when no column can be split. `root_w` (length `n_cols`)
    /// is only read by scale-free branching, which the default config leaves off.
    fn branch<'py>(
        &self,
        x: PyReadonlyArray1<'py, f64>,
        lo: PyReadonlyArray1<'py, f64>,
        hi: PyReadonlyArray1<'py, f64>,
        root_w: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(f64, i64, f64)> {
        let n = self.spec.n_cols;
        let (x, lo, hi, rw) = (
            x.as_slice()?,
            lo.as_slice()?,
            hi.as_slice()?,
            root_w.as_slice()?,
        );
        if x.len() < n || lo.len() != n || hi.len() != n || rw.len() != n {
            return Err(PyValueError::new_err(
                "x / lo / hi / root_w must have length n_cols",
            ));
        }
        let cfg = SpatialTreeConfig::default();
        let (gap, pick) = spatial_branch_pick(&self.spec, x, lo, hi, rw, &cfg);
        Ok(match pick {
            Some((c, at)) => (gap, c as i64, at),
            None => (gap, -1, f64::NAN),
        })
    }

    /// The kernel's per-node FBBT fixpoint on `(lo, hi)` (as `propagate_spec_py`):
    /// `(live, lo, hi)`; `live = False` proves the box empty.
    #[pyo3(signature = (lo, hi, rounds=15))]
    fn propagate<'py>(
        &self,
        py: Python<'py>,
        lo: PyReadonlyArray1<'py, f64>,
        hi: PyReadonlyArray1<'py, f64>,
        rounds: usize,
    ) -> PyResult<(bool, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let mut lo = lo.as_slice()?.to_vec();
        let mut hi = hi.as_slice()?.to_vec();
        if lo.len() != self.spec.n_cols || hi.len() != self.spec.n_cols {
            return Err(PyValueError::new_err("lo / hi must have length n_cols"));
        }
        let live = py
            .allow_threads(|| propagate_spec_fixpoint(&self.spec, &mut lo, &mut hi, None, rounds));
        Ok((live, PyArray1::from_vec(py, lo), PyArray1::from_vec(py, hi)))
    }
}
