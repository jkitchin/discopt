//! PyO3 bindings for the discopt MINLP solver.
//!
//! Provides Python-accessible wrappers for the Rust B&B tree manager,
//! expression IR, batch dispatch, and .nl parser. The IPM NLP solver
//! is POUNCE (https://github.com/jkitchin/pounce), used from Python.

#![deny(missing_docs)]

use pyo3::prelude::*;

mod batch;
mod bnb_bindings;
mod convex_bindings;
#[cfg(feature = "solver")]
mod debug_bindings;
mod decomp_bindings;
mod expr_bindings;
mod heuristics_bindings;
mod kkt_work_bindings;
mod knapsack_bindings;
mod lot_sizing_bindings;
mod lp_bindings;
mod lp_file_bindings;
mod milp_handle;
mod mps_bindings;
mod nl_bindings;
mod persistent_lp;
mod relax_bindings;
mod routing_bindings;
mod sat_bindings;
#[cfg(feature = "solver")]
mod solver_bindings;
mod spatial_bindings;
mod spatial_build_bindings;
mod tape_plan_bindings;

/// Returns the discopt version.
#[pyfunction]
fn version() -> &'static str {
    discopt_core::version()
}

/// On macOS the extension's large allocations are `mmap`ed and unmapped on
/// free, so they leave the process instead of staying in `malloc`'s
/// large-block cache (#2576; measurements in `discopt_core::large_alloc`).
#[cfg(target_os = "macos")]
#[global_allocator]
static GLOBAL: discopt_core::large_alloc::LargeMmap = discopt_core::large_alloc::LargeMmap;

/// The C `getrusage` as the browser wheel has it: it always fails and writes nothing.
///
/// Rust's `libc::rusage` on emscripten lacks the C struct's `__reserved[16]`, so it is
/// 88 bytes where emscripten's own `getrusage` clears `sizeof(struct rusage)`, 152. Each
/// call therefore zeroes 64 bytes of its caller's stack. POUNCE reads its CPU clock with
/// it at every iteration, and convex solves in the browser ended in "tried to drop a ref to
/// Id(0)" or a trap. Linked here, this definition is the one POUNCE calls. On a failure
/// POUNCE uses the wall clock, which also advances (emscripten's reports 1.000002 s always).
///
/// `examples_in_pyodide.mjs` checks that the extension does not import the original.
#[cfg(target_os = "emscripten")]
#[no_mangle]
extern "C" fn getrusage(_who: std::ffi::c_int, _usage: *mut std::ffi::c_void) -> std::ffi::c_int {
    -1
}

/// Allocate `n_bytes` through the extension's global allocator, touch every
/// page, free it, and return the process's resident bytes before, while held
/// and after the free (`None` where there is no reader), plus whether the
/// returning allocator is installed. A test hook for #2576.
#[pyfunction]
fn _large_alloc_probe(n_bytes: usize) -> (Option<u64>, Option<u64>, Option<u64>, bool) {
    #[cfg(unix)]
    let resident = discopt_core::large_alloc::resident_bytes;
    #[cfg(not(unix))]
    let resident = || None::<u64>;
    let before = resident();
    let mut block = vec![0u8; n_bytes];
    for i in (0..n_bytes).step_by(4096) {
        block[i] = 1;
    }
    let held = resident();
    std::hint::black_box(&block);
    drop(block);
    (before, held, resident(), cfg!(target_os = "macos"))
}

/// Keep what the extension computes for this Python thread on it, or let it use others again
/// (`discopt_core::parallel::one_thread`). Returns what held before, to be given back at the end.
#[pyfunction]
fn set_one_thread(on: bool) -> bool {
    discopt_core::parallel::set_one_thread(on)
}

/// The discopt Rust extension module.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::solve_model_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::is_rounded_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::solve_if_convex_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::solve_convex_once_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::solve_lp_model_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::solve_geometric_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::work_of_last_solve_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(solver_bindings::plainly_nonconvex_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_function(wrap_pyfunction!(debug_bindings::replay_trace_py, m)?)?;
    #[cfg(feature = "solver")]
    m.add_class::<debug_bindings::Console>()?;
    m.add_function(wrap_pyfunction!(_large_alloc_probe, m)?)?;
    m.add_function(wrap_pyfunction!(set_one_thread, m)?)?;
    m.add_function(wrap_pyfunction!(kkt_work_bindings::ipm_kkt_work_py, m)?)?;
    m.add_class::<batch::PyBatchDispatcher>()?;
    m.add_class::<sat_bindings::PySatSolver>()?;
    m.add_class::<relax_bindings::PyRowBuffer>()?;
    m.add_class::<bnb_bindings::PyTreeManager>()?;
    m.add_class::<milp_handle::PyMilpHandle>()?;
    m.add_class::<persistent_lp::PyPersistentLp>()?;
    m.add_function(wrap_pyfunction!(routing_bindings::price_routes_py, m)?)?;
    m.add_function(wrap_pyfunction!(knapsack_bindings::price_knapsack_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        lot_sizing_bindings::price_lot_sizing_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        lot_sizing_bindings::probe_lot_sizing_py,
        m
    )?)?;
    m.add_class::<expr_bindings::PyModelRepr>()?;
    m.add_class::<expr_bindings::PyPoleCheck>()?;
    m.add_class::<expr_bindings::PySubstitutionChain>()?;
    m.add_class::<expr_bindings::PyModelBuilder>()?;
    m.add_function(wrap_pyfunction!(expr_bindings::model_to_repr, m)?)?;
    m.add_function(wrap_pyfunction!(tape_plan_bindings::tape_chunk_plan, m)?)?;
    m.add_function(wrap_pyfunction!(nl_bindings::parse_nl_file, m)?)?;
    m.add_function(wrap_pyfunction!(nl_bindings::parse_nl_string, m)?)?;
    m.add_function(wrap_pyfunction!(mps_bindings::read_mps_text, m)?)?;
    m.add_function(wrap_pyfunction!(lp_file_bindings::read_lp_text, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::crossover_to_vertex_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::recover_basis_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::gomory_cuts_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::cmir_rows_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::profile_counters_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::profile_reset_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::milp_last_solve_stats_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::feasibility_jump_rows_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::trivial_points_rows_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::fix_and_propagate_rows_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::milp_pre_root_heuristic_totals_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::linear_shift_repair_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::milp_driver_top_level_solves_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        heuristics_bindings::set_milp_pre_root_heuristics_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::mir_cuts_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_warm_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_warm_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(convex_bindings::solve_convex_node_py, m)?)?;
    m.add_function(wrap_pyfunction!(convex_bindings::solve_convex_tree_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        convex_bindings::convex_warmlp_probe_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        spatial_bindings::solve_spatial_tree_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(spatial_bindings::propagate_spec_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        spatial_build_bindings::build_spatial_spec_py,
        m
    )?)?;
    m.add_class::<spatial_bindings::PySpatialNodeLp>()?;
    m.add_function(wrap_pyfunction!(
        spatial_bindings::solve_spatial_node_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_relu_csc_py, m)?)?;
    m.add_class::<lp_bindings::PyReluIdealSeparator>()?;
    m.add_function(wrap_pyfunction!(lp_bindings::ns_safe_bound_csc_py, m)?)?;
    // The relative margin `ns_safe_bound*` subtracts (issue #1230). Exported so the
    // Python side asserts against the real constant instead of a copy that can drift.
    m.add(
        "NS_MARGIN_REL",
        discopt_core::lp::simplex::refine::NS_MARGIN_REL,
    )?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_lazy_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_connected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_strongly_connected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_articulation_and_bridges,
        m
    )?)?;
    Ok(())
}
