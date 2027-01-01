//! Branch-and-Bound engine — node pool, branching, pruning.

pub mod branching;
pub mod complement;
pub(crate) mod convex_finish;
pub mod convex_kernel;
pub(crate) mod convex_model;
pub mod convex_quad_cuts;
pub mod convex_solve;
pub mod convex_terms;
pub mod curvature;
pub mod dual_proof;
pub mod elementary;
pub mod feas_jump;
pub mod fix_propagate;
mod flows;
pub mod highs_search;
mod hull_cuts;
pub mod in_tree_presolve;
pub mod kernel_mip_cuts;
pub mod linear_shift;
mod lp_dive;
pub mod mccormick_patch;
pub mod milp_driver;
pub mod milp_handle;
pub mod milp_presolve;
pub mod milp_symmetry;
pub mod minor_cuts;
mod mode_cuts;
mod neighborhoods;
pub mod node;
mod nonconvex_pump;
pub mod obbt_sweep;
pub mod obj_floor;
pub mod obj_integral;
pub mod outer_approx;
pub mod pattern_bounds;
pub mod point_check;
mod poly_cuts;
pub mod pool;
mod pump;
mod relaxation_milp;
pub mod relu_ideal;
pub mod root_cuts;
pub mod root_tighten;
pub mod search_memory;
pub mod second_order;
mod sides;
mod slp;
pub mod spatial_build;
pub mod spatial_kernel;
pub mod spatial_propagate;
pub mod spatial_solve;
pub mod spatial_tree;
mod support_cuts;
pub mod tree_manager;
pub mod uni_tangent_cuts;
pub mod vertex_cuts;

// Re-export primary public types for convenience.
pub use branching::{BranchDecision, Pseudocosts, UniFn, VarBranchInfo};
pub use in_tree_presolve::{
    array_rows_enabled, expand_rows_for_fbbt, is_scalar_layout, run_in_tree_presolve,
    run_in_tree_presolve_scalar, run_in_tree_presolve_scalar_cached, run_in_tree_presolve_view,
    scalarize_for_fbbt, ArrayRowStats, ArrayRowViewCache, ArrayRowsOutcome, InTreeDelta,
    InTreePresolveOptions, ScalarFbbtView, ARRAY_ROW_INSTRUCTION_BUDGET,
};
pub use node::{BranchRecord, Node, NodeId, NodeLineage, NodeStatus};
pub use pool::{NodePool, SelectionStrategy};
pub use tree_manager::{ExportBatch, NodeResult, ProcessingStats, TreeManager, TreeStats};
