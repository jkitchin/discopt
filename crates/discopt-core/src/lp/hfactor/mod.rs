//! Provenance: derived from HiGHS 1.15.1 (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS,
//! MIT License): a translation of the basis factorization `HFactor`
//! (`highs/util/HFactor.cpp`, `HFactor.h`, `HFactorConst.h`) -- `setup`, `build`,
//! `buildSimple`, `buildKernel`, `buildHandleRankDeficiency`, `buildMarkSingC`,
//! `buildFinish`, `zeroCol`, `luClear` and the inline count-link and column/row helpers.
//! See `THIRD_PARTY_NOTICES.md` at the repository root for the license text.
//!
//! # Why a port
//!
//! The dual simplex factors its basis every few dozen pivots. Simplex bases are nearly
//! triangular: on piperout-d27's root, 95% of each 13.4k-row basis peels away as row and
//! column singletons, leaving a kernel of under 750 rows. HiGHS's INVERT handles that
//! shape directly: a triangular pass over flat count arrays (`buildSimple`), then
//! Markowitz with count-bucket linked lists on the kernel only (`buildKernel`). feral's
//! general sparse LU runs every pivot through one elimination loop, and on the same
//! dumped bases it is 3.1-5.2x slower (`lu_bench` vs `HFactor::build`, 2026-12-01).
//!
//! # Scope of this module (step 1: the build)
//!
//! This is the factorization only, translated statement by statement so that its output
//! (the `L`/`U` factors, their row-wise copies, the pivot order and the permuted
//! `basic_index`) is **bit-identical** to HiGHS's on the same input; `tests` and the
//! `hfactor_replay` binary check that against arrays dumped from HiGHS. The solves
//! (`ftran`/`btran`) and the Forrest-Tomlin update are later steps. Left out on purpose:
//! HiGHS's build time limit (infinite by default; only its presolve sets one), its debug
//! reporting, and `rebuild` (the refactor from a recorded pivot sequence), whose input,
//! the pivot record, *is* kept here.
//!
//! Indices are `i32`, HiGHS's default `HighsInt`, so its sentinels (`-1`, `-2 - count`)
//! and its merit arithmetic (`1.0 * (count - 1) * (row_count - 1)` in `f64`) carry over
//! unchanged.

pub mod replay;
pub mod solve;
#[cfg(test)]
mod tests;
pub mod update;

/// HiGHS `HFactorConst.h` / `HConst.h` constants used by the build.
/// HiGHS `kMinPivotThreshold`.
pub const MIN_PIVOT_THRESHOLD: f64 = 8e-4;
/// HiGHS `kDefaultPivotThreshold`: relative magnitude a Markowitz pivot must reach.
pub const DEFAULT_PIVOT_THRESHOLD: f64 = 0.1;
/// HiGHS `kMaxPivotThreshold`.
pub const MAX_PIVOT_THRESHOLD: f64 = 0.5;
/// HiGHS `kMinPivotTolerance`.
pub const MIN_PIVOT_TOLERANCE: f64 = 0.0;
/// HiGHS `kDefaultPivotTolerance`: smallest absolute value accepted as a pivot.
pub const DEFAULT_PIVOT_TOLERANCE: f64 = 1e-10;
/// HiGHS `kMaxPivotTolerance`.
pub const MAX_PIVOT_TOLERANCE: f64 = 1.0;
const HIGHS_TINY: f64 = 1e-14;
const MC_EXTRA_ENTRIES_MULTIPLIER: usize = 2;
const MR_EXTRA_ENTRIES_MULTIPLIER: usize = 2;
const L_FACTOR_EXTRA_ENTRIES_MULTIPLIER: usize = 3;
const U_FACTOR_EXTRA_VECTORS: usize = 1000;
const U_FACTOR_EXTRA_ENTRIES_MULTIPLIER: usize = 3;
/// `ur_stuff_size` for the Forrest-Tomlin update (`kUpdateMethodFt`).
const UR_STUFF_SIZE_FT: i32 = 5;

/// How a pivot was found (HiGHS `kPivot*`), recorded for a refactor from the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PivotType {
    /// A logical (identity) column.
    Logical,
    /// A column singleton (including unit structural columns).
    ColSingleton,
    /// A row singleton.
    RowSingleton,
    /// A kernel pivot chosen by the Markowitz search.
    Markowitz,
}

impl PivotType {
    /// HiGHS's `kPivot*` code (`lp_data/HConst.h`).
    pub fn code(self) -> i8 {
        match self {
            PivotType::Logical => 0,
            PivotType::RowSingleton => 2,
            PivotType::ColSingleton => 3,
            PivotType::Markowitz => 4,
        }
    }
}

/// The pivot sequence of the last successful build (HiGHS `RefactorInfo`).
#[derive(Clone, Debug, Default)]
pub struct RefactorInfo {
    /// Row of each pivot, in pivot order.
    pub pivot_row: Vec<i32>,
    /// Variable of each pivot.
    pub pivot_var: Vec<i32>,
    /// How each pivot was found.
    pub pivot_type: Vec<PivotType>,
}

impl RefactorInfo {
    fn clear(&mut self) {
        self.pivot_row.clear();
        self.pivot_var.clear();
        self.pivot_type.clear();
    }
}

/// The constraint matrix, column-wise, as HiGHS's `setup` receives it. Columns
/// `0..num_col` are structural; a `basic_index` entry `>= num_col` is the logical of row
/// `entry - num_col` (an identity column, never stored).
#[derive(Clone, Debug)]
pub struct ColMatrix {
    /// Number of structural columns.
    pub num_col: i32,
    /// Number of rows.
    pub num_row: i32,
    /// Column starts, `num_col + 1` entries.
    pub start: Vec<i32>,
    /// Row index of each entry.
    pub index: Vec<i32>,
    /// Value of each entry.
    pub value: Vec<f64>,
}

/// HiGHS `HFactor`: the LU factors of a simplex basis and the state that builds them.
#[derive(Clone, Debug, Default)]
pub struct HFactor {
    // Problem size and settings.
    /// Rows of the basis.
    pub num_row: i32,
    /// Structural columns of the matrix.
    pub num_col: i32,
    /// Basic variables (`num_row` for a square basis).
    pub num_basic: i32,
    pivot_threshold: f64,
    pivot_tolerance: f64,
    basis_matrix_limit_size: usize,

    // Outputs and statistics.
    /// Rank deficiency found by the last build.
    pub rank_deficiency: i32,
    /// Entries in the basis matrix.
    pub basis_matrix_num_el: i32,
    /// Entries in the factor (`L`, `U` and the pivots).
    pub invert_num_el: i32,
    /// Dimension of the kernel left after the singleton passes.
    pub kernel_dim: i32,
    /// Entries in that kernel (with its pivots).
    pub kernel_num_el: i32,
    /// HiGHS's synthetic work measure for the build.
    pub build_synthetic_tick: f64,
    /// The pivot sequence of the last build.
    pub refactor_info: RefactorInfo,
    /// Rows left without a pivot (rank-deficient builds).
    pub row_with_no_pivot: Vec<i32>,
    /// Basic positions left without a pivot.
    pub col_with_no_pivot: Vec<i32>,
    /// Variables displaced by logicals in a rank-deficient build.
    pub var_with_no_pivot: Vec<i32>,

    // Working buffer.
    nwork: i32,
    iwork: Vec<i32>,

    // Basis matrix.
    b_var: Vec<i32>,
    b_start: Vec<i32>,
    b_index: Vec<i32>,
    b_value: Vec<f64>,

    /// `permute[i]`: the row pivoted on by basic variable `i` (`-1` if none).
    pub permute: Vec<i32>,

    // Kernel matrix, column-wise: an active part (`mc_count_a`) growing from
    // `mc_start`, and an inactive part (`mc_count_n`) growing down from
    // `mc_start + mc_space`.
    mc_var: Vec<i32>,
    mc_start: Vec<i32>,
    mc_count_a: Vec<i32>,
    mc_count_n: Vec<i32>,
    mc_space: Vec<i32>,
    mc_index: Vec<i32>,
    mc_value: Vec<f64>,
    mc_min_pivot: Vec<f64>,

    // Kernel matrix, row-wise (indices only).
    mr_start: Vec<i32>,
    mr_count: Vec<i32>,
    mr_space: Vec<i32>,
    mr_count_before: Vec<i32>,
    mr_index: Vec<i32>,

    // Kernel column buffer.
    mwz_column_index: Vec<i32>,
    mwz_column_mark: Vec<u8>,
    mwz_column_array: Vec<f64>,

    // Count-bucket linked lists.
    col_link_first: Vec<i32>,
    col_link_next: Vec<i32>,
    col_link_last: Vec<i32>,
    row_link_first: Vec<i32>,
    row_link_next: Vec<i32>,
    row_link_last: Vec<i32>,

    // Factor L.
    /// Row to pivot position, for `L`.
    pub l_pivot_lookup: Vec<i32>,
    /// Pivot position to row, for `L`.
    pub l_pivot_index: Vec<i32>,
    /// Column starts of `L`, one column per pivot.
    pub l_start: Vec<i32>,
    /// Row indices of `L`.
    pub l_index: Vec<i32>,
    /// Values of `L`.
    pub l_value: Vec<f64>,
    /// Row-wise copy of `L`: starts.
    pub lr_start: Vec<i32>,
    /// Row-wise copy of `L`: indices.
    pub lr_index: Vec<i32>,
    /// Row-wise copy of `L`: values.
    pub lr_value: Vec<f64>,

    // Factor U.
    /// Row to pivot position, for `U`.
    pub u_pivot_lookup: Vec<i32>,
    /// Pivot position to row, for `U`.
    pub u_pivot_index: Vec<i32>,
    /// Pivot values (the diagonal of `U`).
    pub u_pivot_value: Vec<f64>,
    /// Re-factor merit (HiGHS `u_merit_x`).
    pub u_merit_x: i32,
    /// Entries of `U` at the build.
    pub u_total_x: i32,
    /// Column starts of `U`.
    pub u_start: Vec<i32>,
    /// Column ends of `U`.
    pub u_last_p: Vec<i32>,
    /// Row indices of `U`.
    pub u_index: Vec<i32>,
    /// Values of `U`.
    pub u_value: Vec<f64>,
    /// Row-wise copy of `U`: starts.
    pub ur_start: Vec<i32>,
    /// Row-wise copy of `U`: ends.
    pub ur_lastp: Vec<i32>,
    /// Row-wise copy of `U`: free slots per row for updates.
    pub ur_space: Vec<i32>,
    /// Row-wise copy of `U`: indices.
    pub ur_index: Vec<i32>,
    /// Row-wise copy of `U`: values.
    pub ur_value: Vec<f64>,

    // Update buffer (product-form updates; cleared by every build).
    /// Product-form update buffer: pivots.
    pub pf_pivot_value: Vec<f64>,
    /// Product-form update buffer: pivot rows.
    pub pf_pivot_index: Vec<i32>,
    /// Product-form update buffer: starts.
    pub pf_start: Vec<i32>,
    /// Product-form update buffer: indices.
    pub pf_index: Vec<i32>,
    /// Product-form update buffer: values.
    pub pf_value: Vec<f64>,
}

impl HFactor {
    /// HiGHS `HFactor::setupGeneral` (with `num_basic = num_row` from `setup`): sizes
    /// every buffer from the matrix's column counts. `pivot_threshold` and
    /// `pivot_tolerance` are clamped to HiGHS's ranges.
    pub fn setup(
        a: &ColMatrix,
        num_basic: i32,
        pivot_threshold: f64,
        pivot_tolerance: f64,
    ) -> Self {
        let num_row = a.num_row;
        let num_col = a.num_col;
        let nr = num_row as usize;
        let mut f = HFactor {
            num_row,
            num_col,
            num_basic,
            pivot_threshold: MIN_PIVOT_THRESHOLD.max(pivot_threshold.min(MAX_PIVOT_THRESHOLD)),
            pivot_tolerance: MIN_PIVOT_TOLERANCE.max(pivot_tolerance.min(MAX_PIVOT_TOLERANCE)),
            ..Default::default()
        };

        let mut iwork = vec![0i32; nr + 1];
        let limit = Self::basis_matrix_limit(a, num_basic, &mut iwork);
        f.basis_matrix_limit_size = limit;
        let bmd = num_row.max(num_basic) as usize;

        f.iwork = iwork;
        f.b_var = vec![0; bmd];
        f.b_start = vec![0; bmd + 1];
        f.b_index = vec![0; limit];
        f.b_value = vec![0.0; limit];
        f.permute = vec![0; bmd];

        let mc_dim = num_basic as usize;
        f.mc_var = vec![0; mc_dim];
        f.mc_start = vec![0; mc_dim];
        f.mc_count_a = vec![0; mc_dim];
        f.mc_count_n = vec![0; mc_dim];
        f.mc_space = vec![0; mc_dim];
        f.mc_min_pivot = vec![0.0; mc_dim];
        f.mc_index = vec![0; limit * MC_EXTRA_ENTRIES_MULTIPLIER];
        f.mc_value = vec![0.0; limit * MC_EXTRA_ENTRIES_MULTIPLIER];

        f.mr_start = vec![0; nr];
        f.mr_count = vec![0; nr];
        f.mr_space = vec![0; nr];
        f.mr_count_before = vec![0; nr];
        f.mr_index = vec![0; limit * MR_EXTRA_ENTRIES_MULTIPLIER];

        f.mwz_column_mark = vec![0; nr];
        f.mwz_column_index = vec![0; nr];
        f.mwz_column_array = vec![0.0; nr];

        f.col_link_first = vec![-1; nr + 1];
        f.col_link_next = vec![0; mc_dim];
        f.col_link_last = vec![0; mc_dim];
        f.row_link_first = vec![-1; mc_dim + 1];
        f.row_link_next = vec![0; nr];
        f.row_link_last = vec![0; nr];

        f.l_pivot_lookup = vec![0; nr];
        f.l_pivot_index = Vec::with_capacity(nr);
        f.l_start = Vec::with_capacity(nr + 1);
        f.l_index = Vec::with_capacity(limit * L_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.l_value = Vec::with_capacity(limit * L_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.lr_start = Vec::with_capacity(nr + 1);
        f.lr_index = Vec::with_capacity(limit * L_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.lr_value = Vec::with_capacity(limit * L_FACTOR_EXTRA_ENTRIES_MULTIPLIER);

        f.u_pivot_lookup = vec![0; nr];
        f.u_pivot_index = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS);
        f.u_pivot_value = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS);
        f.u_start = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS + 1);
        f.u_last_p = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS);
        f.u_index = Vec::with_capacity(limit * U_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.u_value = Vec::with_capacity(limit * U_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.ur_start = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS + 1);
        f.ur_lastp = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS);
        f.ur_space = Vec::with_capacity(nr + U_FACTOR_EXTRA_VECTORS);
        f.ur_index = Vec::with_capacity(limit * U_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f.ur_value = Vec::with_capacity(limit * U_FACTOR_EXTRA_ENTRIES_MULTIPLIER);
        f
    }

    /// Basis matrix limit size: the largest `max(num_row, num_basic)` column counts of
    /// `a`, plus that many (HiGHS `setupGeneral`). `iwork` (length `num_row + 1`) is the
    /// count histogram.
    fn basis_matrix_limit(a: &ColMatrix, num_basic: i32, iwork: &mut [i32]) -> usize {
        let num_row = a.num_row;
        iwork.fill(0);
        for i in 0..a.num_col as usize {
            iwork[(a.start[i + 1] - a.start[i]) as usize] += 1;
        }
        let b_max_dim = num_row.max(num_basic);
        let mut limit: i64 = 0;
        let mut counted: i32 = 0;
        let mut i = num_row;
        while i >= 0 && counted < b_max_dim {
            limit += i as i64 * iwork[i as usize] as i64;
            counted += iwork[i as usize];
            i -= 1;
        }
        limit += b_max_dim as i64;
        limit as usize
    }

    /// [`HFactor::setup`] for a factor that has already been built, keeping its
    /// buffers. HiGHS sets up once per LP and builds many times on the same buffers;
    /// a build initialises everything it reads (`build_simple`, `build_kernel` and
    /// `build_finish` clear or overwrite each work array before use), so only the
    /// thresholds and the basis-matrix buffers sized by the matrix need refreshing.
    /// Falls back to a fresh `setup` when the dimensions changed. Call it only on a
    /// factor whose last build succeeded: a build abandoned part way (a singular
    /// basis) can leave the kernel's column marks set.
    pub fn setup_reuse(
        &mut self,
        a: &ColMatrix,
        num_basic: i32,
        pivot_threshold: f64,
        pivot_tolerance: f64,
    ) {
        if a.num_row != self.num_row || a.num_col != self.num_col || num_basic != self.num_basic {
            *self = Self::setup(a, num_basic, pivot_threshold, pivot_tolerance);
            return;
        }
        self.pivot_threshold = MIN_PIVOT_THRESHOLD.max(pivot_threshold.min(MAX_PIVOT_THRESHOLD));
        self.pivot_tolerance = MIN_PIVOT_TOLERANCE.max(pivot_tolerance.min(MAX_PIVOT_TOLERANCE));
        self.iwork.resize(a.num_row as usize + 1, 0);
        let limit = Self::basis_matrix_limit(a, num_basic, &mut self.iwork);
        self.basis_matrix_limit_size = limit;
        if self.b_index.len() < limit {
            self.b_index.resize(limit, 0);
            self.b_value.resize(limit, 0.0);
        }
    }

    /// HiGHS `HFactor::build` (no recorded refactor, no time limit): factor the basis
    /// `basic_index` of `a`. Returns the rank deficiency (0 for a nonsingular basis).
    /// On return `basic_index` is permuted so that entry `i` is the variable pivoted on
    /// row `i`, and a rank-deficient basis has its unpivoted variables replaced by the
    /// logicals of the rows left without a pivot, exactly as HiGHS does.
    pub fn build(&mut self, a: &ColMatrix, basic_index: &mut [i32]) -> i32 {
        assert_eq!(
            a.num_row, self.num_row,
            "matrix row count changed since setup"
        );
        assert_eq!(
            a.num_col, self.num_col,
            "matrix column count changed since setup"
        );
        assert_eq!(basic_index.len(), self.num_basic as usize);
        self.refactor_info.clear();
        self.build_synthetic_tick = 0.0;
        self.build_simple(a, basic_index);
        self.rank_deficiency = self.build_kernel(basic_index);
        let incomplete_basis = self.num_basic < self.num_row;
        if self.rank_deficiency != 0 || incomplete_basis {
            self.build_handle_rank_deficiency(basic_index);
            self.build_mark_sing_c(basic_index);
        }
        if incomplete_basis {
            self.refactor_info.clear();
            return self.rank_deficiency - (self.num_row - self.num_basic);
        }
        self.build_finish(basic_index);
        if self.rank_deficiency != 0 {
            self.refactor_info.clear();
        }
        let nr = self.num_row as usize;
        // HiGHS reads `u_last_p[num_row - 1]` unguarded, out of bounds for an empty
        // basis (undefined behaviour in C++); an empty basis has no entries.
        self.invert_num_el = if nr == 0 {
            0
        } else {
            self.l_start[nr] + self.u_last_p[nr - 1] + self.num_row
        };
        self.kernel_dim -= self.rank_deficiency;
        self.rank_deficiency
    }

    fn lu_clear(&mut self) {
        self.l_start.clear();
        self.l_start.push(0);
        self.l_index.clear();
        self.l_value.clear();
        self.u_pivot_index.clear();
        self.u_pivot_value.clear();
        self.u_start.clear();
        self.u_start.push(0);
        self.u_index.clear();
        self.u_value.clear();
    }

    /// HiGHS `HFactor::buildSimple`: unit columns, then repeated passes taking row and
    /// column singletons, then the kernel's row/column storage and count links.
    // Index loops over parallel arrays, kept as HiGHS writes them so the translation
    // can be checked line by line.
    #[allow(clippy::needless_range_loop)]
    fn build_simple(&mut self, a: &ColMatrix, basic_index: &[i32]) {
        self.lu_clear();
        let num_basic = self.num_basic;
        let num_row = self.num_row;
        let num_col = self.num_col;
        let nb = num_basic as usize;
        self.permute.clear();
        self.permute.resize(nb, -1);

        // 1. Prepare the basis matrix and deal with unit columns.
        let mut bcount_x: i32 = 0;
        self.mr_count_before[..num_row as usize].fill(0);
        self.nwork = 0;
        self.iwork.clear();
        self.iwork.resize(nb + 1, 0);
        for i_col in 0..nb {
            let i_mat = basic_index[i_col];
            let mut i_row: i32 = -1;
            let mut pivot_type: Option<PivotType> = None;
            if i_mat >= num_col {
                // 1.1 Logical column.
                let lc_i_row = i_mat - num_col;
                if self.mr_count_before[lc_i_row as usize] >= 0 {
                    pivot_type = Some(PivotType::Logical);
                    i_row = lc_i_row;
                } else {
                    self.mr_count_before[lc_i_row as usize] += 1;
                    self.b_index[bcount_x as usize] = lc_i_row;
                    self.b_value[bcount_x as usize] = 1.0;
                    bcount_x += 1;
                    self.iwork[self.nwork as usize] = i_col as i32;
                    self.nwork += 1;
                }
            } else {
                // 1.2 Structural column.
                let start = a.start[i_mat as usize];
                let count = a.start[i_mat as usize + 1] - start;
                let mut ok_unit_col = false;
                if count == 1 {
                    ok_unit_col = a.value[start as usize] == 1.0
                        && self.mr_count_before[a.index[start as usize] as usize] >= 0;
                }
                if ok_unit_col {
                    pivot_type = Some(PivotType::ColSingleton);
                    i_row = a.index[start as usize];
                } else {
                    for k in start..start + count {
                        let k = k as usize;
                        self.mr_count_before[a.index[k] as usize] += 1;
                        self.b_index[bcount_x as usize] = a.index[k];
                        self.b_value[bcount_x as usize] = a.value[k];
                        bcount_x += 1;
                    }
                    self.iwork[self.nwork as usize] = i_col as i32;
                    self.nwork += 1;
                }
            }

            if i_row >= 0 {
                // 1.3 Record the unit column.
                self.permute[i_col] = i_row;
                self.l_start.push(self.l_index.len() as i32);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as i32);
                self.mr_count_before[i_row as usize] = -num_basic;
                self.refactor_info.pivot_row.push(i_row);
                self.refactor_info.pivot_var.push(i_mat);
                self.refactor_info
                    .pivot_type
                    .push(pivot_type.expect("a recorded pivot has a type"));
            }
            self.b_start[i_col + 1] = bcount_x;
            self.b_var[i_col] = i_mat;
        }
        self.basis_matrix_num_el = num_row - self.nwork + bcount_x;
        self.build_synthetic_tick += bcount_x as f64 * 60.0 + (num_row - self.nwork) as f64 * 80.0;

        // 2. Search for and deal with singletons.
        let mut t2_search = 0.0f64;
        let mut t2_store_l = self.l_index.len() as f64;
        let mut t2_store_u = self.u_index.len() as f64;
        let mut t2_store_p = self.nwork as f64;
        while self.nwork > 0 {
            let nwork_last = self.nwork;
            self.nwork = 0;
            for i in 0..nwork_last as usize {
                let i_col = self.iwork[i] as usize;
                let start = self.b_start[i_col];
                let end = self.b_start[i_col + 1];
                let mut pivot_k: i32 = -1;
                let mut found_row_singleton = false;
                let mut count = 0;

                // 2.1 Search for a singleton.
                t2_search += (end - start) as f64;
                for k in start..end {
                    let i_row = self.b_index[k as usize] as usize;
                    if self.mr_count_before[i_row] == 1 {
                        pivot_k = k;
                        found_row_singleton = true;
                        break;
                    }
                    if self.mr_count_before[i_row] > 1 {
                        pivot_k = k;
                        count += 1;
                    }
                }

                if found_row_singleton {
                    // 2.2 Row singleton.
                    let pivot_multiplier = 1.0 / self.b_value[pivot_k as usize];
                    for section in 0..2 {
                        let (p0, p1) = if section == 0 {
                            (start, pivot_k)
                        } else {
                            (pivot_k + 1, end)
                        };
                        for k in p0..p1 {
                            let k = k as usize;
                            let i_row = self.b_index[k];
                            if self.mr_count_before[i_row as usize] > 0 {
                                self.l_index.push(i_row);
                                self.l_value.push(self.b_value[k] * pivot_multiplier);
                            } else {
                                self.u_index.push(i_row);
                                self.u_value.push(self.b_value[k]);
                            }
                            self.mr_count_before[i_row as usize] -= 1;
                        }
                    }
                    let i_row = self.b_index[pivot_k as usize];
                    self.mr_count_before[i_row as usize] = 0;
                    self.permute[i_col] = i_row;
                    self.l_start.push(self.l_index.len() as i32);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as i32);
                    self.refactor_info.pivot_row.push(i_row);
                    self.refactor_info.pivot_var.push(basic_index[i_col]);
                    self.refactor_info.pivot_type.push(PivotType::RowSingleton);
                } else if count == 1 {
                    // 2.3 Column singleton.
                    for k in start..pivot_k {
                        self.u_index.push(self.b_index[k as usize]);
                        self.u_value.push(self.b_value[k as usize]);
                    }
                    for k in pivot_k + 1..end {
                        self.u_index.push(self.b_index[k as usize]);
                        self.u_value.push(self.b_value[k as usize]);
                    }
                    let i_row = self.b_index[pivot_k as usize];
                    self.mr_count_before[i_row as usize] = 0;
                    self.permute[i_col] = i_row;
                    self.l_start.push(self.l_index.len() as i32);
                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as i32);
                    self.refactor_info.pivot_row.push(i_row);
                    self.refactor_info.pivot_var.push(basic_index[i_col]);
                    self.refactor_info.pivot_type.push(PivotType::ColSingleton);
                } else {
                    self.iwork[self.nwork as usize] = i_col as i32;
                    self.nwork += 1;
                }
            }
            if nwork_last == self.nwork {
                break;
            }
        }
        t2_store_l = self.l_index.len() as f64 - t2_store_l;
        t2_store_u = self.u_index.len() as f64 - t2_store_u;
        t2_store_p -= self.nwork as f64;
        self.build_synthetic_tick +=
            t2_search * 20.0 + (t2_store_p + t2_store_l + t2_store_u) * 80.0;

        // 3. Prepare the kernel parts.
        // 3.1 Row links and row-matrix space.
        self.row_link_first.clear();
        self.row_link_first.resize(nb + 1, -1);
        self.mr_count.clear();
        self.mr_count.resize(num_row as usize, 0);
        let mut mr_count_x: i32 = 0;
        self.kernel_num_el = 0;
        for i_row in 0..num_row {
            let count = self.mr_count_before[i_row as usize];
            if count > 0 {
                self.mr_start[i_row as usize] = mr_count_x;
                self.mr_space[i_row as usize] = count * 2;
                mr_count_x += count * 2;
                self.rlink_add(i_row, count);
                self.kernel_num_el += count + 1;
            }
        }
        self.mr_index.resize(mr_count_x as usize, 0);

        // 3.2 Column links and the kernel matrix.
        self.col_link_first.clear();
        self.col_link_first.resize(num_row as usize + 1, -1);
        self.mc_index.clear();
        self.mc_value.clear();
        self.mc_count_a.clear();
        self.mc_count_a.resize(nb, 0);
        self.mc_count_n.clear();
        self.mc_count_n.resize(nb, 0);
        let mut mc_count_x: i32 = 0;
        for i in 0..self.nwork as usize {
            let i_col = self.iwork[i];
            let ic = i_col as usize;
            self.mc_var[ic] = self.b_var[ic];
            self.mc_start[ic] = mc_count_x;
            self.mc_space[ic] = (self.b_start[ic + 1] - self.b_start[ic]) * 2;
            mc_count_x += self.mc_space[ic];
            self.mc_index.resize(mc_count_x as usize, 0);
            self.mc_value.resize(mc_count_x as usize, 0.0);
            for k in self.b_start[ic]..self.b_start[ic + 1] {
                let i_row = self.b_index[k as usize];
                let value = self.b_value[k as usize];
                if self.mr_count_before[i_row as usize] > 0 {
                    self.col_insert(i_col, i_row, value);
                    self.row_insert(i_col, i_row);
                } else {
                    self.col_store_n(i_col, i_row, value);
                }
            }
            self.col_fix_max(i_col);
            self.clink_add(i_col, self.mc_count_a[ic]);
        }
        self.build_synthetic_tick +=
            (num_row + self.nwork + mc_count_x) as f64 * 40.0 + mr_count_x as f64 * 20.0;
        self.kernel_dim = self.nwork;
        debug_assert_eq!(
            self.refactor_info.pivot_row.len() as i32,
            num_basic - self.nwork
        );
    }

    /// HiGHS `HFactor::buildKernel`: threshold Markowitz on the kernel, searching
    /// columns and rows by count through the linked lists. Returns the rank deficiency.
    fn build_kernel(&mut self, basic_index: &[i32]) -> i32 {
        let mut fake_search = 0.0f64;
        let mut fake_fill = 0.0f64;
        let mut fake_eliminate = 0.0f64;
        let num_row = self.num_row;
        let num_basic = self.num_basic;

        loop {
            let nwork_before = self.nwork;
            self.nwork -= 1;
            if nwork_before <= 0 {
                break;
            }
            let nwork = self.nwork;

            // 1. Search for the pivot.
            let mut j_col_pivot: i32 = -1;
            let mut i_row_pivot: i32 = -1;
            let search_limit = nwork.min(8);
            let mut search_count = 0;
            let merit_limit = 1.0 * num_basic as f64 * num_row as f64;
            let mut merit_pivot = merit_limit;

            // 1.2 Local singletons.
            let mut found_pivot = false;
            if self.col_link_first[1] != -1 {
                j_col_pivot = self.col_link_first[1];
                i_row_pivot = self.mc_index[self.mc_start[j_col_pivot as usize] as usize];
                found_pivot = true;
            }
            if !found_pivot && self.row_link_first[1] != -1 {
                i_row_pivot = self.row_link_first[1];
                j_col_pivot = self.mr_index[self.mr_start[i_row_pivot as usize] as usize];
                found_pivot = true;
            }

            // 1.3 Major search loop.
            let max_count = num_row.max(num_basic);
            let mut count = 2;
            while !found_pivot && count <= max_count {
                if count <= num_row {
                    // 1.3.1 Columns.
                    let mut j = self.col_link_first[count as usize];
                    while j != -1 {
                        let ju = j as usize;
                        let min_pivot = self.mc_min_pivot[ju];
                        let start = self.mc_start[ju];
                        let end = start + self.mc_count_a[ju];
                        for k in start..end {
                            let k = k as usize;
                            if self.mc_value[k].abs() >= min_pivot {
                                let i = self.mc_index[k];
                                let row_count = self.mr_count[i as usize];
                                let merit_local = 1.0 * (count - 1) as f64 * (row_count - 1) as f64;
                                if merit_pivot > merit_local {
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (row_count < count);
                                }
                            }
                        }
                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }
                        fake_search += count as f64;
                        j = self.col_link_next[ju];
                    }
                }
                if count <= num_basic {
                    // 1.3.2 Rows.
                    let mut i = self.row_link_first[count as usize];
                    while i != -1 {
                        let iu = i as usize;
                        let start = self.mr_start[iu];
                        let end = start + self.mr_count[iu];
                        for k in start..end {
                            let j = self.mr_index[k as usize];
                            let column_count = self.mc_count_a[j as usize];
                            let merit_local = 1.0 * (count - 1) as f64 * (column_count - 1) as f64;
                            if merit_local < merit_pivot {
                                let mut ifind = self.mc_start[j as usize] as usize;
                                while self.mc_index[ifind] != i {
                                    ifind += 1;
                                }
                                if self.mc_value[ifind].abs() >= self.mc_min_pivot[j as usize] {
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (column_count <= count);
                                }
                            }
                        }
                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }
                        i = self.row_link_next[iu];
                    }
                    fake_search += count as f64;
                }
                count += 1;
            }

            // 1.4 Nothing found: singular.
            // HiGHS returns here without adding the kernel's synthetic ticks.
            if i_row_pivot < 0 {
                debug_assert!(j_col_pivot < 0);
                return nwork + 1;
            }

            // 2. Eliminate the other elements by the pivot.
            // 2.1 Delete the pivot.
            let pivot_multiplier = self.col_delete(j_col_pivot, i_row_pivot);
            self.row_delete(j_col_pivot, i_row_pivot);
            self.clink_del(j_col_pivot);
            self.rlink_del(i_row_pivot);
            if pivot_multiplier.abs() < self.pivot_tolerance {
                // Singular pivot: defer, since other valid pivots may exist.
                if self.mr_count[i_row_pivot as usize] == 0 {
                    self.clink_add(j_col_pivot, self.mc_count_a[j_col_pivot as usize]);
                } else {
                    self.zero_col(j_col_pivot);
                    self.rlink_add(i_row_pivot, self.mr_count[i_row_pivot as usize]);
                }
                self.nwork += 1;
                continue;
            }
            let jp = j_col_pivot as usize;
            self.permute[jp] = i_row_pivot;
            debug_assert_eq!(self.mc_var[jp], basic_index[jp]);
            self.refactor_info.pivot_row.push(i_row_pivot);
            self.refactor_info.pivot_var.push(basic_index[jp]);
            self.refactor_info.pivot_type.push(PivotType::Markowitz);

            // 2.2 Store the active pivot column to L.
            let start_a = self.mc_start[jp];
            let end_a = start_a + self.mc_count_a[jp];
            let mut mwz_column_count: usize = 0;
            for k in start_a..end_a {
                let k = k as usize;
                let i_row = self.mc_index[k];
                let value = self.mc_value[k] / pivot_multiplier;
                self.mwz_column_index[mwz_column_count] = i_row;
                mwz_column_count += 1;
                self.mwz_column_array[i_row as usize] = value;
                self.mwz_column_mark[i_row as usize] = 1;
                self.l_index.push(i_row);
                self.l_value.push(value);
                self.mr_count_before[i_row as usize] = self.mr_count[i_row as usize];
                self.row_delete(j_col_pivot, i_row);
            }
            self.l_start.push(self.l_index.len() as i32);
            fake_fill += 2.0 * self.mc_count_a[jp] as f64;

            // 2.3 Store the inactive pivot column to U.
            let end_n = start_a + self.mc_space[jp];
            let start_n = end_n - self.mc_count_n[jp];
            for i in start_n..end_n {
                self.u_index.push(self.mc_index[i as usize]);
                self.u_value.push(self.mc_value[i as usize]);
            }
            self.u_pivot_index.push(i_row_pivot);
            self.u_pivot_value.push(pivot_multiplier);
            self.u_start.push(self.u_index.len() as i32);
            fake_fill += (end_n - start_n) as f64;

            // 2.4 Loop over the pivot row to eliminate the other columns.
            let row_start = self.mr_start[i_row_pivot as usize];
            let row_end = row_start + self.mr_count[i_row_pivot as usize];
            for row_k in row_start..row_end {
                // 2.4.1 This column.
                let i_col = self.mr_index[row_k as usize];
                let ic = i_col as usize;
                let my_count = self.mc_count_a[ic];
                let my_start = self.mc_start[ic];
                let my_end = my_start + my_count - 1;
                let my_pivot = self.col_delete(i_col, i_row_pivot);
                self.col_store_n(i_col, i_row_pivot, my_pivot);

                // 2.4.2 Eliminate on the overlapping part.
                let mut n_fillin = mwz_column_count as i32;
                let mut n_cancel = 0;
                for my_k in my_start..my_end {
                    let mk = my_k as usize;
                    let i_row = self.mc_index[mk] as usize;
                    let mut value = self.mc_value[mk];
                    if self.mwz_column_mark[i_row] != 0 {
                        self.mwz_column_mark[i_row] = 0;
                        n_fillin -= 1;
                        value -= my_pivot * self.mwz_column_array[i_row];
                        if value.abs() < HIGHS_TINY {
                            value = 0.0;
                            n_cancel += 1;
                        }
                        self.mc_value[mk] = value;
                    }
                }
                fake_eliminate += mwz_column_count as f64;
                fake_eliminate += n_fillin as f64 * 2.0;

                // 2.4.3 Remove cancellation gaps.
                if n_cancel > 0 {
                    let mut new_end = my_start;
                    for my_k in my_start..my_end {
                        let mk = my_k as usize;
                        if self.mc_value[mk] != 0.0 {
                            self.mc_index[new_end as usize] = self.mc_index[mk];
                            self.mc_value[new_end as usize] = self.mc_value[mk];
                            new_end += 1;
                        } else {
                            let r = self.mc_index[mk];
                            self.row_delete(i_col, r);
                        }
                    }
                    self.mc_count_a[ic] = new_end - my_start;
                }

                // 2.4.4 Insert fill-in.
                if n_fillin > 0 {
                    // 2.4.4.1 Check the column's space.
                    if self.mc_count_a[ic] + self.mc_count_n[ic] + n_fillin > self.mc_space[ic] {
                        let p1 = self.mc_start[ic] as usize;
                        let p2 = p1 + self.mc_count_a[ic] as usize;
                        let p3 = p1 + (self.mc_space[ic] - self.mc_count_n[ic]) as usize;
                        let p4 = p1 + self.mc_space[ic] as usize;
                        self.mc_space[ic] += self.mc_space[ic].max(n_fillin);
                        let p5 = self.mc_index.len();
                        self.mc_start[ic] = p5 as i32;
                        let p7 = p5 + (self.mc_space[ic] - self.mc_count_n[ic]) as usize;
                        let new_len = p5 + self.mc_space[ic] as usize;
                        self.mc_index.resize(new_len, 0);
                        self.mc_value.resize(new_len, 0.0);
                        self.mc_index.copy_within(p1..p2, p5);
                        self.mc_value.copy_within(p1..p2, p5);
                        self.mc_index.copy_within(p3..p4, p7);
                        self.mc_value.copy_within(p3..p4, p7);
                    }
                    // 2.4.4.2 Fill into the column copy.
                    for i in 0..mwz_column_count {
                        let i_row = self.mwz_column_index[i];
                        if self.mwz_column_mark[i_row as usize] != 0 {
                            let v = -my_pivot * self.mwz_column_array[i_row as usize];
                            self.col_insert(i_col, i_row, v);
                        }
                    }
                    // 2.4.4.3 Fill into the row copy.
                    for i in 0..mwz_column_count {
                        let i_row = self.mwz_column_index[i];
                        let ir = i_row as usize;
                        if self.mwz_column_mark[ir] != 0 {
                            if self.mr_count[ir] == self.mr_space[ir] {
                                let p1 = self.mr_start[ir] as usize;
                                let p2 = p1 + self.mr_count[ir] as usize;
                                let p3 = self.mr_index.len();
                                self.mr_start[ir] = p3 as i32;
                                self.mr_space[ir] *= 2;
                                self.mr_index.resize(p3 + self.mr_space[ir] as usize, 0);
                                self.mr_index.copy_within(p1..p2, p3);
                            }
                            self.row_insert(i_col, i_row);
                        }
                    }
                }

                // 2.4.5 Reset the pivot column mark.
                for i in 0..mwz_column_count {
                    let r = self.mwz_column_index[i] as usize;
                    self.mwz_column_mark[r] = 1;
                }

                // 2.4.6 Fix the max value and the link list.
                self.col_fix_max(i_col);
                if my_count != self.mc_count_a[ic] {
                    self.clink_del(i_col);
                    self.clink_add(i_col, self.mc_count_a[ic]);
                }
            }

            // 2.5 Clear the pivot column buffer.
            for i in 0..mwz_column_count {
                let r = self.mwz_column_index[i] as usize;
                self.mwz_column_mark[r] = 0;
            }

            // 2.6 Correct the row links of the remaining active part.
            for i in start_a..end_a {
                let i_row = self.mc_index[i as usize];
                let ir = i_row as usize;
                if self.mr_count_before[ir] != self.mr_count[ir] {
                    self.rlink_del(i_row);
                    self.rlink_add(i_row, self.mr_count[ir]);
                }
            }
        }
        self.build_synthetic_tick += fake_search * 20.0 + fake_fill * 160.0 + fake_eliminate * 80.0;
        0
    }

    /// HiGHS `HFactor::buildHandleRankDeficiency`: pair each unpivoted column with a row
    /// left without a pivot and give it a unit pivot there.
    // Index loops over parallel arrays, kept as HiGHS writes them so the translation
    // can be checked line by line.
    #[allow(clippy::needless_range_loop)]
    fn build_handle_rank_deficiency(&mut self, basic_index: &[i32]) {
        let num_row = self.num_row;
        let num_basic = self.num_basic;
        if num_basic < num_row {
            self.rank_deficiency += num_row - num_basic;
        }
        let rd = self.rank_deficiency as usize;
        self.row_with_no_pivot.clear();
        self.row_with_no_pivot.resize(rd, 0);
        self.col_with_no_pivot.clear();
        self.col_with_no_pivot.resize(rd, 0);
        let mut lc_rank_deficiency = 0usize;
        if num_basic < num_row {
            self.iwork.resize(num_row as usize, 0);
        } else if num_basic > num_row {
            self.iwork.resize(num_basic as usize, 0);
        }
        for i in 0..num_row as usize {
            self.iwork[i] = -1;
        }
        for i in 0..num_basic as usize {
            let perm_i = self.permute[i];
            if perm_i >= 0 {
                self.iwork[perm_i as usize] = basic_index[i];
            } else {
                self.col_with_no_pivot[lc_rank_deficiency] = i as i32;
                lc_rank_deficiency += 1;
            }
        }
        if num_basic < num_row {
            self.permute.resize(num_row as usize, 0);
            for i in num_basic..num_row {
                self.col_with_no_pivot[lc_rank_deficiency] = i;
                lc_rank_deficiency += 1;
                self.permute[i as usize] = -1;
            }
        }
        debug_assert_eq!(lc_rank_deficiency, rd);
        lc_rank_deficiency = 0;
        for i in 0..num_row as usize {
            if self.iwork[i] < 0 {
                self.row_with_no_pivot[lc_rank_deficiency] = i as i32;
                self.iwork[i] = -(lc_rank_deficiency as i32 + 1);
                lc_rank_deficiency += 1;
            }
        }
        if num_row < num_basic {
            for i in num_row..num_basic {
                self.row_with_no_pivot[lc_rank_deficiency] = i;
                self.iwork[i as usize] = -(lc_rank_deficiency as i32 + 1);
                lc_rank_deficiency += 1;
            }
        }
        debug_assert_eq!(lc_rank_deficiency, rd);
        let row_rank_deficiency = self.rank_deficiency - (num_basic - num_row).max(0);
        for k in 0..rd {
            let i_row = self.row_with_no_pivot[k];
            let i_col = self.col_with_no_pivot[k];
            debug_assert_eq!(self.permute[i_col as usize], -1);
            self.permute[i_col as usize] = i_row;
            if (k as i32) < row_rank_deficiency {
                self.l_start.push(self.l_index.len() as i32);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as i32);
            }
        }
    }

    /// HiGHS `HFactor::buildMarkSingC`: replace each unpivoted basic variable by the
    /// logical of the row it was paired with.
    fn build_mark_sing_c(&mut self, basic_index: &mut [i32]) {
        let rd = self.rank_deficiency as usize;
        self.var_with_no_pivot.clear();
        self.var_with_no_pivot.resize(rd, 0);
        for k in 0..rd {
            let asm_row = self.row_with_no_pivot[k];
            let asm_col = self.col_with_no_pivot[k];
            self.iwork[asm_row as usize] = -(asm_col + 1);
            if asm_col < self.num_basic {
                self.var_with_no_pivot[k] = basic_index[asm_col as usize];
                basic_index[asm_col as usize] = self.num_col + asm_row;
            } else if self.num_basic < self.num_row {
                self.var_with_no_pivot[k] = -1;
            }
        }
    }

    /// HiGHS `HFactor::buildFinish`: lookup tables, the row-wise copies of `L` and `U`
    /// (with `UR_STUFF_SIZE_FT` slack per `U` row for the Forrest-Tomlin update), the
    /// re-factor merit, an empty update buffer, and `basic_index` in pivot order.
    fn build_finish(&mut self, basic_index: &mut [i32]) {
        let nr = self.num_row as usize;
        for i in 0..nr {
            self.u_pivot_lookup[self.u_pivot_index[i] as usize] = i as i32;
        }
        self.l_pivot_index.clone_from(&self.u_pivot_index);
        self.l_pivot_lookup.clone_from(&self.u_pivot_lookup);

        // LR space and pointers.
        let lcount_x = self.l_index.len();
        self.lr_index.clear();
        self.lr_index.resize(lcount_x, 0);
        self.lr_value.clear();
        self.lr_value.resize(lcount_x, 0.0);
        self.iwork.clear();
        self.iwork.resize(nr, 0);
        for k in 0..lcount_x {
            self.iwork[self.l_pivot_lookup[self.l_index[k] as usize] as usize] += 1;
        }
        self.lr_start.clear();
        self.lr_start.resize(nr + 1, 0);
        for i in 1..=nr {
            self.lr_start[i] = self.lr_start[i - 1] + self.iwork[i - 1];
        }
        // LR elements.
        self.iwork.clear();
        self.iwork.extend_from_slice(&self.lr_start[..nr]);
        for i in 0..nr {
            let index = self.l_pivot_index[i];
            for k in self.l_start[i]..self.l_start[i + 1] {
                let k = k as usize;
                let i_row = self.l_pivot_lookup[self.l_index[k] as usize] as usize;
                let i_put = self.iwork[i_row] as usize;
                self.iwork[i_row] += 1;
                self.lr_index[i_put] = index;
                self.lr_value[i_put] = self.l_value[k];
            }
        }

        // U pointers.
        self.u_start.push(0);
        self.u_last_p.clear();
        self.u_last_p.extend_from_slice(&self.u_start[1..nr + 1]);
        self.u_start.truncate(nr);

        // UR space and pointers (`ur_lastp` is scratch here).
        let u_count_x = self.u_index.len();
        let ur_count_size = u_count_x + (UR_STUFF_SIZE_FT as usize) * nr;
        self.ur_index.clear();
        self.ur_index.resize(ur_count_size, 0);
        self.ur_value.clear();
        self.ur_value.resize(ur_count_size, 0.0);
        self.ur_start.clear();
        self.ur_start.resize(nr + 1, 0);
        self.ur_lastp.clear();
        self.ur_lastp.resize(nr, 0);
        self.ur_space.clear();
        self.ur_space.resize(nr, UR_STUFF_SIZE_FT);
        for k in 0..u_count_x {
            self.ur_lastp[self.u_pivot_lookup[self.u_index[k] as usize] as usize] += 1;
        }
        for i in 1..=nr {
            self.ur_start[i] = self.ur_start[i - 1] + self.ur_lastp[i - 1] + UR_STUFF_SIZE_FT;
        }
        self.ur_start.truncate(nr);
        // UR elements (`ur_lastp` initialised here).
        self.ur_lastp.clone_from(&self.ur_start);
        for i in 0..nr {
            let index = self.u_pivot_index[i];
            for k in self.u_start[i]..self.u_last_p[i] {
                let k = k as usize;
                let i_row = self.u_pivot_lookup[self.u_index[k] as usize] as usize;
                let i_put = self.ur_lastp[i_row] as usize;
                self.ur_lastp[i_row] += 1;
                self.ur_index[i_put] = index;
                self.ur_value[i_put] = self.u_value[k];
            }
        }

        // Re-factor merit (HiGHS assigns a double to an int: truncation).
        self.u_merit_x = (self.num_row as f64 + (lcount_x + u_count_x) as f64 * 1.5) as i32;
        self.u_total_x = u_count_x as i32;

        // Clear the update buffer.
        self.pf_pivot_value.clear();
        self.pf_pivot_index.clear();
        self.pf_start.clear();
        self.pf_start.push(0);
        self.pf_index.clear();
        self.pf_value.clear();

        // Permute the basic variables into pivot order.
        let nb = self.num_basic as usize;
        self.iwork.clear();
        self.iwork.extend_from_slice(&basic_index[..nb]);
        for i in 0..nb {
            basic_index[self.permute[i] as usize] = self.iwork[i];
        }
        self.build_synthetic_tick += nr as f64 * 80.0 + (lcount_x + u_count_x) as f64 * 60.0;
    }

    /// HiGHS `HFactor::zeroCol`.
    fn zero_col(&mut self, j_col: i32) {
        let jc = j_col as usize;
        let a_start = self.mc_start[jc];
        let a_end = a_start + self.mc_count_a[jc];
        for i_el in a_start..a_end {
            let i_row = self.mc_index[i_el as usize];
            self.row_delete(j_col, i_row);
            self.rlink_del(i_row);
            self.rlink_add(i_row, self.mr_count[i_row as usize]);
        }
        self.clink_del(j_col);
        self.mc_count_a[jc] = 0;
        self.mc_count_n[jc] = 0;
    }

    // ---- HFactor.h inline helpers ---------------------------------------------------

    #[inline]
    fn col_insert(&mut self, i_col: i32, i_row: i32, value: f64) {
        let ic = i_col as usize;
        let iput = (self.mc_start[ic] + self.mc_count_a[ic]) as usize;
        self.mc_count_a[ic] += 1;
        self.mc_index[iput] = i_row;
        self.mc_value[iput] = value;
    }

    #[inline]
    fn col_store_n(&mut self, i_col: i32, i_row: i32, value: f64) {
        let ic = i_col as usize;
        self.mc_count_n[ic] += 1;
        let iput = (self.mc_start[ic] + self.mc_space[ic] - self.mc_count_n[ic]) as usize;
        self.mc_index[iput] = i_row;
        self.mc_value[iput] = value;
    }

    #[inline]
    fn col_fix_max(&mut self, i_col: i32) {
        let ic = i_col as usize;
        let mut max_value = 0.0f64;
        let s = self.mc_start[ic] as usize;
        let e = s + self.mc_count_a[ic] as usize;
        for x in &self.mc_value[s..e] {
            // std::max(max_value, fabs(v)): returns the first argument on ties/NaN.
            let v = x.abs();
            if max_value < v {
                max_value = v;
            }
        }
        self.mc_min_pivot[ic] = max_value * self.pivot_threshold;
    }

    #[inline]
    fn col_delete(&mut self, i_col: i32, i_row: i32) -> f64 {
        let ic = i_col as usize;
        let mut idel = self.mc_start[ic] as usize;
        self.mc_count_a[ic] -= 1;
        let imov = idel + self.mc_count_a[ic] as usize;
        while self.mc_index[idel] != i_row {
            idel += 1;
        }
        let pivot_multiplier = self.mc_value[idel];
        self.mc_index[idel] = self.mc_index[imov];
        self.mc_value[idel] = self.mc_value[imov];
        pivot_multiplier
    }

    #[inline]
    fn row_insert(&mut self, i_col: i32, i_row: i32) {
        let ir = i_row as usize;
        let iput = (self.mr_start[ir] + self.mr_count[ir]) as usize;
        self.mr_count[ir] += 1;
        self.mr_index[iput] = i_col;
    }

    #[inline]
    fn row_delete(&mut self, i_col: i32, i_row: i32) {
        let ir = i_row as usize;
        let mut idel = self.mr_start[ir] as usize;
        self.mr_count[ir] -= 1;
        let imov = idel + self.mr_count[ir] as usize;
        while self.mr_index[idel] != i_col {
            idel += 1;
        }
        self.mr_index[idel] = self.mr_index[imov];
    }

    #[inline]
    fn clink_add(&mut self, index: i32, count: i32) {
        let mover = self.col_link_first[count as usize];
        self.col_link_last[index as usize] = -2 - count;
        self.col_link_next[index as usize] = mover;
        self.col_link_first[count as usize] = index;
        if mover >= 0 {
            self.col_link_last[mover as usize] = index;
        }
    }

    #[inline]
    fn clink_del(&mut self, index: i32) {
        let xlast = self.col_link_last[index as usize];
        let xnext = self.col_link_next[index as usize];
        if xlast >= 0 {
            self.col_link_next[xlast as usize] = xnext;
        } else {
            self.col_link_first[(-xlast - 2) as usize] = xnext;
        }
        if xnext >= 0 {
            self.col_link_last[xnext as usize] = xlast;
        }
    }

    #[inline]
    fn rlink_add(&mut self, index: i32, count: i32) {
        let mover = self.row_link_first[count as usize];
        self.row_link_last[index as usize] = -2 - count;
        self.row_link_next[index as usize] = mover;
        self.row_link_first[count as usize] = index;
        if mover >= 0 {
            self.row_link_last[mover as usize] = index;
        }
    }

    #[inline]
    fn rlink_del(&mut self, index: i32) {
        let xlast = self.row_link_last[index as usize];
        let xnext = self.row_link_next[index as usize];
        if xlast >= 0 {
            self.row_link_next[xlast as usize] = xnext;
        } else {
            self.row_link_first[(-xlast - 2) as usize] = xnext;
        }
        if xnext >= 0 {
            self.row_link_last[xnext as usize] = xlast;
        }
    }
}
