//! Basis factorization behind the revised simplex.
//!
//! The simplex only needs four operations on the current basis matrix `B`
//! (the `m × m` submatrix of basic columns): factorize it, solve `B x = rhs`
//! (`ftran`), solve `Bᵀ y = rhs` (`btran`), and replace one basic column with a
//! product-form update after a pivot. [`LinearSolver`] abstracts these so the
//! simplex is independent of the backend.
//!
//! - [`FeralLU`] — the production backend, wrapping [`feral`]'s sparse
//!   unsymmetric LU (`PLUQ` with `ftran`/`btran` and simplex-style product-form
//!   column updates). This is what makes warm re-solves cheap.
//! - [`DenseLU`] — a dependency-light oracle/fallback built on the crate's
//!   existing dense Gaussian elimination ([`crate::lp::gomory::solve_dense`]);
//!   it refactorizes on every solve, so it is for bring-up, tiny bases, and
//!   cross-checking `FeralLU` in tests — not performance.

use super::refine::residual_matvec_dd_sparse;
use super::sparse::SparseCols;
use feral::{
    should_use_dense_lu, DenseLu, GeneralMatrix, LuParams, LuPivoting, LuSingularAction,
    RefactorCause, SparseColMatrix, SparseLu, SparseLuSymbolic,
};

/// Error from a basis factorization/solve.
#[derive(Debug, Clone)]
pub enum LinError {
    /// The basis is singular (or numerically so).
    Singular,
    /// No factorization has been computed yet.
    NotFactorized,
    /// Backend error (message).
    Backend(String),
}

/// Operations the revised simplex needs from a basis factorization of `B`.
pub trait LinearSolver {
    /// Factorize the `m × m` basis whose columns are `cols[0..m]` (each an
    /// `m`-vector of that basic column's dense entries).
    fn factorize(&mut self, m: usize, cols: &[Vec<f64>]) -> Result<(), LinError>;

    /// Factorize the `m × m` basis from its **sparse** columns: `cols[slot]` lists
    /// the `(row, value)` nonzeros of basis slot `slot` (`0..m`). This avoids
    /// materializing the dense `m × m` basis (the O(m²) column build + nnz scan +
    /// dense→sparse conversion that dominated refactorization of row-heavy
    /// lifted-McCormick bases — see feral#87 / discopt#229/#268). The matrix built
    /// here is exactly the one [`factorize`](Self::factorize) would build from the
    /// same columns, so the factorization — and every downstream pivot — is
    /// bit-identical.
    ///
    /// The default scatters to dense and delegates to [`factorize`](Self::factorize)
    /// so backends without a native sparse path keep working; [`FeralLU`] overrides
    /// it to build feral's sparse matrix from the sparse columns directly.
    fn factorize_sparse(&mut self, m: usize, cols: &[Vec<(usize, f64)>]) -> Result<(), LinError> {
        // #2695: a repeated row within a column is SUMMED (`+=`), the one rule
        // `SparseCols::from_csc` applies; a column without repeats is unchanged.
        let mut dense = vec![vec![0.0; m]; m];
        for (slot, col) in cols.iter().enumerate() {
            for &(row, v) in col {
                dense[slot][row] += v;
            }
        }
        self.factorize(m, &dense)
    }
    /// Solve `B x = rhs` in place.
    fn ftran(&mut self, rhs: &mut [f64]) -> Result<(), LinError>;
    /// Solve `Bᵀ y = rhs` in place.
    fn btran(&mut self, rhs: &mut [f64]) -> Result<(), LinError>;
    /// Replace the basic column in slot `leaving_slot` with `entering_col`
    /// (product-form update; the caller refactorizes when updates accumulate).
    fn update(&mut self, leaving_slot: usize, entering_col: &[f64]) -> Result<(), LinError>;

    /// Solve `B x = rhs` in place, with iterative refinement when the backend
    /// supports it and it is enabled. The default is a plain [`ftran`](Self::ftran)
    /// — refinement is opt-in and backend-specific (see [`FeralLU::with_refine_steps`]),
    /// so a backend that does not implement it (or has it disabled) degrades to the
    /// unrefined solve with no behavior change.
    fn ftran_refined(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        self.ftran(rhs)
    }

    /// Solve `Bᵀ y = rhs` in place, with iterative refinement when available
    /// (see [`ftran_refined`](Self::ftran_refined)). Defaults to plain
    /// [`btran`](Self::btran).
    fn btran_refined(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        self.btran(rhs)
    }

    /// Solve `B X = RHS` for several right-hand sides at once, each `rhs[k]` an
    /// `m`-vector solved in place. The point is to reuse the single existing
    /// factorization across all `k` solves (sensitivity / strong-branching probes
    /// / multi-rhs LPs) instead of refactorizing per system. The default loops
    /// over [`ftran`](Self::ftran); a backend with a true matrix solve may
    /// override. On the first failing column it stops and returns the error
    /// (later columns are left untouched).
    fn ftran_multi(&mut self, rhs: &mut [&mut [f64]]) -> Result<(), LinError> {
        for col in rhs.iter_mut() {
            self.ftran(col)?;
        }
        Ok(())
    }

    /// Solve `Bᵀ Y = RHS` for several right-hand sides at once (see
    /// [`ftran_multi`](Self::ftran_multi)).
    fn btran_multi(&mut self, rhs: &mut [&mut [f64]]) -> Result<(), LinError> {
        for col in rhs.iter_mut() {
            self.btran(col)?;
        }
        Ok(())
    }
}

/// Production backend: feral's unsymmetric LU, routed dense-or-sparse per basis.
///
/// B&B node bases are small and often dense (design / balance / big-M rows).
/// feral's *dense* LU factorizes in O(m³) with tiny constants and **no**
/// symbolic-analysis phase, while the sparse path re-runs
/// `SparseLuSymbolic::analyze` on every refactorization — measured at
/// ~440 µs/iteration (≈100× too slow) on a ~130-row dense basis, with healthy
/// iteration counts (so the cost was the LU, not pricing/degeneracy). We
/// therefore route small bases (and feral-judged dense ones) to `DenseLu`, and
/// leave genuinely large/sparse bases on `SparseLu`.
///
/// `Clone` duplicates the factorization itself (both feral LUs are `Clone`), so
/// a prepared basis factorization can be cloned and re-optimized from several
/// times — the dual warm-start reuses one factorization across a node's
/// strong-branching probes instead of refactorizing the identical basis per probe.
#[derive(Debug, Clone)]
enum Factored {
    // Both boxed: feral v0.11.2 grew `SparseLu` to ~736 B (vs `DenseLu` ~424 B),
    // so an unboxed enum trips clippy's `large_enum_variant` on the size gap (and
    // reserves the larger size for every `Factored`). Boxing both keeps the enum
    // to two pointers; method calls in ftran/btran/update auto-deref through the
    // boxes, so only the construction sites add `Box::new`.
    Sparse(Box<SparseLu>),
    Dense(Box<DenseLu>),
    /// discopt's port of HiGHS's `HFactor` (`DISCOPT_LU_ENGINE=hfactor`).
    HFactor(Box<super::hfactor_lu::HFactorLu>),
}

thread_local! {
    /// Set while a failure-triggered feral retry runs (`with_hfactor_suppressed`).
    static HFACTOR_SUPPRESSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether factorizations on this thread go through the `HFactor` port now: the engine
/// is selected and no feral retry is running.
pub(crate) fn hfactor_active() -> bool {
    hfactor_engine_enabled() && !HFACTOR_SUPPRESSED.get()
}

/// Keep this thread's factorizations on feral from now on (tests whose measured
/// trajectory or counts belong to feral; each test runs on its own thread).
#[cfg(test)]
pub(crate) fn pin_feral_for_this_thread() {
    HFACTOR_SUPPRESSED.set(true);
}

/// Run `f` with every factorization on this thread on feral (restoring the outer
/// state): the failure-triggered retry of an `HFactor`-route solve
/// (`primal::engine_retry`).
pub(crate) fn with_hfactor_suppressed<T>(f: impl FnOnce() -> T) -> T {
    let outer = HFACTOR_SUPPRESSED.replace(true);
    let out = f();
    HFACTOR_SUPPRESSED.set(outer);
    out
}

/// `DISCOPT_LU_ENGINE`: which factorization the simplex's `FeralLU` builds. Unset, empty
/// or `hfactor` (the default since 2026-12-02): discopt's port of HiGHS 1.15.1's `HFactor`
/// (`crate::lp::hfactor`, bit-exact against HiGHS on its replays), for every
/// factorization that is not in numeric-focus or singular-perturb mode (those stay on
/// feral), with HiGHS's numerical-trouble check before each pivot and a
/// failure-triggered retry on feral (`primal::engine_retry`). `feral`: feral's
/// sparse/dense LU everywhere, the opt-out (kept so the default can be A/B'd).
/// Garbage is refused.
///
/// Graduated on the §5 panels (cert-clean on the MIPLIB population and the MINLP
/// corpus, positive on MILP). The last blocker, `test_sign_envelope[equality_at_jump]`
/// (feasible set the single point `x = 0`, which the `HFactor` route's split points
/// missed by rounding), was a candidate-generation gap closed by trying the simplest
/// point of a tight box (`solver._simplest_in_box`). Measurements on the
/// `DISCOPT_LU_ENGINE` row of `docs/dev/flag-retirement-audit.md`.
pub(crate) fn hfactor_engine_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DISCOPT_LU_ENGINE") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "hfactor" => true,
            "feral" => false,
            other => panic!("DISCOPT_LU_ENGINE={other:?} is not recognized (feral|hfactor)"),
        },
    })
}

#[cfg(test)]
thread_local! {
    static PIVOTING_PINNED: std::cell::Cell<Option<LuPivoting>> =
        const { std::cell::Cell::new(None) };
}

/// Factor this thread's sparse feral LUs under `rule` from now on, whatever
/// `DISCOPT_LU_PIVOTING` says: for tests that need one rule, either because their
/// fixture pins a simplex path (a pivot count, an unstable pivot) measured on it or
/// because they test that rule. Each test runs on its own thread, so this does not
/// leak.
#[cfg(test)]
pub(crate) fn pin_pivoting_for_this_thread(rule: LuPivoting) {
    PIVOTING_PINNED.set(Some(rule));
}

/// `DISCOPT_LU_PIVOTING`: the pivoting rule of feral's sparse LU in [`FeralLU`] (#2708).
/// Unset, empty or `suhl` (the default since #2708): `LuPivoting::MarkowitzSuhl` (feral
/// 0.27, jkitchin/feral#232), threshold Markowitz organised as Suhl and Suhl (1990) do
/// for LP bases (singletons peeled by counts, the kernel searched through count lists),
/// the INVERT organisation of HiGHS's `HFactor`. Same threshold, search budget, zero
/// tolerance and singular handling as `Markowitz`, a different pivot order.
/// `markowitz`: feral's `LuPivoting::Markowitz` (pivot order held bit-identical to feral
/// 0.22), the previous default, kept as the opt-out so the default can be A/B'd.
/// Garbage is refused.
///
/// Graduated on the CLAUDE.md §5 panels (2026-12-20; row in
/// `docs/dev/flag-retirement-audit.md`): in-repo MINLP corpus, 74 instances, 20 s, on
/// the default engine and under `DISCOPT_LU_ENGINE=feral`: 0 problems, certified 59 = 59
/// and 58 = 58, geomean wall 0.99x and 0.93x; 47 MIPLIB LP relaxations: every verdict
/// and objective equal, LU numeric time 1.63x lower. The first measurement found a
/// false `Optimal` on the nous1 node LP under this rule; its cause was the dual's
/// optimal exit certifying from a flagged factor whose fresh refactor was refused
/// (fixed there, `flagged_factor_without_fresh_refactor_is_not_certified_2708`), not
/// this rule.
///
/// This governs only factorizations that run on feral: the numeric-focus and
/// singular-perturb modes, and every basis under `DISCOPT_LU_ENGINE=feral` (on the
/// default engine, 19 of the 74 corpus instances reach a feral factor). The
/// `engine_retry` fallback keeps `Markowitz` (see [`sparse_pivoting`]). Both rules
/// feed `refactor_markowitz`, so the in-place refactor and the `natural` symbolic
/// placeholder apply to either.
pub(crate) fn lu_pivoting() -> LuPivoting {
    #[cfg(test)]
    if let Some(p) = PIVOTING_PINNED.get() {
        return p;
    }
    static P: std::sync::OnceLock<LuPivoting> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("DISCOPT_LU_PIVOTING") {
        Err(_) => LuPivoting::MarkowitzSuhl,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "suhl" => LuPivoting::MarkowitzSuhl,
            "markowitz" => LuPivoting::Markowitz,
            other => panic!("DISCOPT_LU_PIVOTING={other:?} is not recognized (suhl|markowitz)"),
        },
    })
}

/// The sparse pivoting rule of the factorization being built on this thread:
/// [`lu_pivoting`], except inside the `HFactor` route's failure-triggered feral retry
/// (`primal::engine_retry`, on the default engine), which keeps `Markowitz`.
///
/// That retry exists because the two factorizations take different pivot paths, and a
/// few ill-conditioned LPs refused on one decide on the other. `MarkowitzSuhl` is
/// `HFactor`'s own INVERT organisation, so a retry under it repeats much of the path
/// that just failed. Measured on the #2142 cstr big-M warm node LPs
/// (`test_2142_cstr_node_lps`, with #2705's refactorization clock): retry under
/// `MarkowitzSuhl` 8 of 12 decided (51 retries, 3 rescues), under `Markowitz` 10 of 12
/// (34 retries, 5 rescues), every other factorization under `MarkowitzSuhl` in both.
/// Under `DISCOPT_LU_ENGINE=feral` there is no retry and [`lu_pivoting`] applies
/// everywhere; a test's [`pin_pivoting_for_this_thread`] wins over both.
fn sparse_pivoting() -> LuPivoting {
    #[cfg(test)]
    if let Some(p) = PIVOTING_PINNED.get() {
        return p;
    }
    if hfactor_engine_enabled() && HFACTOR_SUPPRESSED.get() {
        return LuPivoting::Markowitz;
    }
    lu_pivoting()
}

/// Force-dense cutoff: at or below this `m`, a dense LU is always at least as
/// fast as sparse (the O(m³) factor is cheap and there is no symbolic phase),
/// regardless of density — so route there even when feral's density test, which
/// also gates on sparsity, would not. Above it we defer to feral's heuristic.
const FORCE_DENSE_M: usize = 256;

/// Tiny-basis cutoff (mirrors feral's `M_TINY`): at or below this `m` a dense LU
/// always wins and the density-aware route never diverts to sparse.
const M_TINY: usize = 16;

/// Choose the dense vs sparse LU route for an `m`×`m` basis with `nnz` stored
/// entries — the discopt-side policy on top of feral's `should_use_dense_lu`.
///
/// **Default (OFF):** the historical policy — force dense for every `m ≤
/// FORCE_DENSE_M`, else defer to feral's `should_use_dense_lu` (which itself is
/// dense for `m ≤ 16`, dense if `m ≤ dense_threshold` and ≥ 25% dense, else
/// sparse). Byte-identical to prior behavior.
///
/// **Density-aware route (`DISCOPT_LU_DENSITY_ROUTE=1`):** for the band
/// `M_TINY < m ≤ FORCE_DENSE_M`, consult the *same* density gate feral uses
/// (`nnz·4 ≥ m·m`, i.e. ≥ 25% dense) instead of forcing dense. Sparse-but-large
/// bases (`nnz·4 < m·m`) then take feral's sparse LU. Motivation (#557): the
/// wide lifted-McCormick node bases land at `m ≈ 200–256` but are only ~4% dense;
/// forcing them dense pays an O(m³) refactor **and** triggers the dense FT
/// update's `TinyPivot` refactor-every-pivot storm, whereas the sparse LU factors
/// them ~13× faster and its FT update commits (measured on st_e36: a captured
/// m=225 4.4%-dense node LP goes 62 ms → 4.6 ms, `RefacFtTinyPivot` 201/solve →
/// ~0). Truly-dense small bases and `m ≤ M_TINY` still route dense (the density
/// gate keeps them there), so the ~440 µs/iter sparse-symbolic overhead the
/// dense cutoff was built to avoid is not paid on the bases that need dense.
/// Instrumentation (`DISCOPT_LU_DUMP_DIR`, off when unset): write every
/// `DISCOPT_LU_DUMP_EVERY`-th (default 100) basis handed to the sparse factor to
/// `<dir>/basis_<pid>_<k>.txt`, so a factorization benchmark can replay the exact
/// bases a solve factors (the LU-speed work against HiGHS's `HFactor`). Format:
/// a line `m`, then one line per basis slot: the column's entry count followed by
/// `row value` pairs, values in Rust's shortest round-trip form. A write error
/// panics: an instrument that silently fails to record is worse than none
/// (CLAUDE.md section 7).
fn maybe_dump_basis(m: usize, cols: &[Vec<(usize, f64)>]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;
    static DIR: OnceLock<Option<(String, usize)>> = OnceLock::new();
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    let Some((dir, every)) = DIR
        .get_or_init(|| {
            let dir = std::env::var("DISCOPT_LU_DUMP_DIR").ok()?;
            let every = std::env::var("DISCOPT_LU_DUMP_EVERY")
                .ok()
                .map(|v| {
                    v.parse::<usize>()
                        .expect("DISCOPT_LU_DUMP_EVERY must be a count")
                })
                .unwrap_or(100)
                .max(1);
            Some((dir, every))
        })
        .as_ref()
    else {
        return;
    };
    let k = SEEN.fetch_add(1, Ordering::Relaxed);
    if !k.is_multiple_of(*every) {
        return;
    }
    use std::fmt::Write as _;
    let mut out = String::new();
    writeln!(out, "{m}").unwrap();
    for col in cols {
        write!(out, "{}", col.len()).unwrap();
        for &(r, v) in col {
            write!(out, " {r} {v:?}").unwrap();
        }
        out.push('\n');
    }
    let path = format!("{dir}/basis_{}_{k:06}.txt", std::process::id());
    std::fs::write(&path, out).unwrap_or_else(|e| panic!("DISCOPT_LU_DUMP_DIR: {path}: {e}"));
}

fn want_dense_route(m: usize, nnz: usize, params: &LuParams) -> bool {
    route_dense_decision(m, nnz, params, density_route_enabled())
}

/// Pure routing decision (env flag passed in, so it is deterministically
/// testable). See [`want_dense_route`] for the policy rationale.
fn route_dense_decision(m: usize, nnz: usize, params: &LuParams, density_route: bool) -> bool {
    // Off: preserve the exact historical routing.
    if !density_route {
        return m <= FORCE_DENSE_M || should_use_dense_lu(m, nnz, params);
    }
    // Density-aware: tiny always dense; the (M_TINY, FORCE_DENSE_M] band defers to
    // the density gate; above FORCE_DENSE_M feral's heuristic decides (unchanged).
    if m <= M_TINY {
        return true;
    }
    if m <= FORCE_DENSE_M {
        // feral's exact density criterion: dense iff at least a quarter dense.
        // Saturating so a huge m can't overflow m·m / nnz·4.
        return nnz.saturating_mul(4) >= m.saturating_mul(m);
    }
    should_use_dense_lu(m, nnz, params)
}

/// Whether the `DISCOPT_LU_DENSITY_ROUTE` density-aware LU route (#557) is on
/// for new factorizations: the env flag is not explicitly disabled AND no
/// dense-retry suppression is in effect (#85 — a failed solve is re-run once
/// with the route suppressed; see [`with_density_route_suppressed`]).
///
/// Default ON. Graduated per T2.6 with 3 consecutive green held-out verdicts:
/// BR-3 #602 (verdict 1), FLAG-GRAD #612 (verdict 2), and the P0 SPATIAL-CERT
/// re-run (`docs/dev/p0-spatial-cert-2026-07-10.md`, verdict 3 — incorrect 0,
/// oracle-cross 0, cert-loss 0; the nvs22 loss that broke the first verdict-3
/// attempt was a spatial-driver certification-accounting bug, fixed there).
/// Set `DISCOPT_LU_DENSITY_ROUTE=0` to restore the historical dense-preferring
/// routing byte-identically.
fn density_route_enabled() -> bool {
    !route_suppressed()
        && std::env::var("DISCOPT_LU_DENSITY_ROUTE")
            .map(|v| v != "0")
            .unwrap_or(true)
}

std::thread_local! {
    /// #85 failure-triggered dense retry: while `true`, [`want_dense_route`]
    /// ignores the `DISCOPT_LU_DENSITY_ROUTE` flag and every factorization takes
    /// the historical dense-preferring policy. Set only for the duration of a
    /// retry re-solve (see `dense_retry_wanted` in `primal.rs`); thread-local
    /// because the parallel B&B feature solves independent node LPs on rayon
    /// workers.
    static DENSITY_ROUTE_SUPPRESSED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether the density-route suppression (a dense retry in progress) is active
/// on this thread.
fn route_suppressed() -> bool {
    DENSITY_ROUTE_SUPPRESSED.with(|s| s.get())
}

/// The `PerturbToEps` floor the #671 hardened factorization used: below
/// `zero_pivot_tol` (1e-13) so genuine small pivots are preserved, above 0 so
/// exactly-singular / sub-tolerance pivots are floored and the factorization
/// completes (the balance mapped by the `regularized_lu.rs` boundary experiment).
/// Test-only since #2211 retired the failure-triggered retry that used it.
#[cfg(test)]
pub(crate) const HARDENING_ABS_FLOOR: f64 = 1e-14;

/// A basis solver for a node solve: the plain `FeralLU::new()`. The single
/// construction helper the simplex uses, so a future factorization mode is
/// honored uniformly. (It built a hardened factor during the #671 retry, retired
/// by #2211.)
pub(crate) fn node_feral_lu() -> FeralLU {
    FeralLU::new()
}

/// #85: whether a *failed* LP solve may be retried on the dense route — true iff
/// the density route is currently active (so the failure may be
/// sparse-route-specific) and we are not already inside a retry (a retry that
/// fails again must fall through to the existing fallback chain, never recurse;
/// [`density_route_enabled`] is false under suppression, which provides exactly
/// that guarantee).
pub(crate) fn density_route_retry_available() -> bool {
    density_route_enabled()
}

/// Run `f` with the density-aware LU route suppressed: every factorization under
/// `f` takes the historical dense-preferring routing (the robust path the
/// default configuration uses). Restores the previous suppression state on exit,
/// including on unwind (guard-based), so a panicking solve cannot leave the
/// thread stuck in suppressed mode.
pub(crate) fn with_density_route_suppressed<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DENSITY_ROUTE_SUPPRESSED.with(|s| s.set(self.0));
        }
    }
    let _guard = Restore(DENSITY_ROUTE_SUPPRESSED.with(|s| s.replace(true)));
    f()
}

/// The retained basis matrix, kept **in sync** with every
/// [`update`](LinearSolver::update) so a refined solve or condition estimate can
/// form the residual `r = b − B·x` against the matrix the factor *currently*
/// represents — not the one it was originally factorized from. Only populated in
/// numeric-focus mode (`refine_steps > 0`); off by default it stays empty, so the
/// hot path pays no retention cost. The feral matrix is rebuilt lazily, only when
/// a refined solve is actually requested.
///
/// **Sparse columns, not dense ones (#2153).** `cols[slot]` lists the nonzeros of
/// basis slot `slot` as `(row, value)`, sorted by row with exact zeros dropped —
/// the canonical form [`canonical_sparse_columns`] produces, and exactly the
/// pattern `SparseColMatrix::from_dense_columns` would read off the dense column,
/// so every matrix rebuilt from it is the one the dense copy gave. The dense copy
/// cost `O(m²)` memory and time per numeric-focus factorization (and again per
/// refined solve, which rebuilt a sparse matrix by scanning it): measured on the
/// GDPlib `stranded_gas` LOA master (m = 22 501), one in-engine refined recovery
/// (`refined_basic_values` in the dual) took 13–21 s of a 2 s MILP budget, which
/// is the long mode of the #2153 time-limit overrun. An update's dense
/// `entering_col` is compressed in `O(m)`.
#[derive(Debug, Clone, Default)]
struct RetainedBasis {
    m: usize,
    cols: Vec<Vec<(usize, f64)>>,
}

impl RetainedBasis {
    /// The dense columns, for feral's dense LU route only (small `m`: that route
    /// is chosen by [`want_dense_route`] for bases where `O(m²)` is the factor's
    /// own size anyway).
    fn dense_columns(&self) -> Vec<Vec<f64>> {
        let mut d = vec![vec![0.0; self.m]; self.m];
        for (slot, col) in self.cols.iter().enumerate() {
            for &(row, v) in col {
                d[slot][row] = v;
            }
        }
        d
    }
}

/// The nonzeros of a dense column, in row order: the pattern
/// `SparseColMatrix::from_dense_columns` reads off it.
fn sparse_of_dense(col: &[f64]) -> Vec<(usize, f64)> {
    col.iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(i, &v)| (i, v))
        .collect()
}

/// Sparse columns in canonical form (#2153): each column's entries summed per row,
/// sorted by row, exact zeros dropped — what `SparseColMatrix::from_sparse_columns`
/// builds from the same input, so a matrix rebuilt from the result is the one the
/// factor was built from. `O(nnz)` with one `m`-length scratch vector.
pub(crate) fn canonical_sparse_columns(
    m: usize,
    cols: &[Vec<(usize, f64)>],
) -> Vec<Vec<(usize, f64)>> {
    let mut acc = vec![0.0_f64; m];
    let mut touched: Vec<usize> = Vec::new();
    cols.iter()
        .map(|col| {
            for &(r, v) in col {
                if acc[r] == 0.0 {
                    touched.push(r);
                }
                acc[r] += v;
            }
            touched.sort_unstable();
            touched.dedup();
            let out: Vec<(usize, f64)> = touched
                .iter()
                .filter(|&&r| acc[r] != 0.0)
                .map(|&r| (r, acc[r]))
                .collect();
            for &r in &touched {
                acc[r] = 0.0;
            }
            touched.clear();
            out
        })
        .collect()
}

/// A feral basis matrix in whichever form the current factor consumes.
enum BasisMat {
    Sparse(SparseColMatrix),
    Dense(GeneralMatrix),
}

/// Number of iterative-refinement steps used in numeric-focus mode. feral's own
/// refined solve caps at this many `r = b − B·x; B δ = r; x += δ` rounds and
/// early-exits once `‖r‖/‖b‖ < refine_tol`, so 2 is a cheap, effective default
/// (matches feral's internal refined-path default and the hand-rolled 3-round
/// loop the root Gomory solve already used).
const NUMERIC_FOCUS_REFINE_STEPS: usize = 2;

/// Basis factorization backend: feral's LU, dispatched dense-or-sparse per
/// basis at factorize time (see the [`Factored`] docs for the rationale).
#[derive(Default, Clone)]
pub struct FeralLU {
    lu: Option<Factored>,
    /// Iterative-refinement steps baked into the factor's [`LuParams`] at
    /// factorize time. `0` (default) → refinement is a no-op and no basis is
    /// retained, i.e. byte-for-byte the pre-numeric-focus behavior.
    refine_steps: usize,
    /// The in-sync basis, populated iff refinement or singular-perturb mode is on
    /// (see [`RetainedBasis`]).
    retained: Option<RetainedBasis>,
    /// Singular-pivot perturbation floor (issue #671 factorization hardening). When
    /// `Some(abs_floor)`, the factorization uses `LuSingularAction::PerturbToEps`
    /// so a near-singular basis (the hda-class ill-conditioned relaxations) yields
    /// a *completed* factor of a nearby matrix `B'` instead of aborting
    /// (`SingularBasis` → `Numerical`), and the refined solves recover accuracy
    /// against the true `B` in **double-double** precision (feral's own
    /// double-precision refinement was falsified on this class, #671). `None`
    /// (default) → strict `Fail`, byte-identical to today.
    singular_perturb: Option<f64>,
    /// Entries a full solve through the current factor touches (`L`, `U` and the
    /// update etas; `m²` for the dense backend), for the [`crate::work`] count.
    solve_cost: u64,
    /// The `HFactor` route's Markowitz pivot threshold, raised on numerical trouble and
    /// kept across this solver's builds (`None`: HiGHS's default 0.1).
    hfactor_threshold: Option<f64>,
    /// Keep this solver on feral whatever `DISCOPT_LU_ENGINE` selects (tests of feral's
    /// own behaviour: its condition estimate, growth record, in-place refactor).
    feral_only: bool,
}

/// Credit LU work to the running solve's [`crate::work`] total. The count is the
/// entries touched, a function of the factor only, so it is deterministic.
#[inline]
fn lu_work(units: u64) {
    crate::work::add(crate::work::Kind::Lu, units);
}

impl FeralLU {
    /// Recompute [`Self::solve_cost`] after the factor changed.
    fn refresh_solve_cost(&mut self) {
        self.solve_cost = match &self.lu {
            Some(Factored::Sparse(lu)) => (lu.factor_nnz() + lu.eta_ops()) as u64,
            Some(Factored::Dense(lu)) => (lu.dim() * lu.dim()) as u64,
            Some(Factored::HFactor(lu)) => lu.factor_nnz() as u64,
            None => 0,
        };
    }

    /// Credit a factorization (`nnz` basis entries) and refresh the solve cost.
    fn credit_factor(&mut self, nnz: usize) {
        self.refresh_solve_cost();
        let extra = match &self.lu {
            // Dense LU: m³/3 multiply-adds.
            Some(Factored::Dense(lu)) => (lu.dim() as u64).pow(3) / 3,
            _ => self.solve_cost,
        };
        lu_work(nnz as u64 + extra);
    }

    /// Credit a hypersparse solve with `nin` input and `nout` output entries: each
    /// output entry costs about one average factor column.
    fn credit_sparse_solve(&self, m: usize, nin: usize, nout: usize) {
        lu_work((nin + nout) as u64 * (1 + self.solve_cost / m.max(1) as u64));
    }

    /// Whether this factorization goes through the `HFactor` port: the engine is
    /// selected and the solver is not in a mode that needs feral (numeric focus,
    /// singular perturbation).
    fn hfactor_route(&self) -> bool {
        hfactor_active()
            && !self.feral_only
            && !self.refine_enabled()
            && self.singular_perturb.is_none()
    }

    /// This solver on feral whatever `DISCOPT_LU_ENGINE` selects (see `feral_only`).
    #[cfg(test)]
    pub(crate) fn feral_only(mut self) -> Self {
        self.feral_only = true;
        self
    }

    /// Build the `HFactor` route's factor of the slot columns `cols`.
    fn factor_hfactor<I, C>(&mut self, m: usize, cols: I) -> Result<(), LinError>
    where
        I: Iterator<Item = C>,
        C: Iterator<Item = (usize, f64)>,
    {
        // Raw entry count, explicit zeros included, as the factor credit always counted.
        let nnz = std::cell::Cell::new(0usize);
        // A failed build leaves no factor (every caller abandons its solve then).
        let prev = match self.lu.take() {
            Some(Factored::HFactor(p)) => Some(p),
            other => {
                self.lu = other;
                None
            }
        };
        let lu = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::LuNumeric);
            super::hfactor_lu::HFactorLu::factor_cols(
                m,
                cols.map(|c| c.inspect(|_| nnz.set(nnz.get() + 1))),
                self.hfactor_threshold
                    .unwrap_or(crate::lp::hfactor::DEFAULT_PIVOT_THRESHOLD),
                prev,
            )?
        };
        crate::profile::incr(crate::profile::Ctr::LuHFactorFactorizations);
        self.lu = Some(Factored::HFactor(Box::new(lu)));
        self.retained = None;
        self.credit_factor(nnz.get());
        Ok(())
    }

    /// Whether the simplex should verify each pivot before committing it (HiGHS's
    /// `updateVerify`): on the `HFactor` route, which has no update-growth monitoring of
    /// its own (feral's reports trouble through a failed `update`).
    pub fn wants_pivot_verify(&self) -> bool {
        matches!(self.lu, Some(Factored::HFactor(_)))
    }

    /// HiGHS's numerical-trouble test on a pivot about to be taken: `alpha_col` from the
    /// FTRAN of the entering column, `alpha_row` from the pivot row of `B⁻¹` times that
    /// column, `updates` since the last factorization. `true`: do not take the pivot;
    /// refactorize the current basis and iterate again (the pivot threshold of the next
    /// builds has been raised as HiGHS raises it). Always `false` off the `HFactor`
    /// route.
    pub fn pivot_in_trouble(&mut self, alpha_col: f64, alpha_row: f64, updates: usize) -> bool {
        if !self.wants_pivot_verify() {
            return false;
        }
        let mut t = self
            .hfactor_threshold
            .unwrap_or(crate::lp::hfactor::DEFAULT_PIVOT_THRESHOLD);
        let trouble =
            super::hfactor_lu::reinvert_on_numerical_trouble(&mut t, alpha_col, alpha_row, updates);
        self.hfactor_threshold = Some(t);
        trouble
    }

    /// A new, unfactorized solver.
    pub fn new() -> Self {
        Self::default()
    }

    /// Factor `a` with feral's sparse LU: fill-reducing analysis, then numeric
    /// factorization.
    ///
    /// The two halves are timed separately (#1008): the entry flamegraph
    /// attributed 59.5% of LP wall to "refactorize" without saying which half,
    /// and they have completely different fixes. The split measured numeric
    /// ≈50% of total LP wall and symbolic ≈11% (2.7%–25.5% across 18 captured
    /// QPLIB relaxation LPs) — see the #1008 record.
    ///
    /// **In place when it can be** (feral 0.23, jkitchin/feral#232). Under either
    /// Markowitz rule (the default `MarkowitzSuhl` since feral 0.27 and #2708, or
    /// `Markowitz` under `DISCOPT_LU_PIVOTING=markowitz`), `SparseLu::factor` is `factor_markowitz`, and `refactor_markowitz`
    /// on the factor this solver already holds returns exactly what it would
    /// (same pivots, same `L`/`U` bits, pending updates discarded; feral's
    /// `tests/lu_refactor_inplace.rs` checks both rules) while reusing that
    /// factor's memory: 7.3 -> 5.65 ms per factor
    /// on piperout-d27's basis (feral#234). On `Err` feral leaves the old factor
    /// intact and it is put back, so a failed factorization leaves `self.lu` as
    /// the fresh path does.
    fn factor_sparse_ordered(
        &mut self,
        a: &SparseColMatrix,
        params: LuParams,
    ) -> Result<Box<SparseLu>, LinError> {
        if params.pivoting.is_markowitz() && matches!(self.lu, Some(Factored::Sparse(_))) {
            if let Some(Factored::Sparse(mut prev)) = self.lu.take() {
                // `refactor_markowitz` validates `params` first, as `factor`
                // does before its Markowitz dispatch.
                let res = {
                    let _t = crate::profile::Timer::new(crate::profile::Phase::LuNumeric);
                    prev.refactor_markowitz(a, params)
                };
                return match res {
                    Ok(()) => {
                        crate::profile::incr(crate::profile::Ctr::LuInPlaceRefactors);
                        Ok(prev)
                    }
                    Err(e) => {
                        self.lu = Some(Factored::Sparse(prev));
                        Err(feral_err(e))
                    }
                };
            }
        }
        let sym = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::LuSymbolic);
            symbolic_for(a, &params)?
        };
        let lu = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::LuNumeric);
            SparseLu::factor(a, &sym, params).map_err(feral_err)?
        };
        Ok(Box::new(lu))
    }

    /// Enable numeric-focus mode with the default refinement depth: refined
    /// [`ftran`](LinearSolver::ftran_refined)/[`btran`](LinearSolver::btran_refined)
    /// solves and [`condition_estimate`](Self::condition_estimate)/[`growth`](Self::growth)
    /// signals become available. The in-engine analogue of Gurobi's `NumericFocus`
    /// — the principled alternative to falling back to a different solver on an
    /// ill-conditioned basis (discopt#364).
    pub fn with_numeric_focus(self) -> Self {
        self.with_refine_steps(NUMERIC_FOCUS_REFINE_STEPS)
    }

    /// Set the iterative-refinement depth (0 disables; see [`with_numeric_focus`]).
    /// Takes effect at the next factorization (the depth is baked into the
    /// factor's [`LuParams`]). A positive depth turns on basis retention.
    pub fn with_refine_steps(mut self, steps: usize) -> Self {
        self.refine_steps = steps;
        self
    }

    /// Enable **factorization hardening** for near-singular bases (issue #671): the
    /// factorization uses `LuSingularAction::PerturbToEps { abs_floor }` so a
    /// singular / near-singular pivot is floored to `abs_floor` and the factor
    /// *completes* (a nearby matrix `B'`) instead of aborting, and
    /// [`ftran_refined`](LinearSolver::ftran_refined) /
    /// [`btran_refined`](LinearSolver::btran_refined) run **double-double**
    /// iterative refinement against the true retained `B` to recover accuracy.
    ///
    /// `abs_floor` must sit **below** the genuine small pivots of the class (else
    /// the perturbed factor discards a direction the solution needs — see the entry
    /// experiment in `regularized_lu.rs`); a small value like `1e-12` floors the
    /// exactly-zero / sub-`zero_pivot_tol` pivots while preserving genuine ones.
    /// Turns on basis retention (needed for the true-`B` residual). Failure-
    /// triggered by design: callers escalate to this only when the strict factor
    /// aborted, so with it unused every solve is byte-identical to today.
    pub fn with_singular_perturb(mut self, abs_floor: f64) -> Self {
        self.singular_perturb = Some(abs_floor);
        self
    }

    /// Whether basis retention (and hence a refined solve) is active: a positive
    /// refine depth. **Not** implied by singular-perturb alone — retention is an
    /// O(m²) dense copy per factorization, and the hot hardened solve does not need
    /// it (its plain ftran/btran are raw; only the audit-path recovery, which builds
    /// its own numeric-focus LU, refines). A caller that wants a refined solve on a
    /// hardened factor combines `with_singular_perturb` with `with_numeric_focus`.
    fn refine_enabled(&self) -> bool {
        self.refine_steps > 0
    }

    /// The [`LuParams`] for this solver's factorizations, carrying the configured
    /// refinement depth and, when hardening is on, the `PerturbToEps` singular
    /// action, under the sparse pivoting rule [`lu_pivoting`] selects. All other
    /// fields are feral's defaults (`zero_pivot_tol = 1e-13`, etc.), except the update
    /// budget.
    ///
    /// `max_updates` is at least the simplex's own refactorization interval
    /// (`DISCOPT_LP_REFAC_INTERVAL`): feral's default budget is 64, so an interval set
    /// above 64 used to be silently cut to 64 by feral (`RefactorCause::UpdateBudget`,
    /// counted as a failed update), which is what #1008's interval sweep measured
    /// (#2705). At the default interval (48) the budget stays feral's 64, unchanged.
    fn params(&self) -> LuParams {
        let default = LuParams::default();
        LuParams {
            pivoting: sparse_pivoting(),
            max_updates: default
                .max_updates
                .max(super::dual::refac_interval_default()),
            refine_steps: self.refine_steps,
            on_singular: match self.singular_perturb {
                Some(abs_floor) => LuSingularAction::PerturbToEps { abs_floor },
                None => LuSingularAction::Fail,
            },
            ..default
        }
    }

    /// Rebuild the retained basis as the feral matrix the current factor consumes
    /// (sparse for a `SparseLu`, dense for a `DenseLu`). Returns `None` when not in
    /// numeric-focus mode / unfactorized; propagates a construction error otherwise.
    fn build_basis_matrix(&self) -> Option<Result<BasisMat, LinError>> {
        let rb = self.retained.as_ref()?;
        Some(match self.lu.as_ref()? {
            Factored::Sparse(_) => SparseColMatrix::from_sparse_columns(rb.m, &rb.cols)
                .map(BasisMat::Sparse)
                .map_err(feral_err),
            Factored::Dense(_) => GeneralMatrix::from_columns(rb.m, &rb.dense_columns())
                .map(BasisMat::Dense)
                .map_err(feral_err),
            // Numeric focus never builds an `HFactor` (it stays on feral).
            Factored::HFactor(_) => return None,
        })
    }

    /// One-norm condition estimate `κ₁ ≈ ‖B‖₁·‖B⁻¹‖₁` of the current basis
    /// (Hager–Higham, via feral#94), reconstructing `B` from the numeric-focus
    /// retained copy. `None` unless in numeric-focus mode and factorized.
    ///
    /// **This is the convenience form, not the one the engine calls.** Every node
    /// factor comes from [`node_feral_lu`], which has no numeric focus, so this
    /// returns `None` there — pinned by `condition_estimate_tracks_conditioning`.
    /// A caller that *has* the basis (every simplex site does) wants
    /// [`condition_estimate_sparse`](Self::condition_estimate_sparse), which needs
    /// no retained copy.
    ///
    /// This docstring used to claim κ₁ was "the signal that drives in-engine
    /// recovery (refine / perturb / branch)". That was false for the whole life of
    /// the method: it had zero production callers, and the recovery trigger at
    /// [`super::dual`]'s optimality confirmation read [`growth`](Self::growth)
    /// instead. Corrected here rather than deleted, because the measurement that
    /// found the false claim also found the signal is worth having — see
    /// [`condition_estimate_sparse`](Self::condition_estimate_sparse).
    pub fn condition_estimate(&mut self) -> Option<f64> {
        let mat = self.build_basis_matrix()?.ok()?;
        match (self.lu.as_mut()?, mat) {
            (Factored::Sparse(lu), BasisMat::Sparse(b)) => lu.condition_estimate_1(&b).ok(),
            (Factored::Dense(lu), BasisMat::Dense(b)) => lu.condition_estimate_1(&b).ok(),
            // build_basis_matrix builds to match the live factor kind, so the
            // cross arms are unreachable; degrade to None rather than panic.
            _ => None,
        }
    }

    /// One-norm condition estimate `κ₁ ≈ ‖B‖₁·‖B⁻¹‖₁` of the basis whose sparse
    /// columns are `cols`, solving with the factor already in hand.
    ///
    /// `cols[slot]` lists the `(row, value)` nonzeros of basis slot `slot`, exactly
    /// the form [`LinearSolver::factorize_sparse`] takes — so a caller passes the
    /// same columns it factorized.
    ///
    /// **Why this exists alongside [`condition_estimate`](Self::condition_estimate).**
    /// feral's estimator takes the basis as an *argument* and does not retain it
    /// (`SparseLu::condition_estimate_1`); the no-argument wrapper rebuilds it from
    /// the numeric-focus retained copy, which the hot path never pays for. The
    /// signal was therefore unreachable exactly where it was wanted. This form asks
    /// the caller for what it already has.
    ///
    /// Cost: one `O(nnz)` matrix build plus feral's `≤ 2·5+1` ftran/btran solves
    /// against the existing factor. No refactorization, no `with_numeric_focus`, no
    /// `O(m²)` retention.
    ///
    /// **The working factor is not the basis's fresh LU, and that was measured, not
    /// assumed.** At a mid-solve call the factor may carry Forrest-Tomlin eta
    /// updates on top of its base LU, so the solves this estimator performs are not
    /// the ones a fresh factorization of `cols` would perform. Over the 66-instance
    /// `minlplib_nl` corpus at 20 s/instance — 335,033 dual optimality-confirmation
    /// points, each estimated both ways — the ratio of this estimate to one from a
    /// fresh `with_numeric_focus` factorization of the same basis has
    /// `p01 = p25 = median = p75 = p99 = 1.0000`, with 335,031/335,033 (100.00%)
    /// agreeing inside one order of magnitude (extremes 0.080 and 6.2). Treat them
    /// as the same signal at the decade granularity a condition-number trigger
    /// uses; do not read a factor-of-two difference as meaningful.
    ///
    /// `None` when unfactorized, or when the matrix build or the estimate fails.
    /// Callers must read `None` as *no signal*, never as *well-conditioned*: the
    /// conservative response is to fall back to whatever decision would have been
    /// made without κ₁. Note feral only checks the dimension, so passing a basis
    /// other than the factored one yields a meaningless number rather than an error.
    pub fn condition_estimate_sparse(
        &mut self,
        m: usize,
        cols: &[Vec<(usize, f64)>],
    ) -> Option<f64> {
        match self.lu.as_mut()? {
            Factored::Sparse(lu) => {
                let b = SparseColMatrix::from_sparse_columns(m, cols).ok()?;
                lu.condition_estimate_1(&b).ok()
            }
            Factored::Dense(lu) => {
                // The dense factor is only chosen for small `m`, so the O(m²)
                // scatter here is bounded by the same rule that picked it.
                let mut dense = vec![vec![0.0; m]; m];
                for (slot, col) in cols.iter().enumerate() {
                    for &(row, v) in col {
                        dense[slot][row] = v;
                    }
                }
                let b = GeneralMatrix::from_columns(m, &dense).ok()?;
                lu.condition_estimate_1(&b).ok()
            }
            // No condition estimator on the `HFactor` route: "no signal".
            Factored::HFactor(_) => None,
        }
    }

    /// The factor's element-growth high-water ratio `‖U‖∞ / ‖U₀‖∞` (feral#93), or
    /// `None` when unfactorized. A cheap conditioning proxy: growth ≫ 1 signals a
    /// factorization that lost digits. Available regardless of numeric-focus mode
    /// (it is read straight off the factor, needing no retained basis).
    pub fn growth(&self) -> Option<f64> {
        match &self.lu {
            Some(Factored::Sparse(lu)) => Some(lu.growth()),
            Some(Factored::Dense(lu)) => Some(lu.growth()),
            // `HFactor` keeps no growth record: "no signal", as unfactorized.
            Some(Factored::HFactor(_)) => None,
            None => None,
        }
    }

    /// Why the last [`update`](LinearSolver::update) demanded a refactorization,
    /// with a cause-specific magnitude (feral#95): `Growth`/`TinyPivot` mean
    /// *ill-conditioning* (refine-and-retry is the right response), `UpdateBudget`
    /// is mere bookkeeping (a plain refactor suffices). `None` if the last update
    /// succeeded or the solver is unfactorized.
    pub fn last_refactor(&self) -> Option<(RefactorCause, f64)> {
        match &self.lu {
            Some(Factored::Sparse(lu)) => lu.last_refactor(),
            Some(Factored::Dense(lu)) => lu.last_refactor(),
            Some(Factored::HFactor(_)) => None,
            None => None,
        }
    }

    /// HiGHS's synthetic tick of the most recent solve (`HVector::synthetic_tick`) on
    /// the `HFactor` route; `0` on every other route, which keeps no such measure.
    pub fn last_solve_tick(&self) -> f64 {
        match &self.lu {
            Some(Factored::HFactor(lu)) => lu.last_solve_tick(),
            _ => 0.0,
        }
    }

    /// Charge `tick` to the current factor's refactorization clock (HiGHS
    /// `HEkk::total_synthetic_tick_ += ...`; #2705). A no-op off the `HFactor` route.
    pub fn charge_solve_ticks(&mut self, tick: f64) {
        if let Some(Factored::HFactor(lu)) = &mut self.lu {
            lu.charge_ticks(tick);
        }
    }

    /// `(charged, build)` on the `HFactor` route: the solve ticks charged since the
    /// current factor was built and the build's own synthetic tick. `None` on any
    /// other route (feral, dense), which has no synthetic clock.
    pub fn synthetic_clock(&self) -> Option<(f64, f64)> {
        match &self.lu {
            Some(Factored::HFactor(lu)) => Some(lu.synthetic_clock()),
            _ => None,
        }
    }

    /// Cumulative Forrest–Tomlin bump-update work (feral's `eta_ops`) accumulated
    /// on the current factorization since it was built. `0` for the dense backend
    /// (its updates are not product-form etas) and when unfactorized. The simplex
    /// uses this to refactorize *before* wide-bump updates compound into the
    /// O(bump²) FT blowup that dominates row-heavy McCormick bases
    /// (discopt#268 / feral#87).
    pub fn ft_update_work(&self) -> usize {
        match &self.lu {
            Some(Factored::Sparse(lu)) => lu.eta_ops(),
            _ => 0,
        }
    }

    /// nnz of the current sparse factor (`0` for the dense backend / unfactorized).
    /// The work budget the FT-update accumulation is compared against.
    pub fn factor_nnz(&self) -> usize {
        match &self.lu {
            Some(Factored::Sparse(lu)) => lu.factor_nnz(),
            Some(Factored::HFactor(lu)) => lu.factor_nnz(),
            _ => 0,
        }
    }

    /// Double-double iterative refinement of `B x = rhs` (`transpose=false`) or
    /// `Bᵀ x = rhs` (`transpose=true`) using the retained *true* basis `B` and the
    /// current factor as the correction solver (issue #671 hardening). The residual
    /// `rhs − B x` is accumulated in ≈106-bit double-double
    /// ([`super::refine::residual_dd`]) — that high precision is what recovers
    /// accuracy past a `PerturbToEps` factor's error (feral's own double-precision
    /// refinement could not, #671). Used only when a retained basis is present;
    /// falls back to the plain solve otherwise.
    fn dd_refined(&mut self, rhs: &mut [f64], transpose: bool) -> Result<(), LinError> {
        // A `PerturbToEps` factor of a near-singular basis has κ ≈ 1/abs_floor, so
        // the Wilkinson refinement gains ~`-log10(κ·u)` digits/step; a dozen steps
        // with an early exit is ample and inert on well-conditioned solves (one
        // correction, residual ≤ TOL, break). Failure-triggered path.
        const MAX_STEPS: usize = 12;
        const TOL: f64 = 1e-13;
        let (_m, cols) = match self.retained.as_ref() {
            Some(rb) => (rb.m, rb.cols.clone()),
            None => {
                return if transpose {
                    self.btran_raw(rhs)
                } else {
                    self.ftran_raw(rhs)
                }
            }
        };
        let target = rhs.to_vec();
        let mut x = vec![0.0f64; cols.len()];
        for _ in 0..MAX_STEPS {
            // High-precision residual `target − (B or Bᵀ)·x`, sparse-aware O(nnz).
            let mut r = residual_matvec_dd_sparse(&cols, &x, &target, transpose);
            let resnorm = r.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
            if resnorm <= TOL {
                break;
            }
            // Correction through the (perturbed) factor: solve `B' dr = r`.
            if transpose {
                self.btran_raw(&mut r)?;
            } else {
                self.ftran_raw(&mut r)?;
            }
            for (xi, ri) in x.iter_mut().zip(&r) {
                *xi += ri;
            }
        }
        rhs.copy_from_slice(&x);
        Ok(())
    }

    /// Raw `B x = rhs` with both sides sparse: `rhs` as `(row, value)` pairs
    /// (repeats accumulate), the nonzeros of `x` written to `out` sorted by row, exact
    /// zeros dropped. On the sparse route this is feral's work-proportional
    /// `SparseLu::ftran_sparse` (no term in `m`); the dense route solves densely and
    /// gathers. **Not bit-identical** to [`LinearSolver::ftran`] on the sparse route
    /// (feral sums the same terms in another order), so a caller switching to it changes
    /// its rounding trajectory. Raw, like the hot-loop `ftran`: no refinement.
    pub fn ftran_sparse(
        &mut self,
        m: usize,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::Sparse(lu) => {
                lu.ftran_sparse(rhs, out).map_err(feral_err)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            Factored::HFactor(lu) => {
                lu.ftran_sparse(rhs, out)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            Factored::Dense(lu) => {
                let mut v = vec![0.0; m];
                for &(i, x) in rhs {
                    v[i] += x;
                }
                lu.ftran(&mut v).map_err(feral_err)?;
                gather_nonzeros(&v, out);
                lu_work(self.solve_cost);
                Ok(())
            }
        }
    }

    /// [`Self::ftran_sparse`] for a caller that uses the entries one at a time: on the
    /// `HFactor` route `out` comes in the solve's index order instead of sorted by row
    /// (the same entries, no sort); every other route is [`Self::ftran_sparse`].
    pub fn ftran_sparse_unordered(
        &mut self,
        m: usize,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::HFactor(lu) => {
                lu.ftran_sparse_ordered(rhs, out, false)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            _ => self.ftran_sparse(m, rhs, out),
        }
    }

    /// [`Self::ftran_sparse_unordered`] for a solve that no basis update will reuse
    /// (the dual steepest-edge `τ`): on the `HFactor` route the solve skips the packed
    /// copy and the update cache (`HFactorLu::ftran_sparse_uncached`), the same values
    /// bit for bit; every other route is [`Self::ftran_sparse`].
    pub fn ftran_sparse_uncached(
        &mut self,
        m: usize,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::HFactor(lu) => {
                lu.ftran_sparse_uncached(rhs, out)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            _ => self.ftran_sparse(m, rhs, out),
        }
    }

    /// The transpose twin of [`Self::ftran_sparse`]: `Bᵀ x = rhs`, sparse in and out.
    pub fn btran_sparse(
        &mut self,
        m: usize,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::Sparse(lu) => {
                lu.btran_sparse(rhs, out).map_err(feral_err)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            Factored::HFactor(lu) => {
                lu.btran_sparse(rhs, out)?;
                self.credit_sparse_solve(m, rhs.len(), out.len());
                Ok(())
            }
            Factored::Dense(lu) => {
                let mut v = vec![0.0; m];
                for &(i, x) in rhs {
                    v[i] += x;
                }
                lu.btran(&mut v).map_err(feral_err)?;
                gather_nonzeros(&v, out);
                lu_work(self.solve_cost);
                Ok(())
            }
        }
    }

    /// The dual loop's pivot row `ρ = e_slotᵀB⁻¹`: [`Self::btran_sparse`]'s result,
    /// written to `rho` (all zero on entry) with its nonzeros ascending in `nz`.
    /// `buf` is scratch.
    pub fn btran_pivot_row(
        &mut self,
        m: usize,
        slot: usize,
        rho: &mut Vec<f64>,
        nz: &mut Vec<usize>,
        buf: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        if let Some(Factored::HFactor(lu)) = self.lu.as_mut() {
            lu.btran_pivot_row(slot, rho, nz);
            self.credit_sparse_solve(m, 1, nz.len());
            return Ok(());
        }
        self.btran_sparse(m, &[(slot, 1.0)], buf)?;
        scatter_nonzeros(buf, rho, nz);
        Ok(())
    }

    /// The dual loop's entering column `B⁻¹ a_q`: [`Self::ftran_sparse_unordered`]'s
    /// result, written to `x` (all zero on entry) with its nonzero slots in `nz`.
    pub fn ftran_pivot_col(
        &mut self,
        m: usize,
        (rows, vals): (&[usize], &[f64]),
        x: &mut [f64],
        nz: &mut Vec<usize>,
        buf: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        if let Some(Factored::HFactor(lu)) = self.lu.as_mut() {
            lu.ftran_pivot_col(rows, vals, x, nz);
            self.credit_sparse_solve(m, rows.len(), nz.len());
            return Ok(());
        }
        let rhs: Vec<(usize, f64)> = rows.iter().copied().zip(vals.iter().copied()).collect();
        self.ftran_sparse(m, &rhs, buf)?;
        scatter_nonzeros(buf, x, nz);
        Ok(())
    }

    /// The steepest-edge solve `τ = B⁻¹ρ` at the slots the weight update reads:
    /// `out[k] = τ[slots[k]]`; returns the nonzeros of `τ`. `tau` is a zero scratch
    /// vector (zero again on return), `buf` scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn ftran_dse(
        &mut self,
        m: usize,
        rho: &[f64],
        rho_nz: &[usize],
        slots: &[usize],
        out: &mut Vec<f64>,
        tau: &mut [f64],
        buf: &mut Vec<(usize, f64)>,
    ) -> Result<usize, LinError> {
        if let Some(Factored::HFactor(lu)) = self.lu.as_mut() {
            let nnz = lu.ftran_dse(rho, rho_nz, slots, out);
            self.credit_sparse_solve(m, rho_nz.len(), nnz);
            return Ok(nnz);
        }
        let rhs: Vec<(usize, f64)> = rho_nz.iter().map(|&i| (i, rho[i])).collect();
        self.ftran_sparse(m, &rhs, buf)?;
        for &(i, v) in buf.iter() {
            tau[i] = v;
        }
        out.clear();
        out.extend(slots.iter().map(|&s| tau[s]));
        for &(i, _) in buf.iter() {
            tau[i] = 0.0;
        }
        Ok(buf.len())
    }

    /// [`LinearSolver::update`] for the pivot the last [`Self::btran_pivot_row`] and
    /// [`Self::ftran_pivot_col`] solved, `alpha` its pivot element, already passed by
    /// [`Self::pivot_in_trouble`].
    pub fn update_pivot(
        &mut self,
        leaving_slot: usize,
        entering_col: &[f64],
        alpha: f64,
    ) -> Result<(), LinError> {
        let done = match self.lu.as_mut() {
            Some(Factored::HFactor(lu)) => lu.update_pivot(leaving_slot, alpha),
            _ => None,
        };
        match done {
            Some(res) => self.finish_update(leaving_slot, entering_col, res),
            None => self.update(leaving_slot, entering_col),
        }
    }

    /// The bookkeeping after an update attempt that ended in `res`.
    fn finish_update(
        &mut self,
        leaving_slot: usize,
        entering_col: &[f64],
        res: Result<(), LinError>,
    ) -> Result<(), LinError> {
        // Keep the retained basis in lock-step with the factor: only on a
        // successful update (a failed one rolls the factor back and the caller
        // refactorizes, which rebuilds `retained` from scratch). Without this the
        // residual `b − B·x` in a refined solve would be formed against the stale
        // pre-update basis and silently corrupt the correction.
        if res.is_ok() {
            if let Some(rb) = self.retained.as_mut() {
                rb.cols[leaving_slot] = sparse_of_dense(entering_col);
            }
        }
        // The update's own work is the growth of the eta file (or `m²` dense).
        let before = self.solve_cost;
        self.refresh_solve_cost();
        lu_work(match &self.lu {
            Some(Factored::Dense(_)) => self.solve_cost,
            _ => self.solve_cost.saturating_sub(before).max(1),
        });
        res
    }

    /// `(||e_slotᵀB⁻¹||², nonzeros)` for exact DSE weights: on `HFactor`, a bare BTRAN
    /// of the unit vector (`HFactorLu::btran_unit_norm2`); elsewhere, and when `keep`
    /// asks for the update's packed copy of this row, through [`Self::btran_sparse`].
    /// The same value bit for bit either way, and the same work credit.
    pub fn btran_unit_norm2(
        &mut self,
        m: usize,
        slot: usize,
        keep: bool,
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(f64, usize), LinError> {
        if !keep {
            if let Some(Factored::HFactor(lu)) = self.lu.as_mut() {
                let (sum, nz) = lu.btran_unit_norm2(slot);
                self.credit_sparse_solve(m, 1, nz);
                return Ok((sum, nz));
            }
        }
        self.btran_sparse(m, &[(slot, 1.0)], out)?;
        let sum = out.iter().map(|&(_, v)| v * v).sum::<f64>();
        let nz = out.iter().filter(|&&(_, v)| v != 0.0).count();
        Ok((sum, nz))
    }

    /// Raw `B' x = rhs` solve through the current factor (no refinement).
    fn ftran_raw(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        lu_work(self.solve_cost);
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::Sparse(lu) => lu.ftran(rhs).map_err(feral_err),
            Factored::Dense(lu) => lu.ftran(rhs).map_err(feral_err),
            Factored::HFactor(lu) => lu.ftran(rhs),
        }
    }

    /// Raw `B'ᵀ x = rhs` solve through the current factor (no refinement).
    fn btran_raw(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        lu_work(self.solve_cost);
        match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::Sparse(lu) => lu.btran(rhs).map_err(feral_err),
            Factored::Dense(lu) => lu.btran(rhs).map_err(feral_err),
            Factored::HFactor(lu) => lu.btran(rhs),
        }
    }
}

/// Write the pairs `from` into `x`, and the indices of the nonzero ones into `nz`.
fn scatter_nonzeros(from: &[(usize, f64)], x: &mut [f64], nz: &mut Vec<usize>) {
    nz.clear();
    for &(i, v) in from {
        if v != 0.0 {
            x[i] = v;
            nz.push(i);
        }
    }
}

/// `out` = the nonzeros of `v` as `(index, value)`, ascending.
fn gather_nonzeros(v: &[f64], out: &mut Vec<(usize, f64)>) {
    out.clear();
    out.extend(
        v.iter()
            .enumerate()
            .filter(|(_, &x)| x != 0.0)
            .map(|(i, &x)| (i, x)),
    );
}

/// The symbolic analysis `SparseLu::factor` needs under `params` (#1935).
///
/// Since feral 0.16 `LuPivoting::Markowitz` (and since 0.27 `MarkowitzSuhl`) chooses its own column
/// order during factorization and reads the symbolic for its dimension only
/// (`SparseLu::factor`, feral `src/lu/sparse_factor.rs`). AMD over `AᵀA` was still
/// run on every refactorization and thrown away: on MINLPLib `pooling_bental5stp`'s
/// node LPs (m = 755) that was 2.7 s of 5.4 s of LU time. The `natural` placeholder
/// is O(m) and carries the same dimension, so the factor is bit-identical. Under
/// `GilbertPeierls` the ordering is real and AMD still runs. `analyze` fails only
/// on index overflow or a malformed pattern, never on a singular basis, so this
/// cannot turn a refused factorization into an accepted one.
fn symbolic_for(a: &SparseColMatrix, params: &LuParams) -> Result<SparseLuSymbolic, LinError> {
    if params.pivoting.is_markowitz() {
        Ok(SparseLuSymbolic::natural(a.m))
    } else {
        SparseLuSymbolic::analyze(a).map_err(feral_err)
    }
}

fn feral_err(e: feral::FeralError) -> LinError {
    LinError::Backend(format!("{e:?}"))
}

impl FeralLU {
    /// Factorize the basis `B = A[:, basis]` straight from the CSC view `sp`.
    ///
    /// Same factor as [`LinearSolver::factorize_sparse`] on the per-slot
    /// `(row, value)` lists the simplex used to build from `sp.col(basis[slot])`,
    /// without building them: on piperout-d27 (m = 17 470, ~300 refactors in
    /// the root LP) those `m` small vectors, which `from_sparse_columns` then
    /// scattered, sorted and copied again, cost 0.73 s of the root LP. When every
    /// basis column has strictly ascending rows, the canonical form
    /// `from_sparse_columns` produces (rows sorted, no duplicates, exact zeros
    /// dropped) is the slice itself with its exact zeros removed, so the matrix
    /// is assembled in one copy. Anything else (an unsorted or repeated row, a
    /// non-finite or out-of-range entry, numeric-focus retention) takes the
    /// list path, which keeps that path's canonicalization and its error.
    pub fn factorize_basis(
        &mut self,
        m: usize,
        sp: &SparseCols,
        basis: &[usize],
    ) -> Result<(), LinError> {
        let fallback = |lu: &mut Self| {
            let cols: Vec<Vec<(usize, f64)>> = basis
                .iter()
                .map(|&j| {
                    let (rows, vals) = sp.col(j);
                    rows.iter().zip(vals).map(|(&r, &v)| (r, v)).collect()
                })
                .collect();
            lu.factorize_sparse(m, &cols)
        };
        if self.refine_enabled() || basis.len() != m {
            return fallback(self);
        }
        if self.hfactor_route() {
            return self.factor_hfactor(
                m,
                basis.iter().map(|&j| {
                    let (rows, vals) = sp.col(j);
                    rows.iter().copied().zip(vals.iter().copied())
                }),
            );
        }
        let params = self.params();
        // Raw entry count, explicit zeros included: what `factorize_sparse`
        // routes on (the sum of its list lengths).
        let nnz: usize = basis.iter().map(|&j| sp.col(j).0.len()).sum();
        if want_dense_route(m, nnz, &params) {
            return fallback(self);
        }
        let mut col_ptr = Vec::with_capacity(m + 1);
        let mut row_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        col_ptr.push(0);
        for &j in basis {
            let (rows, vals) = sp.col(j);
            let mut prev: Option<usize> = None;
            for (&r, &v) in rows.iter().zip(vals) {
                if r >= m || prev.is_some_and(|p| p >= r) || !v.is_finite() {
                    return fallback(self);
                }
                prev = Some(r);
                if v != 0.0 {
                    row_idx.push(r);
                    values.push(v);
                }
            }
            col_ptr.push(row_idx.len());
        }
        let a = SparseColMatrix {
            m,
            col_ptr,
            row_idx,
            values,
        };
        a.validate().map_err(feral_err)?;
        let lu = self.factor_sparse_ordered(&a, params)?;
        crate::profile::incr(crate::profile::Ctr::LuSparseFactorizations);
        crate::profile::incr_by(crate::profile::Ctr::LuBasisNnz, nnz as u64);
        crate::profile::incr_by(crate::profile::Ctr::LuFactorNnz, lu.factor_nnz() as u64);
        self.lu = Some(Factored::Sparse(lu));
        self.retained = None;
        self.credit_factor(nnz);
        Ok(())
    }
}

impl LinearSolver for FeralLU {
    fn factorize(&mut self, m: usize, cols: &[Vec<f64>]) -> Result<(), LinError> {
        debug_assert_eq!(cols.len(), m);
        if self.hfactor_route() {
            return self.factor_hfactor(
                m,
                cols.iter().map(|c| {
                    c.iter()
                        .enumerate()
                        .filter(|(_, v)| **v != 0.0)
                        .map(|(i, &v)| (i, v))
                }),
            );
        }
        let params = self.params();
        let nnz: usize = cols
            .iter()
            .map(|c| c.iter().filter(|&&v| v != 0.0).count())
            .sum();
        self.lu = Some(if want_dense_route(m, nnz, &params) {
            Factored::Dense(Box::new(
                DenseLu::factor(cols, m, params).map_err(feral_err)?,
            ))
        } else {
            let a = SparseColMatrix::from_dense_columns(m, cols).map_err(feral_err)?;
            let sym = symbolic_for(&a, &params)?;
            Factored::Sparse(Box::new(
                SparseLu::factor(&a, &sym, params).map_err(feral_err)?,
            ))
        });
        self.retained = self.refine_enabled().then(|| RetainedBasis {
            m,
            cols: cols.iter().map(|c| sparse_of_dense(c)).collect(),
        });
        self.credit_factor(nnz);
        Ok(())
    }

    fn factorize_sparse(&mut self, m: usize, cols: &[Vec<(usize, f64)>]) -> Result<(), LinError> {
        // #2695: one rule for a repeated row in a basis column -- SUM it, as
        // `SparseCols::from_csc` does -- before any backend sees the lists.
        // HFactor's row counts assume distinct rows per column (repeats made it
        // report full rank on a basis whose pivots skipped a row), and the dense
        // scatter below overwrote. Columns without repeats are untouched.
        if cols.iter().any(|c| super::sparse::list_has_repeated_row(c)) {
            let canon: Vec<Vec<(usize, f64)>> = cols
                .iter()
                .map(|c| {
                    if super::sparse::list_has_repeated_row(c) {
                        super::sparse::sum_repeated(c.iter().copied())
                    } else {
                        c.clone()
                    }
                })
                .collect();
            return self.factorize_sparse(m, &canon);
        }
        // nnz is the sum of column lengths — O(m), not the O(m²) dense scan the
        // `Vec<Vec<f64>>` path pays.
        let nnz: usize = cols.iter().map(|c| c.len()).sum();
        maybe_dump_basis(m, cols);
        if self.hfactor_route() {
            return self.factor_hfactor(m, cols.iter().map(|c| c.iter().copied()));
        }
        // After the `HFactor` branch: feral's parameters (and with them
        // `DISCOPT_LU_PIVOTING`) are read only by a factorization that runs on feral.
        let params = self.params();
        // Densify only for the dense LU branch. Numeric-focus retention keeps the
        // sparse columns (#2153): densifying for it was `O(m²)` on every refined
        // recovery, the long mode of the #2153 overrun.
        let want_dense = want_dense_route(m, nnz, &params);
        let dense = want_dense.then(|| {
            let mut d = vec![vec![0.0; m]; m];
            for (slot, col) in cols.iter().enumerate() {
                for &(row, v) in col {
                    d[slot][row] = v;
                }
            }
            d
        });
        self.lu = Some(if want_dense {
            // Small/dense basis: feral's dense LU wins and there is no symbolic
            // phase.
            let dense = dense.as_ref().expect("densified for the dense branch");
            Factored::Dense(Box::new(
                DenseLu::factor(dense, m, params).map_err(feral_err)?,
            ))
        } else {
            // Build feral's sparse matrix directly from the sparse columns —
            // O(nnz), no dense m×m intermediate.
            let a = SparseColMatrix::from_sparse_columns(m, cols).map_err(feral_err)?;
            let lu = self.factor_sparse_ordered(&a, params)?;
            // #1008: fill-in is the quantity that sets the cost of refactorize,
            // FT update and ftran/btran simultaneously — record it so those three
            // can be attributed to "too many factorizations" vs "each factor is
            // too dense". Gated by `profile::enabled()`, so free when off.
            crate::profile::incr(crate::profile::Ctr::LuSparseFactorizations);
            crate::profile::incr_by(crate::profile::Ctr::LuBasisNnz, nnz as u64);
            crate::profile::incr_by(crate::profile::Ctr::LuFactorNnz, lu.factor_nnz() as u64);
            Factored::Sparse(lu)
        });
        self.retained = self.refine_enabled().then(|| RetainedBasis {
            m,
            cols: canonical_sparse_columns(m, cols),
        });
        self.credit_factor(nnz);
        Ok(())
    }

    fn ftran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        // #671 hardening keeps the hot-loop solve RAW even in singular-perturb mode:
        // the perturbation only floors an already-tiny pivot (~1e-13 → abs_floor), so
        // `B' ≈ B` and the simplex's pricing/ratio decisions are essentially
        // unchanged — while a per-solve double-double refine would be O(m²) per pivot
        // (the retained basis is dense) and dominate. Accuracy is recovered where it
        // is *certified*: the audit path calls [`ftran_refined`], which runs the
        // double-double refinement (`dd_refined`) against the true `B`.
        self.ftran_raw(rhs)
    }

    fn btran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        self.btran_raw(rhs)
    }

    fn update(&mut self, leaving_slot: usize, entering_col: &[f64]) -> Result<(), LinError> {
        let res = match self.lu.as_mut().ok_or(LinError::NotFactorized)? {
            Factored::Sparse(lu) => lu.update(leaving_slot, entering_col).map_err(feral_err),
            Factored::Dense(lu) => lu.update(leaving_slot, entering_col).map_err(feral_err),
            Factored::HFactor(lu) => {
                let r = lu.update(leaving_slot, entering_col);
                self.hfactor_threshold = Some(lu.pivot_threshold());
                r
            }
        };
        self.finish_update(leaving_slot, entering_col, res)
    }

    fn ftran_refined(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        // #671 hardening: in singular-perturb mode the factor is of a nearby `B'`,
        // so recover accuracy against the true `B` in double-double precision.
        if self.singular_perturb.is_some() {
            return self.dd_refined(rhs, false);
        }
        // Build the basis matrix first (immutable borrow, produces an owned
        // matrix), then solve (mutable borrow) — the two borrows don't overlap.
        let mat = match self.build_basis_matrix() {
            Some(m) => m?,
            None => return self.ftran(rhs), // not in numeric-focus mode
        };
        match (self.lu.as_mut().ok_or(LinError::NotFactorized)?, mat) {
            (Factored::Sparse(lu), BasisMat::Sparse(b)) => {
                lu.ftran_refined(&b, rhs).map_err(feral_err)
            }
            (Factored::Dense(lu), BasisMat::Dense(b)) => {
                lu.ftran_refined(&b, rhs).map_err(feral_err)
            }
            _ => self.ftran(rhs),
        }
    }

    fn btran_refined(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        if self.singular_perturb.is_some() {
            return self.dd_refined(rhs, true);
        }
        let mat = match self.build_basis_matrix() {
            Some(m) => m?,
            None => return self.btran(rhs),
        };
        match (self.lu.as_mut().ok_or(LinError::NotFactorized)?, mat) {
            (Factored::Sparse(lu), BasisMat::Sparse(b)) => {
                lu.btran_refined(&b, rhs).map_err(feral_err)
            }
            (Factored::Dense(lu), BasisMat::Dense(b)) => {
                lu.btran_refined(&b, rhs).map_err(feral_err)
            }
            _ => self.btran(rhs),
        }
    }
}

/// Dense oracle/fallback: stores the basis columns and refactorizes on every
/// solve via [`crate::lp::gomory::solve_dense`]. For bring-up / tiny bases /
/// cross-checking `FeralLU`, not performance.
#[derive(Default)]
pub struct DenseLU {
    m: usize,
    cols: Vec<Vec<f64>>,
}

impl DenseLU {
    /// A new, unfactorized solver.
    pub fn new() -> Self {
        Self {
            m: 0,
            cols: Vec::new(),
        }
    }
}

impl LinearSolver for DenseLU {
    fn factorize(&mut self, m: usize, cols: &[Vec<f64>]) -> Result<(), LinError> {
        self.m = m;
        self.cols = cols.to_vec();
        Ok(())
    }

    fn ftran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        // B x = rhs, with B[i][j] = cols[j][i] (column-major basis → row-major B).
        let m = self.m;
        let mut mat = vec![0.0_f64; m * m];
        for (j, col) in self.cols.iter().enumerate() {
            for (i, &v) in col.iter().enumerate() {
                mat[i * m + j] = v;
            }
        }
        let x = crate::lp::gomory::solve_dense(&mat, m, rhs, 1e-12).ok_or(LinError::Singular)?;
        rhs.copy_from_slice(&x);
        Ok(())
    }

    fn btran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        // Bᵀ y = rhs, with Bᵀ[i][j] = B[j][i] = cols[i][j].
        let m = self.m;
        let mut mat = vec![0.0_f64; m * m];
        for (i, col) in self.cols.iter().enumerate() {
            for (j, &v) in col.iter().enumerate() {
                mat[i * m + j] = v;
            }
        }
        let y = crate::lp::gomory::solve_dense(&mat, m, rhs, 1e-12).ok_or(LinError::Singular)?;
        rhs.copy_from_slice(&y);
        Ok(())
    }

    fn update(&mut self, leaving_slot: usize, entering_col: &[f64]) -> Result<(), LinError> {
        self.cols[leaving_slot] = entering_col.to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ftran_sparse` / `btran_sparse` agree with the dense raw solves (to rounding:
    /// on the sparse route feral sums in another order) on both factor routes, emit
    /// sorted, zero-free supports, and keep agreeing after a Forrest-Tomlin update.
    /// Counts its comparisons (CLAUDE.md section 6).
    /// `factorize_basis` (direct CSC assembly) must give the factor the list
    /// path gives: identical solves bit for bit, on a basis that is a permuted
    /// subset of the columns and carries explicit zeros, and on an unsorted
    /// column, which must take the list path.
    /// A refactor through the held factor (feral 0.23 `refactor_markowitz`)
    /// must be the factor a fresh solver builds: identical ftran/btran bits on a
    /// second basis after a first, across a dimension change, with the
    /// in-place counter proving the path ran (CLAUDE.md §6).
    #[test]
    fn in_place_refactor_is_bit_identical_to_a_fresh_factor() {
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut checked = 0usize;
        reset();
        set_enabled(true);
        let mut held = FeralLU::new().feral_only();
        for (m, bump) in [(512usize, 0.25), (512, 0.4), (300, 0.3), (700, 0.2)] {
            let cols = tridiagonal_basis(m, bump);
            held.factorize_sparse(m, &cols).unwrap();
            let mut fresh = FeralLU::new().feral_only();
            fresh.factorize_sparse(m, &cols).unwrap();
            assert!(matches!(held.lu, Some(Factored::Sparse(_))), "m = {m}");
            for seed in 0..3usize {
                let rhs: Vec<f64> = (0..m)
                    .map(|i| ((i * 29 + seed * 11) % 17) as f64 - 8.0)
                    .collect();
                let (mut x1, mut x2) = (rhs.clone(), rhs.clone());
                held.ftran(&mut x1).unwrap();
                fresh.ftran(&mut x2).unwrap();
                let (mut y1, mut y2) = (rhs.clone(), rhs);
                held.btran(&mut y1).unwrap();
                fresh.btran(&mut y2).unwrap();
                for i in 0..m {
                    assert_eq!(x1[i].to_bits(), x2[i].to_bits(), "m {m} ftran row {i}");
                    assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "m {m} btran row {i}");
                    checked += 2;
                }
            }
        }
        let in_place = counter(Ctr::LuInPlaceRefactors);
        set_enabled(false);
        // The first factorization of `held` and every `fresh` one are fresh.
        assert_eq!(
            in_place, 3,
            "the held factor must refactor in place 3 times"
        );
        assert_eq!(checked, 2 * 3 * (512 + 512 + 300 + 700));
    }

    /// #2708: with `DISCOPT_LU_PIVOTING` unset the sparse rule is `MarkowitzSuhl`.
    #[test]
    fn default_sparse_pivoting_is_markowitz_suhl() {
        if std::env::var_os("DISCOPT_LU_PIVOTING").is_some() {
            return;
        }
        assert_eq!(lu_pivoting(), LuPivoting::MarkowitzSuhl);
        assert_eq!(FeralLU::new().params().pivoting, LuPivoting::MarkowitzSuhl);
    }

    /// #2708: the `HFactor` route's feral retry keeps `Markowitz` whatever the default
    /// rule, so it takes a pivot path different from `HFactor`'s INVERT (see
    /// `sparse_pivoting`); outside the retry the default rule applies.
    #[test]
    fn engine_retry_factors_keep_markowitz() {
        if std::env::var_os("DISCOPT_LU_PIVOTING").is_some() || !hfactor_engine_enabled() {
            return;
        }
        assert_eq!(FeralLU::new().params().pivoting, LuPivoting::MarkowitzSuhl);
        let inside = with_hfactor_suppressed(|| FeralLU::new().params().pivoting);
        assert_eq!(inside, LuPivoting::Markowitz);
        assert_eq!(FeralLU::new().params().pivoting, LuPivoting::MarkowitzSuhl);
    }

    /// #2708: under `MarkowitzSuhl` a held sparse factor still refactors in place
    /// (the gate tests `is_markowitz()`, not `== Markowitz`), and the result is the
    /// factor a fresh solver builds under the same rule, bit for bit. Before the gate
    /// change every Suhl refactor fell back to a fresh factor: in-place count 0.
    #[test]
    fn suhl_pivoting_refactors_in_place_bit_identically() {
        pin_pivoting_for_this_thread(LuPivoting::MarkowitzSuhl);
        let _guard = crate::profile::test_guard();
        use crate::profile::{counter, reset, set_enabled, Ctr};
        let mut checked = 0usize;
        reset();
        set_enabled(true);
        let mut held = FeralLU::new().feral_only();
        assert_eq!(held.params().pivoting, LuPivoting::MarkowitzSuhl);
        for (m, bump) in [(512usize, 0.25), (512, 0.4), (300, 0.3), (700, 0.2)] {
            let cols = tridiagonal_basis(m, bump);
            held.factorize_sparse(m, &cols).unwrap();
            let mut fresh = FeralLU::new().feral_only();
            fresh.factorize_sparse(m, &cols).unwrap();
            match held.lu.as_ref() {
                Some(Factored::Sparse(f)) => assert!(f.used_markowitz(), "m = {m}"),
                _ => panic!("m = {m} must take the sparse route"),
            }
            for seed in 0..3usize {
                let rhs: Vec<f64> = (0..m)
                    .map(|i| ((i * 31 + seed * 7) % 19) as f64 - 9.0)
                    .collect();
                let (mut x1, mut x2) = (rhs.clone(), rhs.clone());
                held.ftran(&mut x1).unwrap();
                fresh.ftran(&mut x2).unwrap();
                let (mut y1, mut y2) = (rhs.clone(), rhs);
                held.btran(&mut y1).unwrap();
                fresh.btran(&mut y2).unwrap();
                for i in 0..m {
                    assert_eq!(x1[i].to_bits(), x2[i].to_bits(), "m {m} ftran row {i}");
                    assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "m {m} btran row {i}");
                    checked += 2;
                }
            }
        }
        let in_place = counter(Ctr::LuInPlaceRefactors);
        set_enabled(false);
        assert_eq!(
            in_place, 3,
            "the held Suhl factor must refactor in place 3 times"
        );
        assert_eq!(checked, 2 * 3 * (512 + 512 + 300 + 700));
    }

    #[test]
    fn factorize_basis_is_bit_identical_to_the_list_path() {
        let m = 400usize;
        let tri = tridiagonal_basis(m, 0.25);
        // n = m + 50 columns: the tridiagonal columns with an explicit zero
        // appended where the row is free, plus 50 decoy unit columns.
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        let mut vals = Vec::new();
        for (k, col) in tri.iter().enumerate() {
            let mut c = col.clone();
            let z = (k + 3) % m;
            if !c.iter().any(|&(r, _)| r == z) {
                c.push((z, 0.0));
            }
            c.sort_by_key(|&(r, _)| r);
            for (r, v) in c {
                row_idx.push(r);
                vals.push(v);
            }
            col_ptr.push(row_idx.len());
        }
        for k in 0..50 {
            row_idx.push((7 * k) % m);
            vals.push(1.0);
            col_ptr.push(row_idx.len());
        }
        let sp = SparseCols::from_csc(col_ptr, row_idx, vals);
        // Basis slots in reversed order.
        let basis: Vec<usize> = (0..m).rev().collect();
        let lists: Vec<Vec<(usize, f64)>> = basis
            .iter()
            .map(|&j| {
                let (r, v) = sp.col(j);
                r.iter().zip(v).map(|(&r, &v)| (r, v)).collect()
            })
            .collect();
        let mut checked = 0usize;
        let mut compare = |sp: &SparseCols, lists: &[Vec<(usize, f64)>]| {
            let mut a = FeralLU::new().feral_only();
            let mut b = FeralLU::new().feral_only();
            a.factorize_basis(m, sp, &basis).unwrap();
            b.factorize_sparse(m, lists).unwrap();
            assert!(matches!(a.lu, Some(Factored::Sparse(_))));
            for seed in 0..4usize {
                let rhs: Vec<f64> = (0..m)
                    .map(|i| ((i * 31 + seed * 17) % 13) as f64 - 6.0)
                    .collect();
                let (mut x1, mut x2) = (rhs.clone(), rhs.clone());
                a.ftran(&mut x1).unwrap();
                b.ftran(&mut x2).unwrap();
                let (mut y1, mut y2) = (rhs.clone(), rhs);
                a.btran(&mut y1).unwrap();
                b.btran(&mut y2).unwrap();
                for i in 0..m {
                    assert_eq!(x1[i].to_bits(), x2[i].to_bits(), "ftran row {i}");
                    assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "btran row {i}");
                    checked += 2;
                }
            }
        };
        compare(&sp, &lists);
        // An unsorted column: swap the first two entries of column 5.
        let (cp, ri, vv) = sp.raw();
        let (cp, mut ri, mut vv) = (cp.to_vec(), ri.to_vec(), vv.to_vec());
        let s5 = cp[5];
        assert!(cp[6] - s5 >= 2);
        ri.swap(s5, s5 + 1);
        vv.swap(s5, s5 + 1);
        let sp2 = SparseCols::from_csc(cp, ri, vv);
        assert!(!sp2.rows_ascending());
        let lists2: Vec<Vec<(usize, f64)>> = basis
            .iter()
            .map(|&j| {
                let (r, v) = sp2.col(j);
                r.iter().zip(v).map(|(&r, &v)| (r, v)).collect()
            })
            .collect();
        compare(&sp2, &lists2);
        assert_eq!(checked, 2 * 2 * 4 * m);
    }

    #[test]
    fn sparse_solves_match_the_dense_solves_on_both_routes() {
        let mut checked = 0usize;
        for (m, want_sparse) in [(512usize, true), (6, false)] {
            let cols = tridiagonal_basis(m, 0.25);
            let mut lu = FeralLU::new().feral_only();
            lu.factorize_sparse(m, &cols).unwrap();
            assert_eq!(
                matches!(lu.lu, Some(Factored::Sparse(_))),
                want_sparse,
                "m = {m}"
            );
            let mut check = |lu: &mut FeralLU, rhs: &[(usize, f64)]| {
                for transpose in [false, true] {
                    let mut dense = vec![0.0; m];
                    for &(i, v) in rhs {
                        dense[i] += v;
                    }
                    let mut out = Vec::new();
                    if transpose {
                        lu.btran(&mut dense).unwrap();
                        lu.btran_sparse(m, rhs, &mut out).unwrap();
                    } else {
                        lu.ftran(&mut dense).unwrap();
                        lu.ftran_sparse(m, rhs, &mut out).unwrap();
                    }
                    assert!(out.windows(2).all(|w| w[0].0 < w[1].0), "unsorted support");
                    assert!(out.iter().all(|&(_, v)| v != 0.0), "explicit zero emitted");
                    let mut got = vec![0.0; m];
                    for &(i, v) in &out {
                        got[i] = v;
                    }
                    for i in 0..m {
                        let tol = 1e-12 * (1.0 + dense[i].abs());
                        assert!(
                            (got[i] - dense[i]).abs() <= tol,
                            "m {m} row {i}: {} vs {}",
                            got[i],
                            dense[i]
                        );
                        checked += 1;
                    }
                }
            };
            for r in [0, m / 2, m - 1] {
                check(&mut lu, &[(r, 1.0)]);
            }
            check(&mut lu, &[(1, 2.0), (m - 2, -3.0), (1, 0.5)]);
            // After an update: replace slot 1 with a different column.
            let mut col = vec![0.0; m];
            col[0] = 1.0;
            col[1] = 4.0;
            col[2] = -1.0;
            lu.update(1, &col).unwrap();
            check(&mut lu, &[(0, 1.0)]);
            check(&mut lu, &[(1, 1.0), (2, -2.0)]);
        }
        assert!(checked > 6000, "{checked}");
    }

    /// A tridiagonal basis of order `m`: same sparsity pattern every time, values
    /// shifted by `bump` so successive factorizations are numerically distinct.
    /// `m = 512` is above `FORCE_DENSE_M`, so this exercises the SPARSE path (the
    /// only one with a symbolic phase).
    fn tridiagonal_basis(m: usize, bump: f64) -> Vec<Vec<(usize, f64)>> {
        (0..m)
            .map(|j| {
                let mut col = Vec::with_capacity(3);
                if j > 0 {
                    col.push((j - 1, -1.0));
                }
                col.push((j, 4.0 + bump));
                if j + 1 < m {
                    col.push((j + 1, -1.0));
                }
                col
            })
            .collect()
    }

    /// Factor `cols`, solve `B x = B·1`, and assert `x == 1`. Returns the number
    /// of entries checked so the caller can prove the probe fired.
    fn factor_and_check_unit_solve(
        lu: &mut FeralLU,
        m: usize,
        cols: &[Vec<(usize, f64)>],
    ) -> usize {
        lu.factorize_sparse(m, cols).expect("factorization");
        let mut rhs = vec![0.0; m];
        for col in cols {
            for &(row, v) in col {
                rhs[row] += v;
            }
        }
        lu.ftran(&mut rhs).expect("ftran");
        for (i, x) in rhs.iter().enumerate() {
            assert!((x - 1.0).abs() < 1e-9, "row {i}: solved {x}, expected 1");
        }
        rhs.len()
    }

    #[test]
    fn the_sparse_factorization_counters_fire_and_solves_stay_exact() {
        // #1008 instrumentation: `LuSparseFactorizations` / `LuBasisNnz` /
        // `LuFactorNnz` are what produced the attribution recorded on the issue
        // (numeric LU ≈50% of LP wall, symbolic ≈11%, fill within 6% of SuperLU).
        // They are only trustworthy if they actually count the SPARSE path — a
        // silent fall to the dense route would leave them at zero and read as
        // "no factorizations happened" (CLAUDE.md §6).
        let _guard = crate::profile::test_guard();
        crate::profile::set_enabled(true);
        let m = 512; // above FORCE_DENSE_M, so this is the sparse route
        const N: u64 = 4;
        let mut checked = 0usize;

        let before = crate::profile::counter(crate::profile::Ctr::LuSparseFactorizations);
        let before_basis = crate::profile::counter(crate::profile::Ctr::LuBasisNnz);
        let before_factor = crate::profile::counter(crate::profile::Ctr::LuFactorNnz);
        let mut lu = FeralLU::new().feral_only();
        for k in 0..N {
            let cols = tridiagonal_basis(m, k as f64 * 0.25);
            checked += factor_and_check_unit_solve(&mut lu, m, &cols);
        }
        let factorizations =
            crate::profile::counter(crate::profile::Ctr::LuSparseFactorizations) - before;
        let basis_nnz = crate::profile::counter(crate::profile::Ctr::LuBasisNnz) - before_basis;
        let factor_nnz = crate::profile::counter(crate::profile::Ctr::LuFactorNnz) - before_factor;
        crate::profile::set_enabled(false);

        // Lower bounds, not equalities: these counters are process-global and
        // `set_enabled(true)` also arms them for whatever other tests are running
        // on sibling threads (`test_guard` only serializes the tests that take
        // it). Contamination can only ADD, so a lower bound is exactly as
        // mutation-sensitive as an equality here — suppressing any of the three
        // `incr` sites drives its delta to zero and fails this test — while an
        // equality would be flaky. Verified: with the `LuSparseFactorizations`
        // increment commented out this test fails.
        assert!(
            factorizations >= N,
            "{N} sparse factorizations were performed but only {factorizations} counted — \
             either the sparse route was not taken or the counter is not wired"
        );
        // A tridiagonal basis has 3m-2 stored nonzeros.
        assert!(
            basis_nnz >= N * (3 * m as u64 - 2),
            "basis nnz undercounted: {basis_nnz} < {}",
            N * (3 * m as u64 - 2)
        );
        // Any nonsingular m×m LU stores at least its m diagonal entries.
        assert!(
            factor_nnz >= N * m as u64,
            "factor nnz undercounted: {factor_nnz} < {}",
            N * m as u64
        );
        assert_eq!(checked, N as usize * m, "solved entries checked");
    }

    #[test]
    fn dense_retry_suppression_scopes_and_restores() {
        // #85: the suppression guard must (a) suppress inside the closure —
        // which also makes density_route_retry_available() false, preventing
        // retry recursion; (b) restore on exit; (c) restore on unwind.
        assert!(!route_suppressed());
        with_density_route_suppressed(|| {
            assert!(route_suppressed());
            // No recursion: inside a retry, a further retry is unavailable even
            // if the env flag were set (density_route_enabled() is false here).
            assert!(!density_route_retry_available());
            // Nesting is harmless and restores to the outer (suppressed) state.
            with_density_route_suppressed(|| assert!(route_suppressed()));
            assert!(route_suppressed());
        });
        assert!(!route_suppressed());
        // Unwind safety: a panicking solve must not leave the thread suppressed.
        let _ = std::panic::catch_unwind(|| {
            with_density_route_suppressed(|| panic!("simulated solve panic"))
        });
        assert!(!route_suppressed());
    }

    #[test]
    fn route_default_off_is_historical() {
        // Default (density_route=false) must reproduce the exact historical policy:
        // dense for every m ≤ FORCE_DENSE_M regardless of density, else feral.
        let p = LuParams::default();
        // Wide, sparse McCormick-like band basis: historically forced dense.
        assert!(route_dense_decision(225, 996 + 225, &p, false));
        // A genuinely large sparse basis: feral routes it sparse either way.
        assert!(!route_dense_decision(1000, 1000 * 4, &p, false));
        // Tiny: dense.
        assert!(route_dense_decision(8, 0, &p, false));
    }

    #[test]
    fn route_density_on_diverts_sparse_band_only() {
        let p = LuParams::default();
        // The #557 target: m=225 at ~4.4% density → now SPARSE (was dense).
        assert!(!route_dense_decision(225, 996 + 225, &p, true));
        // A truly-dense small basis (≥25% dense) in the band → still DENSE.
        let dense_nnz = 100 * 100 / 3; // ~33% dense
        assert!(route_dense_decision(100, dense_nnz, &p, true));
        // Exactly the 25% density boundary (nnz·4 == m·m) → dense (≥ gate).
        assert!(route_dense_decision(100, 100 * 100 / 4, &p, true));
        // Just below 25% → sparse.
        assert!(!route_dense_decision(100, 100 * 100 / 4 - 1, &p, true));
        // Tiny stays dense even at 0 nnz.
        assert!(route_dense_decision(16, 0, &p, true));
        // Above FORCE_DENSE_M: feral heuristic, unchanged by the flag.
        assert_eq!(
            route_dense_decision(300, 300, &p, true),
            should_use_dense_lu(300, 300, &p)
        );
    }

    // Matrix-vector B·x with B[i][j] = cols[j][i].
    fn bmatvec(cols: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        let m = cols.len();
        let mut y = vec![0.0; m];
        for (j, col) in cols.iter().enumerate() {
            for (i, &v) in col.iter().enumerate() {
                y[i] += v * x[j];
            }
        }
        y
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol)
    }

    #[test]
    fn feral_matches_dense_ftran_btran_and_update() {
        // B columns: [[2,1,0],[1,2,1],[0,1,2]] → SPD-ish nonsingular.
        let cols = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let m = 3;
        let mut fl = FeralLU::new();
        let mut dl = DenseLU::new();
        fl.factorize(m, &cols).unwrap();
        dl.factorize(m, &cols).unwrap();

        // ftran: B x = rhs.
        let rhs = [1.0, 2.0, 3.0];
        let mut xf = rhs;
        let mut xd = rhs;
        fl.ftran(&mut xf).unwrap();
        dl.ftran(&mut xd).unwrap();
        assert!(close(&xf, &xd, 1e-9), "ftran feral {xf:?} vs dense {xd:?}");
        assert!(close(&bmatvec(&cols, &xf), &rhs, 1e-9), "B·x != rhs");

        // btran: Bᵀ y = rhs.
        let mut yf = rhs;
        let mut yd = rhs;
        fl.btran(&mut yf).unwrap();
        dl.btran(&mut yd).unwrap();
        assert!(close(&yf, &yd, 1e-9), "btran feral {yf:?} vs dense {yd:?}");

        // product-form update: replace column 1 with [0,0,1] (keeps B
        // nonsingular — [1,1,1] would make it singular and feral would
        // correctly signal NeedsRefactor), then re-solve ftran.
        let newcol = [0.0, 0.0, 1.0];
        fl.update(1, &newcol).unwrap();
        dl.update(1, &newcol).unwrap();
        let mut xf2 = rhs;
        let mut xd2 = rhs;
        fl.ftran(&mut xf2).unwrap();
        dl.ftran(&mut xd2).unwrap();
        assert!(
            close(&xf2, &xd2, 1e-9),
            "post-update ftran feral {xf2:?} vs dense {xd2:?}"
        );
        let mut updated = cols.clone();
        updated[1] = newcol.to_vec();
        assert!(
            close(&bmatvec(&updated, &xf2), &rhs, 1e-9),
            "post-update B·x != rhs"
        );
    }

    #[test]
    fn multi_rhs_matches_per_column_solves() {
        // ftran_multi / btran_multi over one factorization must reproduce
        // solving each right-hand side individually.
        let cols = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let m = 3;
        let mut fl = FeralLU::new();
        fl.factorize(m, &cols).unwrap();

        let rhs0 = [1.0, 2.0, 3.0];
        let rhs1 = [3.0, 0.0, -1.0];

        // Reference: individual ftran.
        let (mut r0, mut r1) = (rhs0, rhs1);
        fl.ftran(&mut r0).unwrap();
        fl.ftran(&mut r1).unwrap();

        // Batched ftran_multi.
        let (mut b0, mut b1) = (rhs0, rhs1);
        {
            let mut batch: [&mut [f64]; 2] = [&mut b0, &mut b1];
            fl.ftran_multi(&mut batch).unwrap();
        }
        assert!(close(&b0, &r0, 1e-12) && close(&b1, &r1, 1e-12));
        // Each solved system genuinely satisfies B·x = rhs.
        assert!(close(&bmatvec(&cols, &b0), &rhs0, 1e-9));
        assert!(close(&bmatvec(&cols, &b1), &rhs1, 1e-9));

        // btran_multi likewise matches individual btran.
        let (mut y0, mut y1) = (rhs0, rhs1);
        fl.btran(&mut y0).unwrap();
        fl.btran(&mut y1).unwrap();
        let (mut c0, mut c1) = (rhs0, rhs1);
        {
            let mut batch: [&mut [f64]; 2] = [&mut c0, &mut c1];
            fl.btran_multi(&mut batch).unwrap();
        }
        assert!(close(&c0, &y0, 1e-12) && close(&c1, &y1, 1e-12));
    }

    // ---- numeric-focus: iterative refinement + condition/growth signals ----

    // Residual ‖B·x − rhs‖∞ of a candidate solution.
    fn residual_inf(cols: &[Vec<f64>], x: &[f64], rhs: &[f64]) -> f64 {
        bmatvec(cols, x)
            .iter()
            .zip(rhs)
            .map(|(bx, r)| (bx - r).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn refined_solve_matches_plain_on_well_conditioned() {
        // On a benign basis, refinement must not perturb an already-accurate
        // solution: refined == plain, both exact.
        let cols = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let m = 3;
        let mut fl = FeralLU::new().with_numeric_focus();
        fl.factorize(m, &cols).unwrap();
        let rhs = [1.0, 2.0, 3.0];
        let (mut xr, mut xp) = (rhs, rhs);
        fl.ftran_refined(&mut xr).unwrap();
        fl.ftran(&mut xp).unwrap();
        assert!(close(&xr, &xp, 1e-12), "refined {xr:?} vs plain {xp:?}");
        assert!(residual_inf(&cols, &xr, &rhs) < 1e-9);
    }

    #[test]
    fn refined_solve_valid_after_update_syncs_basis() {
        // The stale-`b` trap: after a product-form update the factor represents
        // the *updated* basis. If the retained basis is not kept in sync, the
        // refined solve forms its residual against the old matrix and corrupts
        // the answer. This asserts the refined solve satisfies the UPDATED system.
        let cols = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let m = 3;
        let mut fl = FeralLU::new().with_numeric_focus();
        fl.factorize(m, &cols).unwrap();

        let newcol = [0.0, 0.0, 1.0]; // keeps B nonsingular
        fl.update(1, &newcol).unwrap();
        let mut updated = cols.clone();
        updated[1] = newcol.to_vec();

        let rhs = [1.0, 2.0, 3.0];
        let mut x = rhs;
        fl.ftran_refined(&mut x).unwrap();
        assert!(
            residual_inf(&updated, &x, &rhs) < 1e-9,
            "refined ftran must satisfy the UPDATED basis; residual too large (stale-b?)"
        );

        // btran against the updated basis transpose likewise.
        let mut y = rhs;
        fl.btran_refined(&mut y).unwrap();
        // Bᵀ y = rhs  ⇔  residual of Bᵀ against y.
        let mut byt = vec![0.0; m];
        for (i, col) in updated.iter().enumerate() {
            byt[i] = col.iter().zip(&y).map(|(a, yj)| a * yj).sum();
        }
        let rt = byt
            .iter()
            .zip(&rhs)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0, f64::max);
        assert!(rt < 1e-9, "refined btran must satisfy updated Bᵀ");
    }

    #[test]
    fn refinement_does_not_worsen_residual_ill_conditioned() {
        // A basis with a large dynamic range across columns. Refinement can only
        // reduce (or leave) the residual, never worsen it — the safety property
        // that makes it a sound in-engine recovery step.
        // Moderate dynamic range: ill-conditioned enough to be a meaningful test,
        // but the smallest pivot (~1e-3) stays well above feral's relative
        // singular floor (zero_pivot_tol · ‖U₀‖∞ ≈ 1e-13 · 1e6), so both paths
        // factorize.
        let cols = vec![
            vec![1.0, 0.0, 0.0],
            vec![1.0, 1e6, 0.0],
            vec![1.0, 1.0, 1e-3],
        ];
        let m = 3;
        let rhs = [1.0, 1.0, 1.0];

        let mut plain = FeralLU::new();
        plain.factorize(m, &cols).unwrap();
        let mut xp = rhs;
        plain.ftran(&mut xp).unwrap();

        let mut nf = FeralLU::new().with_numeric_focus();
        nf.factorize(m, &cols).unwrap();
        let mut xr = rhs;
        nf.ftran_refined(&mut xr).unwrap();

        let rp = residual_inf(&cols, &xp, &rhs);
        let rr = residual_inf(&cols, &xr, &rhs);
        assert!(
            rr <= rp + 1e-18,
            "refined residual {rr:e} must not exceed plain {rp:e}"
        );
    }

    #[test]
    fn condition_estimate_tracks_conditioning() {
        // Identity → κ₁ ≈ 1; a diagonal with a 1e10 dynamic range → κ₁ ≈ 1e10.
        let ident = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let mut fi = FeralLU::new().with_numeric_focus();
        fi.factorize(2, &ident).unwrap();
        let ki = fi.condition_estimate().expect("numeric-focus + factorized");
        assert!((ki - 1.0).abs() < 1e-6, "κ₁(I) ≈ 1, got {ki}");

        let ill = vec![vec![1.0, 0.0], vec![0.0, 1e-10]];
        let mut fx = FeralLU::new().with_numeric_focus();
        fx.factorize(2, &ill).unwrap();
        let kx = fx.condition_estimate().expect("numeric-focus + factorized");
        assert!(kx > 1e9, "κ₁(diag(1,1e-10)) ≈ 1e10, got {kx}");

        // Off by default: no retained basis, so no estimate.
        let mut plain = FeralLU::new();
        plain.factorize(2, &ident).unwrap();
        assert!(plain.condition_estimate().is_none());
    }

    /// The basis-taking form must work on the factor the engine actually runs:
    /// `node_feral_lu()`, no numeric focus, no retained copy — precisely where
    /// `condition_estimate()` returns `None`. That gap is why κ₁ had no callers.
    #[test]
    fn condition_estimate_sparse_works_without_numeric_focus() {
        // diag(1, 1e-10) as sparse columns.
        let cols: Vec<Vec<(usize, f64)>> = vec![vec![(0, 1.0)], vec![(1, 1e-10)]];
        let mut lu = node_feral_lu().feral_only();
        lu.factorize_sparse(2, &cols).unwrap();

        // The old form is blind here — not because the basis is fine, but because
        // it insists on a retained copy this factor never made.
        assert!(
            lu.condition_estimate().is_none(),
            "no retained basis, so the no-argument form cannot estimate"
        );

        let k = lu
            .condition_estimate_sparse(2, &cols)
            .expect("the basis-taking form needs no retention");
        assert!(k > 1e9, "κ₁(diag(1,1e-10)) ≈ 1e10, got {k}");

        // And it agrees with the numeric-focus route on the same matrix, so the
        // cheap form is not a different (weaker) number.
        let dense = vec![vec![1.0, 0.0], vec![0.0, 1e-10]];
        let mut nf = FeralLU::new().feral_only().with_numeric_focus();
        nf.factorize(2, &dense).unwrap();
        let k_nf = nf.condition_estimate().expect("numeric-focus + factorized");
        let ratio = k / k_nf;
        assert!(
            (0.5..=2.0).contains(&ratio),
            "cheap κ₁ {k:e} should track the numeric-focus κ₁ {k_nf:e} (ratio {ratio})"
        );
    }

    /// A well-conditioned basis must read as well-conditioned, or the estimate
    /// carries no information: κ₁(I) ≈ 1 through the same entry point.
    #[test]
    fn condition_estimate_sparse_is_quiet_on_a_benign_basis() {
        let cols: Vec<Vec<(usize, f64)>> = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        let mut lu = node_feral_lu().feral_only();
        lu.factorize_sparse(2, &cols).unwrap();
        let k = lu.condition_estimate_sparse(2, &cols).expect("factorized");
        assert!((k - 1.0).abs() < 1e-6, "κ₁(I) ≈ 1, got {k}");
    }

    #[test]
    fn growth_is_blind_to_a_class_kappa_sees() {
        // `growth` is `‖U‖∞ / ‖U₀‖∞` -- it measures what ELIMINATION did. On a
        // diagonal matrix no elimination happens, so growth is exactly 1 no
        // matter how ill-conditioned the matrix is. κ₁ sees it immediately.
        // This is why the two signals are not interchangeable, and why a
        // growth-only trigger has a blind spot by construction rather than by
        // tuning. Measured on the 66-instance `minlplib_nl` corpus: of 328,711
        // dual optimality-confirmation points, 672 (0.2%) trip
        // `GROWTH_REFINE_TRIGGER`, while 13,768 (4.2%) have growth <= 1e4 and
        // kappa_1 > 1e10 -- the worst at growth exactly 1.000 with kappa_1 ~ 7e18.
        let ill = vec![vec![1.0, 0.0], vec![0.0, 1e-10]];

        let mut plain = FeralLU::new().feral_only();
        plain.factorize(2, &ill).unwrap();
        let g = plain.growth().expect("factorized");

        let mut nf = FeralLU::new().feral_only().with_numeric_focus();
        nf.factorize(2, &ill).unwrap();
        let k = nf.condition_estimate().expect("numeric-focus + factorized");

        assert!(
            g <= 1.0 + 1e-12,
            "growth should be ~1 on a diagonal (no elimination), got {g}"
        );
        assert!(k > 1e9, "κ₁ should be ~1e10, got {k}");
        // The trigger the engine actually uses would stay silent here.
        assert!(g <= 1e4, "growth {g} is below GROWTH_REFINE_TRIGGER=1e4");
    }

    #[test]
    fn growth_signal_available_after_factorize() {
        let cols = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let mut fl = FeralLU::new().feral_only();
        assert!(fl.growth().is_none(), "unfactorized → no growth");
        fl.factorize(2, &cols).unwrap();
        let g = fl.growth().expect("factorized");
        assert!(
            g.is_finite() && g >= 1.0,
            "growth is a ≥1 high-water ratio, got {g}"
        );
    }

    #[test]
    fn numeric_focus_off_retains_nothing() {
        // The default path must not pay retention cost or change behavior.
        let cols = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let mut fl = FeralLU::new();
        fl.factorize(2, &cols).unwrap();
        assert!(fl.retained.is_none());
        // ftran_refined with refinement off is exactly ftran.
        let rhs = [1.0, 1.0];
        let (mut a, mut b) = (rhs, rhs);
        fl.ftran_refined(&mut a).unwrap();
        fl.ftran(&mut b).unwrap();
        assert_eq!(a, b);
    }

    /// A deterministic sparse, diagonally dominant `m × m` basis: each column has
    /// its diagonal plus up to three off-diagonal entries (LCG-placed), given both
    /// densely and as sparse columns that are deliberately *non-canonical*
    /// (reversed row order, one explicit zero) so the canonicalization is exercised.
    fn sparse_basis_2153(m: usize) -> (Vec<Vec<f64>>, Vec<Vec<(usize, f64)>>) {
        let mut seed: u64 = 0x2153;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let mut dense = vec![vec![0.0; m]; m];
        for (j, col) in dense.iter_mut().enumerate() {
            col[j] = 4.0 + (j % 7) as f64;
            for k in 0..3 {
                let r = next() % m;
                if r != j {
                    col[r] = 0.25 * (k as f64 + 1.0) * if next() % 2 == 0 { 1.0 } else { -1.0 };
                }
            }
        }
        let sparse = dense
            .iter()
            .map(|col| {
                let mut c: Vec<(usize, f64)> = col
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v != 0.0)
                    .map(|(i, &v)| (i, v))
                    .collect();
                c.reverse();
                // An explicit zero on a row the column does not otherwise hold (a
                // duplicate would be summed by feral but overwritten by a dense
                // scatter -- a different matrix, not a different storage form).
                if let Some(r) = (0..m).find(|&r| col[r] == 0.0) {
                    c.push((r, 0.0));
                }
                c
            })
            .collect();
        (dense, sparse)
    }

    fn rhs_2153(m: usize) -> Vec<f64> {
        (0..m).map(|i| 1.0 + (i % 5) as f64 * 0.5).collect()
    }

    /// #2153: the sparse double-double residual is bit-identical to the dense one.
    #[test]
    fn residual_dd_sparse_matches_dense_bitwise_2153() {
        use super::super::refine::residual_matvec_dd;
        let m = 40;
        let (dense, sparse) = sparse_basis_2153(m);
        let canon = canonical_sparse_columns(m, &sparse);
        let x: Vec<f64> = (0..m).map(|i| 0.1 * i as f64 - 1.3).collect();
        let rhs = rhs_2153(m);
        let mut n_cmp = 0;
        for transpose in [false, true] {
            let a = residual_matvec_dd(&dense, &x, &rhs, transpose);
            let b = residual_matvec_dd_sparse(&canon, &x, &rhs, transpose);
            for (u, v) in a.iter().zip(&b) {
                assert_eq!(u.to_bits(), v.to_bits());
                n_cmp += 1;
            }
        }
        assert_eq!(n_cmp, 2 * m);
    }

    /// #2153: canonical columns are exactly the dense column's nonzero pattern.
    #[test]
    fn canonical_sparse_columns_match_dense_pattern_2153() {
        let m = 30;
        let (dense, sparse) = sparse_basis_2153(m);
        let canon = canonical_sparse_columns(m, &sparse);
        for (c, d) in canon.iter().zip(&dense) {
            assert_eq!(c, &sparse_of_dense(d));
        }
        // A duplicate row entry is summed, as feral's `from_sparse_columns` does.
        let dup = canonical_sparse_columns(3, &[vec![(2, 1.0), (0, 2.0), (2, 0.5)]]);
        assert_eq!(dup, vec![vec![(0, 2.0), (2, 1.5)]]);
        // Entries that cancel leave no entry.
        let gone = canonical_sparse_columns(3, &[vec![(1, 1.0), (1, -1.0)]]);
        assert_eq!(gone, vec![Vec::<(usize, f64)>::new()]);
    }

    /// #2153: in numeric-focus mode the retained basis is sparse (`O(nnz)`, not
    /// `O(m²)`), and every refined solve -- after factorize, after an update, on the
    /// sparse and the dense LU route, with and without singular-perturb hardening --
    /// is bit-identical whether the factor came from dense or sparse columns.
    #[test]
    fn numeric_focus_sparse_retention_is_bit_identical_2153() {
        let mut n_cmp = 0usize;
        // m = 12 takes feral's dense LU route, m = 400 its sparse route.
        for &m in &[12usize, 400] {
            for perturb in [false, true] {
                let (dense, sparse) = sparse_basis_2153(m);
                let mk = || {
                    let fl = FeralLU::new().with_numeric_focus();
                    if perturb {
                        fl.with_singular_perturb(HARDENING_ABS_FLOOR)
                    } else {
                        fl
                    }
                };
                let mut a = mk();
                let mut b = mk();
                a.factorize(m, &dense).unwrap();
                b.factorize_sparse(m, &sparse).unwrap();
                let nnz: usize = dense
                    .iter()
                    .map(|c| c.iter().filter(|&&v| v != 0.0).count())
                    .sum();
                for fl in [&a, &b] {
                    let rb = fl
                        .retained
                        .as_ref()
                        .expect("numeric focus retains the basis");
                    let kept: usize = rb.cols.iter().map(|c| c.len()).sum();
                    assert_eq!(kept, nnz, "retention is the nonzeros, not m² entries");
                }
                let mut entering = vec![0.0; m];
                entering[m / 2] = 3.0;
                entering[(m / 2 + 3) % m] = -0.75;
                for round in 0..2 {
                    if round == 1 {
                        let leaving = m / 2;
                        a.update(leaving, &entering).unwrap();
                        b.update(leaving, &entering).unwrap();
                    }
                    for transpose in [false, true] {
                        let mut ra = rhs_2153(m);
                        let mut rb = rhs_2153(m);
                        if transpose {
                            a.btran_refined(&mut ra).unwrap();
                            b.btran_refined(&mut rb).unwrap();
                        } else {
                            a.ftran_refined(&mut ra).unwrap();
                            b.ftran_refined(&mut rb).unwrap();
                        }
                        for (u, v) in ra.iter().zip(&rb) {
                            assert_eq!(u.to_bits(), v.to_bits(), "m={m} perturb={perturb}");
                            n_cmp += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(n_cmp, 2 * 2 * 2 * (12 + 400));
    }
}
