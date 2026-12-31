//! Provenance: discopt code adapting its port of HiGHS's `HFactor` (`crate::lp::hfactor`)
//! to the simplex; its numerical-trouble handling and constants are derived from HiGHS
//! 1.15.1's `HEkk::reinvertOnNumericalTrouble` (<https://github.com/ERGO-Code/HiGHS>,
//! Copyright (c) HiGHS, MIT License; see `THIRD_PARTY_NOTICES.md` at the repository root).
//!
//! The basis factorization through discopt's port of HiGHS's `HFactor`
//! (`crate::lp::hfactor`), behind the slot-ordered interface the simplex uses
//! (`FeralLU`'s `factorize_basis` / `ftran` / `btran` / `ftran_sparse` / `btran_sparse`
//! / `update`). Selected by `DISCOPT_LU_ENGINE` (default `hfactor`; `feral` opts out); see
//! `linsolve.rs` `hfactor_engine_enabled`.
//!
//! # The slot / row correspondence
//!
//! The simplex numbers its basic variables by **slot** (`basis[slot]` = column), and
//! FTRAN results are read by slot. `HFactor` factors the slot columns (as the structural
//! matrix, `basic_index = 0..m`) and orders its result by **pivot row**: after a build,
//! slot `s` is pivoted on row `permute[s]`. So FTRAN output is gathered through
//! `permute`, and BTRAN input (indexed by slot) is scattered through it. A
//! Forrest-Tomlin update at slot `s` replaces the variable at row `permute[s]` and
//! keeps the correspondence, so `permute` is fixed between builds.
//!
//! # Update
//!
//! `HFactor::update_ft` needs the entering column's FTRAN and the pivot row's BTRAN with
//! their partially transformed values packed (`HVector::pack`, captured inside the
//! solves). The simplex's `update(leaving_slot, entering_col)` hands over only the
//! column, but it has just solved both: the pivot row `ρ = e_rᵀB⁻¹` with a unit
//! `btran_sparse` and the entering column with `ftran_sparse`. Those solves keep their
//! packed parts here (the last unit BTRAN, keyed by its row; the last
//! `FTRAN_CACHE` FTRANs, keyed by their right-hand side), and `update` uses them when
//! they match; otherwise it re-solves (`LuHFactorUpdateResolves`).
//!
//! # Numerical trouble
//!
//! As HiGHS (`HEkk::reinvertOnNumericalTrouble`, called from `HEkkDual::updateVerify`
//! and `HEkkPrimal`): the pivot computed column-wise (`aq` at the pivot row) and
//! row-wise (the pivot row of `B⁻¹` times the entering column) must agree to a
//! relative `1e-7`. When they do not and the factor has been updated since its build,
//! the update is refused, so the caller refactorizes, and the Markowitz pivot threshold
//! of the next builds is raised: from below the default `0.1` by 5x up to `0.1`; from
//! `0.1` by 5x up to `0.5` when fewer than 10 updates were made. `FeralLU` carries the
//! threshold across builds of one solver.
//!
//! # What is not supported
//!
//! The numeric-focus (refined solves against a retained basis) and singular-perturb
//! modes stay on feral, and a rank-deficient basis is reported as
//! [`LinError::Singular`] (HiGHS would complete it with logicals, which the simplex's
//! slot basis has no place for). A caller that can use the completed basis asks for it
//! with [`complete_basis`].

use super::linsolve::LinError;
use crate::lp::hfactor::solve::HVector;
use crate::lp::hfactor::{ColMatrix, HFactor, DEFAULT_PIVOT_THRESHOLD, DEFAULT_PIVOT_TOLERANCE};

/// HiGHS `kRunningAverageMultiplier`, for the expected-density estimates.
const RUNNING_AVERAGE_MULTIPLIER: f64 = 0.05;
/// An update whose pivot `|aq[row]|` is at or below this is refused (`Singular`), so the
/// caller refactorizes instead of building a factor around a near-zero pivot.
const MIN_UPDATE_PIVOT: f64 = 1e-10;
/// HiGHS `kNumericalTroubleTolerance`.
const NUMERICAL_TROUBLE_TOLERANCE: f64 = 1e-7;
/// HiGHS `kPivotThresholdChangeFactor` / `kMaxPivotThreshold`.
const PIVOT_THRESHOLD_CHANGE_FACTOR: f64 = 5.0;
const MAX_PIVOT_THRESHOLD: f64 = crate::lp::hfactor::MAX_PIVOT_THRESHOLD;
/// Recent FTRANs kept for the update (the entering column's, then possibly a DSE or
/// bound-flip solve after it).
const FTRAN_CACHE: usize = 3;

/// HiGHS `HEkk::reinvertOnNumericalTrouble`: whether the pivot computed column-wise
/// (`alpha_col`) and row-wise (`alpha_row`) disagree beyond a relative `1e-7` with the
/// factor updated since its build (`updates > 0`); when they do, `threshold` (the
/// Markowitz pivot threshold of the next builds) is raised as HiGHS raises it. A NaN or
/// zero comparison counts as disagreement.
pub(crate) fn reinvert_on_numerical_trouble(
    threshold: &mut f64,
    alpha_col: f64,
    alpha_row: f64,
    updates: usize,
) -> bool {
    let (abs_col, abs_row) = (alpha_col.abs(), alpha_row.abs());
    let measure = (abs_col - abs_row).abs() / abs_col.min(abs_row);
    let trouble = measure.is_nan() || measure > NUMERICAL_TROUBLE_TOLERANCE;
    if !(trouble && updates > 0) {
        return false;
    }
    crate::profile::incr(crate::profile::Ctr::LuHFactorNumericalTrouble);
    let t = *threshold;
    let raised = if t < DEFAULT_PIVOT_THRESHOLD {
        (t * PIVOT_THRESHOLD_CHANGE_FACTOR).min(DEFAULT_PIVOT_THRESHOLD)
    } else if t < MAX_PIVOT_THRESHOLD && updates < 10 {
        (t * PIVOT_THRESHOLD_CHANGE_FACTOR).min(MAX_PIVOT_THRESHOLD)
    } else {
        t
    };
    if raised != t {
        crate::profile::incr(crate::profile::Ctr::LuHFactorThresholdRaised);
        *threshold = raised;
    }
    true
}

/// A solve's packed partial result (what `update_ft` reads) and its final nonzeros by
/// row, with the right-hand side that produced it.
#[derive(Clone, Debug, Default)]
struct PackedSolve {
    /// The right-hand side, `(row or pivot row, value)` ascending.
    key: Vec<(i32, f64)>,
    pack_index: Vec<i32>,
    pack_value: Vec<f64>,
    /// Final nonzeros, `(row, value)`, in the solve's index order.
    result: Vec<(i32, f64)>,
}

impl PackedSolve {
    fn capture(v: &HVector, key: Vec<(i32, f64)>) -> Self {
        let mut p = PackedSolve::default();
        p.recapture(v, key.into_iter());
        p
    }

    /// [`Self::capture`] into this solve's buffers, reusing their allocations: the
    /// same contents, without three allocations per solve.
    fn recapture(&mut self, v: &HVector, key: impl Iterator<Item = (i32, f64)>) {
        let n = v.pack_count.max(0) as usize;
        self.key.clear();
        self.key.extend(key);
        self.result.clear();
        if v.count >= 0 {
            for k in 0..v.count as usize {
                let i = v.index[k];
                let x = v.array[i as usize];
                if x != 0.0 {
                    self.result.push((i, x));
                }
            }
        } else {
            for (i, &x) in v.array.iter().enumerate() {
                if x != 0.0 {
                    self.result.push((i as i32, x));
                }
            }
        }
        self.pack_index.clear();
        self.pack_index.extend_from_slice(&v.pack_index[..n]);
        self.pack_value.clear();
        self.pack_value.extend_from_slice(&v.pack_value[..n]);
    }

    /// Only what `update_ft` reads, for a caller that keeps the result itself.
    fn recapture_packed(&mut self, v: &HVector) {
        let n = v.pack_count.max(0) as usize;
        self.key.clear();
        self.result.clear();
        self.pack_index.clear();
        self.pack_index.extend_from_slice(&v.pack_index[..n]);
        self.pack_value.clear();
        self.pack_value.extend_from_slice(&v.pack_value[..n]);
    }

    fn value_at(&self, row: i32) -> f64 {
        self.result.iter().find(|e| e.0 == row).map_or(0.0, |e| e.1)
    }
}

/// A built `HFactor` of the slot basis, with its solve buffers.
#[derive(Clone, Debug)]
pub(crate) struct HFactorLu {
    m: usize,
    f: HFactor,
    /// The basis matrix of the last build (kept for its buffers).
    a: ColMatrix,
    /// `permute[slot]` = the row slot `slot` is pivoted on.
    permute: Vec<i32>,
    /// The inverse: `row_to_slot[row]` = the slot pivoted on `row`.
    row_to_slot: Vec<i32>,
    /// Work vectors: `v` for solves, `aq`/`ep` for an update's packed solves.
    v: HVector,
    aq: HVector,
    ep: HVector,
    /// The Markowitz pivot threshold this factor was built with.
    pivot_threshold: f64,
    /// Updates since the build.
    updates: usize,
    /// Packed solves the next update can use (see the module docs).
    ftran_cache: Vec<PackedSolve>,
    btran_cache: Option<(i32, PackedSolve)>,
    /// Buffers of retired packed solves, reused by the next capture.
    ftran_spare: Option<PackedSolve>,
    btran_spare: Option<PackedSolve>,
    /// The packed parts (no result, no key) of the last [`Self::ftran_pivot_col`] and
    /// [`Self::btran_pivot_row`], the latter with its row: what
    /// [`Self::update_pivot`] uses.
    pivot_col: Option<PackedSolve>,
    pivot_row: Option<(i32, PackedSolve)>,
    /// Running result densities of FTRAN and BTRAN (HiGHS's `col_aq_density` /
    /// `row_ep_density`), the expected density handed to the next solve.
    ftran_density: f64,
    btran_density: f64,
    /// HiGHS's synthetic tick of the most recent solve through [`Self::ftran`],
    /// [`Self::btran`], [`Self::ftran_sparse_ordered`] or [`Self::btran_sparse`]
    /// (`HVector::synthetic_tick`): what the simplex charges to the refactorization
    /// clock for the solves HiGHS charges (#2705).
    last_solve_tick: f64,
    /// The solve ticks the simplex charged since the build (HiGHS
    /// `HEkk::total_synthetic_tick_`, reset by `resetSyntheticClock` at each build):
    /// a fresh factor starts at zero, so every rebuild path resets it.
    charged_ticks: f64,
}

/// How a set of columns that is not a basis becomes one (see [`complete_basis`]).
pub(crate) struct BasisCompletion {
    /// Positions of the given columns left without a pivot: they leave.
    pub(crate) dropped: Vec<usize>,
    /// Rows left without a pivot: a logical of each enters.
    pub(crate) rows: Vec<usize>,
}

/// Which of the columns `cols` to drop, and which rows to give a logical, so that the
/// rest is a nonsingular `m x m` basis: HiGHS's rank-deficiency handling
/// (`HFactor::buildHandleRankDeficiency`), which also takes fewer or more than `m`
/// columns (`num_basic != num_row`). Both lists are empty for a nonsingular basis.
/// `None` on an entry out of range or not finite.
pub(crate) fn complete_basis<I, C>(m: usize, cols: I) -> Option<BasisCompletion>
where
    I: Iterator<Item = C>,
    C: Iterator<Item = (usize, f64)>,
{
    let mut a = ColMatrix {
        num_col: 0,
        num_row: m as i32,
        start: vec![0],
        index: Vec::new(),
        value: Vec::new(),
    };
    for col in cols {
        for (r, v) in col {
            if r >= m || !v.is_finite() {
                return None;
            }
            if v != 0.0 {
                a.index.push(r as i32);
                a.value.push(v);
            }
        }
        a.start.push(a.index.len() as i32);
        a.num_col += 1;
    }
    let nb = a.num_col as usize;
    if m == 0 {
        // The factorization reads the links of a first row.
        return Some(BasisCompletion {
            dropped: (0..nb).collect(),
            rows: Vec::new(),
        });
    }
    let mut f = HFactor::setup(
        &a,
        a.num_col,
        DEFAULT_PIVOT_THRESHOLD,
        DEFAULT_PIVOT_TOLERANCE,
    );
    let mut basic: Vec<i32> = (0..a.num_col).collect();
    f.build(&a, &mut basic);
    if f.rank_deficiency == 0 && nb == m {
        return Some(BasisCompletion {
            dropped: Vec::new(),
            rows: Vec::new(),
        });
    }
    // Entries past the given columns (or rows) are the padding of a non-square set.
    let below = |v: &[i32], n: usize| v.iter().map(|&k| k as usize).filter(|&k| k < n).collect();
    let out = BasisCompletion {
        dropped: below(&f.col_with_no_pivot, nb),
        rows: below(&f.row_with_no_pivot, m),
    };
    (nb - out.dropped.len() + out.rows.len() == m).then_some(out)
}

impl HFactorLu {
    /// Factor the basis whose slot columns are `cols[slot]` (`(row, value)` lists).
    #[cfg(test)]
    pub(crate) fn factor(
        m: usize,
        cols: &[Vec<(usize, f64)>],
        pivot_threshold: f64,
    ) -> Result<Self, LinError> {
        Self::factor_cols(
            m,
            cols.iter().map(|c| c.iter().copied()),
            pivot_threshold,
            None,
        )
    }

    /// Factor the basis whose slot columns `cols` yields, in slot order. `prev`, a
    /// factor of the same dimension this one replaces, lends its solve vectors and
    /// packed-solve buffers (all clean between solves), so a refactorization does not
    /// reallocate and zero them; the factor itself is built from scratch either way.
    pub(crate) fn factor_cols<I, C>(
        m: usize,
        cols: I,
        pivot_threshold: f64,
        prev: Option<Box<HFactorLu>>,
    ) -> Result<Self, LinError>
    where
        I: Iterator<Item = C>,
        C: Iterator<Item = (usize, f64)>,
    {
        // A previous factor of the same size lends its buffers: the basis matrix, the
        // `HFactor` work arrays (set up once, as HiGHS does), the permutation and the
        // solve vectors. Its last build succeeded (a failed one leaves no factor).
        let prev = prev.filter(|p| p.m == m).map(|p| *p);
        let (mut a, f, mut permute, mut row_to_slot, spare) = match prev {
            Some(p) => (
                p.a,
                Some(p.f),
                p.permute,
                p.row_to_slot,
                Some((
                    p.v,
                    p.aq,
                    p.ep,
                    p.ftran_cache.into_iter().next(),
                    p.btran_spare,
                )),
            ),
            None => (
                ColMatrix {
                    num_col: m as i32,
                    num_row: m as i32,
                    start: Vec::with_capacity(m + 1),
                    index: Vec::new(),
                    value: Vec::new(),
                },
                None,
                Vec::new(),
                Vec::new(),
                None,
            ),
        };
        a.start.clear();
        a.index.clear();
        a.value.clear();
        a.start.push(0i32);
        for col in cols {
            for (r, v) in col {
                if r >= m || !v.is_finite() {
                    return Err(LinError::Backend(format!(
                        "hfactor: entry ({r}, {v}) out of range or not finite (m = {m})"
                    )));
                }
                if v != 0.0 {
                    a.index.push(r as i32);
                    a.value.push(v);
                }
            }
            a.start.push(a.index.len() as i32);
        }
        let mut f = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::LuHfSetup);
            match f {
                Some(mut f) => {
                    f.setup_reuse(&a, m as i32, pivot_threshold, DEFAULT_PIVOT_TOLERANCE);
                    f
                }
                None => HFactor::setup(&a, m as i32, pivot_threshold, DEFAULT_PIVOT_TOLERANCE),
            }
        };
        let mut basic: Vec<i32> = (0..m as i32).collect();
        let rank_def = {
            let _t = crate::profile::Timer::new(crate::profile::Phase::LuHfBuild);
            f.build(&a, &mut basic)
        };
        if rank_def != 0 {
            return Err(LinError::Singular);
        }
        permute.clone_from(&f.permute);
        row_to_slot.clear();
        row_to_slot.resize(m, 0);
        for (s, &r) in permute.iter().enumerate() {
            row_to_slot[r as usize] = s as i32;
        }
        let (v, aq, ep, ftran_spare, btran_spare) = spare.unwrap_or_else(|| {
            (
                HVector::new(m as i32),
                HVector::new(m as i32),
                HVector::new(m as i32),
                None,
                None,
            )
        });
        debug_assert!(
            [&v, &aq, &ep]
                .iter()
                .all(|h| h.array.iter().all(|x| x.to_bits() == 0)),
            "recycled solve vectors not clean"
        );
        Ok(HFactorLu {
            m,
            f,
            a,
            permute,
            row_to_slot,
            v,
            aq,
            ep,
            ftran_density: 0.0,
            btran_density: 0.0,
            last_solve_tick: 0.0,
            charged_ticks: 0.0,
            pivot_threshold,
            updates: 0,
            ftran_cache: Vec::with_capacity(FTRAN_CACHE),
            btran_cache: None,
            ftran_spare,
            btran_spare,
            pivot_col: None,
            pivot_row: None,
        })
    }

    /// Entries a full solve touches: `L`, `U` and the row etas.
    pub(crate) fn factor_nnz(&self) -> usize {
        self.f.l_index.len() + self.f.u_index.len() + self.f.pf_index.len() + self.m
    }

    fn note(density: &mut f64, count: i32, m: usize) {
        let local = if count < 0 {
            1.0
        } else {
            count as f64 / m.max(1) as f64
        };
        *density =
            (1.0 - RUNNING_AVERAGE_MULTIPLIER) * *density + RUNNING_AVERAGE_MULTIPLIER * local;
    }

    /// `B x = rhs` in place: `rhs` holds the right-hand side by constraint row on entry
    /// and `x` by slot on return.
    pub(crate) fn ftran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        let m = self.m;
        let v = &mut self.v;
        v.count = -1;
        v.clear();
        v.array[..m].copy_from_slice(&rhs[..m]);
        v.count = -1;
        // Keep the packed parts for an update of this column (see the module docs).
        let key: Vec<(i32, f64)> = rhs[..m]
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.0)
            .map(|(i, &x)| (i as i32, x))
            .collect();
        v.pack_flag = true;
        self.f.ftran_call(v, 1.0);
        self.last_solve_tick = v.synthetic_tick;
        Self::note(&mut self.ftran_density, v.count, m);
        if self.ftran_cache.len() == FTRAN_CACHE {
            self.ftran_cache.remove(0);
        }
        self.ftran_cache.push(PackedSolve::capture(v, key));
        for (s, x) in rhs.iter_mut().enumerate().take(m) {
            *x = v.array[self.permute[s] as usize];
        }
        v.count = -1;
        v.clear();
        Ok(())
    }

    /// `Bᵀ y = rhs` in place: `rhs` holds the right-hand side by slot on entry and `y`
    /// by constraint row on return.
    pub(crate) fn btran(&mut self, rhs: &mut [f64]) -> Result<(), LinError> {
        let m = self.m;
        let v = &mut self.v;
        v.count = -1;
        v.clear();
        let mut nz = 0usize;
        let mut unit_row = None;
        for (s, &x) in rhs.iter().enumerate().take(m) {
            if x != 0.0 {
                nz += 1;
                unit_row = (x == 1.0).then(|| self.permute[s]);
            }
            v.array[self.permute[s] as usize] = x;
        }
        // A unit right-hand side is a pivot row `e_rᵀB⁻¹`: keep its packed parts.
        let unit_row = if nz == 1 { unit_row } else { None };
        v.count = -1;
        v.pack_flag = unit_row.is_some();
        self.f.btran_call(v, 1.0);
        self.last_solve_tick = v.synthetic_tick;
        Self::note(&mut self.btran_density, v.count, m);
        if let Some(row) = unit_row {
            self.btran_cache = Some((row, PackedSolve::capture(v, vec![(row, 1.0)])));
        }
        rhs[..m].copy_from_slice(&v.array[..m]);
        v.count = -1;
        v.clear();
        Ok(())
    }

    /// Load sparse entries into a cleared `v` (repeats accumulate), with an index
    /// list. An index whose partial sum returned to exactly 0 and was then hit again
    /// would be listed twice, so the list is deduplicated; a sum that cancels to 0
    /// stays listed, which the solves tolerate (they skip zeros).
    fn load(v: &mut HVector, entries: impl Iterator<Item = (usize, f64)>) {
        v.count = 0;
        let mut repeats = false;
        for (i, x) in entries {
            if x == 0.0 {
                continue;
            }
            // Any repeated index reaches the `else` branch at least once (its first
            // hit left a nonzero), so `repeats` catches every duplicate.
            if v.array[i] == 0.0 {
                v.index[v.count as usize] = i as i32;
                v.count += 1;
            } else {
                repeats = true;
            }
            v.array[i] += x;
        }
        if repeats {
            let n = v.count as usize;
            v.index[..n].sort_unstable();
            let mut w = 0usize;
            for k in 0..n {
                if k == 0 || v.index[k] != v.index[k - 1] {
                    v.index[w] = v.index[k];
                    w += 1;
                }
            }
            v.count = w as i32;
        }
    }

    /// Sparse `B x = rhs` (`rhs` by constraint row): the nonzeros of `x` by slot,
    /// ascending, into `out`.
    pub(crate) fn ftran_sparse(
        &mut self,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        self.ftran_sparse_ordered(rhs, out, true)
    }

    /// [`Self::ftran_sparse`] with `out` in the solve's own index order when `sorted` is
    /// false: the same entries, for a caller that uses them one at a time (HiGHS never
    /// sorts a solve result).
    pub(crate) fn ftran_sparse_ordered(
        &mut self,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
        sorted: bool,
    ) -> Result<(), LinError> {
        let m = self.m;
        let v = &mut self.v;
        // `v` is all zero between solves (cleared through its index list after each),
        // so only its scalars need resetting here; a dense clear would write all `m`.
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        Self::load(v, rhs.iter().copied());
        // The right-hand side, ascending by row (the update's cache key).
        let mut slot = self.ftran_spare.take().unwrap_or_default();
        slot.key.clear();
        slot.key.extend(
            (0..v.count as usize)
                .map(|k| (v.index[k], v.array[v.index[k] as usize]))
                .filter(|e| e.1 != 0.0),
        );
        slot.key.sort_unstable_by_key(|e| e.0);
        v.pack_flag = true;
        self.f.ftran_call(v, self.ftran_density);
        self.last_solve_tick = v.synthetic_tick;
        let key = std::mem::take(&mut slot.key);
        slot.recapture(v, key.into_iter());
        if self.ftran_cache.len() == FTRAN_CACHE {
            self.ftran_spare = Some(self.ftran_cache.remove(0));
        }
        self.ftran_cache.push(slot);
        Self::note(&mut self.ftran_density, v.count, m);
        // Row -> slot through the inverse of `permute` (ascending by slot if asked).
        if sorted {
            gather_sorted(v, m, Some((&self.permute, &self.row_to_slot)), out);
        } else {
            out.clear();
            let row_to_slot = &self.row_to_slot;
            gather(v, m, |row| row_to_slot[row] as usize, out);
        }
        v.clear();
        Ok(())
    }

    /// [`Self::ftran_sparse_ordered`] (unsorted) for a solve the update never reuses,
    /// such as the dual steepest-edge `τ = B⁻¹ρᵀ`: no packed copy, no cache entry and
    /// no sorted key. The solve itself, its density note and its tick are the same, so
    /// the result is the same bit for bit; only the bookkeeping for
    /// [`Self::update`]'s reuse is skipped, and the cache keeps the entries it had.
    pub(crate) fn ftran_sparse_uncached(
        &mut self,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        let m = self.m;
        let v = &mut self.v;
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        Self::load(v, rhs.iter().copied());
        v.pack_flag = false;
        self.f.ftran_call(v, self.ftran_density);
        self.last_solve_tick = v.synthetic_tick;
        Self::note(&mut self.ftran_density, v.count, m);
        out.clear();
        let row_to_slot = &self.row_to_slot;
        gather(v, m, |row| row_to_slot[row] as usize, out);
        v.clear();
        Ok(())
    }

    /// Sparse `Bᵀ y = rhs` (`rhs` by slot): the nonzeros of `y` by constraint row,
    /// ascending, into `out`.
    pub(crate) fn btran_sparse(
        &mut self,
        rhs: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) -> Result<(), LinError> {
        let m = self.m;
        let permute = &self.permute;
        let v = &mut self.v;
        // Clean between solves; see `ftran_sparse`.
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        Self::load(v, rhs.iter().map(|&(s, x)| (permute[s] as usize, x)));
        // A unit right-hand side is the pivot row `ρ = e_rᵀB⁻¹`: keep its packed parts.
        let unit_row = (rhs.len() == 1 && rhs[0].1 == 1.0).then(|| permute[rhs[0].0]);
        v.pack_flag = unit_row.is_some();
        self.f.btran_call(v, self.btran_density);
        self.last_solve_tick = v.synthetic_tick;
        if let Some(row) = unit_row {
            let mut slot = match self.btran_cache.take() {
                Some((_, p)) => p,
                None => self.btran_spare.take().unwrap_or_default(),
            };
            slot.recapture(v, std::iter::once((row, 1.0)));
            self.btran_cache = Some((row, slot));
        }
        Self::note(&mut self.btran_density, v.count, m);
        gather_sorted(v, m, None, out);
        v.clear();
        Ok(())
    }

    /// `||e_slotᵀB⁻¹||²` and its nonzero count, for exact DSE weights (HiGHS
    /// `HEkk::computeDualSteepestEdgeWeight`): [`Self::btran_sparse`] of the unit vector
    /// without the result list, its sort, or the packed copy kept for an update. The sum
    /// runs over the nonzeros in ascending row order, the order `btran_sparse`'s sorted
    /// result gave, so the weight is bit for bit the one that path computes; the density
    /// note is the same.
    pub(crate) fn btran_unit_norm2(&mut self, slot: usize) -> (f64, usize) {
        let m = self.m;
        let row = self.permute[slot];
        let v = &mut self.v;
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        v.array[row as usize] = 1.0;
        v.index[0] = row;
        v.count = 1;
        self.f.btran_call(v, self.btran_density);
        Self::note(&mut self.btran_density, v.count, m);
        let (mut sum, mut nz) = (0.0f64, 0usize);
        // `gather_sorted`'s two orders: by array position for a dense result, by the
        // sorted index list otherwise. Both are ascending by row.
        if v.count < 0 || v.count as usize > m / 16 {
            for &x in &v.array[..m] {
                if x != 0.0 {
                    sum += x * x;
                    nz += 1;
                }
            }
        } else {
            let n = v.count as usize;
            v.index[..n].sort_unstable();
            for k in 0..n {
                let x = v.array[v.index[k] as usize];
                if x != 0.0 {
                    sum += x * x;
                    nz += 1;
                }
            }
        }
        v.clear();
        (sum, nz)
    }

    /// The synthetic tick of the most recent solve (see `last_solve_tick`).
    pub(crate) fn last_solve_tick(&self) -> f64 {
        self.last_solve_tick
    }

    /// Charge `tick` to this factor's refactorization clock (HiGHS's
    /// `total_synthetic_tick_ += ...`).
    pub(crate) fn charge_ticks(&mut self, tick: f64) {
        self.charged_ticks += tick;
    }

    /// `(charged, build)`: the solve ticks charged since the build and the build's own
    /// synthetic tick (HiGHS `total_synthetic_tick_` / `build_synthetic_tick_`).
    pub(crate) fn synthetic_clock(&self) -> (f64, f64) {
        (self.charged_ticks, self.f.build_synthetic_tick)
    }

    /// The Markowitz pivot threshold the next build should use: this factor's, raised
    /// when an update met numerical trouble.
    pub(crate) fn pivot_threshold(&self) -> f64 {
        self.pivot_threshold
    }

    /// The packed FTRAN of `entering_col` (dense, by constraint row): from the cache
    /// when one of the recent FTRANs had exactly this right-hand side, else solved now.
    fn packed_ftran(&mut self, entering_col: &[f64]) -> PackedSolve {
        let m = self.m;
        let nnz = entering_col[..m].iter().filter(|x| **x != 0.0).count();
        if let Some(k) = self.ftran_cache.iter().rposition(|c| {
            c.key.len() == nnz && c.key.iter().all(|&(i, x)| entering_col[i as usize] == x)
        }) {
            return self.ftran_cache.swap_remove(k);
        }
        crate::profile::incr(crate::profile::Ctr::LuHFactorUpdateResolves);
        let aq = &mut self.aq;
        aq.count = -1;
        aq.clear();
        Self::load(
            aq,
            entering_col[..m]
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0.0)
                .map(|(i, &x)| (i, x)),
        );
        let key = (0..aq.count as usize)
            .map(|k| (aq.index[k], aq.array[aq.index[k] as usize]))
            .collect();
        aq.pack_flag = true;
        self.f.ftran_call(aq, self.ftran_density);
        let out = PackedSolve::capture(aq, key);
        aq.count = -1;
        aq.clear();
        out
    }

    /// The packed BTRAN of `e_row`: from the cache when the last unit BTRAN was this
    /// row's, else solved now.
    fn packed_btran(&mut self, row: i32) -> PackedSolve {
        if let Some((r, c)) = self.btran_cache.take() {
            if r == row {
                return c;
            }
        }
        crate::profile::incr(crate::profile::Ctr::LuHFactorUpdateResolves);
        let ep = &mut self.ep;
        ep.count = -1;
        ep.clear();
        ep.array[row as usize] = 1.0;
        ep.index[0] = row;
        ep.count = 1;
        ep.pack_flag = true;
        self.f.btran_call(ep, self.btran_density);
        let out = PackedSolve::capture(ep, vec![(row, 1.0)]);
        ep.count = -1;
        ep.clear();
        out
    }

    /// The basis change at `leaving_slot` to the column `entering_col` (dense, by
    /// constraint row): a Forrest-Tomlin update, refused (so the caller refactorizes)
    /// on a near-zero pivot or on numerical trouble (see the module docs).
    pub(crate) fn update(
        &mut self,
        leaving_slot: usize,
        entering_col: &[f64],
    ) -> Result<(), LinError> {
        let row = self.permute[leaving_slot];
        let aq = self.packed_ftran(entering_col);
        let ep = self.packed_btran(row);
        let r = self.update_with(row, entering_col, &aq, &ep);
        self.ftran_cache.clear();
        self.btran_cache = None;
        self.pivot_col = None;
        self.pivot_row = None;
        self.ftran_spare = Some(aq);
        self.btran_spare = Some(ep);
        r
    }

    /// The dual loop's pivot row `ρ = e_slotᵀB⁻¹`, into `rho` (by constraint row, all
    /// zero on entry) and its nonzeros, ascending, into `nz`: [`Self::btran_sparse`]'s
    /// values bit for bit, without its copies (#2795). `rho` trades places with the
    /// solve vector.
    pub(crate) fn btran_pivot_row(&mut self, slot: usize, rho: &mut Vec<f64>, nz: &mut Vec<usize>) {
        let m = self.m;
        let row = self.permute[slot];
        let v = &mut self.v;
        assert_eq!(rho.len(), v.array.len());
        debug_assert!(
            v.array.iter().chain(rho.iter()).all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        v.array[row as usize] = 1.0;
        v.index[0] = row;
        v.count = 1;
        v.pack_flag = true;
        self.f.btran_call(v, self.btran_density);
        self.last_solve_tick = v.synthetic_tick;
        let mut pack = match self.pivot_row.take() {
            Some((_, p)) => p,
            None => self.btran_spare.take().unwrap_or_default(),
        };
        pack.recapture_packed(v);
        self.pivot_row = Some((row, pack));
        Self::note(&mut self.btran_density, v.count, m);
        nz.clear();
        // Ascending either way, as `gather_sorted`.
        if v.count < 0 || v.count as usize > m / 16 {
            for (i, x) in v.array.iter_mut().enumerate() {
                if *x != 0.0 {
                    nz.push(i);
                } else {
                    *x = 0.0; // a -0.0 would survive the caller's clear
                }
            }
        } else {
            let array = &v.array;
            nz.extend(
                v.index[..v.count as usize]
                    .iter()
                    .map(|&i| i as usize)
                    .filter(|&i| array[i] != 0.0),
            );
            nz.sort_unstable();
        }
        std::mem::swap(&mut v.array, rho);
        v.clear_scalars();
    }

    /// The dual loop's entering column `B⁻¹ a_q` (`rows`/`vals`: the column), into `x`
    /// (by slot, all zero on entry) and its nonzero slots into `nz`:
    /// [`Self::ftran_sparse_ordered`]'s unsorted result without its copies (#2795).
    pub(crate) fn ftran_pivot_col(
        &mut self,
        rows: &[usize],
        vals: &[f64],
        x: &mut [f64],
        nz: &mut Vec<usize>,
    ) {
        let v = &mut self.v;
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        Self::load(v, rows.iter().copied().zip(vals.iter().copied()));
        v.pack_flag = true;
        self.f.ftran_call(v, self.ftran_density);
        self.last_solve_tick = v.synthetic_tick;
        let mut pack = self
            .pivot_col
            .take()
            .or_else(|| self.ftran_spare.take())
            .unwrap_or_default();
        pack.recapture_packed(v);
        self.pivot_col = Some(pack);
        Self::note(&mut self.ftran_density, v.count, self.m);
        nz.clear();
        debug_assert!(v.count >= 0);
        for &i in &v.index[..v.count.max(0) as usize] {
            let xi = v.array[i as usize];
            if xi != 0.0 {
                let slot = self.row_to_slot[i as usize] as usize;
                x[slot] = xi;
                nz.push(slot);
            }
        }
        v.clear();
    }

    /// The steepest-edge solve `τ = B⁻¹ρ`, read only where the weight update needs it:
    /// `out[k] = τ[slots[k]]`. Returns the number of nonzeros of `τ`. The values are
    /// [`Self::ftran_sparse_uncached`]'s bit for bit (#2795).
    pub(crate) fn ftran_dse(
        &mut self,
        rho: &[f64],
        rho_nz: &[usize],
        slots: &[usize],
        out: &mut Vec<f64>,
    ) -> usize {
        let v = &mut self.v;
        debug_assert!(
            v.array.iter().all(|x| x.to_bits() == 0),
            "solve vector not clean"
        );
        v.clear_scalars();
        for (k, &i) in rho_nz.iter().enumerate() {
            v.index[k] = i as i32;
            v.array[i] = rho[i];
        }
        v.count = rho_nz.len() as i32;
        self.f.ftran_call(v, self.ftran_density);
        self.last_solve_tick = v.synthetic_tick;
        Self::note(&mut self.ftran_density, v.count, self.m);
        out.clear();
        out.extend(slots.iter().map(|&s| v.array[self.permute[s] as usize]));
        debug_assert!(v.count >= 0);
        let nnz = v.count.max(0) as usize;
        debug_assert!(v.index[..nnz].iter().all(|&i| v.array[i as usize] != 0.0));
        v.clear();
        nnz
    }

    /// [`Self::update`] for the pivot whose row and column the last
    /// [`Self::btran_pivot_row`] and [`Self::ftran_pivot_col`] solved, `alpha` the pivot
    /// element from the column. The caller has compared it with the row's
    /// (`FeralLU::pivot_in_trouble`), so it is not compared again here. `None` when
    /// those solves are not of this pivot: the caller uses [`Self::update`].
    pub(crate) fn update_pivot(
        &mut self,
        leaving_slot: usize,
        alpha: f64,
    ) -> Option<Result<(), LinError>> {
        let row = self.permute[leaving_slot];
        let aq = self.pivot_col.take()?;
        let (_, ep) = self.pivot_row.take().filter(|p| p.0 == row)?;
        let res = if alpha.is_nan() || alpha.abs() <= MIN_UPDATE_PIVOT {
            Err(LinError::Singular)
        } else {
            self.f.update_ft_packed(
                &aq.pack_index,
                &aq.pack_value,
                alpha,
                &ep.pack_index,
                &ep.pack_value,
                row,
            );
            self.updates += 1;
            Ok(())
        };
        self.ftran_cache.clear();
        self.btran_cache = None;
        self.ftran_spare = Some(aq);
        self.btran_spare = Some(ep);
        Some(res)
    }

    fn update_with(
        &mut self,
        row: i32,
        entering_col: &[f64],
        aq: &PackedSolve,
        ep: &PackedSolve,
    ) -> Result<(), LinError> {
        let alpha_col = aq.value_at(row);
        // A NaN pivot is refused too (`is_nan`), as a tiny one.
        if alpha_col.is_nan() || alpha_col.abs() <= MIN_UPDATE_PIVOT {
            return Err(LinError::Singular);
        }
        // HiGHS `reinvertOnNumericalTrouble`: the pivot from the column vs from the row.
        let alpha_row: f64 = ep
            .result
            .iter()
            .map(|&(i, y)| y * entering_col[i as usize])
            .sum();
        // A backstop: the simplex loops check the same before committing the pivot
        // (`FeralLU::pivot_in_trouble`), as HiGHS does; this catches a caller that did
        // not.
        if reinvert_on_numerical_trouble(
            &mut self.pivot_threshold,
            alpha_col,
            alpha_row,
            self.updates,
        ) {
            return Err(LinError::Backend(format!(
                "hfactor: numerical trouble (alpha col {alpha_col:e}, row {alpha_row:e})"
            )));
        }
        self.f.update_ft_packed(
            &aq.pack_index,
            &aq.pack_value,
            alpha_col,
            &ep.pack_index,
            &ep.pack_value,
            row,
        );
        self.updates += 1;
        Ok(())
    }
}

/// The nonzeros of `v` as `(slot, value)` ascending by slot, with
/// `perm = (permute, row_to_slot)` mapping rows to slots (`None`: slot = row). Sparse
/// results are gathered through the index list and sorted; dense ones (no index list,
/// or more than `m / 16` entries) are read off in slot order instead, which gives the
/// same entries in the same order without the sort.
fn gather_sorted(
    v: &HVector,
    m: usize,
    perm: Option<(&[i32], &[i32])>,
    out: &mut Vec<(usize, f64)>,
) {
    out.clear();
    if v.count < 0 || v.count as usize > m / 16 {
        match perm {
            Some((permute, _)) => {
                for (s, &r) in permute.iter().enumerate().take(m) {
                    let x = v.array[r as usize];
                    if x != 0.0 {
                        out.push((s, x));
                    }
                }
            }
            None => {
                for (i, &x) in v.array.iter().enumerate().take(m) {
                    if x != 0.0 {
                        out.push((i, x));
                    }
                }
            }
        }
        return;
    }
    match perm {
        Some((_, row_to_slot)) => gather(v, m, |row| row_to_slot[row] as usize, out),
        None => gather(v, m, |row| row, out),
    }
    out.sort_unstable_by_key(|e| e.0);
}

/// The nonzeros of `v` as `(map(row), value)`, using its index list when it has one.
fn gather(v: &HVector, m: usize, map: impl Fn(usize) -> usize, out: &mut Vec<(usize, f64)>) {
    if v.count >= 0 {
        for k in 0..v.count as usize {
            let i = v.index[k] as usize;
            let x = v.array[i];
            if x != 0.0 {
                out.push((map(i), x));
            }
        }
    } else {
        for (i, &x) in v.array.iter().enumerate().take(m) {
            if x != 0.0 {
                out.push((map(i), x));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::linsolve::{FeralLU, LinearSolver};
    use super::{complete_basis, HFactorLu};

    /// The csched008 root basis (m = 276) from the `HFactor` fixtures, as slot columns.
    fn fixture_cols() -> (usize, Vec<Vec<(usize, f64)>>) {
        let path = format!(
            "{}/src/lp/hfactor/testdata/csched008_root.txt",
            env!("CARGO_MANIFEST_DIR")
        );
        let a = crate::lp::hfactor::replay::parse_basis(&std::fs::read_to_string(path).unwrap());
        let m = a.num_row as usize;
        let cols = (0..m)
            .map(|j| {
                (a.start[j] as usize..a.start[j + 1] as usize)
                    .map(|k| (a.index[k] as usize, a.value[k]))
                    .collect()
            })
            .collect();
        (m, cols)
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64) / ((1u64 << 31) as f64)
    }

    fn close(a: &[f64], b: &[f64], what: &str) -> usize {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-8 * (1.0 + x.abs().max(y.abs())),
                "{what}[{i}]: hfactor {x} vs feral {y}"
            );
        }
        a.len()
    }

    /// The slot-ordered interface over `HFactor` gives what feral gives: dense and
    /// sparse FTRAN (by slot) and BTRAN (by row), on the fixture basis, then after each
    /// of 30 slot updates (random sparse entering columns, accepted only where the
    /// pivot is safely nonzero), against feral refactored on the updated basis.
    /// `btran_unit_norm2` (exact DSE weights, #2674) gives the squared norm and nonzero
    /// count of `btran_sparse` of the same unit vector bit for bit, through updates.
    /// Two factors are driven in lockstep, one per path, so their running densities
    /// (which pick the hyper-sparse or sparse solve) stay equal.
    #[test]
    fn unit_btran_norm_matches_btran_sparse_bitwise() {
        let (m, mut cols) = fixture_cols();
        let mut a = HFactorLu::factor(m, &cols, 0.1).expect("hfactor");
        let mut b = HFactorLu::factor(m, &cols, 0.1).expect("hfactor");
        let mut seed = 0x2674_u64;
        let (mut compared, mut updates) = (0usize, 0usize);
        for _ in 0..40 {
            for slot in 0..m {
                let (sum, nz) = a.btran_unit_norm2(slot);
                let mut out = Vec::new();
                b.btran_sparse(&[(slot, 1.0)], &mut out).unwrap();
                let want: f64 = out.iter().map(|&(_, v)| v * v).sum();
                let want_nz = out.iter().filter(|&&(_, v)| v != 0.0).count();
                assert_eq!(
                    sum.to_bits(),
                    want.to_bits(),
                    "slot {slot}: {sum} vs {want}"
                );
                assert_eq!(nz, want_nz, "slot {slot}");
                compared += 1;
            }
            let slot = (lcg(&mut seed) * m as f64) as usize % m;
            let mut col = vec![0.0; m];
            for _ in 0..6 {
                col[(lcg(&mut seed) * m as f64) as usize % m] = lcg(&mut seed) * 4.0 - 2.0;
            }
            let mut x = col.clone();
            a.ftran(&mut x).unwrap();
            if x[slot].abs() < 1e-3 {
                continue;
            }
            let mut y = col.clone();
            b.ftran(&mut y).unwrap();
            if a.update(slot, &col).is_ok() && b.update(slot, &col).is_ok() {
                cols[slot] = col
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(i, &v)| (i, v))
                    .collect();
                updates += 1;
            } else {
                a = HFactorLu::factor(m, &cols, 0.1).expect("hfactor");
                b = HFactorLu::factor(m, &cols, 0.1).expect("hfactor");
            }
        }
        eprintln!("unit btran norms: {compared} compared over {updates} updates");
        assert!(compared > 1000 && updates > 10, "{compared} {updates}");
    }

    #[test]
    fn slot_interface_matches_feral_through_updates() {
        let (m, mut cols) = fixture_cols();
        let mut h = HFactorLu::factor(m, &cols, 0.1).expect("hfactor");
        let mut seed = 0xfac7_u64;
        let mut compared = 0usize;
        let mut updates = 0usize;
        for step in 0..60 {
            let mut fl = FeralLU::new();
            fl.factorize_sparse(m, &cols).expect("feral");
            for _ in 0..3 {
                let rhs: Vec<f64> = (0..m)
                    .map(|_| {
                        if lcg(&mut seed) < 0.05 {
                            lcg(&mut seed) * 4.0 - 2.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let (mut a, mut b) = (rhs.clone(), rhs.clone());
                h.ftran(&mut a).unwrap();
                fl.ftran(&mut b).unwrap();
                compared += close(&a, &b, "ftran");
                let (mut a, mut b) = (rhs.clone(), rhs.clone());
                h.btran(&mut a).unwrap();
                fl.btran(&mut b).unwrap();
                compared += close(&a, &b, "btran");
                let sp: Vec<(usize, f64)> = rhs
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| **x != 0.0)
                    .map(|(i, &x)| (i, x))
                    .collect();
                let (mut oa, mut ob) = (Vec::new(), Vec::new());
                h.ftran_sparse(&sp, &mut oa).unwrap();
                fl.ftran_sparse(m, &sp, &mut ob).unwrap();
                let mut da = vec![0.0; m];
                let mut db = vec![0.0; m];
                for &(i, x) in &oa {
                    da[i] = x;
                }
                for &(i, x) in &ob {
                    db[i] = x;
                }
                assert!(
                    oa.windows(2).all(|w| w[0].0 < w[1].0),
                    "ftran_sparse not ascending"
                );
                compared += close(&da, &db, "ftran_sparse");
                let (mut oa, mut ob) = (Vec::new(), Vec::new());
                h.btran_sparse(&sp, &mut oa).unwrap();
                fl.btran_sparse(m, &sp, &mut ob).unwrap();
                let mut da = vec![0.0; m];
                let mut db = vec![0.0; m];
                for &(i, x) in &oa {
                    da[i] = x;
                }
                for &(i, x) in &ob {
                    db[i] = x;
                }
                assert!(
                    oa.windows(2).all(|w| w[0].0 < w[1].0),
                    "btran_sparse not ascending"
                );
                compared += close(&da, &db, "btran_sparse");
            }
            // A slot update: a random sparse column into a random slot, when the
            // pivot (its FTRAN at that slot) is well away from zero.
            let slot = (lcg(&mut seed) * m as f64) as usize % m;
            let mut col = vec![0.0; m];
            for _ in 0..6 {
                col[(lcg(&mut seed) * m as f64) as usize % m] = lcg(&mut seed) * 4.0 - 2.0;
            }
            let mut x = col.clone();
            fl.ftran(&mut x).unwrap();
            if x[slot].abs() < 1e-3 {
                continue;
            }
            h.update(slot, &col)
                .unwrap_or_else(|e| panic!("step {step}: update {e:?}"));
            cols[slot] = col
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            updates += 1;
        }
        assert!(updates >= 20, "only {updates} updates applied");
        assert!(compared > 100_000, "only {compared} entries compared");
    }

    /// [`complete_basis`] on square, wide and narrow column sets with dependent
    /// columns: what is kept plus the logicals factors, a nonsingular basis is left
    /// alone, and no more is dropped than the dependences put in.
    #[test]
    fn completion_makes_a_basis_of_any_column_set_2796() {
        let (m, cols) = fixture_cols();
        let done = |set: &[Vec<(usize, f64)>]| {
            let c = complete_basis(m, set.iter().map(|c| c.iter().copied())).unwrap();
            let mut kept: Vec<_> = (0..set.len())
                .filter(|k| !c.dropped.contains(k))
                .map(|k| set[k].clone())
                .collect();
            kept.extend(c.rows.iter().map(|&r| vec![(r, 1.0)]));
            assert_eq!(kept.len(), m);
            assert!(HFactorLu::factor(m, &kept, 0.1).is_ok(), "still singular");
            (c.dropped.len(), c.rows.len())
        };
        assert_eq!(done(&cols), (0, 0));
        let mut singular = cols.clone();
        singular[5] = singular[7].clone();
        singular[9] = Vec::new();
        assert_eq!(done(&singular), (2, 2));
        let mut wide = cols.clone();
        wide.push(cols[3].clone());
        wide.push(vec![(0, 1.0)]);
        assert_eq!(done(&wide), (2, 0));
        assert_eq!(done(&cols[4..]), (0, 4));
        let mut narrow = cols[4..].to_vec();
        narrow[0] = narrow[1].clone();
        assert_eq!(done(&narrow), (1, 5));
        assert_eq!(done(&[]), (0, m));
        let none = complete_basis(0, [[], []].iter().map(|c: &[_; 0]| c.iter().copied()));
        assert_eq!(none.unwrap().dropped, [0, 1]);
    }

    /// A singular basis is refused (`Singular`), not completed with logicals.
    /// The dual loop's solves (`btran_pivot_row`, `ftran_pivot_col`, `ftran_dse`,
    /// `update_pivot`) against the general ones they replace, bit for bit, through a run
    /// of basis changes (#2795).
    #[test]
    fn pivot_solves_match_the_sparse_ones_bitwise() {
        let (m, mut cols) = fixture_cols();
        let mut a = HFactorLu::factor(m, &cols, 0.1).unwrap();
        let mut b = HFactorLu::factor(m, &cols, 0.1).unwrap();
        let bits = |v: &[(usize, f64)]| -> Vec<(usize, u64)> {
            v.iter().map(|e| (e.0, e.1.to_bits())).collect()
        };
        let (mut rho, mut rho_nz) = (vec![0.0; m], Vec::new());
        let (mut x, mut x_nz) = (vec![0.0; m], Vec::new());
        let (mut tau, mut out) = (Vec::new(), Vec::new());
        let mut seed = 5u64;
        let (mut updates, mut compared) = (0, 0usize);
        for k in 0..60 {
            let slot = (lcg(&mut seed) * m as f64) as usize % m;
            b.btran_sparse(&[(slot, 1.0)], &mut out).unwrap();
            a.btran_pivot_row(slot, &mut rho, &mut rho_nz);
            let got: Vec<_> = rho_nz.iter().map(|&i| (i, rho[i])).collect();
            assert_eq!(bits(&got), bits(&out), "rho {k}");
            assert_eq!(a.last_solve_tick(), b.last_solve_tick());
            let rho_pairs = out.clone();

            // An entering column: another basis column, scaled, plus one entry.
            let src = (lcg(&mut seed) * m as f64) as usize % m;
            let mut col: Vec<(usize, f64)> = cols[src].iter().map(|e| (e.0, 1.5 * e.1)).collect();
            let extra = (lcg(&mut seed) * m as f64) as usize % m;
            if col.iter().all(|e| e.0 != extra) {
                col.push((extra, 2.0));
            }
            let (rows, vals): (Vec<usize>, Vec<f64>) = col.iter().copied().unzip();
            b.ftran_sparse_ordered(&col, &mut out, false).unwrap();
            a.ftran_pivot_col(&rows, &vals, &mut x, &mut x_nz);
            let got: Vec<_> = x_nz.iter().map(|&s| (s, x[s])).collect();
            assert_eq!(bits(&got), bits(&out), "alpha {k}");

            b.ftran_sparse_uncached(&rho_pairs, &mut out).unwrap();
            let nnz = a.ftran_dse(&rho, &rho_nz, &x_nz, &mut tau);
            assert_eq!(nnz, out.len(), "tau count {k}");
            for (&s, t) in x_nz.iter().zip(&tau) {
                let want = out.iter().find(|e| e.0 == s).map_or(0.0, |e| e.1);
                assert_eq!(t.to_bits(), want.to_bits(), "tau {k} slot {s}");
                compared += 1;
            }

            if x[slot].abs() > 1e-3 {
                let mut dense = vec![0.0; m];
                col.iter().for_each(|&(i, v)| dense[i] = v);
                b.update(slot, &dense).unwrap();
                a.update_pivot(slot, x[slot]).unwrap().unwrap();
                cols[slot] = col;
                updates += 1;
            }
            rho_nz.iter().for_each(|&i| rho[i] = 0.0);
            x_nz.iter().for_each(|&s| x[s] = 0.0);
        }
        assert!(updates >= 10 && compared >= 100, "{updates} {compared}");
        // Without the solves of this pivot there is nothing to update with.
        assert!(a.update_pivot(0, 1.0).is_none());
    }

    #[test]
    fn a_singular_basis_is_refused() {
        let (m, mut cols) = fixture_cols();
        cols[5] = cols[7].clone();
        assert!(matches!(
            HFactorLu::factor(m, &cols, 0.1),
            Err(super::super::linsolve::LinError::Singular)
        ));
    }
}
