//! Provenance: derived from HiGHS 1.15.1 (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS,
//! MIT License): a translation of `HFactor::ftranCall`, `btranCall`, `ftranL`, `btranL`,
//! `ftranU`, `btranU`, `ftranFT`, `btranFT` and the file-local `solveHyper`
//! (`highs/util/HFactor.cpp`), and of `HVectorBase` (`highs/util/HVectorBase.h`/`.cpp`:
//! `setup`, `clear`, `clearScalars`, `tight`, `pack`, `reIndex`). See
//! `THIRD_PARTY_NOTICES.md` at the repository root for the license text.
//!
//! The solves with the factor `B = L U` (plus the Forrest-Tomlin update etas, empty
//! until updates are ported): FTRAN `B x = b` runs `L` then `U`, BTRAN `Bᵀ y = b` runs
//! `U` then `L`. Each triangular solve picks, as HiGHS does, between a pass over every
//! pivot ("sparse" in HiGHS's naming) and a hyper-sparse depth-first search over the
//! pivots the right-hand side can reach, from the right-hand side's current density and
//! the caller's expected result density.

use super::HFactor;

const HIGHS_TINY: f64 = 1e-14;
/// HiGHS `kHighsZero`: the value stored for an entry that cancels to below
/// `kHighsTiny` in the update solves, so it stays in the index list.
const HIGHS_ZERO: f64 = 1e-50;
const HYPER_FTRAN_L: f64 = 0.15;
const HYPER_FTRAN_U: f64 = 0.10;
const HYPER_BTRAN_L: f64 = 0.10;
const HYPER_BTRAN_U: f64 = 0.15;
const HYPER_CANCEL: f64 = 0.05;

/// HiGHS `HVector`: a full-length value array with an index list of its (possible)
/// nonzeros (`count < 0`: no index list), plus work buffers for the hyper-sparse solve.
#[derive(Clone, Debug, Default)]
pub struct HVector {
    /// Dimension.
    pub size: i32,
    /// Entries of `index` in use; negative when the indices are not known.
    pub count: i32,
    /// Indices of the (possible) nonzeros.
    pub index: Vec<i32>,
    /// Full-length values.
    pub array: Vec<f64>,
    /// HiGHS's synthetic work measure for operations on this vector.
    pub synthetic_tick: f64,
    cwork: Vec<u8>,
    iwork: Vec<i32>,
    /// Whether the next `pack` copies the nonzeros into `pack_index`/`pack_value`.
    pub pack_flag: bool,
    /// Entries packed.
    pub pack_count: i32,
    /// Packed indices.
    pub pack_index: Vec<i32>,
    /// Packed values.
    pub pack_value: Vec<f64>,
}

impl HVector {
    /// `HVectorBase::setup`.
    pub fn new(size: i32) -> Self {
        let n = size as usize;
        HVector {
            size,
            count: 0,
            index: vec![0; n],
            array: vec![0.0; n],
            synthetic_tick: 0.0,
            cwork: vec![0; n + 6400],
            iwork: vec![0; n * 4],
            pack_flag: false,
            pack_count: 0,
            pack_index: vec![0; n],
            pack_value: vec![0.0; n],
        }
    }

    /// `HVectorBase::clear`.
    pub fn clear(&mut self) {
        let dense_clear = self.count < 0 || self.count as f64 > self.size as f64 * 0.3;
        if dense_clear {
            self.array.fill(0.0);
        } else {
            for i in 0..self.count as usize {
                self.array[self.index[i] as usize] = 0.0;
            }
        }
        self.clear_scalars();
    }

    /// `HVectorBase::clearScalars`.
    pub fn clear_scalars(&mut self) {
        self.pack_flag = false;
        self.count = 0;
        self.synthetic_tick = 0.0;
    }

    /// `HVectorBase::tight`: zero the values below `kHighsTiny`, dropping them from the
    /// index list when there is one.
    pub fn tight(&mut self) {
        if self.count < 0 {
            for v in self.array.iter_mut() {
                if v.abs() < HIGHS_TINY {
                    *v = 0.0;
                }
            }
        } else {
            let mut total = 0usize;
            for i in 0..self.count as usize {
                let my_index = self.index[i];
                let value = self.array[my_index as usize];
                if value.abs() >= HIGHS_TINY {
                    self.index[total] = my_index;
                    total += 1;
                } else {
                    self.array[my_index as usize] = 0.0;
                }
            }
            self.count = total as i32;
        }
    }

    /// `HVectorBase::pack`.
    pub fn pack(&mut self) {
        if !self.pack_flag {
            return;
        }
        self.pack_flag = false;
        self.pack_count = 0;
        for i in 0..self.count as usize {
            let ipack = self.index[i];
            self.pack_index[self.pack_count as usize] = ipack;
            self.pack_value[self.pack_count as usize] = self.array[ipack as usize];
            self.pack_count += 1;
        }
    }

    /// `HVectorBase::reIndex`: rebuild the index list from the array, unless the vector
    /// already has a short one.
    pub fn re_index(&mut self) {
        if self.count >= 0 && self.count as f64 <= self.size as f64 * 0.1 {
            return;
        }
        // A local count and a zipped walk: the same list as the indexed loop, without
        // a store of `count` and two bounds checks per entry.
        let size = self.size as usize;
        let mut count = 0usize;
        for (i, &x) in self.array[..size].iter().enumerate() {
            if x != 0.0 {
                self.index[count] = i as i32;
                count += 1;
            }
        }
        self.count = count as i32;
    }
}

/// `array[index[k]] -= mult * value[k]` over the paired slices, in order: the inner
/// loop of every triangular solve. Zipped so the two sequential reads carry no bounds
/// checks (the arithmetic and its order are the indexed loop's).
#[inline(always)]
fn scatter_sub(array: &mut [f64], index: &[i32], value: &[f64], mult: f64) {
    for (&i, &v) in index.iter().zip(value) {
        array[i as usize] -= mult * v;
    }
}

/// The triangular factor a hyper-sparse solve walks.
struct Hyper<'a> {
    lookup: &'a [i32],
    pivot_index: &'a [i32],
    pivot_value: Option<&'a [f64]>,
    start: &'a [i32],
    end: &'a [i32],
    index: &'a [i32],
    value: &'a [f64],
}

/// HiGHS `solveHyper`: a depth-first search from the right-hand side's nonzeros over the
/// factor's dependency graph gives the pivots to process, in topological order; then the
/// elimination runs over just those.
fn solve_hyper(h_size: i32, h: &Hyper<'_>, rhs: &mut HVector) {
    let rhs_count = rhs.count as usize;
    let mut list_count = 0usize;
    let mut count_pivot: f64 = 0.0;
    let mut count_entry: f64 = 0.0;
    let hs = h_size as usize;
    {
        let (list_index, list_stack) = rhs.iwork.split_at_mut(hs);
        let list_mark = &mut rhs.cwork;
        for i in 0..rhs_count {
            let i_trans = h.lookup[rhs.index[i] as usize];
            if list_mark[i_trans as usize] != 0 {
                continue;
            }
            let mut hi = i_trans;
            let mut hk = h.start[hi as usize];
            let mut n_stack: isize = -1;
            list_mark[hi as usize] = 1;
            loop {
                if hk < h.end[hi as usize] {
                    let hi_sub = h.lookup[h.index[hk as usize] as usize];
                    hk += 1;
                    if list_mark[hi_sub as usize] == 0 {
                        list_mark[hi_sub as usize] = 1;
                        n_stack += 1;
                        list_stack[n_stack as usize] = hi;
                        n_stack += 1;
                        list_stack[n_stack as usize] = hk;
                        hi = hi_sub;
                        hk = h.start[hi as usize];
                        if hi >= h_size {
                            count_pivot += 1.0;
                            count_entry += (h.end[hi as usize] - h.start[hi as usize]) as f64;
                        }
                    }
                } else {
                    list_index[list_count] = hi;
                    list_count += 1;
                    if n_stack == -1 {
                        break;
                    }
                    hk = list_stack[n_stack as usize];
                    n_stack -= 1;
                    hi = list_stack[n_stack as usize];
                    n_stack -= 1;
                }
            }
        }
    }
    rhs.synthetic_tick += count_pivot * 20.0 + count_entry * 10.0;

    // Solve with the list.
    let mut count = 0usize;
    for i_list in (0..list_count).rev() {
        let i = rhs.iwork[i_list] as usize;
        rhs.cwork[i] = 0;
        let pivot_row = h.pivot_index[i] as usize;
        let mut pivot_multiplier = rhs.array[pivot_row];
        if pivot_multiplier.abs() > HIGHS_TINY {
            if let Some(pv) = h.pivot_value {
                pivot_multiplier /= pv[i];
                rhs.array[pivot_row] = pivot_multiplier;
            }
            rhs.index[count] = pivot_row as i32;
            count += 1;
            let (s, e) = (h.start[i] as usize, h.end[i] as usize);
            scatter_sub(
                &mut rhs.array,
                &h.index[s..e],
                &h.value[s..e],
                pivot_multiplier,
            );
        } else {
            rhs.array[pivot_row] = 0.0;
        }
    }
    rhs.count = count as i32;
}

impl HFactor {
    /// HiGHS `HFactor::ftranCall` (`HVector` form): `rhs` becomes `B⁻¹ rhs`.
    /// `expected_density` is the caller's estimate of the result's density, which steers
    /// the choice of hyper-sparse solves.
    pub fn ftran_call(&self, rhs: &mut HVector, expected_density: f64) {
        let use_indices = rhs.count >= 0;
        self.ftran_l(rhs, expected_density);
        self.ftran_u(rhs, expected_density);
        if use_indices {
            rhs.re_index();
        }
    }

    /// HiGHS `HFactor::btranCall` (`HVector` form): `rhs` becomes `B⁻ᵀ rhs`.
    pub fn btran_call(&self, rhs: &mut HVector, expected_density: f64) {
        let use_indices = rhs.count >= 0;
        self.btran_u(rhs, expected_density);
        self.btran_l(rhs, expected_density);
        if use_indices {
            rhs.re_index();
        }
    }

    fn inv_num_row(&self) -> f64 {
        1.0 / self.num_row as f64
    }

    /// HiGHS `HFactor::ftranL`.
    fn ftran_l(&self, rhs: &mut HVector, expected_density: f64) {
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row();
        let sparse_solve =
            rhs.count < 0 || current_density > HYPER_CANCEL || expected_density > HYPER_FTRAN_L;
        if sparse_solve {
            let mut rhs_count = 0usize;
            let n = self.num_row as usize;
            // Plain slices hoisted out of the loop and the pivot arrays walked by
            // iterator: the same operations in the same order as indexing through
            // `self`/`rhs`, without a `Vec` reload and bounds check per access.
            let (array, index) = (&mut rhs.array[..], &mut rhs.index[..]);
            let (l_index, l_value) = (&self.l_index[..], &self.l_value[..]);
            let pivots = self.l_pivot_index[..n]
                .iter()
                .zip(&self.l_start[..n])
                .zip(&self.l_start[1..=n]);
            for ((&pivot_row, &s), &e) in pivots {
                let pr = pivot_row as usize;
                let pivot_multiplier = array[pr];
                if pivot_multiplier.abs() > HIGHS_TINY {
                    index[rhs_count] = pivot_row;
                    rhs_count += 1;
                    let (s, e) = (s as usize, e as usize);
                    scatter_sub(array, &l_index[s..e], &l_value[s..e], pivot_multiplier);
                } else {
                    array[pr] = 0.0;
                }
            }
            rhs.count = rhs_count as i32;
        } else {
            let h = Hyper {
                lookup: &self.l_pivot_lookup,
                pivot_index: &self.l_pivot_index,
                pivot_value: None,
                start: &self.l_start,
                end: &self.l_start[1..],
                index: &self.l_index,
                value: &self.l_value,
            };
            solve_hyper(self.num_row, &h, rhs);
        }
    }

    /// HiGHS `HFactor::btranL`.
    fn btran_l(&self, rhs: &mut HVector, expected_density: f64) {
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row();
        let sparse_solve =
            rhs.count < 0 || current_density > HYPER_CANCEL || expected_density > HYPER_BTRAN_L;
        if sparse_solve {
            let mut rhs_count = 0usize;
            let n = self.num_row as usize;
            // Hoisted slices and an iterator walk; see `ftran_l`.
            let (array, index) = (&mut rhs.array[..], &mut rhs.index[..]);
            let (lr_index, lr_value) = (&self.lr_index[..], &self.lr_value[..]);
            let pivots = self.l_pivot_index[..n]
                .iter()
                .zip(&self.lr_start[..n])
                .zip(&self.lr_start[1..=n]);
            for ((&pivot_row, &s), &e) in pivots.rev() {
                let pr = pivot_row as usize;
                let pivot_multiplier = array[pr];
                if pivot_multiplier.abs() > HIGHS_TINY {
                    index[rhs_count] = pivot_row;
                    rhs_count += 1;
                    array[pr] = pivot_multiplier;
                    let (s, e) = (s as usize, e as usize);
                    scatter_sub(array, &lr_index[s..e], &lr_value[s..e], pivot_multiplier);
                } else {
                    array[pr] = 0.0;
                }
            }
            rhs.count = rhs_count as i32;
        } else {
            let h = Hyper {
                lookup: &self.l_pivot_lookup,
                pivot_index: &self.l_pivot_index,
                pivot_value: None,
                start: &self.lr_start,
                end: &self.lr_start[1..],
                index: &self.lr_index,
                value: &self.lr_value,
            };
            solve_hyper(self.num_row, &h, rhs);
        }
    }

    /// HiGHS `HFactor::ftranU` (Forrest-Tomlin update method).
    fn ftran_u(&self, rhs: &mut HVector, expected_density: f64) {
        debug_assert!(rhs.count >= 0);
        // The update part.
        self.ftran_ft(rhs);
        rhs.tight();
        rhs.pack();

        // The regular part.
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row();
        let sparse_solve =
            rhs.count < 0 || current_density > HYPER_CANCEL || expected_density > HYPER_FTRAN_U;
        if sparse_solve {
            let mut rhs_synthetic_tick = 0.0f64;
            let mut rhs_count = 0usize;
            let u_pivot_count = self.u_pivot_index.len() as i32;
            let num_row = self.num_row as usize;
            // Hoisted slices and an iterator walk; see `ftran_l`.
            let (array, index) = (&mut rhs.array[..], &mut rhs.index[..]);
            let (u_index, u_value) = (&self.u_index[..], &self.u_value[..]);
            let np = self.u_pivot_index.len();
            let pivots = self
                .u_pivot_index
                .iter()
                .zip(&self.u_pivot_value[..np])
                .zip(&self.u_start[..np])
                .zip(&self.u_last_p[..np])
                .enumerate();
            for (il, (((&pivot_row, &pivot_value), &start), &end)) in pivots.rev() {
                if pivot_row == -1 {
                    continue;
                }
                let pr = pivot_row as usize;
                let mut pivot_multiplier = array[pr];
                if pivot_multiplier.abs() > HIGHS_TINY {
                    pivot_multiplier /= pivot_value;
                    index[rhs_count] = pivot_row;
                    rhs_count += 1;
                    array[pr] = pivot_multiplier;
                    if il >= num_row {
                        rhs_synthetic_tick += (end - start) as f64;
                    }
                    let (s, e) = (start as usize, end as usize);
                    scatter_sub(array, &u_index[s..e], &u_value[s..e], pivot_multiplier);
                } else {
                    array[pr] = 0.0;
                }
            }
            rhs.count = rhs_count as i32;
            rhs.synthetic_tick +=
                rhs_synthetic_tick * 15.0 + (u_pivot_count - self.num_row) as f64 * 10.0;
        } else {
            let h = Hyper {
                lookup: &self.u_pivot_lookup,
                pivot_index: &self.u_pivot_index,
                pivot_value: Some(&self.u_pivot_value),
                start: &self.u_start,
                end: &self.u_last_p,
                index: &self.u_index,
                value: &self.u_value,
            };
            solve_hyper(self.num_row, &h, rhs);
        }
    }

    /// HiGHS `HFactor::btranU` (Forrest-Tomlin update method).
    fn btran_u(&self, rhs: &mut HVector, expected_density: f64) {
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row();
        let sparse_solve =
            rhs.count < 0 || current_density > HYPER_CANCEL || expected_density > HYPER_BTRAN_U;
        if sparse_solve {
            let mut rhs_synthetic_tick = 0.0f64;
            let mut rhs_count = 0usize;
            let u_pivot_count = self.u_pivot_index.len() as i32;
            let num_row = self.num_row as usize;
            // Hoisted slices and an iterator walk; see `ftran_l`.
            let (array, index) = (&mut rhs.array[..], &mut rhs.index[..]);
            let (ur_index, ur_value) = (&self.ur_index[..], &self.ur_value[..]);
            let np = self.u_pivot_index.len();
            let pivots = self
                .u_pivot_index
                .iter()
                .zip(&self.u_pivot_value[..np])
                .zip(&self.ur_start[..np])
                .zip(&self.ur_lastp[..np])
                .enumerate();
            for (il, (((&pivot_row, &pivot_value), &start), &end)) in pivots {
                if pivot_row == -1 {
                    continue;
                }
                let pr = pivot_row as usize;
                let mut pivot_multiplier = array[pr];
                if pivot_multiplier.abs() > HIGHS_TINY {
                    pivot_multiplier /= pivot_value;
                    index[rhs_count] = pivot_row;
                    rhs_count += 1;
                    array[pr] = pivot_multiplier;
                    if il >= num_row {
                        rhs_synthetic_tick += (end - start) as f64;
                    }
                    let (s, e) = (start as usize, end as usize);
                    scatter_sub(array, &ur_index[s..e], &ur_value[s..e], pivot_multiplier);
                } else {
                    array[pr] = 0.0;
                }
            }
            rhs.count = rhs_count as i32;
            rhs.synthetic_tick +=
                rhs_synthetic_tick * 15.0 + (u_pivot_count - self.num_row) as f64 * 10.0;
        } else {
            let h = Hyper {
                lookup: &self.u_pivot_lookup,
                pivot_index: &self.u_pivot_index,
                pivot_value: Some(&self.u_pivot_value),
                start: &self.ur_start,
                end: &self.ur_lastp,
                index: &self.ur_index,
                value: &self.ur_value,
            };
            solve_hyper(self.num_row, &h, rhs);
        }

        // The update part.
        debug_assert!(rhs.count >= 0);
        rhs.tight();
        rhs.pack();
        self.btran_ft(rhs);
        rhs.tight();
    }

    /// HiGHS `HFactor::ftranFT`: apply the Forrest-Tomlin row etas forward.
    fn ftran_ft(&self, rhs: &mut HVector) {
        debug_assert!(rhs.count >= 0);
        let mut rhs_count = rhs.count as usize;
        let pf_pivot_count = self.pf_pivot_index.len();
        for i in 0..pf_pivot_count {
            let i_row = self.pf_pivot_index[i] as usize;
            let value0 = rhs.array[i_row];
            let mut value1 = value0;
            for k in self.pf_start[i]..self.pf_start[i + 1] {
                let k = k as usize;
                value1 -= rhs.array[self.pf_index[k] as usize] * self.pf_value[k];
            }
            if value0 != 0.0 || value1 != 0.0 {
                if value0 == 0.0 {
                    rhs.index[rhs_count] = i_row as i32;
                    rhs_count += 1;
                }
                rhs.array[i_row] = if value1.abs() < HIGHS_TINY {
                    HIGHS_ZERO
                } else {
                    value1
                };
            }
        }
        rhs.count = rhs_count as i32;
        let pf_end = self.pf_start[pf_pivot_count];
        rhs.synthetic_tick += pf_pivot_count as f64 * 20.0 + pf_end as f64 * 5.0;
        // HiGHS: integer division of HighsInts.
        if pf_end / (pf_pivot_count as i32 + 1) < 5 {
            rhs.synthetic_tick += pf_end as f64 * 5.0;
        }
    }

    /// HiGHS `HFactor::btranFT`: apply the Forrest-Tomlin row etas backward.
    fn btran_ft(&self, rhs: &mut HVector) {
        debug_assert!(rhs.count >= 0);
        let mut rhs_count = rhs.count as usize;
        let pf_pivot_count = self.pf_pivot_index.len();
        let mut rhs_synthetic_tick = 0.0f64;
        for i in (0..pf_pivot_count).rev() {
            let pivot_row = self.pf_pivot_index[i] as usize;
            let pivot_multiplier = rhs.array[pivot_row];
            if pivot_multiplier != 0.0 {
                let start = self.pf_start[i];
                let end = self.pf_start[i + 1];
                rhs_synthetic_tick += (end - start) as f64;
                for k in start..end {
                    let k = k as usize;
                    let i_row = self.pf_index[k] as usize;
                    let value0 = rhs.array[i_row];
                    let value1 = value0 - pivot_multiplier * self.pf_value[k];
                    if value0 == 0.0 {
                        rhs.index[rhs_count] = i_row as i32;
                        rhs_count += 1;
                    }
                    rhs.array[i_row] = if value1.abs() < HIGHS_TINY {
                        HIGHS_ZERO
                    } else {
                        value1
                    };
                }
            }
        }
        rhs.synthetic_tick += rhs_synthetic_tick * 15.0 + pf_pivot_count as f64 * 10.0;
        rhs.count = rhs_count as i32;
    }
}
