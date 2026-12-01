//! The basis factorization through discopt's port of HiGHS's `HFactor`
//! (`crate::lp::hfactor`), behind the slot-ordered interface the simplex uses
//! (`FeralLU`'s `factorize_basis` / `ftran` / `btran` / `ftran_sparse` / `btran_sparse`
//! / `update`). Selected by `DISCOPT_LU_ENGINE=hfactor` (default: feral); see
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
//! column, so this first version recomputes both solves with `pack_flag` set: two
//! extra solves per update, the cost to remove once the route is measured.
//!
//! # What is not supported
//!
//! The numeric-focus (refined solves against a retained basis) and singular-perturb
//! modes stay on feral, and a rank-deficient basis is reported as
//! [`LinError::Singular`] (HiGHS would complete it with logicals, which the simplex's
//! slot basis has no place for).

use super::linsolve::LinError;
use crate::lp::hfactor::solve::HVector;
use crate::lp::hfactor::{ColMatrix, HFactor, DEFAULT_PIVOT_THRESHOLD, DEFAULT_PIVOT_TOLERANCE};

/// HiGHS `kRunningAverageMultiplier`, for the expected-density estimates.
const RUNNING_AVERAGE_MULTIPLIER: f64 = 0.05;
/// An update whose pivot `|aq[row]|` is at or below this is refused (`Singular`), so the
/// caller refactorizes instead of building a factor around a near-zero pivot.
const MIN_UPDATE_PIVOT: f64 = 1e-10;

/// A built `HFactor` of the slot basis, with its solve buffers.
#[derive(Clone, Debug)]
pub(crate) struct HFactorLu {
    m: usize,
    f: HFactor,
    /// `permute[slot]` = the row slot `slot` is pivoted on.
    permute: Vec<i32>,
    /// The inverse: `row_to_slot[row]` = the slot pivoted on `row`.
    row_to_slot: Vec<i32>,
    /// Work vectors: `v` for solves, `aq`/`ep` for an update's packed solves.
    v: HVector,
    aq: HVector,
    ep: HVector,
    /// Running result densities of FTRAN and BTRAN (HiGHS's `col_aq_density` /
    /// `row_ep_density`), the expected density handed to the next solve.
    ftran_density: f64,
    btran_density: f64,
}

impl HFactorLu {
    /// Factor the basis whose slot columns are `cols[slot]` (`(row, value)` lists).
    pub(crate) fn factor(m: usize, cols: &[Vec<(usize, f64)>]) -> Result<Self, LinError> {
        let mut start = Vec::with_capacity(m + 1);
        let nnz: usize = cols.iter().map(|c| c.len()).sum();
        let mut index = Vec::with_capacity(nnz);
        let mut value = Vec::with_capacity(nnz);
        start.push(0i32);
        for col in cols {
            for &(r, v) in col {
                if r >= m || !v.is_finite() {
                    return Err(LinError::Backend(format!(
                        "hfactor: entry ({r}, {v}) out of range or not finite (m = {m})"
                    )));
                }
                if v != 0.0 {
                    index.push(r as i32);
                    value.push(v);
                }
            }
            start.push(index.len() as i32);
        }
        let a = ColMatrix {
            num_col: m as i32,
            num_row: m as i32,
            start,
            index,
            value,
        };
        let mut f = HFactor::setup(
            &a,
            m as i32,
            DEFAULT_PIVOT_THRESHOLD,
            DEFAULT_PIVOT_TOLERANCE,
        );
        let mut basic: Vec<i32> = (0..m as i32).collect();
        if f.build(&a, &mut basic) != 0 {
            return Err(LinError::Singular);
        }
        let permute = f.permute.clone();
        let mut row_to_slot = vec![0i32; m];
        for (s, &r) in permute.iter().enumerate() {
            row_to_slot[r as usize] = s as i32;
        }
        Ok(HFactorLu {
            m,
            f,
            permute,
            row_to_slot,
            v: HVector::new(m as i32),
            aq: HVector::new(m as i32),
            ep: HVector::new(m as i32),
            ftran_density: 0.0,
            btran_density: 0.0,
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
        self.f.ftran_call(v, 1.0);
        Self::note(&mut self.ftran_density, v.count, m);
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
        for (s, &x) in rhs.iter().enumerate().take(m) {
            v.array[self.permute[s] as usize] = x;
        }
        v.count = -1;
        self.f.btran_call(v, 1.0);
        Self::note(&mut self.btran_density, v.count, m);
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
        let m = self.m;
        let v = &mut self.v;
        v.count = -1;
        v.clear();
        Self::load(v, rhs.iter().copied());
        self.f.ftran_call(v, self.ftran_density);
        Self::note(&mut self.ftran_density, v.count, m);
        out.clear();
        // Row -> slot through the inverse of `permute`, then ascending by slot.
        let row_to_slot = &self.row_to_slot;
        gather(v, m, |row| row_to_slot[row] as usize, out);
        out.sort_unstable_by_key(|e| e.0);
        v.count = -1;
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
        v.count = -1;
        v.clear();
        Self::load(v, rhs.iter().map(|&(s, x)| (permute[s] as usize, x)));
        self.f.btran_call(v, self.btran_density);
        Self::note(&mut self.btran_density, v.count, m);
        out.clear();
        gather(v, m, |row| row, out);
        out.sort_unstable_by_key(|e| e.0);
        v.count = -1;
        v.clear();
        Ok(())
    }

    /// The basis change at `leaving_slot` to the column `entering_col` (dense, by
    /// constraint row): a Forrest-Tomlin update.
    pub(crate) fn update(
        &mut self,
        leaving_slot: usize,
        entering_col: &[f64],
    ) -> Result<(), LinError> {
        let m = self.m;
        let row = self.permute[leaving_slot];
        let aq = &mut self.aq;
        aq.count = -1;
        aq.clear();
        Self::load(
            aq,
            entering_col
                .iter()
                .enumerate()
                .take(m)
                .filter(|(_, x)| **x != 0.0)
                .map(|(i, &x)| (i, x)),
        );
        aq.pack_flag = true;
        self.f.ftran_call(aq, self.ftran_density);
        let alpha = aq.array[row as usize];
        // A NaN pivot is refused too (`is_nan`), as a tiny one.
        if alpha.is_nan() || alpha.abs() <= MIN_UPDATE_PIVOT {
            aq.count = -1;
            aq.clear();
            return Err(LinError::Singular);
        }
        let ep = &mut self.ep;
        ep.count = -1;
        ep.clear();
        ep.array[row as usize] = 1.0;
        ep.index[0] = row;
        ep.count = 1;
        ep.pack_flag = true;
        self.f.btran_call(ep, self.btran_density);
        self.f.update_ft(&self.aq, &self.ep, row);
        self.aq.count = -1;
        self.aq.clear();
        self.ep.count = -1;
        self.ep.clear();
        Ok(())
    }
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
    use super::HFactorLu;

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
    #[test]
    fn slot_interface_matches_feral_through_updates() {
        let (m, mut cols) = fixture_cols();
        let mut h = HFactorLu::factor(m, &cols).expect("hfactor");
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

    /// A singular basis is refused (`Singular`), not completed with logicals.
    #[test]
    fn a_singular_basis_is_refused() {
        let (m, mut cols) = fixture_cols();
        cols[5] = cols[7].clone();
        assert!(matches!(
            HFactorLu::factor(m, &cols),
            Err(super::super::linsolve::LinError::Singular)
        ));
    }
}
