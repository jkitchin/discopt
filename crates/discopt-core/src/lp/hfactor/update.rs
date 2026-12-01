//! Provenance: derived from HiGHS 1.15.1 (https://github.com/ERGO-Code/HiGHS, Copyright (c) HiGHS,
//! MIT License): a translation of `HFactor::updateFT` (`highs/util/HFactor.cpp`), the
//! Forrest-Tomlin update. See `THIRD_PARTY_NOTICES.md` at the repository root for the
//! license text.
//!
//! A basis change replaces the variable pivoted on row `i_row` by an entering column.
//! Forrest-Tomlin keeps `L` and rewrites `U`: the pivotal row and column of `U` are
//! deleted, the entering column partially transformed by `L` and the earlier etas (the
//! "spike", `aq`'s packed values) becomes a new last column of `U`, and the partially
//! transformed pivotal row of `B⁻¹` (`ep`'s packed values) becomes a row eta that
//! `ftranFT`/`btranFT` apply. Both packed vectors are what [`super::solve::HVector::pack`]
//! captured inside `ftran_call`/`btran_call` when the caller set `pack_flag` beforehand,
//! as HiGHS's dual simplex does.

use super::solve::HVector;
use super::HFactor;

impl HFactor {
    /// HiGHS `HFactor::updateFT`: the basis change at `i_row` with `aq` the FTRAN of the
    /// entering column and `ep` the BTRAN of `e_{i_row}`, both solved with `pack_flag` set.
    pub fn update_ft(&mut self, aq: &HVector, ep: &HVector, i_row: i32) {
        let n_aq = aq.pack_count as usize;
        let n_ep = ep.pack_count as usize;
        self.update_ft_packed(
            &aq.pack_index[..n_aq],
            &aq.pack_value[..n_aq],
            aq.array[i_row as usize],
            &ep.pack_index[..n_ep],
            &ep.pack_value[..n_ep],
            i_row,
        );
    }

    /// [`Self::update_ft`] from the packed parts it reads: the entering column's packed
    /// partial FTRAN, its final value at `i_row` (`alpha`), and the pivot row's packed
    /// partial BTRAN. Lets a caller that kept those from its own solves update without
    /// re-solving.
    pub fn update_ft_packed(
        &mut self,
        aq_pack_index: &[i32],
        aq_pack_value: &[f64],
        alpha: f64,
        ep_pack_index: &[i32],
        ep_pack_value: &[f64],
        i_row: i32,
    ) {
        let ir = i_row as usize;
        // Store the pivot.
        let p_logic = self.u_pivot_lookup[ir] as usize;
        let pivot = self.u_pivot_value[p_logic];
        self.u_pivot_index[p_logic] = -1;

        // Delete the pivotal row from U.
        for k in self.ur_start[p_logic]..self.ur_lastp[p_logic] {
            let i_logic = self.u_pivot_lookup[self.ur_index[k as usize] as usize] as usize;
            let mut i_find = self.u_start[i_logic];
            self.u_last_p[i_logic] -= 1;
            let i_last = self.u_last_p[i_logic];
            while i_find <= i_last {
                if self.u_index[i_find as usize] == i_row {
                    break;
                }
                i_find += 1;
            }
            self.u_index[i_find as usize] = self.u_index[i_last as usize];
            self.u_value[i_find as usize] = self.u_value[i_last as usize];
        }

        // Delete the pivotal column from UR.
        for k in self.u_start[p_logic]..self.u_last_p[p_logic] {
            let i_logic = self.u_pivot_lookup[self.u_index[k as usize] as usize] as usize;
            let mut i_find = self.ur_start[i_logic];
            self.ur_lastp[i_logic] -= 1;
            let i_last = self.ur_lastp[i_logic];
            while i_find <= i_last {
                if self.ur_index[i_find as usize] == i_row {
                    break;
                }
                i_find += 1;
            }
            self.ur_space[i_logic] += 1;
            self.ur_index[i_find as usize] = self.ur_index[i_last as usize];
            self.ur_value[i_find as usize] = self.ur_value[i_last as usize];
        }

        // Store the column to U.
        self.u_start.push(self.u_index.len() as i32);
        for (&i, &v) in aq_pack_index.iter().zip(aq_pack_value) {
            if i != i_row {
                self.u_index.push(i);
                self.u_value.push(v);
            }
        }
        self.u_last_p.push(self.u_index.len() as i32);
        let u_start_x = *self.u_start.last().unwrap();
        let u_end_x = *self.u_last_p.last().unwrap();
        self.u_total_x += u_end_x - u_start_x + 1;

        // Store the column as UR elements.
        for k in u_start_x..u_end_x {
            let i_logic = self.u_pivot_lookup[self.u_index[k as usize] as usize] as usize;
            // Move the row to the end if it has no space left.
            if self.ur_space[i_logic] == 0 {
                let row_start = self.ur_start[i_logic];
                let row_count = self.ur_lastp[i_logic] - row_start;
                let new_start = self.ur_index.len() as i32;
                // HiGHS assigns a double to a HighsInt: truncation.
                let new_space = (row_count as f64 * 1.1 + 5.0) as i32;
                let new_len = (new_start + new_space) as usize;
                self.ur_index.resize(new_len, 0);
                self.ur_value.resize(new_len, 0.0);
                let (from, end, to) = (
                    row_start as usize,
                    (row_start + row_count) as usize,
                    new_start as usize,
                );
                self.ur_index.copy_within(from..end, to);
                self.ur_value.copy_within(from..end, to);
                self.ur_start[i_logic] = new_start;
                self.ur_lastp[i_logic] = new_start + row_count;
                self.ur_space[i_logic] = new_space - row_count;
            }
            // Put it into the next available space.
            self.ur_space[i_logic] -= 1;
            let i_put = self.ur_lastp[i_logic] as usize;
            self.ur_lastp[i_logic] += 1;
            self.ur_index[i_put] = i_row;
            self.ur_value[i_put] = self.u_value[k as usize];
        }

        // Store the UR pointers.
        let (s, l, sp) = (
            self.ur_start[p_logic],
            self.ur_lastp[p_logic],
            self.ur_space[p_logic],
        );
        self.ur_start.push(s);
        self.ur_lastp.push(s);
        self.ur_space.push(sp + l - s);

        // Update the pivot count.
        self.u_pivot_lookup[ir] = self.u_pivot_index.len() as i32;
        self.u_pivot_index.push(i_row);
        self.u_pivot_value.push(pivot * alpha);

        // Store row_ep as the R matrix.
        for (&i, &v) in ep_pack_index.iter().zip(ep_pack_value) {
            if i != i_row {
                self.pf_index.push(i);
                self.pf_value.push(-v * pivot);
            }
        }
        self.u_total_x += self.pf_index.len() as i32 - *self.pf_start.last().unwrap();

        // Store the R matrix pivot.
        self.pf_pivot_index.push(i_row);
        self.pf_start.push(self.pf_index.len() as i32);

        // Update the total count.
        self.u_total_x -= self.u_last_p[p_logic] - self.u_start[p_logic];
        self.u_total_x -= self.ur_lastp[p_logic] - self.ur_start[p_logic];
    }
}
