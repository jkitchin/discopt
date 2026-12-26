//! Cuts on what the modes of a "pick one" block ask of one shared column (#2591, #2610).
//!
//! Of the binaries `y_j` at most one is 1. Mode `j` has a load `t_j` in `0..=M_j y_j` and a convex
//! row `g_j(t_j, s) <= 0` over it and a column `s >= 0` that all the modes share, as the
//! service level in `t_j <= alpha s / (c + s)`. A tangent of that row, solved for `s`, is
//! `s >= a_j t_j - b_j`. It is asked only of the mode that is on, and the loads of the others
//! are 0, so
//!
//! ```text
//! s >= sum_j (a_j t_j - b_j y_j)
//! ```
//!
//! holds at every choice, with any tangent for each mode. At a fraction the perspective of
//! each row (Gunluk and Linderoth 2010) may hold while this sum does not.
//!
//! After `python/discopt/_relax/shared_service.py`, which knows the rational function above by
//! its form. Here the tangent is one of the row as it was proven convex, whatever it is.

use crate::bnb::convex_model::{ConvexModel, LinearRow, Scratch};
use crate::bnb::hull_cuts::HullRow;
use crate::presolve::directed::{add_down, add_up, div_down, div_up, mul_up};
use std::collections::{BTreeMap, BTreeSet};

/// A row is given only when the point breaks it by more than this (relative).
const MIN_VIOLATION: f64 = 1e-5;
/// The rows are widened by the tolerance a point is accepted with (relative).
const FEAS_TOL: f64 = 1e-6;
/// Loads, as shares of the most a mode can have, of the tangents every group starts with. A
/// vertex of the relaxation slips past the cut of the last one, so that alone they raise it
/// very slowly.
const STARTERS: [f64; 3] = [1.0 / 3.0, 0.5, 0.75];
/// Steps to the `s` at which a mode's row is tight, and how often a load without one is
/// lowered.
const STEPS: usize = 30;
const LOWER: usize = 6;
/// The steepest `a_j`.
const MAX_SLOPE: f64 = 1e6;

/// Sets of two or more binaries of which at most one is 1 by one of `rows`, and whether one
/// has to be. `binary` tells the binaries.
pub(super) fn selectors(
    rows: &[LinearRow],
    binary: impl Fn(usize) -> bool,
) -> BTreeMap<Vec<usize>, bool> {
    let mut groups: BTreeMap<Vec<usize>, bool> = BTreeMap::new();
    for r in rows {
        let a = r.terms.first().map_or(0.0, |t| t.1);
        let same = r.terms.iter().all(|&(j, c)| c == a && binary(j));
        let one = r.rhs == a && (a > 0.0 || (r.eq && a < 0.0));
        if r.terms.len() >= 2 && same && one {
            let mut g: Vec<usize> = r.terms.iter().map(|t| t.0).collect();
            g.sort_unstable();
            *groups.entry(g).or_default() |= r.eq;
        }
    }
    groups
}

struct Mode {
    /// The convex row, its load, and the binary that is 1 when the mode is on.
    row: usize,
    load: usize,
    on: usize,
    /// `load <= most * on`
    most: f64,
}

struct Group {
    shared: usize,
    modes: Vec<Mode>,
}

pub(super) struct Modes {
    groups: Vec<Group>,
}

/// `shared >= slope * load + constant` while the mode is on, and how far a point that is accepted
/// may miss it.
struct Need {
    slope: f64,
    constant: f64,
    pad: f64,
}

impl Modes {
    pub(super) fn find(model: &ConvexModel) -> Modes {
        let mut whole = vec![false; model.lo.len()];
        model.integer.iter().for_each(|&j| whole[j] = true);
        let binary = |j: usize| whole[j] && model.lo[j] >= 0.0 && model.hi[j] <= 1.0;
        let picks = selectors(&model.rows, binary);
        // `load <= most * on`, by the load.
        let mut links: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        for r in &model.rows {
            let &[a, b] = &r.terms[..] else { continue };
            for (t, y) in [(a, b), (b, a)] {
                let load = t.0 < model.n_vars && !whole[t.0] && model.lo[t.0] >= 0.0;
                if load && binary(y.0) && r.rhs == 0.0 && t.1 > 0.0 && y.1 < 0.0 {
                    let most = div_up(-y.1, t.1);
                    links.entry(t.0).or_default().push((y.0, most));
                }
            }
        }
        if picks.is_empty() || links.is_empty() {
            return Modes { groups: Vec::new() };
        }
        // The convex rows over a load and one other column, by load and shared column.
        let mut rows: Vec<(usize, usize, Option<usize>, usize)> = Vec::new();
        for i in 0..model.rows.len() {
            let Some(vars) = model.curved_row(i) else {
                continue;
            };
            let (switches, free): (Vec<usize>, Vec<usize>) = vars.iter().partition(|&&j| binary(j));
            let (&[a, b], true) = (&free[..], switches.len() < 2) else {
                continue;
            };
            for (t, s) in [(a, b), (b, a)] {
                if links.contains_key(&t) && !whole[s] && model.lo[s] >= 0.0 {
                    rows.push((t, s, switches.first().copied(), i));
                }
            }
        }
        let mut groups = Vec::new();
        for pick in picks.keys() {
            let mut found: BTreeMap<usize, Vec<Mode>> = BTreeMap::new();
            for &(load, s, with, row) in &rows {
                for &(on, most) in &links[&load] {
                    if pick.binary_search(&on).is_ok() && with.is_none_or(|y| y == on) {
                        let modes = found.entry(s).or_default();
                        modes.push(Mode {
                            row,
                            load,
                            on,
                            most,
                        });
                    }
                }
            }
            for (shared, mut modes) in found {
                // One row per mode and one mode per load.
                let mut seen = BTreeSet::new();
                modes.retain(|m| seen.insert((m.on, m.load)));
                let count = |f: fn(&Mode) -> usize| modes.iter().map(f).collect::<BTreeSet<_>>();
                let n = modes.len();
                if n >= 2 && count(|m| m.on).len() == n && count(|m| m.load).len() == n {
                    groups.push(Group { shared, modes });
                }
            }
        }
        Modes { groups }
    }

    /// Rows of each group for any point, with the shared column near `from`.
    pub(super) fn starters(
        &self,
        model: &ConvexModel,
        from: &[f64],
        w: &mut Scratch,
    ) -> Vec<HullRow> {
        let mut at = from.to_vec();
        let mut out = Vec::new();
        for g in &self.groups {
            for part in STARTERS {
                let load = |m: &Mode| part * m.top(model);
                out.extend(g.row(model, load, from[g.shared], &mut at, w));
            }
        }
        out
    }

    /// The row of each group whose tangents are at the loads per share of `x`, where `x`
    /// breaks it.
    pub(super) fn separate(&self, model: &ConvexModel, x: &[f64], w: &mut Scratch) -> Vec<HullRow> {
        let mut at = x.to_vec();
        let rows = self
            .groups
            .iter()
            .filter_map(|g| g.separate(model, x, &mut at, w));
        rows.collect()
    }
}

impl Group {
    fn separate(
        &self,
        model: &ConvexModel,
        x: &[f64],
        at: &mut [f64],
        w: &mut Scratch,
    ) -> Option<HullRow> {
        let load = |m: &Mode| match x[m.on] > 1e-6 {
            true => (x[m.load] / x[m.on]).clamp(0.0, m.top(model)),
            false => 0.0,
        };
        let row = self.row(model, load, x[self.shared], at, w)?;
        let parts = || row.terms.iter().map(|&(j, a)| a * x[j]);
        let size = parts().fold(1.0, |m: f64, v| m.max(v.abs()));
        (parts().sum::<f64>() - row.rhs > MIN_VIOLATION * size).then_some(row)
    }

    /// The row with the tangent of each mode at the load that `load` gives.
    fn row(
        &self,
        model: &ConvexModel,
        load: impl Fn(&Mode) -> f64,
        from: f64,
        at: &mut [f64],
        w: &mut Scratch,
    ) -> Option<HullRow> {
        let mut terms = vec![(self.shared, -1.0)];
        // What all the loads that are off may add, and the one that is on.
        let (mut off, mut on) = (0.0, 0.0f64);
        for m in &self.modes {
            let before = [m.load, m.on, self.shared].map(|j| (j, at[j]));
            let need = m.need(model, self.shared, load(m), from, at, w);
            before.iter().for_each(|&(j, v)| at[j] = v);
            let need = need?;
            terms.push((m.load, need.slope));
            terms.push((m.on, need.constant));
            off = add_up(off, mul_up(need.slope, FEAS_TOL * m.most.max(1.0)));
            on = on.max(need.pad);
        }
        // The shared column may be below 0 by the tolerance too.
        let rhs = add_up(add_up(off, on), FEAS_TOL);
        Some(HullRow { terms, rhs })
    }
}

impl Mode {
    /// The largest load.
    fn top(&self, model: &ConvexModel) -> f64 {
        self.most.min(model.hi[self.load])
    }

    /// A tangent of the mode's row at `load`, or at a smaller one if it has no point there.
    fn need(
        &self,
        model: &ConvexModel,
        shared: usize,
        load: f64,
        from: f64,
        at: &mut [f64],
        w: &mut Scratch,
    ) -> Option<Need> {
        let loads = (0..LOWER as i32).map(|k| load * 0.9f64.powi(k));
        let mut made = loads.map(|load| self.touch(model, shared, load, from, at, w));
        made.find_map(|need| need)
    }

    /// The tangent of the row where it is tight at `load`, by Newton steps from `from`.
    fn touch(
        &self,
        model: &ConvexModel,
        shared: usize,
        load: f64,
        from: f64,
        at: &mut [f64],
        w: &mut Scratch,
    ) -> Option<Need> {
        (at[self.load], at[self.on]) = (load, 1.0);
        let (lo, hi) = (model.lo[shared], model.hi[shared]);
        let mut s = from.clamp(lo, hi);
        for step in 0..STEPS {
            at[shared] = s;
            let (_, terms, rhs) = model.row_cut(self.row, at, w)?;
            let of = |j: usize| terms.iter().filter(|t| t.0 == j).map(|t| t.1).sum::<f64>();
            let (a, b, c) = (of(self.load), -of(shared), of(self.on));
            if !(a >= 0.0 && b > 0.0 && a <= MAX_SLOPE * b) {
                return None;
            }
            // `a load + c <= rhs + b s`
            let next = ((a * load + c - rhs) / b).clamp(lo, hi);
            if (next - s).abs() > 1e-9 * s.abs().max(1.0) && step + 1 < STEPS {
                s = next;
                continue;
            }
            return Some(Need {
                slope: div_down(a, b),
                constant: div_down(add_down(c, -rhs), b),
                pad: div_up(FEAS_TOL * rhs.abs().max(1.0), b),
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::convex_model::Proof;

    /// Three modes with loads `t_j <= m_j y_j` and `t_j <= a_j s / (c_j + s)`.
    fn blocks(a: [f64; 3], c: [f64; 3], m: [f64; 3], one: bool) -> crate::expr::ModelRepr {
        // Variables: s, t0..t2, y0..y2.
        let mut nl =
            String::from("g3 0 1 0\n 7 7 1 0 0\n 3 0\n 0 0\n 1 0 0\n 0 0 0 1\n 3 0 0 0 0\n");
        nl += " 15 1\n 0 0\n 0 0 0 0 0\n";
        for j in 0..3 {
            nl += &format!("C{j}\no2\nn{}\no3\nv0\no0\nn{}\nv0\n", -a[j], c[j]);
        }
        (3..7).for_each(|i| nl += &format!("C{i}\nn0\n"));
        nl += "O0 0\nn0\nr\n1 0\n1 0\n1 0\n1 0\n1 0\n1 0\n";
        nl += if one { "4 1\n" } else { "1 1\n" };
        nl += "b\n0 0 50\n0 0 9\n0 0 9\n0 0 9\n0 0 1\n0 0 1\n0 0 1\n";
        nl += "k6\n3\n5\n7\n9\n11\n13\n";
        for j in 0..3 {
            nl += &format!("J{j} 2\n0 0\n{} 1\n", j + 1);
        }
        for j in 0..3 {
            nl += &format!("J{} 2\n{} 1\n{} {}\n", j + 3, j + 1, j + 4, -m[j]);
        }
        nl += "J6 3\n4 1\n5 1\n6 1\nG0 1\n0 1\n";
        crate::nl_parser::parse_nl(&nl).unwrap()
    }

    /// Random blocks: the rows cut the point asked about and no point of the model, and they
    /// reach what the sum of the perspectives says.
    #[test]
    fn rows_cut_the_point_and_nothing_else() {
        let mut state = 0x2591u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let how = Proof {
            more: true,
            ..Proof::default()
        };
        let (mut cuts, mut inside) = (0, 0);
        for case in 0..60 {
            let mut three = |least: f64, more: f64| [0; 3].map(|_| least + more * unit());
            let (a, c) = (three(2.0, 6.0), three(0.2, 2.0));
            let m: [f64; 3] = std::array::from_fn(|j| 0.9 * a[j]);
            let repr = blocks(a, c, m, case % 2 == 0);
            let (lo, hi) = (vec![0.0; 7], vec![50.0, 9.0, 9.0, 9.0, 1.0, 1.0, 1.0]);
            let model = ConvexModel::prove(&repr, &lo, &hi, how, None)
                .unwrap()
                .expect("convex");
            let modes = Modes::find(&model);
            assert_eq!(modes.groups.len(), 1);
            assert_eq!(modes.groups[0].modes.len(), 3);
            let mut y = three(0.1, 1.0);
            let sum: f64 = y.iter().sum();
            y.iter_mut().for_each(|v| *v /= sum);
            let share = three(0.0, 0.9);
            let mut x = vec![0.0; model.lo.len()];
            let mut want = 0.0;
            for j in 0..3 {
                let r = share[j] * m[j];
                (x[1 + j], x[4 + j]) = (r * y[j], y[j]);
                want += y[j] * c[j] * r / (a[j] - r);
            }
            x[0] = 0.5 * want;
            let mut w = Scratch::default();
            let own = modes.separate(&model, &x, &mut w);
            let starters = modes.starters(&model, &x, &mut w);
            assert_eq!(starters.len(), 3);
            for (k, cut) in own.iter().chain(&starters).enumerate() {
                let at = |x: &[f64]| cut.terms.iter().map(|&(j, c)| c * x[j]).sum::<f64>();
                if k < own.len() {
                    // `s >= want` at these loads and shares.
                    assert!((at(&x) - 0.5 * want).abs() < 1e-6 * want.max(1.0));
                    assert!(at(&x) > cut.rhs);
                    cuts += 1;
                }
                for _ in 0..500 {
                    let mut p = [0.0; 7];
                    p[0] = 20.0 * unit() * unit();
                    let j = (4.0 * unit()) as usize;
                    if j < 3 {
                        p[4 + j] = 1.0;
                        p[1 + j] = m[j].min(a[j] * p[0] / (c[j] + p[0]));
                    }
                    inside += 1;
                    assert!(at(&p) <= cut.rhs, "{p:?} is cut in case {case}");
                }
            }
        }
        assert!(cuts > 40 && inside > 10_000, "{cuts} {inside}");
    }
}
