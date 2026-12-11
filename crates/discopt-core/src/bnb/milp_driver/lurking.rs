//! HiGHS's "lurking" root reduced-cost bounds (`DISCOPT_HIGHS_LURKING_REDCOST`, #2452).
//!
//! Derived from HiGHS (`highs/mip/HighsRedcostFixing.cpp`, `addRootRedcost` and
//! `propagateRootRedcost`), Copyright (c) the HiGHS authors, MIT License; see
//! `THIRD_PARTY_NOTICES.md`.
//!
//! Every root LP the separation loop solves stores, per integer column at a bound
//! with a nonzero reduced cost, the cutoffs at which reduced-cost fixing against that
//! LP would move the column's other bound (`addRootRedcost`). When a better incumbent
//! lowers the upper limit later, anywhere in the solve (a root heuristic after the
//! last round, or a tree node), every stored bound whose cutoff the new limit reaches
//! is applied to the global domain (`propagateRootRedcost`). Fixing only at each
//! round's own LP against the incumbent held at that moment (what the driver did
//! before) misses every fixing whose incumbent arrives after the round.
//!
//! Soundness. Root LP `z` with reduced cost `d_j > 0` at lower bound `l_j`: every point
//! of the root box has value at least `z + d_j (x_j - l_j)` (the root box only shrinks
//! afterwards, and later rows only cut points off). So a point with `x_j >= b + 1` has
//! value at least `z + d_j (b + 1 - l_j)`, which exceeds the stored key
//! `z + d_j (b + 1 - 10 feastol - l_j)`. Applying `x_j <= b` once the upper limit `U`
//! is at or below the key removes only points worse than `U`. The inputs carry the
//! driver's existing safety margins: `z` is the LP value less its margin and `d_j` the
//! deflated magnitude ([`crate::numeric::deflated_magnitude`]), both moving the key
//! down; and a key is applied only when it is at least `U + 1e-6 (1 + |U|)`, the
//! slack the driver's own reduced-cost fixing allows (HiGHS applies at `key >= U`).
//! A column whose stored bound is not integral is skipped: HiGHS truncates it to an
//! integer, which would move the key up.
//!
//! Deviations from HiGHS, all on the side of fewer bounds: only nonbasic columns with
//! the sign their bound status allows are stored (HiGHS stores every column whose
//! reduced cost exceeds `feastol`, after `computeBasicDegenerateDuals`, which is not
//! ported); the key slack above; and only the top-level search keeps a store (HiGHS
//! keeps one per `HighsMipSolver`, sub-MIPs included).

/// One root LP column eligible for a lurking bound.
#[derive(Clone, Copy, Debug)]
pub(super) struct RootRc {
    pub col: usize,
    /// `+1`: at its lower bound with `rc > 0` (stores upper bounds); `-1`: at its upper
    /// bound with `rc < 0` (stores lower bounds).
    pub dir: i8,
    /// The signed reduced cost, its magnitude deflated to the safe value.
    pub rc: f64,
    /// The bound the column sits at, and its other bound, in the LP's box.
    pub bound: f64,
    pub other: f64,
}

/// `min(kHighsIInf, kHighsInvMacheps)`.
const MAX_BOUND: f64 = i32::MAX as f64;
const IINF: i64 = i32::MAX as i64;

/// A `std::multimap<double, HighsInt>`: `(key, bound)` sorted by key, equal keys in
/// insertion order.
type Lurk = Vec<(f64, i64)>;

/// `lower_bound(key)`: the first entry with key `>= k`.
fn lb_pos(v: &Lurk, k: f64) -> usize {
    v.partition_point(|e| e.0 < k)
}

/// `upper_bound(key)`: the first entry with key `> k`.
fn ub_pos(v: &Lurk, k: f64) -> usize {
    v.partition_point(|e| e.0 <= k)
}

/// The store of one search's structural columns (`HighsRedcostFixing`'s
/// `lurkingColLower` / `lurkingColUpper`).
#[derive(Clone, Debug)]
pub(super) struct Lurking {
    pub ns: usize,
    lower: Vec<Lurk>,
    upper: Vec<Lurk>,
    feastol: f64,
}

impl Lurking {
    pub(super) fn new(ns: usize, feastol: f64) -> Self {
        Lurking {
            ns,
            lower: vec![Vec::new(); ns],
            upper: vec![Vec::new(); ns],
            feastol,
        }
    }

    /// Stored entries (for tests and counters).
    pub(super) fn len(&self) -> usize {
        self.lower
            .iter()
            .chain(self.upper.iter())
            .map(Vec::len)
            .sum()
    }

    /// `addRootRedcost(lpredcost, lpobjective)` with `lower_bound` the solve's dual bound
    /// (all values in the same objective space as the later upper limits).
    pub(super) fn add_root(&mut self, cols: &[RootRc], lp_objective: f64, lower_bound: f64) {
        let ft = self.feastol;
        let large = cols
            .iter()
            .filter(|c| (c.other - c.bound).abs() >= 512.0 && c.rc.abs() > ft)
            .count() as i64;
        let mut max_steps_exp: i64 = 10;
        // `std::frexp(numRedcostLargeDomainCols / 10, &expshift)` (integer division).
        let q = large / 10;
        let expshift: i64 = if q == 0 {
            0
        } else {
            64 - (q as u64).leading_zeros() as i64
        };
        if expshift > 5 {
            let e = expshift.min(max_steps_exp);
            max_steps_exp = max_steps_exp - e + 5;
        }
        let max_steps: i64 = 1i64 << max_steps_exp;
        for c in cols {
            if c.col >= self.ns || c.rc.abs() <= ft || c.dir == 0 {
                continue;
            }
            // HiGHS truncates the bound to an integer; a fractional one would move
            // every key up (unsound), so it is skipped.
            if (c.bound - c.bound.round()).abs() > 1e-9 {
                continue;
            }
            let (lurk, other) = if c.dir > 0 {
                (&mut self.upper[c.col], &mut self.lower[c.col])
            } else {
                (&mut self.lower[c.col], &mut self.upper[c.col])
            };
            find_lurking_bounds(
                c.dir as i64,
                c.bound,
                c.other,
                lp_objective,
                c.rc,
                max_steps,
                max_steps_exp,
                lower_bound,
                ft,
                lurk,
                other,
            );
        }
    }

    /// `getLurkingBounds`: every stored bound tighter than the box `col_lower` /
    /// `col_upper`, as `(key, col, is_upper, value)`, columns in order, lower bounds
    /// before upper ones, each list in key order.
    pub(super) fn bounds(
        &self,
        col_lower: &[f64],
        col_upper: &[f64],
    ) -> Vec<(f64, usize, bool, f64)> {
        let mut out = Vec::new();
        for col in 0..self.ns {
            for &(k, b) in &self.lower[col] {
                if b as f64 > col_lower[col] {
                    out.push((k, col, false, b as f64));
                }
            }
            for &(k, b) in &self.upper[col] {
                if (b as f64) < col_upper[col] {
                    out.push((k, col, true, b as f64));
                }
            }
        }
        out
    }

    /// `propagateRootRedcost`: drop entries at or below `lower_bound`, then hand every
    /// stored bound whose key is at least the upper limit (plus the soundness slack)
    /// and that is tighter than the domain's to `apply(col, is_upper, value)`, which
    /// returns `false` to stop (an infeasible domain). `col_lower` / `col_upper` are
    /// the domain's bounds before the call; the caller counts the bounds that change.
    pub(super) fn propagate(
        &mut self,
        lower_bound: f64,
        upper_limit: f64,
        col_lower: &[f64],
        col_upper: &[f64],
        mut apply: impl FnMut(usize, bool, f64) -> bool,
    ) {
        if !upper_limit.is_finite() {
            return;
        }
        let thr = upper_limit + 1e-6 * (1.0 + upper_limit.abs());
        for col in 0..self.ns {
            if lower_bound.is_finite() {
                let p = ub_pos(&self.lower[col], lower_bound);
                self.lower[col].drain(..p);
                let p = ub_pos(&self.upper[col], lower_bound);
                self.upper[col].drain(..p);
            }
            let p = lb_pos(&self.lower[col], thr);
            for e in self.lower[col][p..].iter() {
                let v = e.1 as f64;
                if v > col_lower[col] && !apply(col, false, v) {
                    return;
                }
            }
            let p = lb_pos(&self.upper[col], thr);
            for e in self.upper[col][p..].iter() {
                let v = e.1 as f64;
                if v < col_upper[col] && !apply(col, true, v) {
                    return;
                }
            }
        }
    }
}

/// `addRootRedcost`'s `findLurkingBounds` lambda.
#[allow(clippy::too_many_arguments)]
fn find_lurking_bounds(
    direction: i64,
    input_bound: f64,
    input_other: f64,
    lp_objective: f64,
    red_cost: f64,
    max_steps: i64,
    max_steps_exp: i64,
    lower_bound: f64,
    feastol: f64,
    lurking: &mut Lurk,
    other_lurking: &mut Lurk,
) {
    if input_bound.abs() >= MAX_BOUND {
        return;
    }
    let bound = input_bound as i64;
    if (direction as f64 * red_cost).is_infinite() {
        lurking.clear();
        other_lurking.clear();
        lurking.push((f64::NEG_INFINITY, bound));
        return;
    }
    let last_bound: i64 = if direction as f64 * input_other >= MAX_BOUND {
        let lb = bound + direction * max_steps;
        direction * (direction * lb).min(IINF)
    } else {
        input_other as i64 - direction
    };
    let mut step: i64 = 1;
    let range = direction * (last_bound - bound);
    if range > max_steps {
        step = (range + max_steps - 1) >> max_steps_exp;
    }
    let shift = direction as f64 * (1.0 - 10.0 * feastol);
    step *= direction;
    let mut lurking_bound = bound;
    while direction * lurking_bound <= direction * last_bound {
        let lb_here = lurking_bound;
        lurking_bound += step;
        let frac_bound = (lb_here - bound) as f64 + shift;
        let required = frac_bound * red_cost + lp_objective;
        if lower_bound.is_finite() && required < lower_bound + feastol {
            continue;
        }
        let pos = lb_pos(lurking, required);
        let useful = lurking[pos..]
            .iter()
            .all(|e| direction * e.1 >= direction * (lb_here + step));
        if !useful {
            continue;
        }
        lurking.insert(pos, (required, lb_here));
        // Erase the dominated entries before it.
        let mut i = 0usize;
        let mut it = pos;
        while i < it {
            if direction * lurking[i].1 >= direction * lb_here {
                lurking.remove(i);
                it -= 1;
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force check: for an upper limit `u`, every bound the store applies keeps
    /// every integer value whose reduced-cost bound `z + d (x - l)` is at most `u`.
    #[test]
    fn lurking_bounds_never_cut_an_improving_value() {
        let mut checks = 0usize;
        for &(rc, l, u) in &[(0.7, 0.0, 1.0), (1.3, 2.0, 40.0), (0.05, -5.0, 3000.0)] {
            for dir in [1i8, -1] {
                let (bound, other, rcs) = if dir > 0 { (l, u, rc) } else { (u, l, -rc) };
                let mut s = Lurking::new(1, 1e-6);
                let z = 10.0;
                s.add_root(
                    &[RootRc {
                        col: 0,
                        dir,
                        rc: rcs,
                        bound,
                        other,
                    }],
                    z,
                    f64::NEG_INFINITY,
                );
                assert!(s.len() > 0);
                for t in 0..200 {
                    let ulim = z + 0.173 * t as f64;
                    let mut lo = l;
                    let mut hi = u;
                    s.clone()
                        .propagate(f64::NEG_INFINITY, ulim, &[l], &[u], |_, up, v| {
                            if up {
                                hi = hi.min(v)
                            } else {
                                lo = lo.max(v)
                            }
                            true
                        });
                    let mut x = l;
                    while x <= u {
                        let val = z + rcs * (x - bound);
                        if val <= ulim {
                            assert!(x >= lo && x <= hi, "x={x} cut by [{lo},{hi}] at U={ulim}");
                            checks += 1;
                        }
                        x += 1.0;
                    }
                }
            }
        }
        assert!(checks > 1000, "probe ran {checks} checks");
    }

    /// The store applies what the instantaneous rule would: with `d = 1`, `z = 0`,
    /// `l = 0` and upper limit 2.5, `x <= 2`.
    #[test]
    fn lurking_bound_matches_the_direct_rule() {
        let mut s = Lurking::new(1, 1e-6);
        s.add_root(
            &[RootRc {
                col: 0,
                dir: 1,
                rc: 1.0,
                bound: 0.0,
                other: 10.0,
            }],
            0.0,
            f64::NEG_INFINITY,
        );
        let mut got = None;
        s.propagate(f64::NEG_INFINITY, 2.5, &[0.0], &[10.0], |_, up, v| {
            assert!(up);
            got = Some(got.map_or(v, |g: f64| g.min(v)));
            true
        });
        assert_eq!(got, Some(2.0));
    }

    /// `bounds` lists exactly the stored bounds tighter than the box, and each key is a
    /// cutoff at which `propagate` applies that bound (so the root reduced-cost dive that
    /// orders by key applies only bounds the store itself would apply at that limit).
    #[test]
    fn bounds_lists_tighter_entries_with_their_cutoffs() {
        let mut s = Lurking::new(2, 1e-6);
        s.add_root(
            &[
                RootRc {
                    col: 0,
                    dir: 1,
                    rc: 1.0,
                    bound: 0.0,
                    other: 10.0,
                },
                RootRc {
                    col: 1,
                    dir: -1,
                    rc: -0.5,
                    bound: 8.0,
                    other: 0.0,
                },
            ],
            0.0,
            f64::NEG_INFINITY,
        );
        let all = s.bounds(&[0.0, 0.0], &[10.0, 8.0]);
        assert_eq!(all.len(), s.len());
        assert!(all.iter().any(|e| e.2) && all.iter().any(|e| !e.2));
        let mut checks = 0usize;
        for &(key, col, up, v) in &all {
            if up {
                assert!(v < [10.0, 8.0][col]);
            } else {
                assert!(v > 0.0);
            }
            let ulim = key - 1e-6 * (1.0 + key.abs()) - 1e-9;
            let mut hit = false;
            s.clone().propagate(
                f64::NEG_INFINITY,
                ulim,
                &[0.0, 0.0],
                &[10.0, 8.0],
                |c, u2, w| {
                    if c == col && u2 == up && ((up && w <= v) || (!up && w >= v)) {
                        hit = true;
                    }
                    true
                },
            );
            assert!(
                hit,
                "bound ({key}, {col}, {up}, {v}) not applied at its cutoff"
            );
            checks += 1;
        }
        // Tightening the box removes the entries it already implies.
        let tight = s.bounds(&[0.0, 5.0], &[3.0, 8.0]);
        for &(_, col, up, v) in &tight {
            assert!(if up {
                v < [3.0, 8.0][col]
            } else {
                v > [0.0, 5.0][col]
            });
        }
        assert!(tight.len() < all.len());
        assert!(checks >= 4, "probe ran {checks} checks");
    }

    /// A fractional stored bound is skipped, not truncated.
    #[test]
    fn fractional_bound_is_skipped() {
        let mut s = Lurking::new(1, 1e-6);
        s.add_root(
            &[RootRc {
                col: 0,
                dir: 1,
                rc: 1.0,
                bound: 0.3,
                other: 10.0,
            }],
            0.0,
            f64::NEG_INFINITY,
        );
        assert_eq!(s.len(), 0);
    }
}
