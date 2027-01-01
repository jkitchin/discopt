//! Where the multipliers of the next round come from ([`Stabilization`]). None of this can
//! make a bound wrong, as each `L(u)` is proven by itself.

use super::{Master, Node, Pricing, Relaxed, Run, Stabilization, INF, SMOOTHING};
use discopt_core::expr::ConstraintSense;
use discopt_core::lp::simplex::dual::solve_lp_warm_csc;
use discopt_core::lp::simplex::{LpStatus, SimplexOptions, SparseCols};

/// The side of the box of [`Stabilization::BoxStep`], relative to the size of a multiplier.
const BOX: f64 = 0.1;
/// How much of the master's promise [`Stabilization::Level`] asks for.
const LEVEL: f64 = 0.5;
/// The first step of [`Stabilization::Subgradient`], the rounds without a better bound after
/// which it is halved, and the least before the master takes over.
const STEP: f64 = 1.5;
const STALLS: usize = 8;
const LEAST: f64 = 0.02;

/// What a round came to, besides the master.
pub(super) struct Round {
    /// The master meets all rows and has costs.
    pub(super) steer: bool,
    /// There was a new column.
    pub(super) added: bool,
    pub(super) best: f64,
    pub(super) cutoff: f64,
}

pub(super) struct Steady {
    how: Stabilization,
    smoothing: f64,
    /// Rounds in a row without a new column.
    missed: u32,
    /// Which way the last master's multipliers are from the best ones.
    ahead: Option<Vec<f64>>,
    /// The inner point of [`Stabilization::InOut`].
    inner: Vec<f64>,
    /// The last point and its value and slope.
    last: Option<(Vec<f64>, f64, Vec<f64>)>,
    step: f64,
    stalls: usize,
    met: bool,
}

/// `u` with the signs its rows ask for.
pub(super) fn signed(u: f64, sense: ConstraintSense) -> f64 {
    match sense {
        ConstraintSense::Le => u.max(0.0),
        ConstraintSense::Ge => u.min(0.0),
        ConstraintSense::Eq => u,
    }
}

impl Steady {
    pub(super) fn new(how: Stabilization, u: &[f64]) -> Self {
        Steady {
            how,
            smoothing: SMOOTHING,
            missed: 0,
            ahead: None,
            inner: u.to_vec(),
            last: None,
            step: STEP,
            stalls: 0,
            met: false,
        }
    }

    /// Start again, at `u`: the rows of the master are others.
    pub(super) fn restart(&mut self, u: &[f64]) {
        (self.missed, self.ahead, self.last) = (0, None, None);
        self.inner = u.to_vec();
        self.met = false;
    }

    /// Take note of `l`, found at `u`, and whether it is the best yet.
    pub(super) fn learn(&mut self, l: &Relaxed, u: &[f64], better: bool) {
        if let (Some(slope), Some(ahead), 0) = (&l.slope, &self.ahead, self.missed) {
            let rise: f64 = slope.iter().zip(ahead).map(|(s, a)| s * a).sum();
            self.smoothing = if rise <= 0.0 {
                (self.smoothing + 0.1 * (1.0 - self.smoothing)).min(SMOOTHING)
            } else if self.smoothing > 0.1 {
                self.smoothing - 0.1
            } else {
                0.0
            };
        }
        if better {
            self.inner = u.to_vec();
            self.stalls = 0;
        } else {
            self.stalls += 1;
        }
        if self.stalls >= STALLS {
            (self.step, self.stalls) = (0.5 * self.step, 0);
        }
        let slope = l.slope.as_ref().filter(|_| l.value.is_finite());
        self.last = slope.map(|s| (u.to_vec(), l.value, s.clone()));
    }

    /// The box the master's multipliers are kept in, once it has met its rows.
    pub(super) fn around(&self, best: &[f64]) -> Option<Vec<(f64, f64)>> {
        let on = self.how == Stabilization::BoxStep && self.met;
        on.then(|| best.iter().map(|&c| (c, BOX * c.abs().max(1.0))).collect())
    }

    /// The next multipliers, `node.u` being the best.
    pub(super) fn next(
        &mut self,
        p: &Pricing,
        node: &Node,
        master: &Master,
        round: &Round,
        run: &Run,
    ) -> Vec<f64> {
        // Without a new column the smoothed multipliers said nothing: twice as near to
        // the master's each time, until they are the master's.
        self.missed = if round.added { 0 } else { self.missed + 1 };
        self.met |= round.steer;
        self.ahead = None;
        let free = !round.steer || self.missed >= 30;
        let share = |far: f64| (1.0 - f64::from(1u32 << self.missed.min(30)) * far).max(0.0);
        let mix = |share: f64, from: &[f64]| -> Vec<f64> {
            (master.u.iter().zip(from))
                .map(|(u, b)| (1.0 - share) * u + share * b)
                .collect()
        };
        match self.how {
            Stabilization::Smoothing => {
                let share = if free {
                    0.0
                } else {
                    share(1.0 - self.smoothing)
                };
                self.ahead = (share > 0.0)
                    .then(|| (master.u.iter().zip(&node.u)).map(|(u, b)| u - b).collect());
                mix(share, &node.u)
            }
            Stabilization::InOut => {
                let share = if free { 0.0 } else { share(0.5) };
                let next = mix(share, &self.inner);
                if !round.added {
                    self.inner.clone_from(&next); // no column cuts it off
                }
                next
            }
            Stabilization::None | Stabilization::BoxStep => master.u.clone(),
            _ if free || self.missed > 2 || !round.best.is_finite() => master.u.clone(),
            Stabilization::Level => p
                .level(node, master, round.best, run)
                .unwrap_or_else(|| master.u.clone()),
            Stabilization::Subgradient => {
                let at = self.last.as_ref().filter(|_| self.step >= LEAST);
                let Some((u, value, slope)) = at else {
                    return master.u.clone();
                };
                let size: f64 = slope.iter().map(|s| s * s).sum();
                let rise = round.cutoff.min(master.value) - value;
                if size == 0.0 || rise.is_nan() || rise <= 0.0 {
                    return master.u.clone();
                }
                let far = self.step * rise / size;
                (u.iter().zip(slope).zip(p.sides(node)))
                    .map(|((u, s), (sense, _))| signed(u + far * s, sense))
                    .collect()
            }
        }
    }
}

impl Pricing<'_> {
    /// The multipliers nearest to `node.u` in the largest distance, relative to their size,
    /// where the columns allow a bound of [`LEVEL`] between `best` and what `master` says.
    fn level(&self, node: &Node, master: &Master, best: f64, run: &Run) -> Option<Vec<f64>> {
        let kinds = self.kinds(node);
        let sides = self.sides(node);
        let (m, own) = (sides.len(), kinds.len());
        // Columns: the multipliers, an estimate per kind, the distance; then slacks.
        let far = m + own;
        let mut rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new(); // `<=`
        for (g, blocks) in kinds.iter().enumerate() {
            for col in &self.columns {
                if col.kind != self.same[blocks[0]] || !self.inside(col, blocks[0], node) {
                    continue;
                }
                let adds = self.adds(col, blocks[0], node).into_iter().enumerate();
                let row = adds.map(|(i, a)| (i, -a)).chain([(m + g, 1.0)]);
                rows.push((row.collect(), col.cost));
            }
        }
        let level = best + LEVEL * (master.value - best);
        let promise = (kinds.iter().enumerate())
            .map(|(g, blocks)| (m + g, -(blocks.len() as f64)))
            .chain(sides.iter().enumerate().map(|(i, s)| (i, s.1)));
        rows.push((promise.collect(), self.constant - level));
        for (i, &c) in node.u.iter().enumerate() {
            let size = -c.abs().max(1.0);
            rows.push((vec![(i, 1.0), (far, size)], c));
            rows.push((vec![(i, -1.0), (far, size)], -c));
        }
        let mut by: Vec<Vec<(usize, f64)>> = vec![Vec::new(); far + 1];
        for (r, (row, _)) in rows.iter().enumerate() {
            for &(j, v) in row.iter().filter(|t| t.1 != 0.0) {
                by[j].push((r, v));
            }
        }
        by.extend((0..rows.len()).map(|r| vec![(r, 1.0)]));
        let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
        for column in &by {
            idx.extend(column.iter().map(|t| t.0));
            val.extend(column.iter().map(|t| t.1));
            ptr.push(idx.len());
        }
        let n = by.len();
        let (mut l, mut u, mut c) = (vec![0.0; n], vec![INF; n], vec![0.0; n]);
        for (i, (sense, _)) in sides.iter().enumerate() {
            l[i] = signed(-INF, *sense);
            u[i] = signed(INF, *sense);
        }
        l[m..far].fill(-INF);
        c[far] = 1.0;
        let b: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let options = SimplexOptions {
            deadline: run.deadline,
            ..SimplexOptions::default()
        };
        let a = SparseCols::from_csc(ptr, idx, val);
        let r = solve_lp_warm_csc(a, rows.len(), n, &c, &l, &u, &b, None, &options);
        (r.status == LpStatus::Optimal && r.x.len() == n).then(|| {
            (r.x.iter().zip(&sides))
                .map(|(&x, (sense, _))| signed(x, *sense))
                .collect()
        })
    }
}
