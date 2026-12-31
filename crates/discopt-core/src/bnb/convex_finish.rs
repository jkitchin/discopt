//! Plain MILP solves that finish the search of a convex model (#2914).
//!
//! The tree of [`super::convex_solve`] asks for tangents at its nodes, which only the MILP
//! engine's batched search can do. The engine's other search, without such questions, is far
//! quicker where branching is the difficulty, as on layout models. So after some nodes the
//! tree may give its MILP away: it is then solved as it stands, its points are cut and get
//! their NLP, and it is solved again. Every one of those MILPs is a relaxation of the model,
//! so the greatest of their bounds holds.
//!
//! After `_run_plain_finish` and `_plain_finish_declined` in `solvers/oa.py` (#2895;
//! sections 233 and 234 of `docs/dev/performance-plan.md`).

use crate::bnb::convex_model::Tangent;
use crate::bnb::convex_solve::{milp_options, working_form, Master, Root, State, INF, VIOLATION};
use crate::bnb::convex_terms::ConvexTerms;
use crate::bnb::milp_driver::{solve_milp_hooked, MilpResult, MilpStatus, MilpStop};
use crate::bnb::spatial_solve::SolveOptions;
use crate::clock;
use crate::clock::Instant;
use crate::lp::simplex::SimplexOptions;
use std::sync::Arc;
use std::time::Duration;

/// The tree is asked from this many nodes on, until this share of the time has gone: every
/// solve starts a tree of its own, and a late one cannot make up for the one it replaces.
const FROM_NODES: usize = 1000;
const LATEST: f64 = 0.5;
/// A tree that has closed this share of the gap of its root, or is this near to its end
/// (relative), goes on.
const CLOSING: f64 = 0.3;
const TAIL: f64 = 0.01;
/// Share of the caller's gap that a MILP is solved to.
const GAP: f64 = 0.5;
/// Nodes of a MILP while there is no point: it has no cutoff then and tells its points only
/// at its end. Twice as many after one that brought nothing.
const FIRST_NODES: usize = 1000;
/// A term may exceed its column by this much (relative) where a solve brought nothing else
/// and the gap is open: beside a row that two terms fill, 5e-8 was worth 3e-4 of the
/// objective.
const FINE: f64 = 1e-9;
/// Solves in a row that may end at one choice of the integers with nothing better.
const REPEATS: usize = 3;
/// Points of a MILP that are cut.
const POOL: usize = 8;
/// Share of the time that is kept for the NLPs of the last one.
const RESERVE: f64 = 0.03;
/// Tangents per term, and rows of them, where the solves come first
/// ([`Master::starts_plain`]); and the share of the time that these have. With a tenth of 30 s
/// clay0205m, fo7_ar5_1 and rsyn0815m03m stayed open, which end in 10 to 20 s of them; with
/// all of it rsyn0830m04m ended with a much worse bound than the tree has.
const GRID: usize = 8;
/// The same for a term that only rows use and that the engine cuts inside its tree
/// ([`ConvexModel::engine_terms`]): few of the rows bind at any one node, and each tangent is
/// a row of every node's LP (#2895).
const ROW_GRID: usize = 4;
const GRID_ROWS: usize = 4000;
const FIRST_SHARE: f64 = 0.6;
/// The cuts at the root of a MILP and their rounds. With 500 in 50 rounds, which serve the
/// tree, the layout models have half the nodes per second and a worse bound.
const ROOT_CUTS: (usize, usize) = (16, 1);

/// What the solves found out.
pub(super) struct Finish {
    /// No point is better, in the MILP's units.
    pub(super) bound: f64,
    /// One that holds before any branching.
    pub(super) root: Root,
    pub(super) nodes: usize,
    /// The model has no point.
    pub(super) infeasible: bool,
}

/// Where the solves end at the latest.
struct Limits {
    nodes: usize,
    end: Option<Instant>,
}

/// Where the tree of a search stands.
#[derive(Default)]
pub(super) struct Standing {
    /// Its first bound.
    first: Option<f64>,
    /// Whether it may be asked to give its MILP away, and whether it has.
    pub(super) asked: bool,
    pub(super) gone: bool,
}

impl Master<'_, '_> {
    /// Whether the tree is to end here and give its MILP away. That pays where branching is
    /// what holds it up. It is not where the gap closes, nor where the points of the tree
    /// still give a tangent per node: a solve cuts only its last few.
    pub(super) fn gives_away(&self, nodes: usize, bound: f64) -> bool {
        let st = &mut *self.lock();
        // Only the tree asks a caller who writes rows.
        if !st.standing.asked || self.asking.is_some() {
            return false;
        }
        if !bound.is_finite() {
            return false;
        }
        let first = *st.standing.first.get_or_insert(bound);
        let gone = self.started.elapsed().as_secs_f64();
        let all = gone + self.left().as_secs_f64();
        if nodes < FROM_NODES || self.deadline.is_some() && gone > LATEST * all {
            return false;
        }
        if st.cuts.len() - st.at_nodes.len() >= nodes {
            return false;
        }
        if let Some(value) = st.points.value() {
            let near = value - bound <= TAIL * value.abs().max(bound.abs());
            let closing = value > first && bound - first >= CLOSING * (value - first);
            if near || closing {
                return false;
            }
        }
        st.standing.gone = true;
        true
    }

    /// Whether the plain solves come before any tree: every term is a function of one linear
    /// form over a finite range. A tangent then holds for that term at every combination of
    /// the others, and a grid of them leaves little to find. Not where a binary switches a
    /// term off: the tree with its tangents ends those sooner. Nor for a caller who writes rows
    /// ([`crate::caller_cuts`]), whom only the tree asks.
    fn starts_plain(&self) -> bool {
        let c = self.convex;
        let st = &mut *self.lock();
        self.asking.is_none()
            && !c.integer.is_empty()
            && c.n_atoms() > 0
            && c.n_atoms() <= GRID_ROWS
            && (0..c.n_atoms())
                .all(|k| !c.is_switched(k) && !c.outline(k, 1, &mut st.work).is_empty())
    }

    /// If [`Self::starts_plain`], solve so over a grid of tangents, which does not stay if
    /// that ends without an answer.
    pub(super) fn begin(&self, opts: &SolveOptions) -> Option<Finish> {
        if !self.starts_plain() {
            return None;
        }
        let mut grid = Vec::new();
        {
            let st = &mut *self.lock();
            let from = st.cuts.len();
            let most = GRID_ROWS / self.convex.n_atoms();
            for k in 0..self.convex.n_atoms() {
                let few = self.convex.engine_term(k).is_some() && !self.convex.in_cost(k);
                let places = if few { ROW_GRID } else { GRID }.min(most);
                for cut in self.convex.outline(k, places, &mut st.work) {
                    st.keep(k, &cut);
                }
            }
            grid.extend(from..st.cuts.len());
        }
        // Where the engine cuts every term by itself, the tree after this has nothing to add.
        let all = self.convex.engine_terms().is_some_and(|t| t.1);
        let share = if all { 1.0 } else { FIRST_SHARE };
        let share = (self.deadline).map(|_| self.left().mul_f64(share));
        let limits = Limits {
            nodes: opts.max_nodes,
            // A share (role 2): under `determine` the rounds end on their nodes and repeats.
            end: share.map(|t| crate::clock::stage_end(Instant::now() + t)),
        };
        let found = self.rounds(opts, f64::NEG_INFINITY, 0, &limits);
        self.lock().forget(grid);
        Some(found)
    }

    /// Give the MILP of a tree that ended by [`Self::gives_away`] to the plain solves, with
    /// the tree's bound and nodes.
    pub(super) fn finish(&self, opts: &SolveOptions, bound: f64, nodes: usize) -> Finish {
        // The tangents at the tree's fractional points are hundreds of rows that slow every
        // LP, and the bound was better without them.
        {
            let st = &mut *self.lock();
            let at_nodes = std::mem::take(&mut st.at_nodes);
            st.forget(at_nodes);
        }
        let limits = Limits {
            nodes: opts.max_nodes.saturating_sub(nodes),
            end: self.deadline,
        };
        self.rounds(opts, bound, nodes, &limits)
    }

    /// Solve and cut the MILP until its bound meets the best point, nothing new comes of it
    /// or a limit is reached. `nodes` are those before.
    fn rounds(&self, opts: &SolveOptions, bound: f64, nodes: usize, limits: &Limits) -> Finish {
        let n = self.convex.n_vars;
        let mut out = Finish {
            bound,
            root: None,
            nodes: 0,
            infeasible: false,
        };
        let left = || {
            let end = limits.end?;
            Some(end.saturating_duration_since(Instant::now()))
        };
        let reserve = match crate::clock::is_deterministic() {
            true => Duration::ZERO, // a share (role 2); the deadline is the caller's
            false => left().unwrap_or(Duration::ZERO).mul_f64(RESERVE),
        };
        let (terms, all) = match self.convex.engine_terms() {
            Some((terms, all)) => (Some(Arc::new(terms)), all),
            None => (None, false),
        };
        // Where every term is cut inside the tree, its points are the model's.
        let mut budget = if all { usize::MAX } else { FIRST_NODES };
        let mut first_point = false;
        let (mut last, mut repeats): (Option<Vec<i64>>, usize) = (None, 0);
        loop {
            let room = limits.nodes.saturating_sub(out.nodes);
            if left().is_some_and(|t| t <= reserve) || self.over() || room == 0 {
                return out;
            }
            let value = self.lock().points.value();
            let seeking = value.is_none();
            first_point &= seeking;
            let most = if seeking && !first_point {
                room.min(budget)
            } else {
                room
            };
            let time = left().map(|t| t.saturating_sub(reserve).as_secs_f64());
            let telling = self.listen(opts, nodes + out.nodes, out.bound, value);
            let tree = crate::debug::tree();
            let found = self.plain(opts, value, time, most, first_point, &terms);
            drop((telling, tree));
            out.nodes += found.nodes;
            if found.status == MilpStatus::Infeasible && seeking {
                out.infeasible = true;
                return out;
            }
            // Nothing is below the cutoff, or nothing that was found.
            let own = match found.status {
                MilpStatus::Infeasible => f64::INFINITY,
                _ => found.bound,
            };
            let own = own.min(value.unwrap_or(f64::INFINITY));
            let before = out.bound;
            if own.is_finite() {
                out.bound = out.bound.max(own);
            }
            if out.root.is_none() {
                out.root = found.proved_root().filter(|(b, _)| *b <= out.bound);
            }
            let has_point = found.status != MilpStatus::Infeasible
                && found.x.len() >= self.convex.lo.len()
                && found.obj.is_finite();
            let mut points: Vec<&Vec<f64>> = Vec::new();
            if has_point {
                points.push(&found.x);
                let others = found.incumbent_pool.iter().rev().map(|p| &p.0);
                points.extend(others.filter(|x| **x != found.x));
                points.truncate(POOL);
            }
            // NLPs until one is better, and cuts alone for the rest: the next MILP is then
            // tight wherever this one liked to be.
            let (mut added, mut better) = (false, false);
            for x in points {
                let st = &mut *self.lock();
                if self.offer(st, &x[..n]).is_none() {
                    st.rejected += 1;
                }
                let (cuts, _) = self.separate_at(st, x, |v| VIOLATION * v.abs().max(1.0));
                for (k, cut) in &cuts {
                    added |= st.keep(*k, cut);
                }
                if !better && st.solved.insert(self.choice(x)) {
                    added |= self.settle(st, x);
                }
                better = st.points.value() != value;
            }
            if self.told(nodes + out.nodes, out.bound) {
                return out;
            }
            let now = self.lock().points.value();
            if now.is_some_and(|v| self.closed(v, out.bound)) {
                return out;
            }
            if has_point && !(added || better) {
                let st = &mut *self.lock();
                let (cuts, _) = self.separate_at(st, &found.x, |v| FINE * v.abs().max(1.0));
                for (k, cut) in &cuts {
                    added |= st.keep(*k, cut);
                }
            }
            let ended = has_point && found.stop == MilpStop::None;
            let choice = ended.then(|| self.choice(&found.x));
            let still = out.bound - before <= 1e-9 * out.bound.abs().max(1.0);
            let stuck = choice.is_some() && choice == last && still && !better;
            repeats = if stuck { repeats + 1 } else { 0 };
            last = choice;
            if repeats >= REPEATS {
                return out;
            }
            if added || better {
                continue;
            }
            if !(seeking && found.stop == MilpStop::Nodes) {
                return out;
            }
            // The next one would repeat this one. Without a point at all, it ends at its
            // first, whatever that takes.
            first_point = !has_point;
            budget = budget.saturating_mul(2);
        }
    }

    /// Report from inside the next solve, which only this can do without changing it: with
    /// the nodes and the bound before it and the model's own best value.
    fn listen(
        &self,
        opts: &SolveOptions,
        nodes: usize,
        bound: f64,
        value: Option<f64>,
    ) -> Option<clock::Telling> {
        opts.log.as_ref()?;
        let (sign, monitor) = (self.convex.sign, Arc::clone(&self.monitor));
        let best = value.map(|v| sign * v);
        Some(clock::tell(Some(Box::new(move |more, open, now, _| {
            if let Ok(mut monitor) = monitor.lock() {
                let now = now.max(bound).min(value.unwrap_or(f64::INFINITY));
                monitor.step(nodes + more, open, sign * now, best);
            }
        }))))
    }

    /// The MILP over the rows found so far, for points below `cutoff`.
    fn plain(
        &self,
        opts: &SolveOptions,
        cutoff: Option<f64>,
        time: Option<f64>,
        max_nodes: usize,
        first_point: bool,
        terms: &Option<Arc<ConvexTerms>>,
    ) -> MilpResult {
        let c = self.convex;
        let n_struct = c.lo.len();
        let rows = {
            let st = self.lock();
            self.rows(&st.cuts, &st.hull_rows)
        };
        let m = rows.len();
        let (matrix, b, n) = working_form(&rows, n_struct);
        let cut_rows = (0..m).map(|i| i >= c.rows.len()).collect();
        let mut options = milp_options(n_struct, opts, time, None, cut_rows);
        options.integer_cols = c.integer.clone();
        options.gap_tol = GAP * opts.rel_gap;
        options.abs_gap_tol = Some(GAP * opts.abs_gap);
        // The value and not the point: with one the engine leaves out its presolve, its
        // symmetries and its restarts.
        options.objective_cutoff = cutoff;
        (options.root_cuts, options.cut_rounds) = ROOT_CUTS;
        (options.cut_select, options.cmir_cuts) = (false, false);
        options.max_nodes = max_nodes;
        options.max_improving_sols = usize::from(first_point);
        options.incumbent_pool = POOL;
        options.tree_threads = opts.tree_threads();
        options.convex_terms = terms.clone();
        options.caller_rechecks_points = true;
        options.simplex.dual_dse = SimplexOptions::default().dual_dse;
        let mut cost = vec![0.0; n];
        for &(j, a) in &c.cost {
            cost[j] += a;
        }
        let (l, u) = self.box_of(n);
        debug_assert!(l.iter().chain(&u).all(|v| v.abs() <= INF));
        solve_milp_hooked(matrix, m, n, &cost, &l, &u, &b, c.offset, &options, None)
            .tallied(&options)
    }

    /// Solve the NLP with the integers of `x` and keep its tangents. Whether one is new.
    fn settle(&self, st: &mut State, x: &[f64]) -> bool {
        let Some(y) = self.fixed_nlp(st, x) else {
            return false;
        };
        let before = st.points.value();
        self.offer(st, &y);
        if st.points.value() != before {
            st.search.iter_mut().for_each(|s| s.improvements += 1);
        }
        !self.tangents(st, &y).is_empty()
    }

    fn choice(&self, x: &[f64]) -> Vec<i64> {
        let integer = self.convex.integer.iter();
        integer.map(|&j| x[j].round() as i64).collect()
    }
}

impl State<'_> {
    /// Leave out the cuts at these places, ascending.
    fn forget(&mut self, places: Vec<usize>) {
        let mut places = places.into_iter().peekable();
        let all: Vec<(usize, Tangent)> = std::mem::take(&mut self.cuts);
        self.known.clear();
        for (i, (k, cut)) in all.into_iter().enumerate() {
            if places.next_if_eq(&i).is_none() {
                self.keep(k, &cut);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bnb::convex_solve::prove_convex;
    use crate::bnb::spatial_solve::{SolveOptions, SolveStatus};
    use crate::expr::ModelRepr;
    use crate::nl_parser::parse_nl_file;

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    /// Optima of `minlplib.solu`; without an NLP solver only cuts settle a point.
    #[test]
    fn plain_solves_reach_the_known_optima() {
        let mut nodes = 0;
        for (name, optimum) in [("m3", 37.8), ("flay02m", 37.94733192), ("gbd", 2.2)] {
            let m = load(name);
            let opts = SolveOptions::default();
            let s = prove_convex(&m, None)
                .unwrap()
                .expect("convex")
                .with_master(&opts, None, None, true, |master| {
                    master.root(&opts);
                    let first = master.begin(&opts);
                    let end = master.finish(&opts, f64::NEG_INFINITY, 0);
                    assert!(!end.infeasible, "{name}");
                    nodes += end.nodes + first.as_ref().map_or(0, |f| f.nodes);
                    for f in first.iter().chain([&end]) {
                        assert!(f.bound <= optimum + 1e-3, "{name} {}", f.bound);
                    }
                    let mut st = master.lock();
                    master.answer(&mut st, SolveStatus::Optimal, Some(end.bound), None, 0)
                })
                .unwrap();
            for v in [s.objective, s.bound] {
                assert!((v.unwrap() - optimum).abs() <= 2e-3, "{name} {s:?}");
            }
        }
        assert!(nodes > 0);
    }

    /// Every line has the best point's value and a bound that holds.
    #[test]
    fn plain_solves_report() {
        use crate::bnb::spatial_solve::Log;
        use std::sync::{Arc, Mutex};
        let lines = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&lines);
        let m = load("flay02m");
        let opts = SolveOptions {
            log: Some(Log::new(move |l: &str| {
                kept.lock().unwrap().push(l.to_string())
            })),
            ..SolveOptions::default()
        };
        prove_convex(&m, None)
            .unwrap()
            .expect("convex")
            .with_master(&opts, None, None, true, |master| {
                let end = master.finish(&opts, f64::NEG_INFINITY, 0);
                assert!(end.nodes > 0);
                let mut st = master.lock();
                master.answer(&mut st, SolveStatus::Optimal, None, None, 0)
            })
            .unwrap();
        let lines = lines.lock().unwrap();
        assert!(!lines.is_empty());
        for line in lines.iter() {
            let words: Vec<&str> = line.split_whitespace().collect();
            let bound: f64 = words[5].parse().unwrap();
            assert!(bound <= 37.94733192 + 4e-3, "{line}");
        }
    }

    #[test]
    fn plain_solves_keep_the_node_limit_and_find_infeasibility() {
        let run = |m: &ModelRepr, max_nodes: usize| {
            let opts = SolveOptions {
                max_nodes,
                ..SolveOptions::default()
            };
            let mut seen = None;
            prove_convex(m, None)
                .unwrap()
                .expect("convex")
                .with_master(&opts, None, None, true, |master| {
                    let end = master.finish(&opts, f64::NEG_INFINITY, 0);
                    seen = Some((end.infeasible, end.nodes));
                    let mut st = master.lock();
                    master.answer(&mut st, SolveStatus::Unresolved, None, None, end.nodes)
                })
                .unwrap();
            seen.unwrap()
        };
        let mut m = load("flay02m");
        assert_eq!(run(&m, 0), (false, 0));
        m.constraints.push(crate::expr::ConstraintRepr {
            body: m.objective,
            sense: crate::expr::ConstraintSense::Le,
            rhs: 37.9,
            name: None,
        });
        assert!(run(&m, 100_000).0);
    }
}
