//! A model in blocks that share a few variables, such as the parameters of a law that every
//! measurement follows, by a search over these variables alone.
//!
//! For `min g(p) + sum_k f_k(x_k, p)` with the rows of each block `k` reading `x_k` and the few
//! variables `p`, every block gets its own copy of `p`. On a box `P` of `p`, and for any `u_k`,
//!
//! ```text
//! min over P of { g(p) + sum_k u_k p }  +  sum_k min over P of { f_k(x_k, p) - u_k p }
//! ```
//!
//! is a bound. Each part is a model of a few variables, which a search solves. What the bound misses
//! is that the copies are free to differ, and with the right `u_k` that costs nothing to the first
//! order: let `u_k` be the slope of the least value of block `k` in `p` at the best point, and
//! they sum to 0 there with that of `g`. Without them each part goes to its own end of `P`, and the
//! boxes around the best point have to be as small as the gap. With them the gap of a box falls with
//! the square of its width.
//!
//! The rows' multipliers at the best point give these slopes. A tree over all variables has the
//! same bound only when it has split those of every block
//! (off by default: see `Extra::few_shared`).

use crate::benders::{lowered, near, sign, Run};
use crate::blocks::{columns, split, terms, Split, Writer};
use crate::PounceLocal;
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{ExprId, ModelRepr, VarType};
use discopt_core::parallel::threads_available;
use discopt_core::presolve::fbbt::fbbt_with_cutoff_until;
use std::collections::{BTreeSet, BinaryHeap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Most shared variables, and the fewest blocks that are not linear.
const SHARED: usize = 3;
const BLOCKS: usize = 3;
/// Most variables of a model, and of a block.
const VARIABLES: usize = 2000;
const OWN: usize = 12;
/// The variables that most rows read, among which the shared ones are looked for.
const BUSIEST: usize = 12;
/// Of the time, where the search for a first point ends, and where this one does. And the nodes for
/// the first point: a model that falls with these needs no more.
const ENDS: [f64; 2] = [0.1, 0.6];
const FIRST: usize = 200;
/// Of the gap that the whole may have, the part for the blocks.
const GAP: f64 = 0.3;
/// Of what a box lacks, the part that the gaps of the blocks may take.
const ROUGH: f64 = 0.1;
/// Most nodes for a block on a box. Its bound then counts as it is.
const NODES: usize = 500;
/// A step for a slope, as a part of the width of the variable.
const STEP: f64 = 1e-6;
/// Sweeps of interval propagation, and the least change that counts.
const SWEEPS: usize = 20;
const MOVED: f64 = 1e-3;

/// The columns of each row and each term of the objective that reads more than one.
fn read(model: &ModelRepr) -> Option<Vec<BTreeSet<usize>>> {
    let arena = &model.arena;
    let goal = terms(arena, model.objective).into_iter().map(|t| t.1);
    let all = goal.chain(model.constraints.iter().map(|c| c.body));
    let sets: Option<Vec<_>> = all.map(|id| columns(arena, id)).collect();
    Some(sets?.into_iter().filter(|s| s.len() > 1).collect())
}

/// The size of the largest part, and the sum of the squares of all, without the columns `out`.
fn sizes(n: usize, sets: &[BTreeSet<usize>], out: &BTreeSet<usize>) -> (usize, usize) {
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut j: usize) -> usize {
        while parent[j] != j {
            parent[j] = parent[parent[j]];
            j = parent[j];
        }
        j
    }
    for set in sets {
        let mut own = set.iter().filter(|j| !out.contains(j));
        let Some(&first) = own.next() else { continue };
        for &j in own {
            let (a, b) = (root(&mut parent, first), root(&mut parent, j));
            parent[a] = b;
        }
    }
    let mut count = vec![0usize; n];
    for j in (0..n).filter(|j| !out.contains(j)) {
        count[root(&mut parent, j)] += 1;
    }
    let largest = count.iter().copied().max().unwrap_or(0);
    (largest, count.iter().map(|c| c * c).sum())
}

/// The fewest shared variables that leave small blocks, and these.
fn shared(model: &ModelRepr) -> Option<(Vec<usize>, Split)> {
    let n = model.n_vars;
    if n > VARIABLES || model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let sets = read(model)?;
    let mut reads = vec![0usize; n];
    sets.iter().flatten().for_each(|&j| reads[j] += 1);
    let continuous = |j: &usize| model.variables[*j].var_type == VarType::Continuous;
    let mut busiest: Vec<usize> = (0..n).filter(continuous).collect();
    busiest.sort_by_key(|&j| (std::cmp::Reverse(reads[j]), j));
    busiest.truncate(BUSIEST);
    let mut out = BTreeSet::new();
    // Blocks that share nothing are for others.
    if sizes(n, &sets, &out).0 <= OWN {
        return None;
    }
    for _ in 0..SHARED {
        let with = |j: usize| {
            let mut out = out.clone();
            out.insert(j);
            (sizes(n, &sets, &out), j)
        };
        // Where no single one parts the model, all are alike, and the first is the busiest.
        let next = busiest.iter().filter(|j| !out.contains(*j));
        let ((largest, _), j) = next.map(|&j| with(j)).min_by_key(|w| w.0)?;
        out.insert(j);
        if largest > OWN {
            continue;
        }
        let parts = split(model, &out, &BTreeSet::new())?;
        let linear = |id: &ExprId| model.arena.is_linear(*id);
        let bent = (parts.blocks.iter())
            .filter(|b| {
                let rows = b.rows.iter().map(|&i| &model.constraints[i].body);
                !b.shared.is_empty() && !rows.chain(b.goal.iter().map(|t| &t.1)).all(linear)
            })
            .count();
        return (bent >= BLOCKS).then(|| (out.into_iter().collect(), parts));
    }
    None
}

/// The model of a block, its shared variables with their places in it, and a point to start from.
type Part = (ModelRepr, Vec<(usize, usize)>, Vec<f64>);

/// What the search knows of the model at its best point.
struct Priced {
    /// A block each: its model with its slopes taken off, where the shared variables are in it, and
    /// the best point.
    parts: Vec<Part>,
    /// The sum of the slopes, for what reads the shared variables alone if that is linear.
    rest: Vec<f64>,
    /// The ends of the shared variables.
    lo: Vec<f64>,
    hi: Vec<f64>,
}

/// What the boxes are priced for.
struct Aim {
    /// A box with this bound is done.
    enough: f64,
    /// The gap that the whole may have, and the size of its value.
    gap: f64,
    scale: f64,
    threads: usize,
}

/// A box of the shared variables with a bound of every part.
#[derive(Clone)]
struct Box {
    lo: Vec<f64>,
    hi: Vec<f64>,
    parts: Vec<f64>,
    /// How much each part gained at the last box that it was solved on.
    gains: Vec<f64>,
    bound: f64,
}

impl PartialEq for Box {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Box {}
impl PartialOrd for Box {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Box {
    /// The one with the least bound is the greatest.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.bound.total_cmp(&self.bound)
    }
}

impl Priced {
    /// The blocks of `split` at the point `x` with the multipliers `u` of the rows, on the box
    /// `ends` of all variables.
    fn new(
        model: &ModelRepr,
        shared: &[usize],
        split: &Split,
        (x, u): (&[f64], &[f64]),
        ends: &[(f64, f64)],
    ) -> Priced {
        let mut rest = vec![0.0; shared.len()];
        let mut at = x.to_vec();
        let mut slope = |own: &[(f64, ExprId)], rows: &[usize], j: usize| {
            let (lo, hi) = ends[j];
            let step = STEP * (hi - lo).max(f64::MIN_POSITIVE);
            let mut value = |x: f64| {
                at[j] = x;
                let goal = own.iter().map(|t| t.0 * model.arena.evaluate(t.1, &at));
                let goal: f64 = goal.sum();
                let row = |&i: &usize| u[i] * model.arena.evaluate(model.constraints[i].body, &at);
                goal + rows.iter().map(row).sum::<f64>()
            };
            let (a, b) = ((x[j] - step).max(lo), (x[j] + step).min(hi));
            let slope = (value(b) - value(a)) / (b - a);
            at[j] = x[j];
            if slope.is_finite() {
                slope
            } else {
                0.0
            }
        };
        let mut parts = Vec::new();
        for b in &split.blocks {
            let mut w = Writer::new(model, b.own.iter().chain(&b.shared).copied());
            for &t in &b.goal {
                let t = w.term(t);
                w.aim(t);
            }
            b.rows.iter().for_each(|&i| w.copy_row(i, Vec::new()));
            let mut places = Vec::new();
            for &j in &b.shared {
                let k = shared.iter().position(|&s| s == j).expect("one of them");
                let (u, here) = (slope(&b.goal, &b.rows, j), w.at[&j]);
                rest[k] += u;
                let t = w.times(-u, here);
                w.aim(t);
                places.push((k, here));
            }
            for (&j, &here) in &w.at {
                (w.out.variables[here].lb[0], w.out.variables[here].ub[0]) = ends[j];
            }
            let start = w.at.keys().map(|&j| x[j]).collect();
            parts.push((w.finish(), places, start));
        }
        let plain = split.goal.is_empty() && split.rows.is_empty();
        if !plain {
            let mut w = Writer::new(model, shared.iter().copied());
            for &t in &split.goal {
                let t = w.term(t);
                w.aim(t);
            }
            split.rows.iter().for_each(|&i| w.copy_row(i, Vec::new()));
            let places: Vec<_> = (0..shared.len()).map(|k| (k, w.at[&shared[k]])).collect();
            for &(k, here) in &places {
                let t = w.times(rest[k], here);
                w.aim(t);
                rest[k] = 0.0;
            }
            let start = w.at.keys().map(|&j| x[j]).collect();
            parts.push((w.finish(), places, start));
        }
        let (lo, hi) = shared.iter().map(|&j| ends[j]).unzip();
        Priced {
            parts,
            rest,
            lo,
            hi,
        }
    }

    fn whole(&self) -> Box {
        Box {
            lo: self.lo.clone(),
            hi: self.hi.clone(),
            parts: vec![f64::NEG_INFINITY; self.parts.len()],
            gains: vec![f64::INFINITY; self.parts.len()],
            bound: f64::NEG_INFINITY,
        }
    }

    /// The bound of a box from those of its parts.
    fn sum(&self, b: &Box) -> f64 {
        let ends = b.lo.iter().zip(&b.hi);
        let rest = (self.rest.iter().zip(ends)).map(|(u, (lo, hi))| (u * lo).min(u * hi));
        let all: Vec<f64> = rest.chain(b.parts.iter().copied()).collect();
        // A price is paid twice, and each time as large as the variable.
        let size: f64 = all.iter().map(|v| v.abs()).sum();
        let sum: f64 = all.iter().sum();
        if sum.is_finite() {
            lowered(sum, size)
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Bounds for the parts on each of the boxes, until their sum is `enough`. `None` for a box
    /// that has no point. And whether the time was enough for all that.
    fn price(&self, boxes: Vec<Box>, aim: &Aim, run: &mut Run) -> (Vec<Option<Box>>, bool) {
        struct Work {
            b: Option<Box>,
            order: Vec<usize>,
        }
        let mut all: Vec<Work> = (boxes.into_iter())
            .map(|mut b| {
                let mut order: Vec<usize> = (0..self.parts.len()).collect();
                // The last one is the next.
                order.sort_by(|&i, &k| b.gains[i].total_cmp(&b.gains[k]).then(k.cmp(&i)));
                b.bound = self.sum(&b).max(b.bound);
                Work { b: Some(b), order }
            })
            .collect();
        loop {
            let mut jobs = Vec::new();
            loop {
                let before = jobs.len();
                for (w, work) in all.iter_mut().enumerate() {
                    let open = work.b.as_ref().is_some_and(|b| b.bound < aim.enough);
                    if open && jobs.len() < aim.threads {
                        jobs.extend(work.order.pop().map(|k| (w, k)));
                    }
                }
                if jobs.len() == before {
                    break;
                }
            }
            if jobs.is_empty() {
                return (all.into_iter().map(|w| w.b).collect(), true);
            }
            if run.over().is_some() {
                return (all.into_iter().map(|w| w.b).collect(), false);
            }
            let asked: Vec<(usize, &Box)> = (jobs.iter())
                .map(|&(w, k)| (k, all[w].b.as_ref().expect("it is open")))
                .collect();
            let found = self.each(&asked, aim, run);
            for ((w, k), s) in jobs.into_iter().zip(found) {
                let Some(s) = s else {
                    return (all.into_iter().map(|w| w.b).collect(), false);
                };
                run.nodes += s.nodes;
                let Some(b) = &mut all[w].b else { continue };
                if s.status == SolveStatus::Infeasible {
                    all[w].b = None;
                    continue;
                }
                let old = b.parts[k];
                b.parts[k] = old.max(s.bound.unwrap_or(f64::NEG_INFINITY));
                b.gains[k] = b.parts[k] - old;
                b.bound = self.sum(b).max(b.bound);
            }
        }
    }

    /// Part `k` on a box, for each of `asked`; `None` where it is refused.
    fn each(&self, asked: &[(usize, &Box)], aim: &Aim, run: &Run) -> Vec<Option<Solution>> {
        let one = |&(k, b): &(usize, &Box)| {
            let (model, places, start) = &self.parts[k];
            let mut model = model.clone();
            for &(j, here) in places {
                let v = &mut model.variables[here];
                (v.lb[0], v.ub[0]) = (b.lo[j], b.hi[j]);
            }
            // Far from the aim a rough bound says as much as an exact one.
            let short = aim.enough - b.bound;
            let short = if short.is_finite() { short } else { aim.scale };
            let gap = (GAP * aim.gap).max(ROUGH * short) / self.parts.len() as f64;
            let opts = SolveOptions {
                time_limit: run
                    .deadline
                    .map(|d| d.saturating_duration_since(Instant::now())),
                max_nodes: run.opts.max_nodes.saturating_sub(run.nodes).min(NODES),
                rel_gap: 0.0,
                abs_gap: gap,
                start: Some(start.clone()),
                log: None,
                first_point: None,
                threads: 1,
                one_thread: true,
                ..run.opts.clone()
            };
            crate::solve(&model, &opts).ok()
        };
        let next = AtomicUsize::new(0);
        let out: Vec<Mutex<Option<Solution>>> = asked.iter().map(|_| Mutex::new(None)).collect();
        let work = || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some(a) = asked.get(k) else { return };
            *out[k].lock().expect("no thread panics") = one(a);
        };
        match aim.threads.min(asked.len()) {
            0 | 1 => work(),
            threads => std::thread::scope(|scope| {
                for _ in 0..threads {
                    let watched = clock::watched();
                    let work = &work;
                    scope.spawn(move || {
                        let _watch = watched.watch();
                        work();
                    });
                }
            }),
        }
        let taken = |m: Mutex<Option<Solution>>| m.into_inner().expect("no thread panics");
        out.into_iter().map(taken).collect()
    }

    /// The box in halves, across its relatively widest side.
    fn halves(&self, b: &Box) -> [Box; 2] {
        let width = |k: usize| (b.hi[k] - b.lo[k]) / (self.hi[k] - self.lo[k]).max(1e-300);
        let k = (0..b.lo.len()).max_by(|&i, &k| width(i).total_cmp(&width(k)).then(k.cmp(&i)));
        let k = k.expect("a shared variable");
        let middle = 0.5 * (b.lo[k] + b.hi[k]);
        let (mut low, mut high) = (b.clone(), b.clone());
        (low.hi[k], high.lo[k]) = (middle, middle);
        [low, high]
    }
}

/// `model` by a search over its few shared variables; `None` where it is of another kind. The status
/// is `Unresolved` where a gap is left, and the bound holds. `look` finds the first point.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
    look: impl Fn(&ModelRepr, &SolveOptions, &mut PounceLocal) -> Option<Solution>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.few_shared || hooked {
        return None;
    }
    let (shared, split) = shared(model)?;
    let started = Instant::now();
    let [first_ends, ends] = ENDS.map(|part| opts.time_limit.map(|t| t.mul_f64(part)));
    let inner = SolveOptions {
        time_limit: first_ends.map(clock::budget),
        max_nodes: FIRST.min(opts.max_nodes),
        log: None,
        first_point: None,
        memory: None,
        ..opts.clone()
    };
    let first = look(model, &inner, local)?;
    if matches!(first.status, SolveStatus::Optimal | SolveStatus::Infeasible) {
        return Some(first);
    }
    let sign = sign(model);
    let (value, x) = (sign * first.objective?, first.x.clone()?);
    let own = SolveOptions {
        time_limit: ends.map(|t| t.saturating_sub(started.elapsed())),
        max_nodes: opts.max_nodes.saturating_sub(first.nodes),
        ..opts.clone()
    };
    let mut parts_opts = own.clone();
    parts_opts.extra.few_shared = false;
    let mut run = Run::new(&parts_opts);
    let count = split.blocks.len();
    let threads = if threads_available() {
        opts.tree_threads()
    } else {
        1
    };
    let rates = local.multipliers_by_distance(&x, model)?;
    let cutoff = Some(sign * value);
    let tight = fbbt_with_cutoff_until(model, SWEEPS, MOVED, cutoff, run.deadline);
    let all: Vec<(f64, f64)> = (tight.iter().zip(&x))
        .map(|(t, &x)| (t.lo.min(x), t.hi.max(x)))
        .collect();
    let finite = |&j: &usize| all[j].0.abs() < 1e19 && all[j].1.abs() < 1e19;
    if !shared.iter().all(finite) {
        return Some(first);
    }
    let gap = (opts.rel_gap * value.abs()).max(opts.abs_gap);
    let aim = Aim {
        enough: value - gap,
        gap,
        scale: value.abs().max(gap),
        threads,
    };
    let priced = Priced::new(model, &shared, &split, (&x, &rates), &all);
    // The least bound of a box that is done, and all others.
    let (mut done, mut open) = (value, BinaryHeap::new());
    let (mut boxes, mut todo) = (0usize, vec![priced.whole()]);
    loop {
        let (found, in_time) = priced.price(std::mem::take(&mut todo), &aim, &mut run);
        boxes += found.len();
        for b in found.into_iter().flatten() {
            match b.bound >= aim.enough {
                true => done = done.min(b.bound),
                false => open.push(b),
            }
        }
        // The open boxes stay, as the bound is the least of them.
        if !in_time {
            break;
        }
        let Some(next) = open.pop() else { break };
        todo = priced.halves(&next).into();
    }
    let bound = open.iter().map(|b| b.bound).fold(done, f64::min);
    if let Some(log) = &opts.log {
        log.line(&format!(
            "{count} blocks that share {} variables, a search over these alone: {boxes} boxes, \
             bound {:.9e}, best point {:.9e}",
            shared.len(),
            sign * bound,
            sign * value
        ));
    }
    let bound = bound.max(first.bound.map_or(f64::NEG_INFINITY, |b| sign * b));
    let contradicted = bound > value + 1e-6 * value.abs().max(1.0);
    let bound = bound.min(value);
    Some(Solution {
        method: SolveMethod::Decomposition,
        status: match near(value, bound, opts) && !contradicted {
            true => SolveStatus::Optimal,
            false => SolveStatus::Unresolved,
        },
        objective: Some(sign * value),
        x: Some(x),
        bound: bound.is_finite().then_some(sign * bound),
        bound_contradicted: first.bound_contradicted || contradicted,
        nodes: first.nodes + run.nodes,
        root_bound: None,
        root_at: None,
        ..first
    })
}
