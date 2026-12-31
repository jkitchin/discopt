//! discopt's own code (not a HiGHS translation): the parallel tree search (#2868).
//!
//! HiGHS 1.16 searches its tree with several workers; the port's search ([`super::run`])
//! had one. Here the tree is ramped up by the serial search and then *forked*: every
//! worker gets a copy of the search's whole state (domains, conflicts, cut pools, LP,
//! pseudocosts, separators) and a share of the open nodes, and the workers search
//! disjoint sets of nodes from then on. Nothing is shared while they run.
//!
//! **Lockstep epochs.** Each worker runs main-loop rounds until it has spent the epoch's
//! budget of LP iterations, then waits at a barrier. There the calling thread (worker 0)
//! merges what they found, in worker order: the best incumbent, the global bounds, the
//! pseudocosts (HiGHS's `flushPseudoCost` / `syncPseudoCost`), and a few nodes of every
//! worker, which it deals out again so that no worker runs dry and the lowest bounds are
//! spread over all of them. Every quantity that decides anything is a deterministic count,
//! so at a given number of threads the tree is the same on every run (a wall-clock limit
//! aside), as the serial search's is. Workers that finish early wait: the price of that.
//!
//! **Soundness.** At any barrier the workers' queues, the unresolved floors and the nodes
//! in transit partition the open tree, so the smallest of their bounds is a valid bound on
//! every point better than the incumbent, and the search is complete when all are empty.
//! What a worker takes from another holds for the whole tree: incumbents are verified by
//! their finder, and conflicts, cuts and global bounds are valid for every improving point
//! in the serial search already (it applies them across subtrees). The in-tree symmetry
//! reductions depend on a node's branchings from the root only, so a node travels with its
//! ancestry ([`Moved::chain`]).

use super::*;
use crate::debug::{Kept, Progress};
use std::sync::{Arc, Barrier, Mutex};

/// Work (`super::super::work_units`, about nanoseconds) of the search's own LPs before it
/// forks: below it a solve is over before the copies pay off, and stays bit for bit the
/// serial search.
const FORK_WORK: u64 = 500_000_000;
/// ... each node counting for this much beside its LP iterations: on a model of 58 columns
/// a node takes ~350 us, of which the iterations explain a small part, and a 5 s tree of
/// 15,000 nodes never forked.
const FORK_NODE_WORK: u64 = 100_000;
/// Open nodes per worker at the fork.
const FORK_NODES_PER_WORKER: i64 = 2;
/// Epoch budget of a worker: this share of all LP iterations so far, over the workers.
const EPOCH_SHARE: f64 = 0.05;
/// ... and at least this much work.
const EPOCH_MIN_WORK: u64 = 50_000_000;
/// Nodes each worker offers for redistribution at a barrier, at least; one that holds
/// more than its share of the open nodes (as of the last barrier) offers the excess, up to
/// the maximum. With a fixed offer one worker kept 150 of neos-911970's open nodes while
/// the other three got two each and waited 90 % of every epoch.
const OFFER: usize = 8;
const OFFER_MAX: usize = 512;
/// Workers hold deep simplex, sub-MIP and propagation recursion; spawned threads default
/// to 2 MiB, the main thread to 8.
const STACK: usize = 64 << 20;

/// Makes a worker its own heuristics (`run`'s `sub_mip`, with a schedule of its own).
pub(in super::super) type SubMipFactory<'a> = &'a (dyn Fn() -> OwnedSubMip<'a> + Sync);

/// A node's ancestors, `(id, (parent, branching))`, itself first.
type Chain = Vec<(u64, (Option<u64>, Option<QDomainChange>))>;

/// An open node on its way between workers.
struct Moved {
    node: OpenNode,
    /// For the symmetry shadow tree; empty without one.
    chain: Chain,
    /// For the debugger, if there is one.
    lineage: Option<NodeLineage>,
}

impl Moved {
    fn new(env: &HighsEnv<'_, '_>, node: OpenNode) -> Self {
        let id = node.ident.id;
        Moved {
            node,
            chain: chain_of(env.shadow.as_ref(), id),
            lineage: env.dbg.as_ref().map(|d| d.lineage[&id]),
        }
    }
}

/// What a worker shows at a barrier, and what it takes away.
#[derive(Default)]
struct Slot {
    // Shown.
    best: Option<(Vec<f64>, f64)>,
    /// Valid bound over what the worker keeps (queue, unresolved floor).
    lower: f64,
    floor: f64,
    active: i64,
    nodes: i64,
    iters: i64,
    stop: Option<Stop>,
    infeasible: bool,
    unbounded: bool,
    offers: Vec<Moved>,
    gbox: Option<(Vec<f64>, Vec<f64>)>,
    pc: Option<Pseudocost>,
    /// For the debugger.
    kept: Kept,
    panic: Option<Box<dyn std::any::Any + Send>>,
    // Taken.
    inbox: Vec<Moved>,
}

/// The coordinator's word to every worker for the next epoch.
#[derive(Default)]
struct Order {
    done: bool,
    best: Option<Arc<(Vec<f64>, f64)>>,
    gbox: Option<Arc<crate::debug::Domain>>,
    pc: Option<Arc<Pseudocost>>,
    /// LP iterations each worker may spend.
    budget: i64,
    /// Nodes each worker may evaluate.
    node_share: i64,
    /// Open nodes per worker.
    fair: i64,
}

struct Shared {
    slots: Vec<Mutex<Slot>>,
    order: Mutex<Order>,
    shown: Barrier,
    ordered: Barrier,
}

/// How the parallel phase ended.
pub(super) struct End {
    /// Valid bound over everything left open, unresolved floors included.
    pub lower: f64,
    /// Lowest unresolved floor.
    pub floor: f64,
    /// The tree is exhausted, or the gap closed.
    pub closed: bool,
    pub unbounded: bool,
    pub epochs: u64,
}

/// The counters of [`Outcome`] a worker adds to the calling search's.
#[derive(Default)]
struct Tally {
    nodes: i64,
    lp_iters: i64,
    sb_iters: i64,
    counts: [usize; 9],
    stats: crate::bnb::milp_driver::highs_eval::EvalStats,
    conflicts: [u64; 5],
}

impl Tally {
    fn of(env: &HighsEnv<'_, '_>) -> Self {
        let c = env.conf.as_ref();
        Tally {
            nodes: env.nodes,
            lp_iters: env.eval.lp_iters,
            sb_iters: env.eval.sb_iters,
            counts: [
                env.commits,
                env.branched,
                env.heuristic_hits,
                env.sep_calls,
                env.sep_lifts,
                env.sub_mip_hits,
                env.cut_rows_added,
                env.cut_rows_deleted,
                env.improving_sols,
            ],
            stats: env.eval.stats.clone(),
            conflicts: c.map_or([0; 5], |c| {
                [
                    c.added,
                    c.proof_added,
                    c.global_fixings,
                    c.conflict_cuts,
                    c.pool_cuts,
                ]
            }),
        }
    }

    fn counters<'e>(env: &'e mut HighsEnv<'_, '_>) -> [&'e mut usize; 9] {
        [
            &mut env.commits,
            &mut env.branched,
            &mut env.heuristic_hits,
            &mut env.sep_calls,
            &mut env.sep_lifts,
            &mut env.sub_mip_hits,
            &mut env.cut_rows_added,
            &mut env.cut_rows_deleted,
            &mut env.improving_sols,
        ]
    }

    /// Start a worker's counters at the fork's (its evaluation and conflicts are clones
    /// and hold theirs already).
    fn put(self, env: &mut HighsEnv<'_, '_>) {
        env.nodes = self.nodes;
        for (t, v) in Self::counters(env).into_iter().zip(self.counts) {
            *t = v;
        }
    }

    /// Add `self - base` to `env`'s counters.
    fn add_to(self, base: &Tally, env: &mut HighsEnv<'_, '_>) {
        env.nodes += self.nodes - base.nodes;
        env.eval.lp_iters += self.lp_iters - base.lp_iters;
        env.eval.sb_iters += self.sb_iters - base.sb_iters;
        for (k, t) in Self::counters(env).into_iter().enumerate() {
            *t += self.counts[k] - base.counts[k];
        }
        env.eval.stats.add_since(&self.stats, &base.stats);
        if let Some(c) = env.conf.as_mut() {
            let to = [
                &mut c.added,
                &mut c.proof_added,
                &mut c.global_fixings,
                &mut c.conflict_cuts,
                &mut c.pool_cuts,
            ];
            for (k, t) in to.into_iter().enumerate() {
                *t += self.conflicts[k] - base.conflicts[k];
            }
        }
    }
}

fn test_panic() -> bool {
    #[cfg(test)]
    return PANIC_WORKER.with(|c| c.get());
    #[cfg(not(test))]
    false
}

/// The copy of the ramped-up search a worker starts from.
struct Seed {
    eval: HighsEval,
    pc: Pseudocost,
    best: Option<(Vec<f64>, f64)>,
    pool: Vec<GomoryCut>,
    pool_sigs: std::collections::HashSet<Vec<(u32, i64)>>,
    lp: Option<SearchLp>,
    in_lp: std::collections::HashSet<Vec<(u32, i64)>>,
    pool_lp: std::collections::HashMap<Vec<(u32, i64)>, i32>,
    conf: Option<Conflicts>,
    lurking: Option<super::super::lurking::Lurking>,
    hsep: Option<crate::lp::highs_cutgen::bridge::RootSeparation>,
    hsep_ids: std::collections::HashMap<Vec<(u32, i64)>, i32>,
    hsep_iters: i64,
    term_done: std::collections::HashSet<Vec<i64>>,
    shadow: Option<SymShadow>,
    node_simplex: Option<SimplexOptions>,
    root_obj: f64,
    last_lp_obj: f64,
    nseen: usize,
    queue_pruned: f64,
    progress: (f64, i64, i64),
    search_t0: (crate::clock::Instant, f64),
    search: (f64, i64, u64),
    num_nodes: i64,
    base: Tally,
    /// Tests only: this worker panics at its start.
    test_panic: bool,
    nest: super::super::SearchThreadState,
}

impl Seed {
    fn of(env: &HighsEnv<'_, '_>, search: &Search, ml: &MainLoop, w: usize) -> Self {
        Seed {
            // The points waiting for a repair stay with the calling worker.
            eval: HighsEval {
                term_points: Vec::new(),
                ..env.eval.clone()
            },
            pc: env.pc.clone(),
            best: env.best.clone(),
            pool: env.pool.clone(),
            pool_sigs: env.pool_sigs.clone(),
            lp: env.lp.clone(),
            in_lp: env.in_lp.clone(),
            pool_lp: env.pool_lp.clone(),
            conf: env.conf.clone(),
            lurking: env.lurking.clone(),
            hsep: env.hsep.as_deref().cloned(),
            hsep_ids: env.hsep_ids.clone(),
            hsep_iters: env.hsep_iters,
            term_done: env.term_done.clone(),
            shadow: env.shadow.clone(),
            node_simplex: env.node_simplex.clone(),
            root_obj: env.root_obj,
            last_lp_obj: env.last_lp_obj,
            nseen: env.nseen,
            queue_pruned: env.queue_pruned,
            progress: env.progress,
            search_t0: env.search_t0,
            // Node ids stay unique across workers: each counts from its own base.
            search: (
                search.treeweight,
                search.nleaves,
                search.next_id + ((w as u64) << 40),
            ),
            num_nodes: ml.num_nodes,
            base: Tally::of(env),
            test_panic: test_panic(),
            nest: super::super::SearchThreadState::capture(),
        }
    }
}

/// LP iterations of `env`'s search so far, its heuristics' included: the epoch clock.
fn clock(env: &HighsEnv<'_, '_>) -> i64 {
    env.eval.lp_iters + env.eval.sb_iters + super::super::heur_lp_iters_here()
}

/// Whether this search may fork at all: nothing attached to it is tied to one thread or
/// counts what several workers would each count for themselves.
pub(super) fn eligible(env: &HighsEnv<'_, '_>) -> bool {
    let (o, l) = (env.ctx.opts, env.lim);
    o.tree_threads > 1
        && env.dbg.as_ref().is_none_or(|d| d.ear.is_some())
        && env.refp.is_none()
        && o.bound_hook.is_none()
        && l.max_work.is_none()
        && l.max_stall_nodes == 0
        && l.max_leaves == 0
        && l.max_improving_sols == 0
        && !crate::work::metered()
        && !super::super::reduced_abort_armed()
        && crate::parallel::threads_available()
}

/// Whether the ramped-up search is worth forking now.
pub(super) fn due(env: &HighsEnv<'_, '_>) -> bool {
    let size = (env.ctx.m_w + env.ctx.n_w) as i64;
    let threads = env.ctx.opts.tree_threads as i64;
    env.q.num_active_nodes() >= threads * FORK_NODES_PER_WORKER
        && iter_work(env.eval.lp_iters + env.eval.sb_iters, size)
            + env.nodes.max(0) as u64 * FORK_NODE_WORK
            >= fork_work()
}

fn iter_work(iters: i64, size: i64) -> u64 {
    super::super::work_units(iters.max(0) as usize, 0, size as usize, 0, 0, 0)
}

#[cfg(test)]
thread_local! {
    /// Tests fork small models: overrides [`FORK_WORK`] on this thread.
    pub(in super::super) static FORK_WORK_TEST: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
    /// Forks on this thread, and the epochs they ran.
    pub(in super::super) static FORKS: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };
    /// Of those, the ones that carried a symmetry shadow tree.
    static SYM_FORKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The workers of a search forked from this thread panic.
    static PANIC_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn fork_work() -> u64 {
    #[cfg(test)]
    if let Some(v) = FORK_WORK_TEST.with(|c| c.get()) {
        return v;
    }
    FORK_WORK
}

fn chain_of(sh: Option<&SymShadow>, id: u64) -> Chain {
    let mut out = Chain::new();
    let Some(sh) = sh else { return out };
    let mut at = Some(id);
    while let Some(i) = at {
        let &e = sh
            .tree
            .get(&i)
            .unwrap_or_else(|| panic!("node {i} is missing from the shadow tree"));
        out.push((i, e));
        at = e.0;
    }
    out
}

/// Pop up to `k` active nodes, alternately by bound and by the search's own estimate.
fn pop_nodes(env: &mut HighsEnv<'_, '_>, k: usize) -> Vec<Moved> {
    let mut out = Vec::new();
    while out.len() < k && !env.q.is_empty() {
        let (_, node) = if out.len() % 2 == 0 {
            env.q.pop_best_bound_node()
        } else {
            env.q.pop_best_node()
        };
        out.push(Moved::new(env, node));
    }
    out
}

fn push_node(env: &mut HighsEnv<'_, '_>, m: Moved) {
    if let Some(sh) = env.shadow.as_mut() {
        for (id, e) in m.chain {
            if sh.tree.insert(id, e).is_some() {
                // The rest of the way to the root is known here already.
                break;
            }
        }
    }
    if let (Some(d), Some(l)) = (env.dbg.as_mut(), m.lineage) {
        d.lineage.insert(m.node.ident.id, l);
    }
    let n = m.node;
    let (slot, w) = env.q.emplace_node(
        n.domchgstack,
        n.branchings,
        n.lower_bound,
        n.estimate,
        n.depth,
    );
    env.queue_pruned += w;
    env.q.set_ident(slot, n.ident);
}

/// Take up the coordinator's word and this worker's new nodes.
fn take_order(env: &mut HighsEnv<'_, '_>, sh: &Shared, w: usize) -> (i64, i64) {
    let (best, gbox, pc, budget, share, fair) = {
        let o = sh.order.lock().unwrap();
        (
            o.best.clone(),
            o.gbox.clone(),
            o.pc.clone(),
            o.budget,
            o.node_share,
            o.fair,
        )
    };
    let inbox = std::mem::take(&mut sh.slots[w].lock().unwrap().inbox);
    if let Some(b) = best {
        if env.best.as_ref().is_none_or(|(_, v)| b.1 < *v) {
            // Verified and admitted by its finder, under the same cutoff.
            let held = super::super::RESTART_UB_SUSPEND.with(|c| c.replace(true));
            env.accept_point(b.0.clone(), b.1);
            super::super::RESTART_UB_SUSPEND.with(|c| c.set(held));
        }
    }
    if let (Some(g), Some(cf)) = (gbox, env.conf.as_mut()) {
        take_global_box(&mut cf.gdom, &g.0, &g.1);
    }
    if let Some(p) = pc {
        p.sync_pseudo_cost(&mut env.pc);
    }
    for m in inbox {
        push_node(env, m);
    }
    env.queue_pruned += env.q.perform_bounding(env.eval.cutoff);
    let optlim = env.optlim();
    env.q.set_optimality_limit(optlim);
    env.gap_stop = false;
    env.stop = None;
    env.node_cap = (env.nodes.max(0) as usize).saturating_add(share.max(0) as usize);
    (budget, fair)
}

/// Tighten the global domain to `[lo, hi]`: bounds other workers derived for every
/// improving point. The next backtrack carries them to the local baseline
/// ([`HighsEnv::sync_global`]).
fn take_global_box(gdom: &mut Domain, lo: &[f64], hi: &[f64]) {
    for j in 0..lo.len() {
        for (tighter, boundval, boundtype) in [
            (lo[j] > gdom.col_lower[j], lo[j], BoundType::Lower),
            (hi[j] < gdom.col_upper[j], hi[j], BoundType::Upper),
        ] {
            if tighter && !gdom.infeasible() {
                gdom.change_bound(
                    DomainChange {
                        boundval,
                        column: j,
                        boundtype,
                    },
                    Reason::Unspecified,
                );
            }
        }
    }
    if !gdom.infeasible() {
        gdom.propagate();
    }
}

/// One epoch of a worker's own search, and its showing at the barrier.
fn epoch(
    env: &mut HighsEnv<'_, '_>,
    search: &mut Search,
    ml: &mut MainLoop,
    sh: &Shared,
    w: usize,
) {
    let (budget, fair) = take_order(env, sh, w);
    let t0 = clock(env);
    while !env.queue_is_empty() && !env.global_infeasible() {
        env.age_conflicts();
        let stop = ml.round(env, search, false, NO_NODE_LIMIT);
        if stop || env.eval.unbounded_seen || clock(env) - t0 >= budget {
            break;
        }
    }
    let infeasible = env.global_infeasible();
    if infeasible {
        env.q.clear();
    }
    let excess = (env.q.num_active_nodes() - fair).max(0) as usize;
    let offers = pop_nodes(env, excess.clamp(OFFER, OFFER_MAX));
    let mut s = sh.slots[w].lock().unwrap();
    s.best = env.best.clone();
    s.lower = env.dual_bound(f64::INFINITY);
    s.floor = env.eval.unresolved_floor;
    s.active = env.q.num_active_nodes();
    s.nodes = env.nodes;
    s.iters = clock(env);
    s.stop = env.stop;
    s.infeasible = infeasible;
    s.unbounded = env.eval.unbounded_seen;
    s.offers = offers;
    s.gbox = (!infeasible)
        .then(|| {
            let ns = env.ctx.ns;
            env.conf.as_ref().map(|c| {
                (
                    c.gdom.col_lower[..ns].to_vec(),
                    c.gdom.col_upper[..ns].to_vec(),
                )
            })
        })
        .flatten();
    s.pc = Some(env.pc.clone());
    if let Some(ear) = env.dbg.as_ref().and_then(|d| d.ear) {
        s.kept = ear.take();
    }
}

/// Run `f`, keeping a panic for the coordinator: a worker that unwound past a barrier
/// would leave the others waiting at it for ever.
fn guarded(sh: &Shared, w: usize, f: impl FnOnce()) {
    if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        let mut s = match sh.slots[w].lock() {
            Ok(s) => s,
            Err(e) => e.into_inner(),
        };
        s.panic = Some(p);
    }
}

/// Merge the workers' showings and order the next epoch; `Some` when the search is over.
fn coordinate(
    lim: &Limits,
    lift: &dyn Fn(f64) -> f64,
    sh: &Shared,
    pc: &mut Pseudocost,
    start: (i64, i64),
    size: i64,
    ear: Option<&Ear<'_>>,
) -> (Option<End>, Option<Stop>) {
    let t = sh.slots.len();
    let mut slots: Vec<_> = sh.slots.iter().map(|s| s.lock().unwrap()).collect();
    let mut order = sh.order.lock().unwrap();
    // Ties go to the lowest worker, so the merge does not depend on timing.
    let best = slots
        .iter()
        .filter_map(|s| s.best.as_ref())
        .fold(None::<&(Vec<f64>, f64)>, |a, b| match a {
            Some(x) if x.1 <= b.1 => Some(x),
            _ => Some(b),
        })
        .cloned();
    let inc = best.as_ref().map_or(f64::INFINITY, |b| b.1);
    let infeasible = slots.iter().any(|s| s.infeasible);
    let unbounded = slots.iter().any(|s| s.unbounded);
    let floor = slots.iter().fold(f64::INFINITY, |a, s| a.min(s.floor));
    let mut offers: Vec<Moved> = slots.iter_mut().flat_map(|s| s.offers.drain(..)).collect();
    let lower = if infeasible {
        // A valid conflict set empties the global box: no open node of any worker holds
        // an improving point.
        lift(floor)
    } else {
        offers
            .iter()
            .map(|m| lift(m.node.lower_bound))
            .chain(slots.iter().map(|s| s.lower))
            .fold(f64::INFINITY, f64::min)
    };
    let nodes = start.0 + slots.iter().map(|s| s.nodes - start.0).sum::<i64>();
    let iters = start.1 + slots.iter().map(|s| s.iters - start.1).sum::<i64>();
    let mut held: Vec<i64> = slots.iter().map(|s| s.active).collect();
    let active = held.iter().sum::<i64>() + offers.len() as i64;
    let exhausted = infeasible || (active == 0);
    let closed = exhausted || gap_closed(lim, inc, lower.min(inc));
    if !super::super::in_sub_mip() {
        let (n, open) = (nodes.max(0) as usize, active.max(0) as usize);
        let (bound, best) = (lower.min(inc), inc.is_finite().then_some(inc));
        if let Some(ear) = ear {
            let now = Progress {
                nodes: n,
                open,
                bound,
                best,
            };
            for s in &mut slots {
                ear.replay(std::mem::take(&mut s.kept), now);
            }
        }
        crate::clock::report(n, open, bound, best);
    }
    let node_room = i64::try_from(lim.max_nodes)
        .unwrap_or(i64::MAX)
        .saturating_sub(nodes);
    let stop = if closed || unbounded {
        None
    } else if node_room < t as i64 {
        Some(Stop::Nodes)
    } else if lower == f64::NEG_INFINITY && nodes.max(0) as usize >= lim.boundless_nodes {
        Some(Stop::NoBound)
    } else if lim.max_open_nodes.is_some_and(|k| active > k as i64) {
        Some(Stop::OpenNodes)
    } else {
        // A worker out of its node share only waits for the next one, and whether the tree has a
        // bound is asked above, of all of them; a worker with no
        // incumbent at the stall guard is overruled by one that holds a point.
        slots.iter().filter_map(|s| s.stop).find(|s| {
            !(matches!(s, Stop::Nodes | Stop::NoBound) || (*s == Stop::Stall && best.is_some()))
        })
    };
    if closed || unbounded || stop.is_some() {
        order.done = true;
        order.best = best.map(Arc::new);
        let end = End {
            lower,
            floor,
            closed,
            unbounded,
            epochs: 0,
        };
        return (Some(end), stop);
    }
    // The pseudocosts: worker 0's own are in `pc` already.
    pc.remove_changed();
    for s in slots.iter_mut().skip(1) {
        if let Some(mut p) = s.pc.take() {
            pc.flush_pseudo_cost(&mut p);
        }
    }
    let gbox = slots
        .iter_mut()
        .filter_map(|s| s.gbox.take())
        .reduce(|mut a, b| {
            for j in 0..a.0.len() {
                a.0[j] = a.0[j].max(b.0[j]);
                a.1[j] = a.1[j].min(b.1[j]);
            }
            a
        });
    // The lowest bounds one to each worker, the rest to whoever holds fewest.
    offers.sort_by(|a, b| {
        (a.node.lower_bound, a.node.ident.id)
            .partial_cmp(&(b.node.lower_bound, b.node.ident.id))
            .expect("NaN bound of an open node")
    });
    for (k, m) in offers.into_iter().enumerate() {
        let to = if k < t {
            k
        } else {
            (0..t).min_by_key(|&w| held[w]).unwrap()
        };
        held[to] += 1;
        slots[to].inbox.push(m);
    }
    order.best = best.map(Arc::new);
    order.gbox = gbox.map(Arc::new);
    order.pc = Some(Arc::new(pc.clone()));
    order.budget = epoch_budget(iters, size, t);
    order.node_share = node_room / t as i64;
    order.fair = active / t as i64;
    (None, None)
}

fn epoch_budget(iters: i64, size: i64, t: usize) -> i64 {
    let per_iter = iter_work(1, size).max(1);
    let share = (iters as f64 * EPOCH_SHARE / t as f64) as i64;
    share.max((EPOCH_MIN_WORK / per_iter) as i64).max(1)
}

/// Finish `env`'s search on `opts.tree_threads` threads, the calling one included. On
/// return `env` holds the best point, the summed counters and the stop reason.
pub(super) fn run(
    env: &mut HighsEnv<'_, '_>,
    search: &mut Search,
    ml: &mut MainLoop,
    make_sub_mip: Option<SubMipFactory<'_>>,
) -> End {
    let t = env.ctx.opts.tree_threads;
    env.shares_tree = true;
    let (ctx, lim) = (env.ctx, env.lim);
    let size = (ctx.m_w + ctx.n_w) as i64;
    env.eval.dom.backtrack_to_global();
    env.pc.remove_changed();
    let start = (env.nodes, clock(env));
    let base = Tally::of(env);
    let seeds: Vec<Seed> = (1..t).map(|w| Seed::of(env, search, ml, w)).collect();
    // Every open node dealt round by bound: worker 0 keeps the first of each round. The
    // suboptimal ones stay with it, where they count for the bound.
    let mut decks: Vec<Vec<Moved>> = (0..t).map(|_| Vec::new()).collect();
    let mut k = 0;
    while !env.q.is_empty() {
        let (_, node) = env.q.pop_best_bound_node();
        decks[k % t].push(Moved::new(env, node));
        k += 1;
    }
    let sh = Shared {
        slots: decks
            .into_iter()
            .map(|inbox| {
                Mutex::new(Slot {
                    inbox,
                    lower: f64::INFINITY,
                    floor: f64::INFINITY,
                    ..Slot::default()
                })
            })
            .collect(),
        order: Mutex::new(Order {
            budget: epoch_budget(start.1, size, t),
            fair: (k / t) as i64,
            node_share: i64::try_from(lim.max_nodes)
                .unwrap_or(i64::MAX)
                .saturating_sub(start.0)
                / t as i64,
            ..Order::default()
        }),
        shown: Barrier::new(t),
        ordered: Barrier::new(t),
    };
    let tm = ctx.tm;
    let lift = |v: f64| tm.round_bound_up(v);
    let (mut end, mut stop) = (None, None);
    let mut epochs = 0u64;
    let flag = crate::clock::watched();
    let ear = env.dbg.as_ref().and_then(|d| d.ear);
    // What the threads do is told at the barriers, by this one.
    let watched = ear.map(|ear| {
        let ns = ctx.ns;
        let dom = &env.eval.dom;
        let root = (dom.col_lower[..ns].to_vec(), dom.col_upper[..ns].to_vec());
        let root = Arc::new(root);
        ear.keep(root.clone());
        (ear.looks(), root)
    });
    let watched = watched.as_ref();
    let tallies: Vec<Tally> = std::thread::scope(|scope| {
        let sh = &sh;
        let handles: Vec<_> = seeds
            .into_iter()
            .enumerate()
            .map(|(k, seed)| {
                let w = k + 1;
                let flag = flag.clone();
                std::thread::Builder::new()
                    .name(format!("milp-tree-{w}"))
                    .stack_size(STACK)
                    .spawn_scoped(scope, move || {
                        let _f = flag.watch();
                        worker(ctx, lim, seed, make_sub_mip, sh, w, watched)
                    })
                    .expect("spawn a tree worker")
            })
            .collect();
        let panicked = loop {
            guarded(sh, 0, || epoch(env, search, ml, sh, 0));
            sh.shown.wait();
            epochs += 1;
            let mut panicked = sh.slots.iter().find_map(|s| match s.lock() {
                Ok(mut s) => s.panic.take(),
                Err(e) => e.into_inner().panic.take(),
            });
            if panicked.is_none() {
                guarded(sh, 0, || {
                    (end, stop) = coordinate(lim, &lift, sh, &mut env.pc, start, size, ear);
                });
                panicked = sh.slots[0]
                    .lock()
                    .map_or_else(|e| e.into_inner().panic.take(), |mut s| s.panic.take());
            }
            let done = end.is_some() || panicked.is_some();
            if done {
                sh.order.lock().unwrap_or_else(|e| e.into_inner()).done = true;
            }
            sh.ordered.wait();
            if done {
                break panicked;
            }
        };
        let out: Vec<_> = handles.into_iter().map(|h| h.join()).collect();
        if let Some(p) = panicked {
            std::panic::resume_unwind(p);
        }
        out.into_iter()
            .map(|r| r.unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    for y in tallies {
        y.add_to(&base, env);
    }
    let mut end = end.expect("the parallel search ended without a verdict");
    end.epochs = epochs;
    let best = sh.order.into_inner().unwrap().best;
    if let Some(b) = best.filter(|b| env.best.as_ref().is_none_or(|(_, v)| b.1 < *v)) {
        let held = super::super::RESTART_UB_SUSPEND.with(|c| c.replace(true));
        env.accept_point(b.0.clone(), b.1);
        super::super::RESTART_UB_SUSPEND.with(|c| c.set(held));
    }
    env.stop = stop;
    env.shares_tree = false;
    if let Some(ear) = ear {
        ear.goes_on();
    }
    crate::profile::incr(crate::profile::Ctr::HighsTreeForks);
    crate::profile::incr_by(crate::profile::Ctr::HighsTreeEpochs, epochs);
    #[cfg(test)]
    FORKS.with(|c| {
        let (f, e) = c.get();
        c.set((f + 1, e + epochs));
    });
    #[cfg(test)]
    if env.shadow.is_some() {
        SYM_FORKS.with(|c| c.set(c.get() + 1));
    }
    end
}

/// A spawned worker: its own environment from the seed, then epochs until told to stop.
fn worker(
    ctx: &NodeCtx<'_>,
    lim: &Limits,
    mut seed: Seed,
    make_sub_mip: Option<SubMipFactory<'_>>,
    sh: &Shared,
    w: usize,
    watched: Option<&(bool, Arc<crate::debug::Domain>)>,
) -> Tally {
    let _nest = seed.nest.install();
    let mut heur = make_sub_mip.map(|mk| mk());
    let mut hsep = seed.hsep.take();
    let mut state = None;
    let ear = watched.map(|(looks, root)| Ear::for_worker(*looks, root.clone()));
    guarded(sh, w, || {
        let sm: Option<SubMip<'_>> = heur.as_mut().map(|h| &mut **h as SubMip<'_>);
        let dbg = ear
            .as_ref()
            .map(|ear| Debugger::for_worker(ear, seed.search_t0.0, seed.best.as_ref()));
        let mut env = HighsEnv::new(ctx, lim, sm, dbg, None)
            .expect("the calling search built this environment");
        if seed.test_panic {
            std::panic::panic_any("tree worker test panic");
        }
        env.eval = seed.eval;
        env.pc = seed.pc;
        env.best = seed.best;
        env.pool = seed.pool;
        env.pool_sigs = seed.pool_sigs;
        env.lp = seed.lp;
        env.in_lp = seed.in_lp;
        env.pool_lp = seed.pool_lp;
        env.conf = seed.conf;
        env.lurking = seed.lurking;
        env.hsep = hsep.as_mut();
        env.hsep_ids = seed.hsep_ids;
        env.hsep_iters = seed.hsep_iters;
        env.term_done = seed.term_done;
        env.shadow = seed.shadow;
        env.node_simplex = seed.node_simplex;
        env.root_obj = seed.root_obj;
        env.last_lp_obj = seed.last_lp_obj;
        env.nseen = seed.nseen;
        env.queue_pruned = seed.queue_pruned;
        env.progress = seed.progress;
        env.search_t0 = seed.search_t0;
        // The stall re-solve runs once per solve, on the calling thread.
        env.stall_redive_done = true;
        // Unresolved nodes of the ramp-up stay on the calling search's account.
        env.eval.unresolved_floor = f64::INFINITY;
        let search = Search {
            count_tree_weight: true,
            treeweight: seed.search.0,
            nleaves: seed.search.1,
            next_id: seed.search.2,
            ..Default::default()
        };
        let ml = MainLoop {
            num_nodes: seed.num_nodes,
            ..Default::default()
        };
        // The counters continue from the fork's; [`Tally::add_to`] takes the difference.
        seed.base.put(&mut env);
        state = Some((env, search, ml));
    });
    loop {
        if let Some((env, search, ml)) = state.as_mut() {
            guarded(sh, w, || epoch(env, search, ml, sh, w));
        }
        sh.shown.wait();
        sh.ordered.wait();
        let done = sh.order.lock().map_or(true, |o| o.done);
        if done {
            break;
        }
    }
    state.map_or_else(Tally::default, |(env, _, _)| Tally::of(&env))
}

#[cfg(test)]
mod tests {
    use super::super::super::hook_stop_2223::opts;
    use super::*;
    use crate::bnb::milp_symmetry::ORBITOPE_TEST;

    struct Milp {
        a: Vec<f64>,
        m: usize,
        n: usize,
        ns: usize,
        b: Vec<f64>,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
    }

    /// `min c x`, rows `A x (<=|=) b` over integer boxes, one slack per row.
    fn milp(rows: &[(Vec<f64>, bool, f64)], c: Vec<f64>, u: Vec<f64>) -> Milp {
        let (m, ns) = (rows.len(), c.len());
        let n = ns + m;
        let mut a = vec![0.0; m * n];
        let (mut l, mut u) = (vec![0.0; n], u);
        for (i, (r, eq, _)) in rows.iter().enumerate() {
            a[i * n..i * n + ns].copy_from_slice(r);
            a[i * n + ns + i] = 1.0;
            u.push(if *eq { 0.0 } else { INF });
        }
        l.truncate(n);
        let mut c = c;
        c.resize(n, 0.0);
        let b = rows.iter().map(|r| r.2).collect();
        Milp {
            a,
            m,
            n,
            ns,
            b,
            c,
            l,
            u,
        }
    }

    fn bare(ns: usize, threads: usize) -> MilpOptions {
        let mut o = opts(ns, (0..ns).collect());
        o.root_cuts = 0;
        o.cut_rounds = 0;
        o.gmi_cuts = false;
        o.presolve = false;
        o.heuristics = false;
        o.tree_threads = threads;
        o
    }

    /// Solve with the fork's work threshold at zero; the result and the forks it made.
    fn solve(p: &Milp, o: &MilpOptions) -> (MilpResult, u64) {
        let lp = LpView {
            a: &p.a,
            m: p.m,
            n: p.n,
            c: &p.c,
            l: &p.l,
            u: &p.u,
        };
        FORK_WORK_TEST.with(|c| c.set(Some(0)));
        let f0 = FORKS.with(|c| c.get().0);
        let r = super::super::super::solve_milp(&lp, &p.b, 0.0, o);
        FORK_WORK_TEST.with(|c| c.set(None));
        (r, FORKS.with(|c| c.get().0) - f0)
    }

    fn rng(seed: &mut u64, lo: i64, hi: i64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (lo + ((*seed >> 33) % ((hi - lo + 1) as u64)) as i64) as f64
    }

    fn knapsacks(seed: &mut u64) -> Milp {
        let ns = rng(seed, 18, 26) as usize;
        let m = rng(seed, 4, 7) as usize;
        let rows: Vec<_> = (0..m)
            .map(|_| {
                let r: Vec<f64> = (0..ns).map(|_| rng(seed, 5, 60)).collect();
                let cap = (r.iter().sum::<f64>() * 0.45).floor();
                (r, false, cap)
            })
            .collect();
        let c = (0..ns).map(|_| -rng(seed, 20, 40)).collect();
        milp(&rows, c, vec![1.0; ns])
    }

    /// Multiple knapsack with interchangeable sacks.
    fn sacks(seed: &mut u64) -> Milp {
        let (items, sacks) = (rng(seed, 11, 13) as usize, 3usize);
        let w: Vec<f64> = (0..items).map(|_| rng(seed, 21, 60)).collect();
        let cap = (w.iter().sum::<f64>() * 0.27).floor();
        let ns = items * sacks;
        let mut rows = Vec::new();
        for i in 0..items {
            let mut r = vec![0.0; ns];
            (0..sacks).for_each(|k| r[i * sacks + k] = 1.0);
            rows.push((r, false, 1.0));
        }
        for k in 0..sacks {
            let mut r = vec![0.0; ns];
            (0..items).for_each(|i| r[i * sacks + k] = w[i]);
            rows.push((r, false, cap));
        }
        let mut c = Vec::new();
        for wi in &w {
            let v = -(wi + rng(seed, 0, 9));
            c.extend(vec![v; sacks]);
        }
        milp(&rows, c, vec![1.0; ns])
    }

    fn check_same(p: &Milp, s: &MilpResult, r: &MilpResult) {
        assert_eq!(r.status, s.status, "serial {s:?}\nparallel {r:?}");
        if s.status != MilpStatus::Optimal {
            return;
        }
        let tol = 1e-6 * (1.0 + s.obj.abs());
        assert!((r.obj - s.obj).abs() <= tol, "{} vs {}", r.obj, s.obj);
        assert!(r.bound <= s.obj + tol, "bound {} > {}", r.bound, s.obj);
        for i in 0..p.m {
            let act: f64 = (0..p.ns).map(|j| p.a[i * p.n + j] * r.x[j]).sum();
            assert!(act <= p.b[i] + 1e-6, "row {i} violated");
            if p.u[p.ns + i] == 0.0 {
                assert!(act >= p.b[i] - 1e-6, "row {i} violated");
            }
        }
    }

    /// The forked search certifies the serial search's optimum, on models with and
    /// without symmetry, and is the same tree every time.
    #[test]
    fn a_forked_search_certifies_the_serial_optimum_2868() {
        let mut seed = 2868u64;
        let mut forked = [0u64; 3];
        SYM_FORKS.with(|c| c.set(0));
        // Kind 2: the same symmetric models under the in-tree reductions, whose shadow
        // tree needs each moved node's ancestry, instead of the static orbitopes.
        for (kind, k) in [(0usize, 25usize), (1, 8), (2, 8)] {
            ORBITOPE_TEST.with(|c| c.set((kind == 2).then_some(false)));
            for _ in 0..k {
                let p = match kind {
                    0 => knapsacks(&mut seed),
                    _ => sacks(&mut seed),
                };
                let mut o = bare(p.ns, 1);
                o.presolve = kind > 0;
                let (s, f) = solve(&p, &o);
                assert_eq!(f, 0, "one thread forked");
                for t in [2, 4] {
                    o.tree_threads = t;
                    let (r, f) = solve(&p, &o);
                    forked[kind] += f;
                    check_same(&p, &s, &r);
                    if f > 0 && t == 4 {
                        let (r2, _) = solve(&p, &o);
                        assert_eq!((r2.nodes, r2.lp_iters), (r.nodes, r.lp_iters));
                        assert_eq!((&r2.x, r2.bound), (&r.x, r.bound));
                    }
                }
            }
        }
        ORBITOPE_TEST.with(|c| c.set(None));
        assert!(forked[0] >= 20 && forked[1] >= 4, "forks {forked:?}");
        let sym = SYM_FORKS.with(|c| c.get());
        assert!(sym >= 4, "only {sym} forks under symmetry: {forked:?}");
    }

    /// No integer point: the workers' empty queues are an infeasibility proof, and an
    /// `Infeasible` agrees with the serial search's. Market splits, some feasible.
    #[test]
    fn a_forked_search_proves_infeasibility_2868() {
        let mut seed = 13u64;
        let mut seen = [0u64; 2];
        for _ in 0..12 {
            let ns = 18;
            let rows: Vec<_> = (0..3)
                .map(|_| {
                    let r: Vec<f64> = (0..ns).map(|_| rng(&mut seed, 1, 99)).collect();
                    let half = (r.iter().sum::<f64>() / 2.0).floor();
                    (r, true, half)
                })
                .collect();
            let p = milp(&rows, vec![0.0; ns], vec![1.0; ns]);
            let (s, _) = solve(&p, &bare(ns, 1));
            let (r, forks) = solve(&p, &bare(ns, 4));
            check_same(&p, &s, &r);
            seen[(s.status == MilpStatus::Infeasible) as usize] += forks;
        }
        assert!(seen[1] >= 4, "forked (feasible, infeasible): {seen:?}");
    }

    /// A node limit holds over all workers together, and its bound is valid.
    #[test]
    fn a_node_limit_is_shared_and_leaves_a_valid_bound_2868() {
        let mut seed = 77u64;
        let mut seen = 0;
        for _ in 0..12 {
            let p = knapsacks(&mut seed);
            let (s, _) = solve(&p, &bare(p.ns, 1));
            let mut o = bare(p.ns, 4);
            o.max_nodes = 150;
            let (r, forks) = solve(&p, &o);
            assert!(r.bound <= s.obj + 1e-6, "bound {} > {}", r.bound, s.obj);
            if forks > 0 && r.status != MilpStatus::Optimal {
                assert_eq!(r.stop, MilpStop::Nodes, "{r:?}");
                // As in the serial search, the cap is checked between dives.
                assert!(r.nodes <= 2 * o.max_nodes, "{} nodes", r.nodes);
                seen += 1;
            }
        }
        assert!(seen >= 3, "only {seen} forked solves hit the limit");
    }

    /// `usize::MAX` is no limit. Read as an `i64` it was -1, which ended the search at
    /// its first merge.
    #[test]
    fn an_unlimited_node_count_is_not_negative_2610() {
        let mut seed = 77u64;
        let mut forked = 0;
        for _ in 0..12 {
            let p = knapsacks(&mut seed);
            let (s, _) = solve(&p, &bare(p.ns, 1));
            assert_eq!(s.status, MilpStatus::Optimal);
            let mut o = bare(p.ns, 4);
            o.max_nodes = usize::MAX;
            let (r, forks) = solve(&p, &o);
            check_same(&p, &s, &r);
            forked += forks;
        }
        assert!(forked >= 6, "only {forked} forks");
    }

    /// What counts or stops across the whole search keeps it serial.
    #[test]
    fn hooks_and_per_search_limits_stay_serial_2868() {
        let mut seed = 5u64;
        let p = knapsacks(&mut seed);
        let on = |f: &dyn Fn(&mut MilpOptions)| {
            let mut o = bare(p.ns, 4);
            f(&mut o);
            solve(&p, &o).1
        };
        assert!(on(&|_| ()) >= 1, "the control never forked");
        assert_eq!(on(&|o| o.max_leaves = 1_000_000), 0);
        assert_eq!(on(&|o| o.max_stall_nodes = 1_000_000), 0);
        assert_eq!(on(&|o| o.max_improving_sols = 1_000_000), 0);
        assert_eq!(on(&|o| o.max_work = Some(u64::MAX / 2)), 0);
    }

    /// One who listens hears of every node of the serial search and of the forked one, and
    /// neither does anything else for it.
    #[test]
    fn a_debugger_hears_of_every_node_2933() {
        use crate::debug::{tests::heard, At, Fate};
        let mut seed = 2933u64;
        let (mut kept, mut nodes, mut reduced) = (0, 0, 0);
        for k in 0..12 {
            let p = match k % 3 {
                0 => knapsacks(&mut seed),
                1 => fixed_charge(&mut seed),
                _ => sacks(&mut seed),
            };
            for t in [1, 4] {
                let mut o = bare(p.ns, t);
                o.presolve = k % 2 == 0;
                let (r, f) = solve(&p, &o);
                let ((told, g), h) = heard(p.ns, || solve(&p, &o));
                assert_eq!((told.nodes, told.lp_iters, g), (r.nodes, r.lp_iters, f));
                assert_eq!((&told.x, told.bound), (&r.x, r.bound));
                assert_eq!((h.kept > 0, h.outside), (f > 0, 0), "model {k} on {t}");
                assert!(h.bound.is_none_or(|b| b <= r.bound.min(r.obj) + 1e-6));
                let begun = h.steps.get(&At::AfterSelect).copied().unwrap_or(0);
                assert!(h.nodes.len() <= begun && begun >= r.nodes.min(1));
                let left = h.nodes.values().filter(|n| n.fate.is_none()).count();
                assert_eq!(left, 0, "model {k} on {t}: {} nodes", h.nodes.len());
                for (n, up) in h.nodes.values().filter_map(|n| Some((n, n.parent?))) {
                    let up = &h.nodes[&up];
                    assert_eq!(up.depth + 1, n.depth);
                    assert!(
                        matches!(up.fate, Some(Fate::Branched(..))),
                        "{up:?} over {n:?}"
                    );
                }
                if r.obj.is_finite() {
                    let (v, x) = h.points.last().expect("a point");
                    assert!((v - r.obj).abs() <= 1e-6 * v.abs().max(1.0));
                    let own: f64 = p.c.iter().zip(x).map(|(c, x)| c * x).sum();
                    assert!((own - v).abs() <= 1e-6 * v.abs().max(1.0), "{own} for {v}");
                }
                kept += h.kept;
                nodes += h.nodes.len();
                reduced += usize::from(o.presolve);
            }
        }
        assert!(kept > 100 && nodes > 500 && reduced > 0, "{kept} {nodes}");
    }

    /// Columns that presolve takes out, turns round or fixes: `x` below its charge, one
    /// bought in lots, and one that the others give.
    fn fixed_charge(seed: &mut u64) -> Milp {
        let k = rng(seed, 9, 12) as usize;
        let ns = 3 * k + 1;
        let mut rows = Vec::new();
        for i in 0..k {
            // Units, their charge, and lots of 3 of them.
            let mut below = vec![0.0; ns];
            (below[i], below[k + i]) = (1.0, -rng(seed, 7, 15));
            rows.push((below, false, 0.0));
            let mut lots = vec![0.0; ns];
            (lots[i], lots[2 * k + i]) = (1.0, -3.0);
            rows.push((lots, true, 0.0));
        }
        let mut need = vec![0.0; ns];
        need[..k].fill(-1.0);
        rows.push((need, false, -rng(seed, 25, 40)));
        let mut all = vec![0.0; ns];
        all[..k].fill(1.0);
        all[3 * k] = -1.0;
        rows.push((all, true, 0.0));
        let mut c: Vec<f64> = (0..ns).map(|_| rng(seed, 1, 5)).collect();
        c[k..2 * k].iter_mut().for_each(|c| *c = rng(seed, 20, 60));
        milp(&rows, c, vec![15.0; ns])
    }

    /// A panicking worker surfaces as the solve's panic instead of a deadlock.
    #[test]
    fn a_worker_panic_is_raised_not_waited_for_2868() {
        let mut seed = 5u64;
        let p = knapsacks(&mut seed);
        PANIC_WORKER.with(|c| c.set(true));
        let r =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solve(&p, &bare(p.ns, 3))));
        PANIC_WORKER.with(|c| c.set(false));
        FORK_WORK_TEST.with(|c| c.set(None));
        let e = r.expect_err("the worker's panic was swallowed");
        assert_eq!(e.downcast_ref::<&str>(), Some(&"tree worker test panic"));
    }
}
