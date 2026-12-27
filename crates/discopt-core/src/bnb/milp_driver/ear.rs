//! Tells the debugger that listens ([`crate::debug`]) of the tree, from what the search
//! reports to a [`MilpDebugHook`] in any case. It never asks the search to stop, and the
//! search does nothing else because of it (#2933).

use super::*;
use crate::bnb::node::NodeStatus;
use crate::debug::{
    At, Domain, Fate, Kept, Look, Nothing, Progress, Raw, RawFate, RawRelaxed, Tap,
};
use std::sync::{Arc, Mutex, MutexGuard};

/// The relaxation of one node, as [`MilpDebugHook::relaxed`] is told of it.
#[derive(Debug, Clone, Copy)]
pub struct NodeRelaxation<'a> {
    /// What it is, as a debugger shows it.
    pub status: &'static str,
    /// The bound proved with it (internal min sense, `obj_const` included).
    pub bound: f64,
    /// Its own optimal value.
    pub value: f64,
    /// Simplex iterations.
    pub iterations: usize,
    /// The box it was solved over.
    pub domain: (&'a [f64], &'a [f64]),
    /// Its point.
    pub x: Option<&'a [f64]>,
}

pub(super) struct Ear<'a> {
    /// The way to the listener; a worker of a parallel tree has none.
    tap: Option<&'a Tap>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// Where steps wait while several threads search ([`Ear::keep`]).
    kept: Option<Kept>,
    looks: bool,
    /// Nodes selected and not closed yet.
    hands: HashMap<u64, Hand>,
}

/// What is known of a node in hand.
struct Hand {
    raw: Raw,
    seen: Seen,
}

/// A box and a point, kept if the listener will ask for them.
#[derive(Default)]
struct Seen {
    domain: Option<(Vec<f64>, Vec<f64>)>,
    x: Option<Vec<f64>>,
}

impl Look for Seen {
    fn domain(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.domain.clone()
    }

    fn point(&self) -> Option<Vec<f64>> {
        self.x.clone()
    }
}

/// 0 is the number of a node that was never taken up.
fn number(id: NodeId) -> u64 {
    id.0 as u64 + 1
}

fn raw(l: &NodeLineage, bound: f64) -> Raw {
    Raw {
        id: number(l.id),
        parent: l.parent.map(number),
        split: l.branch.map(|b| (b.var, !b.up, b.value)),
        bound,
        relaxed: None,
        fate: None,
    }
}

impl<'a> Ear<'a> {
    pub(super) fn new(tap: &'a Tap) -> Self {
        let looks = tap.looks();
        Ear {
            tap: Some(tap),
            state: Mutex::new(State {
                looks,
                ..State::default()
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("a debugger panicked")
    }

    /// One for a worker of a parallel tree, for whose steps this one speaks.
    pub(super) fn for_worker(looks: bool, root: Arc<Domain>) -> Ear<'static> {
        Ear {
            tap: None,
            state: Mutex::new(State {
                kept: Some(Kept::new(looks.then_some(root))),
                looks,
                hands: HashMap::new(),
            }),
        }
    }

    pub(super) fn looks(&self) -> bool {
        self.lock().looks
    }

    /// Keep the steps from now on: several threads search. `root` is a box that most nodes
    /// share most of.
    pub(super) fn keep(&self, root: Arc<Domain>) {
        let st = &mut *self.lock();
        st.kept = Some(Kept::new(st.looks.then_some(root)));
    }

    /// The steps kept since the last time.
    pub(super) fn take(&self) -> Kept {
        let mut st = self.lock();
        st.kept.as_mut().map(Kept::take).unwrap_or_default()
    }

    /// Tell of what a thread kept.
    pub(super) fn replay(&self, kept: Kept, now: Progress) {
        if let Some(tap) = self.tap {
            tap.replay(kept, now);
        }
    }

    /// One thread searches again.
    pub(super) fn goes_on(&self) {
        self.lock().kept = None;
    }

    /// The search starts over, with other numbers for its nodes.
    pub(super) fn starts_over(&self) {
        self.lock().hands.clear();
        if let Some(tap) = self.tap {
            tap.starts_over();
        }
    }

    fn tell(&self, st: &mut State, at: At, now: Progress, node: Option<Raw>, look: &dyn Look) {
        match (&mut st.kept, self.tap) {
            (Some(kept), _) => kept.step(at, node, now.best, look),
            (None, Some(tap)) => tap.step(at, now, node, look),
            (None, None) => {}
        }
    }
}

fn progress(s: &MilpDebugState<'_>) -> Progress {
    Progress {
        nodes: s.total_nodes,
        open: s.open_nodes,
        bound: s.bound,
        best: s.incumbent,
    }
}

impl MilpDebugHook for Ear<'_> {
    fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
        let now = progress(s);
        let st = &mut *self.lock();
        let lineage = s.batch_lineage.unwrap_or_default();
        match s.checkpoint {
            MilpCheckpoint::IterStart => self.tell(st, At::IterStart, now, None, &Nothing),
            MilpCheckpoint::AfterSelect => {
                let boxes = s.batch_lb.unwrap_or_default().iter();
                let boxes = boxes.zip(s.batch_ub.unwrap_or_default());
                for (l, (lo, hi)) in lineage.iter().zip(boxes) {
                    let seen = Seen {
                        domain: st.looks.then(|| (lo.clone(), hi.clone())),
                        x: None,
                    };
                    let raw = raw(l, f64::NEG_INFINITY);
                    self.tell(st, At::AfterSelect, now, Some(raw), &seen);
                    st.hands.insert(raw.id, Hand { raw, seen });
                }
            }
            MilpCheckpoint::AfterProcess => {
                let created = s.created.unwrap_or_default();
                for l in lineage {
                    let hand = st.hands.remove(&number(l.id));
                    let mut hand = hand.unwrap_or_else(|| Hand {
                        raw: raw(l, f64::NEG_INFINITY),
                        seen: Seen::default(),
                    });
                    hand.raw.fate = Some(fate(l, hand.raw.relaxed, created));
                    let node = Some(hand.raw);
                    self.tell(st, At::AfterProcess, now, node, &hand.seen);
                }
                for l in created {
                    if matches!(l.status, NodeStatus::Pruned | NodeStatus::Fathomed) {
                        let raw = Raw {
                            id: 0,
                            fate: Some(RawFate::Is(Fate::Bounded)),
                            ..raw(l, f64::NEG_INFINITY)
                        };
                        self.tell(st, At::AfterProcess, now, Some(raw), &Nothing);
                    }
                }
            }
            MilpCheckpoint::IncumbentFound => match (&mut st.kept, self.tap) {
                (Some(kept), _) => kept.found(now.best, s.incumbent_x),
                (None, Some(tap)) => tap.found(now, s.incumbent_x),
                (None, None) => {}
            },
            // The one who called for the search says how it ended.
            MilpCheckpoint::Terminated => {}
        }
        MilpDebugControl::Continue
    }

    fn relaxed(&self, s: &MilpDebugState<'_>, nodes: &[NodeRelaxation<'_>]) {
        let st = &mut *self.lock();
        for (l, r) in s.batch_lineage.unwrap_or_default().iter().zip(nodes) {
            let id = number(l.id);
            let mut raw = st.hands.get(&id).map_or_else(|| raw(l, r.bound), |h| h.raw);
            let first = raw.relaxed.is_none();
            raw.bound = raw.bound.max(r.bound);
            raw.relaxed = Some(RawRelaxed {
                status: r.status,
                bound: r.bound,
                value: r.value,
                iterations: raw.relaxed.map_or(0, |b| b.iterations) + r.iterations,
            });
            let seen = match st.looks {
                true => Seen {
                    domain: Some((r.domain.0.to_vec(), r.domain.1.to_vec())),
                    x: r.x.map(<[f64]>::to_vec),
                },
                false => Seen::default(),
            };
            // Cuts have it solved again.
            if first {
                self.tell(st, At::BeforeImport, progress(s), Some(raw), &seen);
            }
            st.hands.insert(id, Hand { raw, seen });
        }
    }
}

/// How the node `l` ended.
fn fate(l: &NodeLineage, relaxed: Option<RawRelaxed>, created: &[NodeLineage]) -> RawFate {
    let empty = relaxed.is_some_and(|r| r.status == "infeasible");
    match l.status {
        NodeStatus::Branched => {
            let mut splits = created.iter().filter(|c| c.parent == Some(l.id));
            let split = splits.find_map(|c| c.branch);
            // Between the values of the two children.
            split.map_or(RawFate::Branched(usize::MAX, f64::NAN), |b| {
                RawFate::Branched(b.var, b.value + if b.up { -0.5 } else { 0.5 })
            })
        }
        NodeStatus::Fathomed => RawFate::Is(Fate::Solved),
        NodeStatus::Pending => RawFate::Is(Fate::Again),
        _ if empty => RawFate::Is(Fate::Infeasible),
        _ => RawFate::Is(Fate::Bounded),
    }
}

/// The caller's hook and a debugger's ear.
pub(super) struct Both<'a>(pub(super) &'a dyn MilpDebugHook, pub(super) &'a Ear<'a>);

impl MilpDebugHook for Both<'_> {
    fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
        self.1.checkpoint(s);
        self.0.checkpoint(s)
    }

    fn relaxed(&self, s: &MilpDebugState<'_>, nodes: &[NodeRelaxation<'_>]) {
        self.1.relaxed(s, nodes);
        self.0.relaxed(s, nodes);
    }
}

/// Tell `h` of the relaxations of the nodes of `batch` that have one, in its order, with the
/// iterations each took.
pub(super) fn tell_relaxed(
    h: &dyn MilpDebugHook,
    tm: &TreeManager,
    batch: &ExportBatch,
    results: &[(&NodeResult, f64, usize)],
    t_start: crate::clock::Instant,
) {
    let at = |id| batch.node_ids.iter().position(|&b| b == id);
    let nodes = results.iter().map(|&(r, value, iterations)| {
        let k = at(r.node_id).expect("a result is a node's of the batch");
        let left_out = r.lower_bound >= INFEAS_SENTINEL - 1.0;
        NodeRelaxation {
            status: match () {
                _ if r.certified_infeasible => "infeasible",
                _ if left_out => "excluded",
                _ if r.lower_bound.is_finite() => "optimal",
                _ => "no answer",
            },
            bound: if left_out {
                f64::INFINITY
            } else {
                r.lower_bound
            },
            value: if value.is_finite() || left_out {
                value
            } else {
                r.lower_bound
            },
            iterations,
            domain: (&batch.lb[k], &batch.ub[k]),
            x: (!left_out && r.lower_bound.is_finite()).then_some(&r.solution[..]),
        }
    });
    let nodes: Vec<_> = nodes.collect();
    let ids: Vec<NodeId> = results.iter().map(|r| r.0.node_id).collect();
    let lineage = batch_lineage(tm, &ids);
    let s = tm.stats();
    let state = MilpDebugState {
        checkpoint: MilpCheckpoint::AfterSelect,
        iteration: 0,
        total_nodes: s.total_nodes,
        open_nodes: s.open_nodes,
        incumbent: tm.incumbent().map(|(_, v)| v),
        bound: s.global_lower_bound,
        gap: s.gap,
        elapsed: t_start.elapsed().as_secs_f64(),
        n_vars: batch.lb.first().map_or(0, Vec::len),
        batch_lb: None,
        batch_ub: None,
        batch_ids: Some(&ids),
        batch_lineage: Some(&lineage),
        created: None,
        batch_best_bound: None,
        batch_best_x: None,
        incumbent_x: None,
    };
    h.relaxed(&state, &nodes);
}
