//! What a caller who watches a solve is told of its nodes (#2610): the `node_callback` of
//! Python.
//!
//! It is a [`Listener`] like the debugger, so the search does the same with it as without. The
//! time it takes counts as the solve's, unless a debugger holds the clock: with a time limit a
//! slow one leaves the search less. A search may run on another form of the model, on
//! several of them after each other, or on a part of one that only helps to find a point. The
//! first two are told of in the columns and the units of the model as given, by what each
//! rewriting said of itself ([`debug::stands_for`]). Of any other nothing is said: its bound
//! would be no bound of the model.

use crate::{ObjectiveSense, SolveOptions};
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::debug::{
    self, At, Back, Fate, Listener, Listening, PointOf, Search, Stands, Step,
};
use discopt_core::expr::ModelRepr;
use std::collections::HashMap;

/// The LP layer's infinity.
const INF: f64 = 1e20;

/// A node that is done with, and where the solve stands. Values and bounds are those of the
/// model, also for a maximum.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeDone {
    /// Nodes so far, of all the searches of the solve.
    pub nodes: usize,
    /// The best bound proved so far.
    pub bound: Option<f64>,
    /// The value of the best point so far, checked on the model.
    pub best: Option<f64>,
    /// What the relaxation of the node proves for its box.
    pub node_bound: f64,
    /// The optimal point of that relaxation, in the variables of the model.
    pub x: Vec<f64>,
}

/// Ends what [`watch_nodes`] began.
#[must_use = "the nodes are told of only while this lives"]
pub struct Watching<'m> {
    _given: Stands<'m>,
    _listening: Listening,
}

/// Call `f` after each node of the solves of `model` with `opts` that start on this thread from
/// now on, while the answer lives.
///
/// A node whose relaxation has no point is not told of, and a solve that needs no tree has none
/// to tell of. With several threads the nodes come a batch at a time, always on this thread.
pub fn watch_nodes<'m>(
    model: &'m ModelRepr,
    opts: &SolveOptions,
    mut f: impl FnMut(&NodeDone) + 'static,
) -> Watching<'m> {
    watch(model, opts, move |now| {
        if let Now::Node(done) = now {
            f(done);
        }
        true
    })
}

/// What [`watch`] tells of.
pub(crate) enum Now<'a> {
    Node(&'a NodeDone),
    /// A point of the model that is better than those before it, and the nodes and the bound
    /// so far.
    Point(&'a CheckedPoint, usize, Option<f64>),
}

/// [`watch_nodes`], and of the points: `f` says whether one counts.
pub(crate) fn watch<'m>(
    model: &'m ModelRepr,
    opts: &SolveOptions,
    f: impl FnMut(&Now<'_>) -> bool + 'static,
) -> Watching<'m> {
    let own = one_per_scalar(model).and_then(Result::ok);
    let mut watcher = Watcher {
        model: own.unwrap_or_else(|| model.clone()),
        switched: opts.switched,
        running: Vec::new(),
        before: 0,
        bound: None,
        best: None,
        f,
    };
    if let Some(x) = &opts.start {
        watcher.point(x);
    }
    let _listening = debug::listen_too(Box::new(watcher));
    Watching {
        _given: debug::given(model),
        _listening,
    }
}

struct Watcher<F> {
    /// The model as given, with a variable for each scalar.
    model: ModelRepr,
    switched: bool,
    /// The searches that have begun, each inside of the one before; `None` for one that is not
    /// told of.
    running: Vec<Option<Running>>,
    /// Nodes of the searches that are over.
    before: usize,
    bound: Option<f64>,
    best: Option<f64>,
    f: F,
}

struct Running {
    back: Back,
    /// Variables of its model; its own columns come after them.
    n: usize,
    /// Its nodes so far.
    nodes: usize,
    /// The points of the relaxations of the nodes in hand.
    points: HashMap<u64, Vec<f64>>,
}

impl Running {
    /// `x` in the variables of the model as given.
    fn point(&self, mut x: Vec<f64>, of: PointOf) -> Vec<f64> {
        x.truncate(self.n);
        self.back.point(x, of)
    }

    /// What `b` proves for the model as given.
    fn bound(&self, b: Option<f64>) -> Option<f64> {
        let proves = |b| self.back.bound(b);
        let is_one = |b: &f64| b.abs() < INF;
        b.filter(is_one).map(proves).filter(is_one)
    }
}

impl<F: FnMut(&Now<'_>) -> bool> Watcher<F> {
    /// The lower one of two values of a minimum, the higher one of a maximum.
    fn lower(&self, a: f64, b: f64) -> f64 {
        match self.model.objective_sense {
            ObjectiveSense::Minimize => a.min(b),
            ObjectiveSense::Maximize => a.max(b),
        }
    }

    fn higher(&self, a: f64, b: f64) -> f64 {
        -self.lower(-a, -b)
    }

    /// Take in `x`, if it is a point of the model.
    fn point(&mut self, x: &[f64]) {
        let checked = (PointCheck::new(&self.model).ok())
            .filter(|_| x.len() == self.model.n_vars)
            .and_then(|check| check.switched(self.switched).check(x).ok());
        let Some(p) = checked else { return };
        if (self.best).is_some_and(|v| self.lower(v, p.objective) == v) {
            return;
        }
        let nodes = self.before
            + self
                .running
                .iter()
                .flatten()
                .map(|s| s.nodes)
                .sum::<usize>();
        if (self.f)(&Now::Point(&p, nodes, self.bound)) {
            self.best = Some(p.objective);
        }
    }
}

impl<F: FnMut(&Now<'_>) -> bool> Listener for Watcher<F> {
    fn begins(&mut self, search: &Search<'_>) {
        self.running.push(search.back.clone().map(|back| Running {
            back,
            n: search.model.n_vars,
            nodes: 0,
            points: HashMap::new(),
        }));
    }

    fn step(&mut self, step: &Step<'_>) {
        let Some(search) = self.running.last_mut() else {
            return;
        };
        let Some(search) = search else {
            if step.at == At::Terminated {
                self.running.pop();
            }
            return;
        };
        search.nodes = step.nodes;
        match (step.at, &step.node) {
            (At::BeforeImport, Some(node)) => {
                if let Some(x) = step.look.point() {
                    search.points.insert(node.id, x);
                }
            }
            (At::IncumbentFound, _) => {
                let x = (step.found).map(|x| search.point(x.to_vec(), PointOf::Form));
                if let Some(x) = x {
                    self.point(&x);
                }
            }
            (At::AfterProcess, Some(node)) => {
                let kept = search.points.remove(&node.id);
                if node.fate == Some(Fate::Again) {
                    return; // it comes back
                }
                let relaxed = node.relaxed.and_then(|r| search.bound(r.bound.or(r.value)));
                let x = (step.look.point().or(kept)).map(|x| search.point(x, PointOf::Relaxation));
                self.bound = match (self.bound, search.bound(step.bound)) {
                    (Some(a), Some(b)) => Some(self.higher(a, b)),
                    (a, b) => a.or(b),
                };
                let (Some(node_bound), Some(x)) = (relaxed, x) else {
                    return;
                };
                let done = NodeDone {
                    nodes: self.before + step.nodes,
                    // A bound may pass the point by the tolerances of either.
                    bound: (self.bound).map(|b| self.best.map_or(b, |v| self.lower(b, v))),
                    best: self.best,
                    node_bound,
                    x,
                };
                (self.f)(&Now::Node(&done));
            }
            (At::Terminated, _) => {
                self.before += step.nodes;
                let x = (step.found).map(|x| search.point(x.to_vec(), PointOf::Form));
                self.running.pop();
                if let Some(x) = x {
                    self.point(&x);
                }
            }
            _ => {}
        }
    }
}
