//! What a debugger (#2933) or a caller who watches the nodes (#2610) is told of a solve.
//!
//! A [`Listener`] on the calling thread hears of each search, of the nodes it takes up and
//! of what becomes of them, in the columns and the units of the model that search was
//! given. It only listens: a search does the same with one as without, like those that
//! [`crate::clock::tell`] serves and unlike one with a
//! [`MilpDebugHook`](crate::bnb::milp_driver::MilpDebugHook), which leaves out the MILP
//! engine's presolve. The time it takes is not the solver's ([`crate::clock::hold`]). To end
//! a solve it raises the flag that the solve [`watch`](crate::clock::watch)es.
//!
//! A tree searched by several threads is told of at their meeting points, one worker after
//! the other, from what each has [`Kept`]: the order is the same on every run.

use crate::bnb::convex_terms::{ColMap, NONE};
use crate::bnb::spatial_build::BuildRefusal;
use crate::bnb::spatial_solve::Solution;
use crate::expr::{ModelRepr, ObjectiveSense};
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

/// Where a search stands when it tells of itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum At {
    /// Before it chooses a node.
    IterStart,
    /// It has chosen one: its box is known, its relaxation not yet.
    AfterSelect,
    /// The node's relaxation is solved, and nothing is made of it yet.
    BeforeImport,
    /// The node is branched or closed.
    AfterProcess,
    /// A better point.
    IncumbentFound,
    /// The search is over.
    Terminated,
}

impl At {
    /// All of them, in the order of a node.
    pub const ALL: [At; 6] = [
        At::IterStart,
        At::AfterSelect,
        At::BeforeImport,
        At::AfterProcess,
        At::IncumbentFound,
        At::Terminated,
    ];

    /// Its name in the debugger's protocol.
    pub fn name(self) -> &'static str {
        match self {
            At::IterStart => "iter_start",
            At::AfterSelect => "after_select",
            At::BeforeImport => "before_import",
            At::AfterProcess => "after_process",
            At::IncumbentFound => "incumbent_found",
            At::Terminated => "terminated",
        }
    }
}

/// A column of a search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Column {
    /// A variable of the model it was given.
    Var(usize),
    /// One of the search's own: [`Listener::columns`] says what for.
    Own(usize),
    /// One that presolve made and that is no multiple of a variable.
    Unknown,
}

impl Column {
    /// Column `j` where the first `n_vars` are variables.
    pub fn at(j: usize, n_vars: usize) -> Column {
        match j < n_vars {
            true => Column::Var(j),
            false => Column::Own(j - n_vars),
        }
    }
}

/// One of a search's own columns, which stands for a function of others.
#[derive(Clone, Debug, PartialEq)]
pub struct Own {
    /// The function, in the names of the model.
    pub text: String,
    /// What it reads.
    pub reads: Vec<Column>,
}

/// Characters of [`Own::text`].
pub(crate) const LIFTED_TEXT: usize = 60;

/// A search as it begins.
pub struct Search<'a> {
    /// `linear`, `convex` or `spatial`.
    pub method: &'static str,
    /// The model it searches: the caller's or another form of it.
    pub model: &'a ModelRepr,
    /// How that form came about, outermost first ([`within`]).
    pub path: Vec<&'static str>,
    /// How what it says reads for the model of the solve ([`given`]). `None` where nobody said
    /// that `model` stands for that one ([`stands_for`]): it may be a part of it, or a help to
    /// find a point.
    pub back: Option<Back>,
}

/// Which point of a form is asked for in the columns of the model ([`Back::point`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointOf {
    /// One that meets the form: what the form leaves open gets the value the model has for it.
    Form,
    /// The optimal one of a relaxation, as it is.
    Relaxation,
}

type OfPoint = Rc<dyn Fn(Vec<f64>, PointOf) -> Vec<f64>>;
pub(crate) type OfBound = Arc<dyn Fn(f64) -> f64 + Send + Sync>;

/// What the columns of a model are in a form of it ([`stands_for`]), for who writes rows
/// ([`crate::caller_cuts`]).
#[derive(Clone, Debug)]
pub enum Columns {
    /// The first ones of the form.
    First,
    /// Each one of these.
    Are(Vec<ColMap>),
    /// Something else: functions of the form's that are not linear, or sums of several.
    Curved,
}

/// The way from a form of a model back to the model.
#[derive(Clone, Default)]
pub struct Back(Vec<(OfPoint, OfBound)>);

impl Back {
    /// A point of the form in the columns of the model.
    pub fn point(&self, x: Vec<f64>, of: PointOf) -> Vec<f64> {
        self.0.iter().fold(x, |x, (point, _)| point(x, of))
    }

    /// What a bound of the form proves for the model.
    pub fn bound(&self, b: f64) -> f64 {
        self.0.iter().fold(b, |b, (_, bound)| bound(b))
    }
}

/// The model at the address `is`.
struct Form {
    is: usize,
    /// Columns of the model.
    n: usize,
    /// The one it stands for and the way there; `None` for the model of the solve.
    of: Option<Of>,
}

struct Of {
    is: usize,
    columns: Columns,
    point: OfPoint,
    bound: OfBound,
}

/// `column <= at` if `upper`, else `column >= at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// The column.
    pub col: Column,
    /// Which end of it.
    pub upper: bool,
    /// The bound.
    pub at: f64,
}

/// What the relaxation of a node gave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relaxed {
    /// `optimal`, `infeasible`, or what stopped the solver.
    pub status: &'static str,
    /// The bound proved with it, in the model's units.
    pub bound: Option<f64>,
    /// The LP's own optimal value, which may be a little better than what is proved.
    pub value: Option<f64>,
    /// Simplex iterations.
    pub iterations: usize,
}

/// What became of a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fate {
    /// Split in two there.
    Branched(Column, f64),
    /// Its relaxation has no point.
    Infeasible,
    /// Propagation left nothing of its box that could be better than the best point.
    Empty,
    /// It holds nothing better than the best point.
    Bounded,
    /// Its best point is known.
    Solved,
    /// Too narrow to split, and closed with the bound it has: the search cannot prove more
    /// than that bound.
    Narrow,
    /// The open nodes of the search before took its place.
    Resumed,
    /// Back to the open nodes, to be solved again with the cuts that its point asked for.
    Again,
}

impl Fate {
    /// One word for it.
    pub fn name(self) -> &'static str {
        match self {
            Fate::Branched(..) => "branched",
            Fate::Infeasible => "infeasible",
            Fate::Empty => "empty",
            Fate::Bounded => "bounded",
            Fate::Solved => "solved",
            Fate::Narrow => "narrow",
            Fate::Resumed => "resumed",
            Fate::Again => "again",
        }
    }
}

/// A node of a search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    /// Its number, from 1 in the order the search took them up; 0 for one of
    /// [`Listener::drops`].
    pub id: u64,
    /// The number of the node it came from. A search that starts again has another root.
    pub parent: Option<u64>,
    /// Splits between it and its root.
    pub depth: u32,
    /// The split that made it.
    pub split: Option<Split>,
    /// The best bound proved for it so far, in the model's units.
    pub bound: Option<f64>,
    /// Its relaxation, once solved.
    pub relaxed: Option<Relaxed>,
    /// What became of it, at [`At::AfterProcess`].
    pub fate: Option<Fate>,
}

/// How far one of the search's own columns is from its function at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    /// Its place in [`Listener::columns`].
    pub own: usize,
    /// The column's value.
    pub value: f64,
    /// The function's, if it has one there.
    pub truth: Option<f64>,
}

/// What can be asked of a search while it waits. Entry `j` belongs to [`Column::Var`]`(j)`,
/// and the search's own columns follow; NaN stands for one that presolve took out.
pub trait Look {
    /// The box of the node.
    fn domain(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        None
    }

    /// The point of its relaxation.
    fn point(&self) -> Option<Vec<f64>> {
        None
    }

    /// The search's own columns at that point.
    fn misses(&self) -> Vec<Miss> {
        Vec::new()
    }
}

/// [`Look`] where there is nothing to see.
pub struct Nothing;
impl Look for Nothing {}

/// Where a search stands.
pub struct Step<'a> {
    /// Why it tells of itself now.
    pub at: At,
    /// Nodes taken up.
    pub nodes: usize,
    /// Nodes open.
    pub open: usize,
    /// The bound proved, in the model's units.
    pub bound: Option<f64>,
    /// The value of the best point.
    pub best: Option<f64>,
    /// The node in hand.
    pub node: Option<Node>,
    /// The new point at [`At::IncumbentFound`] and the best one at [`At::Terminated`], if
    /// the search has it in the model's variables.
    pub found: Option<&'a [f64]>,
    /// How the search ended, at [`At::Terminated`].
    pub ended: Option<&'a str>,
    /// Whether several threads search the tree: what is told of happened a little earlier.
    pub kept: bool,
    /// More about the node.
    pub look: &'a dyn Look,
}

/// Hears of the searches on its thread ([`listen`]).
pub trait Listener {
    /// Whether it will ask about boxes and points ([`Step::look`]). They take time and
    /// memory to keep where several threads search.
    fn looks(&self) -> bool {
        true
    }

    /// A search begins. The steps up to its [`At::Terminated`] are its.
    fn begins(&mut self, _search: &Search<'_>) {}

    /// The search has these columns beside the variables of the model. Told again where
    /// they change.
    fn columns(&mut self, _own: Vec<Own>) {}

    /// The search stands somewhere.
    fn step(&mut self, _step: &Step<'_>) {}

    /// An open node is closed without having been taken up, since it holds nothing better
    /// than the best point. Its number is 0.
    fn drops(&mut self, _node: &Node) {}

    /// A part of the solve begins ([`within`]).
    fn enters(&mut self, _part: &'static str) {}

    /// It is over.
    fn leaves(&mut self, _part: &'static str) {}
}

/// The numbers of a search as it holds them: a minimisation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Progress {
    pub(crate) nodes: usize,
    pub(crate) open: usize,
    pub(crate) bound: f64,
    pub(crate) best: Option<f64>,
}

/// A node as the search holds it, with its own numbers for nodes and columns.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Raw {
    pub(crate) id: u64,
    pub(crate) parent: Option<u64>,
    /// Column, whether its upper bound, bound.
    pub(crate) split: Option<(usize, bool, f64)>,
    pub(crate) bound: f64,
    pub(crate) relaxed: Option<RawRelaxed>,
    pub(crate) fate: Option<RawFate>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RawRelaxed {
    pub(crate) status: &'static str,
    pub(crate) bound: f64,
    pub(crate) value: f64,
    pub(crate) iterations: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RawFate {
    Branched(usize, f64),
    Is(Fate),
}

/// Lower and upper bounds of every column.
pub(crate) type Domain = (Vec<f64>, Vec<f64>);

type Lift = Rc<dyn Fn(&[f64]) -> Vec<f64>>;

/// The search in hand.
struct Frame {
    /// The model's value is `sign * (own value + offset)`.
    sign: f64,
    offset: f64,
    /// Variables of the model; its other columns are the search's own.
    n_vars: usize,
    /// Every column from those the engine has now, and back.
    to: Vec<ColMap>,
    back: Vec<Option<usize>>,
    /// For a point: the columns before each of the reductions `to` stands for.
    lifts: Vec<Lift>,
    /// Whether an engine may [`Tap::open`] it ([`tree`]).
    open: bool,
    /// Whether points are told of by [`found`] alone.
    checks: bool,
    /// The numbers and depths of the nodes of this tree, and of nodes in all.
    known: HashMap<u64, (u64, u32)>,
    numbered: u64,
    /// Nodes of the trees before this one.
    before: usize,
    /// The best value a point was told of with.
    told_best: f64,
    now: Progress,
    /// Whether the search looks at what follows.
    steered: bool,
    /// A point of the model that a debugger offers.
    offer: Option<Vec<f64>>,
    /// The column of the model that a debugger wants the node in hand split at.
    wish: Option<Column>,
}

thread_local! {
    static LISTENERS: RefCell<Vec<Box<dyn Listener>>> = const { RefCell::new(Vec::new()) };
    static FRAMES: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static PATH: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    static FORMS: RefCell<Vec<Form>> = const { RefCell::new(Vec::new()) };
}

/// What another solve on this thread, which waits for this one, had there.
struct Before {
    listeners: Vec<Box<dyn Listener>>,
    frames: Vec<Frame>,
    path: Vec<&'static str>,
    forms: Vec<Form>,
}

/// Ends what [`listen`], [`listen_too`] or [`listen_to_none`] began.
#[must_use = "it lasts only while this lives"]
pub struct Listening(Option<Before>);

/// Have `listener` alone hear of the searches that start on this thread from now on.
pub fn listen(listener: Box<dyn Listener>) -> Listening {
    instead(vec![listener])
}

/// Have nobody hear of the searches that start on this thread from now on.
pub fn listen_to_none() -> Listening {
    instead(Vec::new())
}

fn instead(listeners: Vec<Box<dyn Listener>>) -> Listening {
    Listening(Some(Before {
        listeners: LISTENERS.replace(listeners),
        frames: FRAMES.take(),
        path: PATH.take(),
        forms: FORMS.take(),
    }))
}

/// [`listen`], beside those who hear of them already.
pub fn listen_too(listener: Box<dyn Listener>) -> Listening {
    if !is_heard() {
        return listen(listener);
    }
    LISTENERS.with_borrow_mut(|l| l.push(listener));
    Listening(None)
}

impl Drop for Listening {
    fn drop(&mut self) {
        match self.0.take() {
            None => drop(LISTENERS.with_borrow_mut(Vec::pop)),
            Some(before) => {
                LISTENERS.set(before.listeners);
                FRAMES.set(before.frames);
                PATH.set(before.path);
                FORMS.set(before.forms);
            }
        }
    }
}

/// Whether someone listens on this thread. Not while they are being told something: a solve
/// they start then is their own.
pub fn is_heard() -> bool {
    LISTENERS.with_borrow(|l| !l.is_empty())
}

/// `f` with each listener. `false` where there is none. It is outside of the solver's time
/// only under [`crate::clock::holdable`], which a debugger asks for; the time of any other
/// listener counts as the solve's.
fn told(mut f: impl FnMut(&mut dyn Listener)) -> bool {
    let mut listeners = LISTENERS.take();
    if listeners.is_empty() {
        return false;
    }
    crate::clock::hold(|| listeners.iter_mut().for_each(|l| f(&mut **l)));
    LISTENERS.set(listeners);
    true
}

/// Ends what [`given`] or [`stands_for`] began. The models are known by their addresses, so it
/// borrows them: they can neither move nor go while it lives.
#[must_use = "it lasts only while this lives"]
pub struct Stands<'m>(bool, PhantomData<&'m ModelRepr>);

impl Drop for Stands<'_> {
    fn drop(&mut self) {
        if self.0 {
            FORMS.with_borrow_mut(|f| f.pop());
        }
    }
}

fn address(model: &ModelRepr) -> usize {
    std::ptr::from_ref(model) as usize
}

/// A listener wants to know what a search says of `model` ([`Search::back`]).
pub fn given(model: &ModelRepr) -> Stands<'_> {
    let (is, n) = (address(model), model.n_vars);
    FORMS.with_borrow_mut(|f| f.push(Form { is, n, of: None }));
    Stands(true, PhantomData)
}

/// Say that the optimal value of `form` is that of `model`, as far as `bound` tells: it makes
/// a bound of `form` one of `model`. `point` gives the columns of `model` at a point of `form`,
/// and `columns` says what they are there: a row that every solution of `model` keeps then
/// leaves `form` a point of that value.
pub fn stands_for<'m>(
    form: &'m ModelRepr,
    model: &'m ModelRepr,
    columns: Columns,
    point: impl Fn(Vec<f64>, PointOf) -> Vec<f64> + 'static,
    bound: impl Fn(f64) -> f64 + Send + Sync + 'static,
) -> Stands<'m> {
    let news = (is_heard() || crate::caller_cuts::is_on()) && !std::ptr::eq(form, model);
    if news {
        let of = Some(Of {
            is: address(model),
            columns,
            point: Rc::new(point),
            bound: Arc::new(bound),
        });
        let (is, n) = (address(form), form.n_vars);
        FORMS.with_borrow_mut(|f| f.push(Form { is, n, of }));
    }
    Stands(news, PhantomData)
}

/// [`stands_for`] with the columns of `model` first, and its bounds.
pub fn stands_as_it_is<'m>(form: &'m ModelRepr, model: &'m ModelRepr) -> Stands<'m> {
    stands_for(form, model, Columns::First, first(model.n_vars), |b| b)
}

/// The first `n` columns of a point.
pub fn first(n: usize) -> impl Fn(Vec<f64>, PointOf) -> Vec<f64> + 'static {
    move |mut x, _| {
        x.truncate(n);
        x
    }
}

/// `step` with each form on the way from `model` to the [`given`] one, whose number of columns
/// this returns. `None` where the way does not lead there.
fn on_the_way(model: &ModelRepr, mut step: impl FnMut(&Of)) -> Option<usize> {
    let mut at = address(model);
    FORMS.with_borrow(|forms| {
        for form in forms.iter().rev() {
            if form.is != at {
                continue;
            }
            let Some(of) = &form.of else {
                return Some(form.n);
            };
            step(of);
            at = of.is;
        }
        None
    })
}

/// The way from `model` to the [`given`] one.
fn way_back(model: &ModelRepr) -> Option<Back> {
    let mut way = Vec::new();
    on_the_way(model, |of| way.push((of.point.clone(), of.bound.clone())))?;
    Some(Back(way))
}

/// The columns of the [`given`] model from those of `model`, and the way of a bound.
pub(crate) fn way_of_columns(model: &ModelRepr) -> Option<(Vec<ColMap>, Vec<OfBound>)> {
    let mut bounds = Vec::new();
    let mut at: Option<Vec<ColMap>> = Some((0..model.n_vars).map(whole).collect());
    let n = on_the_way(model, |of| {
        bounds.push(of.bound.clone());
        at = at.take().and_then(|at| match &of.columns {
            Columns::First => Some(at),
            Columns::Are(columns) => Some(columns.iter().map(|c| after(c, &at)).collect()),
            Columns::Curved => None,
        });
    })?;
    let mut at = at?;
    at.truncate(n);
    (at.len() == n).then_some((at, bounds))
}

/// `outer` of the columns that `inner` gives.
fn after(outer: &ColMap, inner: &[ColMap]) -> ColMap {
    match outer.col {
        NONE => *outer,
        col => ColMap {
            col: inner[col].col,
            scale: outer.scale * inner[col].scale,
            off: outer.scale * inner[col].off + outer.off,
        },
    }
}

/// Ends what [`within`] began.
#[must_use = "it lasts only while this lives"]
pub struct Within(Option<&'static str>);

/// Name a part of the solve that begins here.
pub fn within(part: &'static str) -> Within {
    let heard = told(|l| l.enters(part));
    if heard {
        PATH.with_borrow_mut(|p| p.push(part));
    }
    Within(heard.then_some(part))
}

impl Drop for Within {
    fn drop(&mut self) {
        if let Some(part) = self.0 {
            PATH.with_borrow_mut(|p| p.pop());
            told(|l| l.leaves(part));
        }
    }
}

/// The names of a model's columns.
pub fn column_names(model: &ModelRepr) -> Vec<String> {
    let names = model.variables.iter().flat_map(|v| {
        let many = v.size != 1;
        (0..v.size).map(move |i| match many {
            true => format!("{}[{i}]", v.name),
            false => v.name.clone(),
        })
    });
    names.collect()
}

/// A search that [`search`] told of.
#[must_use = "it lasts only while this lives"]
pub struct Scope {
    told: bool,
    ended: bool,
}

/// Tell of a search of `model` by `method`. `checks` says that it judges points on the model
/// itself, and calls [`found`]. Nothing is told if no one listens.
pub fn search(method: &'static str, model: &ModelRepr, checks: bool) -> Scope {
    if !is_heard() {
        return Scope {
            told: false,
            ended: true,
        };
    }
    let n = model.n_vars;
    FRAMES.with_borrow_mut(|f| {
        f.push(Frame {
            sign: 1.0,
            offset: 0.0,
            n_vars: n,
            to: (0..n).map(whole).collect(),
            back: (0..n).map(Some).collect(),
            lifts: Vec::new(),
            open: false,
            checks,
            known: HashMap::new(),
            numbered: 0,
            before: 0,
            told_best: f64::INFINITY,
            now: Progress {
                nodes: 0,
                open: 0,
                bound: f64::NEG_INFINITY,
                best: None,
            },
            steered: false,
            offer: None,
            wish: None,
        })
    });
    let search = Search {
        method,
        model,
        path: PATH.with_borrow(Clone::clone),
        back: way_back(model),
    };
    told(|l| l.begins(&search));
    Scope {
        told: true,
        ended: false,
    }
}

/// Tell of `model`'s answer by a method that has no tree: a search that is over as it begins.
pub fn at_once(method: &'static str, model: &ModelRepr, answer: &Solution) {
    let told = search(method, model, false);
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    told.values(sign, 0.0);
    told.answer(answer);
}

fn whole(col: usize) -> ColMap {
    ColMap {
        col,
        scale: 1.0,
        off: 0.0,
    }
}

impl Scope {
    /// What the engine minimises: `v` there is `sign * (v + offset)` for the model.
    pub fn values(&self, sign: f64, offset: f64) {
        if self.told {
            FRAMES.with_borrow_mut(|f| {
                let f = f.last_mut().expect("it is this search's");
                (f.sign, f.offset) = (sign, offset);
            });
        }
    }

    /// The columns the engine has behind those of the model, with the names of these.
    pub(crate) fn columns(&self, model: &ModelRepr, own: impl FnOnce(&[String]) -> Vec<Own>) {
        if !self.told {
            return;
        }
        let own = own(&column_names(model));
        FRAMES.with_borrow_mut(|f| {
            let f = f.last_mut().expect("it is this search's");
            let n = f.n_vars + own.len();
            f.to = (0..n).map(whole).collect();
            f.back = (0..n).map(Some).collect();
        });
        told(|l| l.columns(own.clone()));
    }

    /// The search is over, with this answer.
    pub fn answers(self, answer: &Result<Solution, BuildRefusal>) {
        match answer {
            Ok(s) => self.answer(s),
            Err(r) => self.ends(&format!("refused: {}", r.detail), 0, None, None, None),
        }
    }

    fn answer(self, s: &Solution) {
        let name = s.status.name();
        self.ends(name, s.nodes, s.bound, s.objective, s.x.as_deref());
    }

    /// The search is over: `ended` says how, and the rest is in the model's units.
    pub fn ends(
        mut self,
        ended: &str,
        nodes: usize,
        bound: Option<f64>,
        best: Option<f64>,
        found: Option<&[f64]>,
    ) {
        if std::mem::replace(&mut self.ended, true) {
            return;
        }
        let tell = |at, open, ended| {
            let step = Step {
                at,
                nodes,
                open,
                bound,
                best,
                node: None,
                found,
                ended,
                kept: false,
                look: &Nothing,
            };
            told(|l| l.step(&step));
        };
        // One that ended before its tree has not told of its point.
        let late = best.filter(|_| found.is_some()).and_then(|v| {
            FRAMES.with_borrow(|f| {
                let f = f.last()?;
                let own = f.sign * v - f.offset;
                (own < f.told_best - 1e-9 * own.abs().max(1.0)).then_some(f.now.open)
            })
        });
        if let Some(open) = late {
            tell(At::IncumbentFound, open, None);
        }
        let left = FRAMES.with_borrow(|f| f.last().map_or(0, |f| f.now.open));
        let done = ["optimal", "infeasible"].contains(&ended);
        tell(At::Terminated, if done { 0 } else { left }, Some(ended));
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.ended {
            let me = Scope {
                told: false,
                ended: false,
            };
            me.ends("no answer", 0, None, None, None);
        }
        if self.told {
            FRAMES.with_borrow_mut(|f| f.pop());
        }
    }
}

// A debugger may change a search in two ways, and what is proved holds with both: the search
// checks an offered point on its model as any other, and the two sides of a split cover the
// node wherever it is split.

/// Offer the search in hand the point `x` of its model, which it looks at before its next
/// node. `false` where it takes none while it runs.
pub fn offer(x: Vec<f64>) -> bool {
    steer(|f| f.offer = Some(x))
}

/// Have the search in hand split the node in hand at `col`, if that node is split at all and
/// `col` is wide enough. `false` where it takes no wish.
pub fn split_at(col: Column) -> bool {
    steer(|f| f.wish = Some(col))
}

/// Whether the search in hand takes a point or a wish.
pub fn is_steered() -> bool {
    steer(|_| {})
}

fn steer(f: impl FnOnce(&mut Frame)) -> bool {
    FRAMES.with_borrow_mut(|frames| match frames.last_mut() {
        Some(frame) if frame.steered => {
            f(frame);
            true
        }
        _ => false,
    })
}

/// The search in hand looks at what a debugger offers from now on.
pub(crate) fn takes_steering() {
    FRAMES.with_borrow_mut(|f| {
        if let Some(f) = f.last_mut() {
            f.steered = true;
        }
    });
}

/// The point that a debugger offered, once.
pub(crate) fn offered() -> Option<Vec<f64>> {
    FRAMES.with_borrow_mut(|f| f.last_mut()?.offer.take())
}

/// Ends what [`tree`] or [`Tap::open`] began.
#[must_use = "it lasts only while this lives"]
pub struct Opened(Option<bool>);

/// Let the engine run next on this thread tell of its tree, while the answer lives.
pub fn tree() -> Opened {
    Opened(is_heard().then(|| set_open(true)))
}

fn set_open(open: bool) -> bool {
    FRAMES.with_borrow_mut(|f| {
        f.last_mut()
            .is_some_and(|f| std::mem::replace(&mut f.open, open))
    })
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(open) = self.0 {
            set_open(open);
        }
    }
}

/// Ends what [`reduced`] began.
#[must_use = "it lasts only while this lives"]
pub(crate) struct Reduced(Option<(Vec<ColMap>, Vec<Option<usize>>)>);

/// The engine goes on with `n` other columns: `map` gives each of those it had from them, and
/// a function that does this for a point.
pub(crate) fn reduced(n: usize, map: impl FnOnce() -> (Vec<ColMap>, Lift)) -> Reduced {
    let on = is_heard() && FRAMES.with_borrow(|f| f.last().is_some_and(|f| f.open));
    if !on {
        return Reduced(None);
    }
    let (map, lift) = map();
    FRAMES.with_borrow_mut(|f| {
        let f = f.last_mut().expect("there was one");
        let through = |c: &ColMap| match map.get(c.col) {
            _ if c.col == NONE => *c,
            None => gone(),
            Some(m) => ColMap {
                col: m.col,
                scale: c.scale * m.scale,
                off: c.scale * m.off + c.off,
            },
        };
        let to: Vec<ColMap> = f.to.iter().map(through).collect();
        let mut back = vec![None; n];
        for (j, c) in to.iter().enumerate().rev().filter(|(_, c)| c.col < n) {
            back[c.col] = Some(j);
        }
        f.lifts.push(lift);
        Reduced(Some((
            std::mem::replace(&mut f.to, to),
            std::mem::replace(&mut f.back, back),
        )))
    })
}

/// A column that is no multiple of one that is left.
pub(crate) fn gone() -> ColMap {
    ColMap {
        col: NONE,
        scale: 0.0,
        off: f64::NAN,
    }
}

impl Drop for Reduced {
    fn drop(&mut self) {
        if let Some((to, back)) = self.0.take() {
            FRAMES.with_borrow_mut(|f| {
                if let Some(f) = f.last_mut() {
                    (f.to, f.back) = (to, back);
                    f.lifts.pop();
                }
            });
        }
    }
}

/// Tell of a better point `x` of the model, worth `value` to it.
pub(crate) fn found(value: f64, x: &[f64]) {
    if !is_heard() {
        return;
    }
    let at = FRAMES.with_borrow_mut(|f| {
        let f = f.last_mut().filter(|f| f.checks)?;
        let own = f.sign * value - f.offset;
        if own >= f.told_best {
            return None; // told already
        }
        f.told_best = own;
        f.now.best = Some(own);
        Some((f.now, f.model_value(f.now.bound)))
    });
    let Some((now, bound)) = at else { return };
    let step = Step {
        at: At::IncumbentFound,
        nodes: now.nodes,
        open: now.open,
        bound,
        best: Some(value),
        node: None,
        found: Some(x),
        ended: None,
        kept: false,
        look: &Nothing,
    };
    told(|l| l.step(&step));
}

impl Frame {
    /// An own value for the model, unless it is infinite.
    fn model_value(&self, v: f64) -> Option<f64> {
        v.is_finite().then_some(self.sign * (v + self.offset))
    }

    fn column(&self, col: usize) -> Column {
        match self.back.get(col).copied().flatten() {
            Some(j) => Column::at(j, self.n_vars),
            None => Column::Unknown,
        }
    }

    /// `v` of the engine's column `col`, for that of the model, and whether the ends change
    /// places.
    fn at(&self, col: usize, v: f64) -> (f64, bool) {
        match self.back.get(col).copied().flatten() {
            Some(j) => (
                self.to[j].scale * v + self.to[j].off,
                self.to[j].scale < 0.0,
            ),
            None => (v, false),
        }
    }

    fn node(&mut self, raw: &Raw) -> Node {
        let up = raw.parent.and_then(|p| self.known.get(&p).copied());
        let below = up.map_or(0, |u| u.1 + 1);
        let next = &mut self.numbered;
        let (id, depth) = match raw.id {
            0 => (0, below),
            id => *self.known.entry(id).or_insert_with(|| {
                *next += 1;
                (*next, below)
            }),
        };
        let split = raw.split.map(|(col, upper, at)| {
            let (at, turned) = self.at(col, at);
            Split {
                col: self.column(col),
                upper: upper != turned,
                at,
            }
        });
        Node {
            id,
            parent: up.map(|u| u.0),
            depth,
            split,
            bound: self.model_value(raw.bound),
            relaxed: raw.relaxed.map(|r| Relaxed {
                status: r.status,
                bound: self.model_value(r.bound),
                value: self.model_value(r.value),
                iterations: r.iterations,
            }),
            fate: raw.fate.map(|f| match f {
                RawFate::Branched(col, at) => Fate::Branched(self.column(col), self.at(col, at).0),
                RawFate::Is(fate) => fate,
            }),
        }
    }
}

/// [`Look`] at an engine's columns, in the model's.
struct Through<'a> {
    look: &'a dyn Look,
    to: &'a [ColMap],
    lifts: &'a [Lift],
}

impl Look for Through<'_> {
    fn domain(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let (lo, hi) = self.look.domain()?;
        let ends = |c: &ColMap| match (lo.get(c.col), hi.get(c.col)) {
            (Some(&l), Some(&h)) => {
                let (l, h) = (scaled(c, l), scaled(c, h));
                // An empty box stays one.
                if c.scale < 0.0 {
                    (h, l)
                } else {
                    (l, h)
                }
            }
            _ => (c.off, c.off),
        };
        Some(self.to.iter().map(ends).unzip())
    }

    fn point(&self) -> Option<Vec<f64>> {
        let mut x = lifted(self.lifts, self.look.point()?);
        x.truncate(self.to.len());
        Some(x)
    }

    fn misses(&self) -> Vec<Miss> {
        self.look.misses()
    }
}

fn lifted(lifts: &[Lift], x: Vec<f64>) -> Vec<f64> {
    lifts.iter().rev().fold(x, |x, lift| lift(&x))
}

/// The LP layer's infinity is one here too.
pub(crate) fn scaled(c: &ColMap, v: f64) -> f64 {
    match v.abs() >= 1e20 {
        true => v.signum() * c.scale.signum() * f64::INFINITY,
        false => c.scale * v + c.off,
    }
}

/// An engine's way to the listener. While it lives, nothing else on this thread tells of a
/// tree: the solves inside of a search are not part of it.
pub(crate) struct Tap(#[allow(dead_code)] Opened);

impl Tap {
    /// The way to the listener, for the tree that starts here, if there is one.
    pub(crate) fn open() -> Option<Tap> {
        let open = is_heard()
            && FRAMES.with_borrow_mut(|f| {
                let Some(f) = f.last_mut().filter(|f| f.open) else {
                    return false;
                };
                f.known.clear();
                f.before = f.now.nodes;
                true
            });
        open.then(|| Tap(Opened(Some(set_open(false)))))
    }

    /// Whether boxes and points will be asked for.
    pub(crate) fn looks(&self) -> bool {
        let mut looks = false;
        told(|l| looks |= l.looks());
        looks
    }

    pub(crate) fn step(&self, at: At, now: Progress, node: Option<Raw>, look: &dyn Look) {
        self.tell(at, now, node, None, look, false);
    }

    /// Whether a point is offered.
    pub(crate) fn is_offered(&self) -> bool {
        FRAMES.with_borrow(|f| f.last().is_some_and(|f| f.offer.is_some()))
    }

    /// The engine's column that the node in hand is to be split at, once.
    pub(crate) fn wish(&self) -> Option<usize> {
        FRAMES.with_borrow_mut(|f| {
            let f = f.last_mut()?;
            let j = match f.wish.take()? {
                Column::Var(j) => j,
                Column::Own(k) => f.n_vars + k,
                Column::Unknown => return None,
            };
            f.to.get(j).map(|c| c.col).filter(|&c| c != NONE)
        })
    }

    /// A better point of the engine's own columns.
    pub(crate) fn found(&self, now: Progress, x: Option<&[f64]>) {
        self.tell(At::IncumbentFound, now, None, x, &Nothing, false);
    }

    /// The engine begins again and numbers its nodes from the start.
    pub(crate) fn starts_over(&self) {
        FRAMES.with_borrow_mut(|f| {
            if let Some(f) = f.last_mut() {
                f.known.clear();
                f.before = f.now.nodes;
            }
        });
    }

    /// An open node goes, with its parent, split and bound.
    pub(crate) fn drops(&self, parent: Option<u64>, split: Option<(usize, bool, f64)>, bound: f64) {
        let raw = Raw {
            id: 0,
            parent,
            split,
            bound,
            relaxed: None,
            fate: Some(RawFate::Is(Fate::Bounded)),
        };
        let node = FRAMES.with_borrow_mut(|f| f.last_mut().map(|f| f.node(&raw)));
        if let Some(node) = node {
            told(|l| l.drops(&node));
        }
    }

    /// Tell of what a thread has [`Kept`], with the numbers of the whole search.
    pub(crate) fn replay(&self, kept: Kept, now: Progress) {
        for k in kept.steps {
            let look = KeptLook {
                domain: k.domain.as_deref(),
                root: kept.root.as_deref(),
                point: k.point.as_deref(),
            };
            // As that thread knew it: the point that made it better is told of by itself.
            let now = Progress {
                best: k.best,
                ..now
            };
            self.tell(k.at, now, k.node, k.found.as_deref(), &look, true);
        }
    }

    fn tell(
        &self,
        at: At,
        now: Progress,
        node: Option<Raw>,
        x: Option<&[f64]>,
        look: &dyn Look,
        kept: bool,
    ) {
        if let Some(raw) = node.filter(|n| n.id == 0) {
            return self.drops(raw.parent, raw.split, raw.bound);
        }
        let step = FRAMES.with_borrow_mut(|frames| {
            let f = frames.last_mut()?;
            if at == At::IterStart {
                // It was for the node before.
                f.wish = None;
            }
            // Another thread may have had a better one.
            if at == At::IncumbentFound {
                if f.checks || now.best.is_none_or(|v| v >= f.told_best) {
                    return None;
                }
                f.told_best = now.best.expect("checked above");
            }
            let bound = match crate::clock::is_bound_held() {
                true => f64::NEG_INFINITY,
                false => now.bound,
            };
            f.now = Progress {
                nodes: f.before + now.nodes,
                open: now.open,
                // A tree that starts again has the bound of the one before too.
                bound: f.now.bound.max(bound),
                best: match (f.now.best, now.best) {
                    // The engine's points need not be the model's.
                    (known, _) if f.checks => known,
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                },
            };
            let node = node.map(|n| f.node(&n));
            let found = x.map(|x| {
                let mut x = lifted(&f.lifts, x.to_vec());
                x.truncate(f.n_vars);
                x
            });
            let bound = f.now.bound.min(f.now.best.unwrap_or(f64::INFINITY));
            Some((
                f.now,
                f.model_value(bound),
                f.now.best.and_then(|v| f.model_value(v)),
                node,
                found,
                std::mem::take(&mut f.to),
                f.lifts.clone(),
            ))
        });
        let Some((now, bound, best, node, found, to, lifts)) = step else {
            return;
        };
        let step = Step {
            at,
            nodes: now.nodes,
            open: now.open,
            bound,
            best,
            node,
            found: found.as_deref(),
            ended: None,
            kept,
            look: &Through {
                look,
                to: &to,
                lifts: &lifts,
            },
        };
        told(|l| l.step(&step));
        FRAMES.with_borrow_mut(|f| {
            if let Some(f) = f.last_mut() {
                f.to = to;
            }
        });
    }
}

/// The steps of one thread, for the one with the listener to tell of ([`Tap::replay`]).
#[derive(Default)]
pub(crate) struct Kept {
    /// The box the kept ones are different from; none if boxes and points are not kept.
    pub(crate) root: Option<Arc<Domain>>,
    steps: Vec<KeptStep>,
}

struct KeptStep {
    at: At,
    node: Option<Raw>,
    best: Option<f64>,
    found: Option<Vec<f64>>,
    /// Column, lower and upper bound where they are not the root's.
    domain: Option<Vec<(u32, f64, f64)>>,
    /// Column and value where that is not 0.
    point: Option<Vec<(u32, f64)>>,
}

impl Kept {
    pub(crate) fn new(root: Option<Arc<Domain>>) -> Self {
        Kept {
            root,
            steps: Vec::new(),
        }
    }

    pub(crate) fn found(&mut self, best: Option<f64>, x: Option<&[f64]>) {
        self.steps.push(KeptStep {
            at: At::IncumbentFound,
            node: None,
            best,
            found: x.map(<[f64]>::to_vec),
            domain: None,
            point: None,
        });
    }

    pub(crate) fn step(&mut self, at: At, node: Option<Raw>, best: Option<f64>, look: &dyn Look) {
        let domain = self.root.as_ref().and_then(|root| {
            let (lo, hi) = look.domain()?;
            let ends = (0u32..).zip(lo.into_iter().zip(hi));
            let ends = ends.zip(root.0.iter().zip(&root.1));
            Some(
                ends.filter(|((_, (l, h)), (rl, rh))| l != *rl || h != *rh)
                    .map(|((j, (l, h)), _)| (j, l, h))
                    .collect(),
            )
        });
        let point = self.root.as_ref().and_then(|_| {
            let x = look.point()?;
            Some((0u32..).zip(x).filter(|e| e.1 != 0.0).collect())
        });
        self.steps.push(KeptStep {
            at,
            node,
            best,
            found: None,
            domain,
            point,
        });
    }

    /// What there is so far, leaving room for more.
    pub(crate) fn take(&mut self) -> Kept {
        Kept {
            root: self.root.clone(),
            steps: std::mem::take(&mut self.steps),
        }
    }
}

struct KeptLook<'a> {
    domain: Option<&'a [(u32, f64, f64)]>,
    root: Option<&'a (Vec<f64>, Vec<f64>)>,
    point: Option<&'a [(u32, f64)]>,
}

impl Look for KeptLook<'_> {
    fn domain(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let (mut lo, mut hi) = self.root?.clone();
        for &(j, l, h) in self.domain? {
            (lo[j as usize], hi[j as usize]) = (l, h);
        }
        Some((lo, hi))
    }

    fn point(&self) -> Option<Vec<f64>> {
        let mut x = vec![0.0; self.root?.0.len()];
        for &(j, v) in self.point? {
            x[j as usize] = v;
        }
        Some(x)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What one search told: how often of each step, and the nodes by their numbers.
    #[derive(Default)]
    pub(crate) struct Heard {
        pub(crate) steps: HashMap<At, usize>,
        pub(crate) nodes: HashMap<u64, Node>,
        pub(crate) kept: usize,
        pub(crate) points: Vec<(f64, Vec<f64>)>,
        /// Nodes that began outside of the box of their parent, or of their own split.
        pub(crate) outside: usize,
        boxes: HashMap<u64, (Vec<f64>, Vec<f64>)>,
        pub(crate) bound: Option<f64>,
    }

    struct Ears(Rc<RefCell<Heard>>);

    impl Listener for Ears {
        fn looks(&self) -> bool {
            true
        }

        fn begins(&mut self, _: &Search<'_>) {}

        fn step(&mut self, step: &Step<'_>) {
            let h = &mut *self.0.borrow_mut();
            *h.steps.entry(step.at).or_default() += 1;
            if step.at == At::Terminated {
                return;
            }
            h.kept += usize::from(step.kept);
            assert!(
                step.bound >= h.bound,
                "{:?} after {:?}",
                step.bound,
                h.bound
            );
            h.bound = step.bound;
            if step.at == At::IncumbentFound {
                let x = step.found.expect("a point").to_vec();
                h.points.push((step.best.unwrap(), x));
            }
            let Some(node) = &step.node else { return };
            if let Some(before) = h.nodes.insert(node.id, *node) {
                assert_eq!((before.parent, before.depth), (node.parent, node.depth));
            }
            assert_eq!(node.fate.is_some(), step.at == At::AfterProcess);
            if step.at != At::AfterSelect {
                return;
            }
            let (lo, hi) = step.look.domain().expect("a box");
            let up = node.parent.and_then(|p| h.boxes.get(&p));
            let held = up.is_none_or(|(l, u)| {
                (0..lo.len()).all(|j| lo[j] >= l[j] - 1e-9 && hi[j] <= u[j] + 1e-9)
            });
            let split = node.split.is_none_or(|s| match (s.col, s.upper) {
                (Column::Var(j), true) => hi[j] <= s.at + 1e-9,
                (Column::Var(j), false) => lo[j] >= s.at - 1e-9,
                _ => false,
            });
            h.outside += usize::from(!held || !split);
            h.boxes.insert(node.id, (lo, hi));
        }
    }

    /// `f`, and what it told of the search of a model with `n` columns.
    pub(crate) fn heard<T>(n: usize, f: impl FnOnce() -> T) -> (T, Heard) {
        let mut arena = crate::expr::ExprArena::new();
        let model = ModelRepr {
            objective: arena.add(crate::expr::ExprNode::Constant(0.0)),
            arena,
            objective_sense: crate::expr::ObjectiveSense::Minimize,
            constraints: Vec::new(),
            variables: Vec::new(),
            n_vars: n,
        };
        let all = Rc::new(RefCell::new(Heard::default()));
        let out = {
            let _listening = listen(Box::new(Ears(all.clone())));
            let scope = search("linear", &model, false);
            let tree = tree();
            let out = f();
            drop(tree);
            scope.ends("over", 0, None, None, None);
            out
        };
        assert!(!is_heard());
        (out, all.take())
    }
}
