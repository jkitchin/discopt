//! A model whose objective has no end along a curve, as that of `min x^3` and of
//! `min log(x)` over `x >= 0` has none.
//!
//! [`crate::falls`] knows the directions along which nothing but the linear part changes. Here one
//! column goes its way, as `a + t` or `a - t`, or next to a pole as `a + 1 / t`, where `a` may be
//! that of a wave, as half of pi is for `tan(x)`, and the rows
//! say what the others do: one that it breaks, or that holds the objective back, is solved for a
//! column that occurs in it linearly only, which then follows. `min -y` over `y <= x^2` has
//! `x = t` and `y = t^2`.
//!
//! What each row and the objective is along the curve is a [`Growth`], known at every `t` that is
//! large enough. If all rows hold at all of these and the objective falls below every number, the
//! model has no end, whatever a search finds. Rows without a column of the curve hold as they do at
//! the point that the curve starts from, so that has to be one of theirs.

use crate::falls::is_judged;
use crate::growth::{whole, Growth, Q};
use crate::linear::INF;
use crate::moves::{summands, Line, Lines};
use crate::poly::{self, exact, Poly};
use crate::{remaining, search_nonlinear, unstarted};
use discopt_core::bnb::point_check::{operands, CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_solve::{
    check_nesting, AskedForEnd, Solution, SolveOptions, SolveStatus, When,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug::within;
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, VarInfo, VarType,
};
use discopt_core::presolve::fbbt::{
    fbbt_until, forward_propagate, forward_propagate_into, FwdScratch, Interval,
};
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The time for all curves, and for a point to start from: a share of what is left, and at most
/// this.
const SHARE: u32 = 20;
const MOST: Duration = Duration::from_millis(500);
/// Most nodes read for one curve, and most rows.
const WORK: usize = 200_000;
const ROWS: usize = 2_000;
/// What a row may miss by where the curve does not change it: as much as [`PointCheck`] allows.
const TOLERANCE: f64 = 1e-6;
/// The last power of 2 for a `t` at which a point of the curve is looked at.
const LAST: i32 = 30;
/// The box of [`far`], and most nodes there.
const FAR: f64 = 1000.0;
const FAR_NODES: usize = 50;
/// The steps of a second column that are tried.
const OWN_STEPS: [i64; 6] = [1, -1, 4, -4, 32, -32];

/// A row or the objective: the columns in it, and those that it is a line in, whatever the
/// others are, each with its factor if that is a number.
struct Body {
    columns: BTreeSet<usize>,
    lines: BTreeMap<usize, Option<Q>>,
}

/// The way of the column that goes first.
#[derive(Clone)]
enum Way {
    /// `a + by t`
    Off(i64),
    /// `at + by / t`, `at` with a multiple of pi
    Near(Q, Q, i64),
}

/// The columns of a curve. The others stay where they are.
type Curve = BTreeMap<usize, Growth>;

struct Curves<'a> {
    model: &'a ModelRepr,
    rows: Vec<Body>,
    goal: Body,
    /// The rows of each column.
    of: Vec<Vec<usize>>,
    until: Instant,
}

impl Body {
    fn of(model: &ModelRepr, root: ExprId, seen: &mut [usize], mark: usize) -> Option<Self> {
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        let (mut linear, mut columns) = (BTreeMap::new(), BTreeSet::new());
        let (mut products, mut curved) = (BTreeSet::new(), BTreeSet::new());
        for (id, by) in summands(&model.arena, root)? {
            if let ExprNode::Variable { index, .. } = model.arena.get(id) {
                *linear.entry(*index).or_insert_with(Q::zero) += by;
                continue;
            }
            if let Some(p) = Poly::within(model, id, &plain, &mut 0) {
                for (j, power) in p.0.keys().flatten() {
                    let of = if *power == 1 {
                        &mut products
                    } else {
                        &mut curved
                    };
                    of.insert(*j);
                }
                continue;
            }
            let mut left = vec![id];
            while let Some(id) = left.pop() {
                if std::mem::replace(&mut seen[id.0], mark) == mark {
                    continue;
                }
                match model.arena.get(id) {
                    ExprNode::Variable { index, .. } => {
                        curved.insert(*index);
                    }
                    node => left.extend(operands(node).ok()?),
                }
            }
        }
        columns.extend(linear.keys().chain(&products).chain(&curved));
        linear.retain(|_, by| !by.is_zero());
        let lines = (linear
            .keys()
            .chain(&products)
            .filter(|j| !curved.contains(j)))
        .map(|j| (*j, linear.get(j).filter(|_| !products.contains(j)).cloned()))
        .collect();
        Some(Body { columns, lines })
    }
}

/// Where a wave is 0: at each whole number of half turns, and from where.
fn zeros_of(func: &MathFunc) -> Option<Q> {
    match func {
        MathFunc::Sin | MathFunc::Tan => Some(Q::zero()),
        MathFunc::Cos => Some(whole(1) / whole(2)),
        _ => None,
    }
}

/// The columns next to a pole of a function in `model`, with where that is: a number and a
/// multiple of pi.
///
/// A wave has a zero every half turn. Of those in the box `open` the ones at its two ends are
/// taken, and the two next to 0.
fn poles(
    model: &ModelRepr,
    body: ExprId,
    open: &[Interval],
    out: &mut BTreeSet<(usize, Q, Q)>,
    seen: &mut [bool],
) {
    let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
    // The one column of `a x + b`, with `a` and `b`.
    let line_of = |id: ExprId| {
        let line = Poly::within(model, id, &plain, &mut 0)?;
        let shift = line.0.get(&Vec::new()).cloned().unwrap_or_else(Q::zero);
        let mut terms = line.0.iter().filter(|(m, _)| !m.is_empty());
        let (m, by) = terms.next().filter(|(m, _)| m.len() == 1 && m[0].1 == 1)?;
        terms.next().is_none().then(|| (m[0].0, by.clone(), shift))
    };
    // Where the wave `func` of `arg` is 0.
    let waves = |func: &MathFunc, arg: ExprId, out: &mut BTreeSet<(usize, Q, Q)>| {
        let (Some(from), Some((j, by, shift))) = (zeros_of(func), line_of(arg)) else {
            return;
        };
        let (Some(a), Some(b), Some(f)) = (by.to_f64(), shift.to_f64(), from.to_f64()) else {
            return;
        };
        // `a x + b = (k + f) pi`
        let k_at = |x: f64| (a * x + b) / std::f64::consts::PI - f;
        let ends = [k_at(open[j].lo), k_at(open[j].hi)];
        let (lo, hi) = (ends[0].min(ends[1]).ceil(), ends[0].max(ends[1]).floor());
        let near = k_at(0.0f64.max(open[j].lo).min(open[j].hi));
        for k in [lo, hi, near.floor(), near.ceil()] {
            if (lo..=hi).contains(&k) && k.abs() < 1e9 {
                let turns = (whole(k as i64) + &from) / &by;
                out.insert((j, -&shift / &by, turns));
            }
        }
    };
    let mut left = vec![body];
    while let Some(id) = left.pop() {
        if std::mem::replace(&mut seen[id.0], true) {
            continue;
        }
        let node = model.arena.get(id);
        if let ExprNode::FunctionCall {
            func: MathFunc::Tan,
            args,
        } = node
        {
            args.iter().for_each(|arg| waves(&MathFunc::Cos, *arg, out));
        }
        let pole = match node {
            ExprNode::BinaryOp {
                op: BinOp::Div,
                right,
                ..
            } => Some(*right),
            ExprNode::BinaryOp {
                op: BinOp::Pow,
                left,
                right,
            } => match model.arena.get(*right) {
                ExprNode::Constant(by) if *by < 0.0 => Some(*left),
                _ => None,
            },
            ExprNode::FunctionCall {
                func: MathFunc::Log | MathFunc::Log2 | MathFunc::Log10,
                args,
            } => args.first().copied(),
            _ => None,
        };
        if let Some(ExprNode::FunctionCall { func, args }) = pole.map(|at| model.arena.get(at)) {
            args.iter().for_each(|arg| waves(func, *arg, out));
        }
        let line = pole.and_then(|at| Poly::within(model, at, &plain, &mut 0));
        if let Some(line) = line {
            let mut terms = line.0.iter().filter(|(m, _)| !m.is_empty());
            if let (Some((m, by)), None) = (terms.next(), terms.next()) {
                let shift = line.0.get(&Vec::new()).cloned().unwrap_or_else(Q::zero);
                if m.len() == 1 && m[0].1 == 1 {
                    out.insert((m[0].0, -shift / by, Q::zero()));
                } else if shift.is_zero() {
                    out.extend(m.iter().map(|&(j, _)| (j, Q::zero(), Q::zero())));
                }
            }
        }
        left.extend(operands(node).into_iter().flatten());
    }
}

impl<'a> Curves<'a> {
    fn of(model: &'a ModelRepr, until: Instant) -> Option<Self> {
        let mut seen = vec![usize::MAX; model.arena.len()];
        let mut of = vec![Vec::new(); model.n_vars];
        let mut rows = Vec::with_capacity(model.constraints.len());
        for (i, row) in model.constraints.iter().enumerate() {
            if Instant::now() >= until {
                return None;
            }
            let body = Body::of(model, row.body, &mut seen, i)?;
            body.columns.iter().for_each(|&j| of[j].push(i));
            rows.push(body);
        }
        let goal = Body::of(model, model.objective, &mut seen, rows.len())?;
        Some(Curves {
            model,
            rows,
            goal,
            of,
            until,
        })
    }

    fn whole(&self, j: usize) -> bool {
        self.model.variables[j].var_type != VarType::Continuous
    }

    /// Whether column `j` may be `at`. If it may not for a fraction, `steps` is how many steps at
    /// once to take.
    fn fits(&self, j: usize, at: &Growth, steps: &mut Q) -> bool {
        let v = &self.model.variables[j];
        let side = |end: f64| exact(-end).map(|end| at.clone().plus(&Growth::constant(end)));
        let above = v.lb[0] <= -INF || side(v.lb[0]).is_some_and(|own| !own.signs().0);
        let below = v.ub[0] >= INF || side(v.ub[0]).is_some_and(|own| !own.signs().1);
        if !above || !below || !self.whole(j) {
            return above && below;
        }
        match at.steps() {
            Some(all) if all.is_one() => true,
            Some(all) => {
                *steps = all;
                false
            }
            None => false,
        }
    }

    /// Column `j` on its `way` from `base`, with `steps` steps at once.
    fn one(&self, base: &[f64], (j, way): (usize, &Way), steps: &Q) -> Option<Curve> {
        let first = match way {
            Way::Off(by) => {
                Growth::power(steps * whole(*by), 1).plus(&Growth::constant(exact(base[j])?))
            }
            Way::Near(at, turns, by) => Growth::power(whole(*by), -1)
                .plus(&Growth::constant(at.clone()))
                .plus(&Growth::pi(turns.clone())),
        };
        Some(Curve::from([(j, first)]))
    }

    /// The columns of `first` and those that follow them, if all rows hold along them and the
    /// objective has no end. The others stay as in `base`, and `broken` are the rows that it does
    /// not meet. With `tight` a column follows in each row that it can follow in, and not only in
    /// those that the curve breaks.
    fn along(
        &self,
        base: &[f64],
        broken: &BTreeSet<usize>,
        first: Curve,
        tight: bool,
        steps: &mut Q,
    ) -> Option<Curve> {
        let start = |j: usize| exact(base[j]).map(Growth::constant);
        if !first.iter().all(|(&j, at)| self.fits(j, at, steps)) {
            return None;
        }
        let work = Cell::new(WORK);
        let all: BTreeSet<usize> = (first.keys())
            .flat_map(|&j| self.of[j].iter().copied())
            .collect();
        let mut left = VecDeque::from_iter(all);
        let mut curve = first;
        let mut tied = BTreeSet::new();
        let mut met = BTreeSet::new();
        let of = |curve: &Curve, root| {
            let column = |j: usize| match curve.get(&j) {
                Some(own) => own.clone(),
                None => exact(base[j]).map_or_else(Growth::default, Growth::constant),
            };
            Growth::of(self.model, root, &column, &work)
        };
        let mut looked = 0;
        while let Some(i) = left.pop_front() {
            looked += 1;
            if looked > ROWS {
                return None;
            }
            let row = &self.model.constraints[i];
            let own = of(&curve, row.body)?.plus(&Growth::constant(exact(-row.rhs)?));
            let near = exact(TOLERANCE)?;
            let close = own.as_constant().is_some_and(|v| v.abs() <= near);
            let (below, above) = own.signs();
            let ok = match row.sense {
                _ if close => true,
                ConstraintSense::Eq => false,
                ConstraintSense::Le => !above,
                ConstraintSense::Ge => !below,
            };
            met.insert(i);
            let loose = row.sense != ConstraintSense::Eq && own.as_constant() != Some(Q::zero());
            if ok && !(tight && loose) {
                continue;
            }
            let mut follows = None;
            if tied.insert(i) {
                follows = self.follower(i, &own, &curve, &start, &of, steps);
                // Or one that goes its own way, with a step of its own.
                let free: Vec<_> = (self.rows[i].columns.iter().copied())
                    .filter(|k| !curve.contains_key(k))
                    .collect();
                let tries = free.into_iter().flat_map(|k| OWN_STEPS.map(|by| (k, by)));
                let mut tries = tries.filter(|_| !ok && row.sense != ConstraintSense::Eq);
                while let (None, Some((k, by))) = (&follows, tries.next()) {
                    let at = start(k)?.plus(&Growth::power(&*steps * whole(by), 1));
                    if !self.fits(k, &at, &mut Q::one()) {
                        continue;
                    }
                    curve.insert(k, at.clone());
                    let own = of(&curve, row.body)?.plus(&Growth::constant(exact(-row.rhs)?));
                    curve.remove(&k);
                    let (below, above) = own.signs();
                    let met = if row.sense == ConstraintSense::Le {
                        !above
                    } else {
                        !below
                    };
                    follows = met.then_some((k, at));
                }
            }
            match follows {
                Some((k, at)) => {
                    curve.insert(k, at);
                    let more = self.of[k].iter().filter(|own| **own != i);
                    left.extend(more);
                }
                None if ok => {}
                None => return None,
            }
        }
        let own = of(&curve, self.model.objective)?;
        let falls = match self.model.objective_sense {
            ObjectiveSense::Minimize => own.falls(),
            ObjectiveSense::Maximize => own.scaled(&-Q::one()).falls(),
        };
        (falls && broken.is_subset(&met)).then_some(curve)
    }

    /// A column that row `i`, which is `own` off, can be solved for, with what it is then.
    fn follower(
        &self,
        i: usize,
        own: &Growth,
        curve: &Curve,
        start: &dyn Fn(usize) -> Option<Growth>,
        of: &dyn Fn(&Curve, ExprId) -> Option<Growth>,
        steps: &mut Q,
    ) -> Option<(usize, Growth)> {
        let lines = self.rows[i].lines.iter();
        let (mut lines, products): (Vec<_>, Vec<_>) = lines.partition(|(_, by)| by.is_some());
        lines.extend(products);
        lines.into_iter().find_map(|(&k, by)| {
            if curve.contains_key(&k) {
                return None;
            }
            let back = match by {
                Some(by) => own.scaled(&-by.recip()),
                None => {
                    // One step more of it tells the factor.
                    let mut next = curve.clone();
                    next.insert(k, start(k)?.plus(&Growth::constant(Q::one())));
                    let row = &self.model.constraints[i];
                    let next = of(&next, row.body)?.plus(&Growth::constant(exact(-row.rhs)?));
                    own.over(&own.clone().plus(&next.scaled(&-Q::one())))?
                }
            };
            let at = start(k)?.plus(&back);
            self.fits(k, &at, steps).then_some((k, at))
        })
    }

    /// The ways to go from `base`, with the columns of the objective first.
    fn ways(&self, open: &[Interval]) -> Vec<(usize, Way)> {
        let mut near = BTreeSet::new();
        let mut seen = vec![false; self.model.arena.len()];
        poles(self.model, self.model.objective, open, &mut near, &mut seen);
        for row in &self.model.constraints {
            poles(self.model, row.body, open, &mut near, &mut seen);
        }
        let mut ways = Vec::new();
        for (j, side) in open.iter().enumerate() {
            let mut off = |by| ways.push((j, Way::Off(by)));
            (side.hi >= INF).then(|| off(1));
            (side.lo <= -INF).then(|| off(-1));
        }
        for (j, at, turns) in near {
            if !self.whole(j) {
                let way = |by| (j, Way::Near(at.clone(), turns.clone(), by));
                ways.extend([1, -1].map(way));
            }
        }
        ways.sort_by_key(|(j, _)| !self.goal.columns.contains(j));
        ways
    }

    /// A curve from `base`: of one column, or of all those of `towards`.
    fn find(
        &self,
        base: &[f64],
        ways: &[(usize, Way)],
        towards: &[BTreeMap<usize, i64>],
        tight: bool,
    ) -> Option<Curve> {
        let broken = self.broken(base);
        let late = || Instant::now() >= self.until || clock::raised();
        for d in towards.iter().take_while(|_| !late()) {
            let line = |(&j, &by): (&usize, &i64)| {
                let (_, at) = self.one(base, (j, &Way::Off(by)), &Q::one())?.pop_first()?;
                Some((j, at))
            };
            let first: Curve = d.iter().map(line).collect::<Option<_>>()?;
            let found = self.along(base, &broken, first, tight, &mut Q::one());
            if found.is_some() {
                return found;
            }
        }
        for (j, way) in ways.iter().take_while(|_| !late()) {
            let mut steps = Q::one();
            let first = self.one(base, (*j, way), &steps)?;
            let mut found = self.along(base, &broken, first, tight, &mut steps);
            if found.is_none() && !steps.is_one() {
                let first = self.one(base, (*j, way), &steps)?;
                found = self.along(base, &broken, first, tight, &mut steps);
            }
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// The rows that `x` does not meet.
    fn broken(&self, x: &[f64]) -> BTreeSet<usize> {
        let rows = self.model.constraints.iter().enumerate();
        let breaks = |(i, row): (usize, &discopt_core::expr::ConstraintRepr)| {
            let own = self.model.evaluate_expr(row.body, x) - row.rhs;
            let ok = match row.sense {
                ConstraintSense::Eq => own.abs() <= TOLERANCE,
                ConstraintSense::Le => own <= TOLERANCE,
                ConstraintSense::Ge => own >= -TOLERANCE,
            };
            (!ok).then_some(i) // one without a value is one of these
        };
        rows.filter_map(breaks).collect()
    }
}

/// A point of `curve` that `check` accepts. The other columns are as in `base`.
fn point(curve: &Curve, base: &[f64], check: &mut PointCheck) -> Option<CheckedPoint> {
    (0..=LAST).find_map(|k| {
        let mut x = base.to_vec();
        for (&j, at) in curve {
            x[j] = at.value(2.0f64.powi(k))?;
        }
        check.check(&x).ok()
    })
}

/// A good point of `model` in a box of [`FAR`] to each side that is open. It is one from which all
/// rows hold, and where the objective has no end it has gone a long way there.
fn far(
    model: &ModelRepr,
    open: &[Interval],
    time: Duration,
    opts: &SolveOptions,
) -> Option<Vec<f64>> {
    let mut near = model.clone();
    for (v, side) in near.variables.iter_mut().zip(open) {
        if side.lo <= -INF {
            v.lb[0] = v.lb[0].max(-FAR.max(-2.0 * v.ub[0]));
        }
        if side.hi >= INF {
            v.ub[0] = v.ub[0].min(FAR.max(2.0 * v.lb[0]));
        }
    }
    let _part = within(crate::FIRST_POINT);
    let own = SolveOptions {
        time_limit: Some(time),
        max_nodes: FAR_NODES,
        interrupt: opts.interrupt.clone(),
        local_options: opts.local_options.clone(),
        start: opts.start.clone(),
        one_thread: opts.one_thread,
        deterministic: opts.deterministic,
        switched: opts.switched,
        ..SolveOptions::default()
    };
    search_nonlinear(&near, &own).ok()?.x
}

/// Where the open columns have gone in `x`, a point of [`far`], in whole numbers, coarse ones
/// first.
fn directions(x: &[f64], open: &[Interval]) -> Vec<BTreeMap<usize, i64>> {
    let gone = |j: usize| match open[j] {
        side if (x[j] > 0.0 && side.hi >= INF) || (x[j] < 0.0 && side.lo <= -INF) => x[j],
        _ => 0.0,
    };
    let most = (0..x.len()).fold(0.0f64, |m, j| m.max(gone(j).abs()));
    if most < 0.5 * FAR {
        return Vec::new();
    }
    let parts = [1.0, 2.0, 8.0, 64.0, 1024.0].map(|parts| {
        let all = (0..x.len()).map(|j| (j, (gone(j) / most * parts).round() as i64));
        all.filter(|(_, by)| *by != 0).collect::<BTreeMap<_, _>>()
    });
    let mut all: Vec<_> = parts.into_iter().filter(|d| d.len() > 1).collect();
    all.dedup();
    all
}

/// The nearest to what `v` says in the box of `model`, whole where it has to be.
fn inside(model: &ModelRepr, v: impl Fn(&VarInfo) -> f64) -> Vec<f64> {
    (model.variables.iter())
        .map(|var| {
            let at = v(var).max(var.lb[0]).min(var.ub[0]);
            match var.var_type {
                VarType::Continuous => at,
                _ if at.ceil() <= var.ub[0] => at.ceil(),
                _ => at.floor(),
            }
        })
        .collect()
}

/// What is not further out than the LP layer's infinity.
fn sides(lo: f64, hi: f64) -> Interval {
    let side = |v: f64| match v {
        v if v <= -INF => f64::NEG_INFINITY,
        v if v >= INF => f64::INFINITY,
        v => v,
    };
    Interval::new(side(lo), side(hi))
}

/// Whether the objective has an open side in the box `open`, each term by itself.
fn falls_in(model: &ModelRepr, open: &[Interval]) -> bool {
    let own = forward_propagate(&model.arena, model.objective, open)[model.objective.0];
    match model.objective_sense {
        ObjectiveSense::Minimize => own.lo <= -INF || own.lo.is_nan(),
        ObjectiveSense::Maximize => own.hi >= INF || own.hi.is_nan(),
    }
}

/// Whether the objective may have no end: not if it is a sum of scalars that are bounded in the
/// box of `model`.
pub(crate) fn may_fall(model: &ModelRepr) -> bool {
    let scalars = model.variables.iter().all(|v| v.size == 1);
    let given = || model.variables.iter().map(|v| sides(v.lb[0], v.ub[0]));
    scalars && check_nesting(model).is_ok() && falls_in(model, &given().collect::<Vec<_>>())
}

/// The box of `model` as presolve leaves it, if the objective may have no end in it.
fn open_box(model: &ModelRepr, until: Instant) -> Option<Vec<Interval>> {
    if !may_fall(model) {
        return None;
    }
    let mut open = fbbt_until(model, 2, 1e-3, Some(until));
    for own in &mut open {
        *own = sides(own.lo, own.hi);
    }
    (falls_in(model, &open) && !is_held(model, &open, until).unwrap_or(false)).then_some(open)
}

/// Whether the linear part of the rows holds the objective back, with each nonlinear term a
/// column of its own, as far as that is open. Then the linear program of these has no direction
/// that the objective goes down by, and no search needs to look for a curve.
fn is_held(model: &ModelRepr, open: &[Interval], until: Instant) -> Option<bool> {
    let ways = |own: &Interval| {
        let (down, up) = (own.lo <= -INF, own.hi >= INF);
        (down || own.lo.is_nan(), up || own.hi.is_nan())
    };
    let mut lp = Lines::new(&open.iter().map(ways).collect::<Vec<_>>());
    let mut scratch = FwdScratch::default();
    let mut line = |lp: &mut Lines, root| {
        let mut own = Line::new();
        for (id, by) in summands(&model.arena, root)? {
            let j = match model.arena.get(id) {
                ExprNode::Constant(_) | ExprNode::Parameter { .. } => continue,
                ExprNode::Variable { index, .. } => *index,
                _ => {
                    let all = forward_propagate_into(&model.arena, id, open, &mut scratch);
                    let (down, up) = ways(&sides(all[id.0].lo, all[id.0].hi));
                    let end = |is_open, v| if is_open { v } else { 0.0 };
                    lp.column(end(down, f64::NEG_INFINITY), end(up, f64::INFINITY))
                }
            };
            *own.entry(j).or_insert_with(Q::zero) += by;
        }
        Some(own)
    };
    let _reading = poly::until(Some(until));
    for row in &model.constraints {
        let own = line(&mut lp, row.body)?;
        if !own.is_empty() {
            lp.row(&own, row.sense)?;
        }
    }
    let mut goal = line(&mut lp, model.objective)?;
    if model.objective_sense == ObjectiveSense::Maximize {
        goal.values_mut().for_each(|v| *v = -std::mem::take(v));
    }
    let own = SolveOptions {
        time_limit: Some(until.saturating_duration_since(Instant::now())),
        ..SolveOptions::default()
    };
    let _part = within(crate::NO_END);
    let found = crate::solve(&lp.minimize(&goal)?, &own).ok()?;
    Some(found.status == SolveStatus::Optimal)
}

/// The time for a look, and when it ends.
fn time_of(opts: &SolveOptions) -> Option<(Duration, Instant)> {
    let time = clock::budget(opts.time_limit.map_or(MOST, |t| MOST.min(t / SHARE)));
    Some((time, Instant::now().checked_add(time)?))
}

/// The answer for a model whose objective has no end along a curve that is found from one of a few
/// points, and a point of it. `None` where none is found, or no point that the model accepts, and
/// while someone judges the points ([`is_judged`]).
pub(crate) fn no_end(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    if opts.judge.is_some() || is_judged() {
        return None;
    }
    let (_, until) = time_of(opts)?;
    let open = open_box(model, until)?;
    let _part = within(crate::NO_END);
    let curves = Curves::of(model, until)?;
    let mut bases: Vec<_> = opts.start.iter().cloned().collect();
    bases.extend([0.0, 1.0, -1.0].map(|v| inside(model, |_| v)));
    // Each column at the bound that it has, where a product with it has its other sign.
    let end = |v: f64, other: f64| if v.abs() < INF { v } else { other };
    bases.push(inside(model, |v| end(v.ub[0], 2.0)));
    bases.push(inside(model, |v| end(v.lb[0], -2.0)));
    bases.dedup();
    let ways = curves.ways(&open);
    [false, true].into_iter().find_map(|tight| {
        let mut all = bases.iter();
        all.find_map(|base| Some((curves.find(base, &ways, &[], tight)?, base)))
            .and_then(|(curve, base)| answer(model, opts, &curve, base))
    })
}

/// [`no_end`] from a point in a large box, and along the direction that it has gone in.
fn no_end_from_afar(model: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
    let (time, until) = time_of(opts)?;
    let open = open_box(model, until)?;
    let base = far(model, &open, time, opts)?;
    let _part = within(crate::NO_END);
    let curves = Curves::of(model, Instant::now().checked_add(time)?)?;
    let (ways, towards) = (curves.ways(&open), directions(&base, &open));
    let mut all = [false, true].into_iter();
    let curve = all.find_map(|tight| curves.find(&base, &ways, &towards, tight))?;
    answer(model, opts, &curve, &base)
}

/// The answer of `search`, which looks for a curve when it finds no bound. One that has a bound
/// after its first nodes, as most have, does nothing for it.
pub(crate) fn watched<E>(
    model: &ModelRepr,
    opts: &SolveOptions,
    search: impl FnOnce(&SolveOptions) -> Result<Solution, E>,
) -> Result<Solution, E> {
    let started = Instant::now();
    let look = opts.judge.is_none() && opts.no_end.is_none() && !is_judged();
    if !look || !may_fall(model) {
        return search(opts);
    }
    // What one search has asked another may ask again.
    let looks = Arc::new([const { OnceLock::new() }; 2]);
    let (to, of) = (Arc::clone(&looks), (model.clone(), opts.clone()));
    let ask = AskedForEnd::new(move |when| {
        let look = |look: fn(&_, &_) -> _| look(&of.0, &remaining(&of.1, started));
        let near = to[0].get_or_init(|| look(no_end)).is_some();
        near || (when == When::Late && to[1].get_or_init(|| look(no_end_from_afar)).is_some())
    });
    let own = SolveOptions {
        no_end: Some(ask.clone()),
        ..opts.clone()
    };
    let searched = search(&own)?;
    // A search that ends without a bound before it asks has time left for it.
    if searched.status == SolveStatus::Unresolved && searched.bound.is_none() {
        ask.ask(When::Late);
    }
    let found = looks.iter().find_map(|look| look.get().cloned().flatten());
    Ok(found.unwrap_or(searched))
}

fn answer(model: &ModelRepr, opts: &SolveOptions, curve: &Curve, base: &[f64]) -> Option<Solution> {
    let mut check = PointCheck::new(model).ok()?.switched(opts.switched);
    let p = point(curve, base, &mut check)?;
    if let Some(log) = &opts.log {
        let first = curve.keys().take(5).collect::<Vec<_>>();
        log.line(&format!(
            "the objective has no end along a curve of {} variables, {first:?} among them",
            curve.len()
        ));
    }
    let mut answer = unstarted(model, opts);
    (answer.x, answer.objective) = (Some(p.x), Some(p.objective));
    answer.solutions = 1;
    answer.status = SolveStatus::Unbounded;
    Some(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole as repr;
    use crate::VarType::{Continuous, Integer};
    use crate::{solve, solve_if_convex, Model, Var};
    use ObjectiveSense::{Maximize, Minimize};

    const OPEN: f64 = f64::INFINITY;

    /// A model of `vars`, each with its kind and bounds, with `f` for its objective and rows.
    fn model(
        vars: &[(VarType, f64, f64)],
        sense: ObjectiveSense,
        f: impl Fn(&[Var]) -> (crate::Expr, Vec<(f64, crate::Expr, f64)>),
    ) -> ModelRepr {
        let mut m = Model::new();
        let vars: Vec<Var> = (vars.iter())
            .map(|&(kind, lo, hi)| m.add_var(kind, lo, hi).unwrap())
            .collect();
        let (objective, rows) = f(&vars);
        for (lo, body, hi) in rows {
            m.add_constraint(lo, body, hi).unwrap();
        }
        m.set_objective(sense, objective).unwrap();
        repr(&m)
    }

    fn opts() -> SolveOptions {
        SolveOptions {
            time_limit: Some(Duration::from_secs(20)),
            ..SolveOptions::default()
        }
    }

    /// The looks at a model, the near one and the one from a point far out.
    fn looks(m: &ModelRepr) -> [Option<Solution>; 2] {
        [no_end(m, &opts()), no_end_from_afar(m, &opts())]
    }

    const FREE: (VarType, f64, f64) = (Continuous, -OPEN, OPEN);

    /// Models that go down without end, each in its own way. They ended at a limit.
    fn without_end() -> Vec<(&'static str, ModelRepr)> {
        let up = (Continuous, 0.0, OPEN);
        vec![
            ("x^3", model(&[FREE], Minimize, |v| (v[0].pow(3.0), vec![]))),
            (
                "-x^2",
                model(&[FREE], Minimize, |v| (-v[0].pow(2.0), vec![])),
            ),
            (
                "max x^3",
                model(&[FREE], Maximize, |v| (v[0].pow(3.0), vec![])),
            ),
            (
                "whole x^3",
                model(&[(Integer, -OPEN, OPEN)], Minimize, |v| {
                    (v[0].pow(3.0), vec![])
                }),
            ),
            (
                "ln at its pole",
                model(&[up], Minimize, |v| (v[0].log(), vec![])),
            ),
            (
                "1/x below 0",
                model(&[(Continuous, -OPEN, 1.0)], Minimize, |v| {
                    (1.0 / v[0], vec![])
                }),
            ),
            (
                "1/(x - 1)",
                model(&[(Continuous, 0.0, 2.0)], Maximize, |v| {
                    (1.0 / (v[0] - 1.0), vec![])
                }),
            ),
            ("-sqrt", model(&[up], Minimize, |v| (-v[0].sqrt(), vec![]))),
            (
                "tan at its pole",
                model(&[(Continuous, 1.0, 2.0)], Minimize, |v| {
                    (v[0].tan(), vec![])
                }),
            ),
            (
                "tan of a line, far from 0",
                model(&[(Continuous, 50.0, 52.0)], Maximize, |v| {
                    ((0.3 * v[0] - 1.0).tan() - v[0], vec![])
                }),
            ),
            (
                "1/sin",
                model(&[(Continuous, 3.0, 4.0)], Minimize, |v| {
                    (1.0 / v[0].sin(), vec![])
                }),
            ),
            (
                "ln cos",
                model(&[(Continuous, 0.0, 1.6)], Minimize, |v| {
                    (v[0].cos().log(), vec![])
                }),
            ),
            (
                "tan under a row",
                model(&[FREE, (Continuous, -2.0, 0.0)], Maximize, |v| {
                    (v[0].into(), vec![(-OPEN, v[0] - v[1].tan(), 0.0)])
                }),
            ),
            (
                "x y",
                model(&[FREE, FREE], Minimize, |v| (v[0] * v[1], vec![])),
            ),
            (
                "under a parabola",
                model(&[FREE, FREE], Minimize, |v| {
                    (-v[1] + 1e3 * v[0], vec![(-OPEN, v[1] - v[0].pow(2.0), 0.0)])
                }),
            ),
            (
                "on a parabola",
                model(&[FREE, FREE], Maximize, |v| {
                    (v[1] - v[0], vec![(3.0, v[1] - v[0].pow(2.0), 3.0)])
                }),
            ),
            ("on a parabola at even x", {
                let whole = (Integer, -OPEN, OPEN);
                model(&[whole, whole], Minimize, |v| {
                    (-v[1] + v[0], vec![(0.0, 4.0 * v[1] - v[0].pow(2.0), 0.0)])
                })
            }),
            (
                "log of a column",
                model(&[FREE, FREE], Minimize, |v| {
                    (-v[1], vec![(-OPEN, v[1] - v[0].exp(), 4.0)])
                }),
            ),
            (
                "x^2 - y^2 in a cone",
                model(&[FREE, FREE], Minimize, |v| {
                    let rows = vec![(-OPEN, v[1] - 2.0 * v[0], 1.0), (0.0, v[0].into(), OPEN)];
                    (v[0].pow(2.0) - v[1].pow(2.0), rows)
                }),
            ),
        ]
    }

    /// Models with an end that may look like those: a wave, a limit that is not reached, a row
    /// far out, a curve that the integers leave.
    fn with_end() -> Vec<(&'static str, ModelRepr)> {
        let up = (Continuous, 0.0, OPEN);
        vec![
            (
                "tan just short of its pole",
                model(&[(Continuous, 1.0, 1.57)], Maximize, |v| {
                    (v[0].tan(), vec![])
                }),
            ),
            (
                "tan from above",
                model(&[(Continuous, 1.0, 2.0)], Minimize, |v| {
                    (v[0].tan(), vec![(0.0, v[0].tan(), OPEN)])
                }),
            ),
            (
                "sin over its zero",
                model(&[(Continuous, 3.0, 4.0)], Minimize, |v| {
                    (v[0].sin() / (v[0].sin().pow(2.0) + 1e-3), vec![])
                }),
            ),
            (
                "x^4 - 1e6 x^3",
                model(&[FREE], Minimize, |v| {
                    (v[0].pow(4.0) - 1e6 * v[0].pow(3.0), vec![])
                }),
            ),
            (
                "-x e^-x",
                model(&[up], Minimize, |v| (-v[0] * (-v[0]).exp(), vec![])),
            ),
            (
                "-tanh",
                model(&[FREE], Minimize, |v| (-v[0].tanh(), vec![])),
            ),
            (
                "x ln x",
                model(&[up], Minimize, |v| (v[0].xlogx() - v[0], vec![])),
            ),
            (
                "x y over its rows",
                model(&[up, up], Minimize, |v| {
                    let rows = vec![(1.0, v[0] + v[1], OPEN)];
                    (v[0] * v[1] - 1.0, rows)
                }),
            ),
            (
                "a far row",
                model(&[FREE, FREE], Minimize, |v| {
                    let rows = vec![(-OPEN, v[1] - 1e5 * v[0], 0.0), (-OPEN, v[0] + v[1], 1e12)];
                    (-v[1], rows)
                }),
            ),
            ("x^2 = 2 y^2", {
                let whole = (Integer, -OPEN, OPEN);
                model(&[whole, whole], Minimize, |v| {
                    let rows = vec![(0.0, v[0].pow(2.0) - 2.0 * v[1].pow(2.0), 0.0)];
                    (v[0].into(), rows)
                })
            }),
            (
                "under sqrt",
                model(&[up, FREE], Minimize, |v| {
                    (v[0] - v[1], vec![(-OPEN, v[1] - v[0].sqrt(), 0.0)])
                }),
            ),
        ]
    }

    #[test]
    fn a_model_without_an_end_is_unbounded() {
        for (name, m) in without_end() {
            assert!(looks(&m).iter().any(Option::is_some), "{name}");
            let s = solve(&m, &opts()).unwrap();
            assert_eq!(s.status, SolveStatus::Unbounded, "{name}: {s:?}");
            assert!(s.bound.is_none(), "{name}: {s:?}");
            // Its point is one of the model.
            let p = PointCheck::new(&m).unwrap().check(&s.x.unwrap()).unwrap();
            assert_eq!(Some(p.objective), s.objective, "{name}");
        }
    }

    #[test]
    fn a_model_with_an_end_is_not() {
        for (name, m) in with_end() {
            for (k, found) in looks(&m).into_iter().enumerate() {
                assert!(found.is_none(), "{name} {k}: {found:?}");
            }
        }
    }

    /// The entry for convex models has no search that would ask.
    #[test]
    fn a_convex_model_says_so_too() {
        for f in [|v: Var| -v.sqrt(), |v: Var| (-v).exp() - v.log()] {
            let m = model(&[(Continuous, 0.0, OPEN)], Minimize, |v| (f(v[0]), vec![]));
            let s = solve_if_convex(&m, &opts(), None).unwrap().unwrap();
            assert_eq!(s.status, SolveStatus::Unbounded, "{s:?}");
        }
    }

    /// Most models have a bound and pay nothing: the search does not ask.
    #[test]
    fn a_model_with_a_bound_is_not_asked_about() {
        let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = || asked.load(std::sync::atomic::Ordering::Relaxed);
        let own = Arc::clone(&asked);
        let opts = SolveOptions {
            no_end: Some(AskedForEnd::new(move |_| {
                own.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            })),
            max_nodes: 200,
            ..opts()
        };
        let boxed = [(Continuous, -2.0, 3.0), (Continuous, -1.0, 1.0)];
        let m = model(&boxed, Minimize, |v| (v[0].sin() * v[1] - v[0], vec![]));
        solve(&m, &opts).unwrap();
        assert_eq!(count(), 0);
        let m = model(&[FREE, FREE], Minimize, |v| {
            (v[0].sin() * v[1].pow(3.0) - v[0], vec![])
        });
        solve(&m, &opts).unwrap();
        assert_eq!(count(), 2, "at the root and late");
    }

    /// Who judges the points may refuse all of them.
    #[test]
    fn not_while_someone_judges() {
        let m = model(&[FREE], Minimize, |v| (v[0].pow(3.0), vec![]));
        let _asking = crate::falls::asks_on_the_way();
        assert!(no_end(&m, &opts()).is_none());
    }
}
