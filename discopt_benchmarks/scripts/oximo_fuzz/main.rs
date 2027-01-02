//! Random models against the claims that discopt's Rust solver makes about them.
//!
//! See README.md for how to build and run it and for what the findings mean.

// The models in SCIP's dialect.
#![cfg_attr(not(feature = "others"), allow(dead_code))]

mod generate;
mod spec;

use generate::{Dice, FAMILIES};
use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions, DiscoptPersistent};
#[cfg(feature = "others")]
use oximo_highs::{Highs, HighsOptions};
#[cfg(feature = "others")]
use oximo_scip::{Scip, ScipOptions};
use oximo_solver::{
    Solver, SolverError, SolverResult, TerminationStatus as T, UniversalOptionsExt,
};
use spec::{Head, Spec, E};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The most that a solver's point may violate a side by, relative to a side above 1. The
/// solver's own limit is 1e-6.
const POINT: f64 = 1.01e-6;
/// The most that a point used as evidence may, relative to a side above 1: a few roundings.
const STRICT: f64 = 1e-14;

struct Args {
    families: Vec<String>,
    seeds: std::ops::Range<u64>,
    time: Duration,
    jobs: usize,
    shrink: bool,
    show: bool,
    soft: bool,
    /// For the other solvers, 0 to leave them out.
    others: Duration,
    /// Stop to take new models after this.
    budget: Duration,
}

/// What a solver says about a model.
#[derive(Clone, Debug)]
struct Claim {
    status: T,
    point: Option<Vec<f64>>,
    objective: Option<f64>,
    bound: Option<f64>,
    seconds: f64,
    points: Vec<Vec<f64>>,
    duals: Option<Duals>,
}

/// By row, variable and cone; a cone at its apex has none.
#[derive(Clone, Debug)]
struct Duals {
    rows: Vec<f64>,
    reduced: Vec<f64>,
    cones: Vec<Option<Vec<f64>>>,
}

impl Duals {
    /// `places` are the constraints that each row became, two for a nonlinear one with two sides.
    fn of(r: &SolverResult, spec: &Spec, places: &[std::ops::Range<usize>]) -> Option<Self> {
        r.dual_status
            .eq(&oximo_solver::DualStatus::FeasiblePoint)
            .then(|| {
                let one = |k| {
                    r.dual
                        .get(oximo_core::ConstraintId(k as u32))
                        .unwrap_or(f64::NAN)
                };
                let row = |k: usize| places[k].clone().map(one).sum();
                let own = |k| {
                    r.reduced_costs
                        .get(oximo_core::VarId(k as u32))
                        .unwrap_or(f64::NAN)
                };
                let cone = |k| {
                    r.soc_dual
                        .get(oximo_core::SocConstraintId(k as u32))
                        .map(<[f64]>::to_vec)
                };
                Duals {
                    rows: (0..spec.rows.len()).map(row).collect(),
                    reduced: (0..spec.vars.len()).map(own).collect(),
                    cones: (0..spec.cones.len()).map(cone).collect(),
                }
            })
    }
}

impl Claim {
    fn of(r: &SolverResult, seconds: f64) -> Self {
        let vector = |s: &oximo_solver::SolutionPoint| {
            let n = s.primal.len();
            let at = |k| {
                s.primal
                    .get(oximo_core::VarId(k as u32))
                    .unwrap_or(f64::NAN)
            };
            (0..n).map(at).collect::<Vec<f64>>()
        };
        let points: Vec<Vec<f64>> = r.solutions.iter().map(vector).collect();
        Claim {
            status: r.termination.clone(),
            point: points.first().cloned(),
            objective: r.objective(),
            bound: r.best_bound,
            seconds,
            points,
            duals: None,
        }
    }
}

/// How much a finding means. `Hard` ones are proven here: a point that disproves a claim.
/// `Soft` ones are a disagreement with another solver, which may be the one that is wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Weight {
    Hard,
    Soft,
}

type Finding = (Weight, String, String);

fn build(spec: &Spec) -> Model {
    build_with_places(spec).0
}

/// And the constraints that each row became.
fn build_with_places(spec: &Spec) -> (Model, Vec<std::ops::Range<usize>>) {
    let m = Model::untyped("fuzz");
    let places = {
        let xs = spec::write_vars(spec, &m);
        spec::write_bodies(spec, &m, &xs, &mut |v| m.__constant(v).as_dynamic())
    };
    (m, places)
}

fn discopt_options(seed: u64, time: Duration) -> DiscoptOptions {
    let plain = DiscoptOptions::default()
        .time_limit(time)
        .threads(1)
        .duals(false);
    match seed % 4 {
        0 => plain,
        1 => plain.rel_gap(1e-6),
        2 => plain.rel_gap(1e-8).abs_gap(1e-8),
        _ => plain.rel_gap(1e-6).solutions(3),
    }
}

/// What an error is worth: a model that is refused by name, as for a value past 1e20, has no
/// wrong answer. Everything else that is not an answer is a defect.
fn weight_of(why: &str) -> Weight {
    match why.contains("refused: ") {
        true => Weight::Soft,
        false => Weight::Hard,
    }
}

/// Run `solve`, with a panic as an error of its own.
fn guarded(solve: impl FnOnce() -> Result<SolverResult, SolverError>) -> Result<Claim, String> {
    let begun = Instant::now();
    match catch_unwind(AssertUnwindSafe(solve)) {
        Ok(Ok(r)) => Ok(Claim::of(&r, begun.elapsed().as_secs_f64())),
        Ok(Err(why)) => Err(format!("error: {why}")),
        Err(cause) => {
            let text = cause.downcast_ref::<String>().cloned();
            let text = text.or_else(|| cause.downcast_ref::<&str>().map(ToString::to_string));
            Err(format!("panic: {}", text.unwrap_or_default()))
        }
    }
}

/// What the other solvers say, in a model of their dialect.
#[cfg(not(feature = "others"))]
fn others(_: &Spec, _: Duration) -> Vec<(&'static str, Claim)> {
    Vec::new()
}

/// What the other solvers say, in a model of their dialect.
#[cfg(feature = "others")]
fn others(spec: &Spec, time: Duration) -> Vec<(&'static str, Claim)> {
    let mut out = Vec::new();
    if let Some(theirs) = spec.for_scip() {
        let m = build(&theirs);
        let opts = ScipOptions::default()
            .time_limit(time)
            .threads(1)
            .real_param("limits/gap", 1e-7)
            .real_param("numerics/feastol", 1e-8);
        if Scip::new().validate_model(&m, &opts).is_supported() {
            if let Ok(c) = guarded(|| Scip::new().solve(&m, &opts)) {
                out.push(("scip", c));
            }
        }
    }
    if spec.is_linear() && spec.sets.is_empty() && spec.switches.is_empty() {
        let m = build(spec);
        let opts = HighsOptions::default()
            .time_limit(time)
            .threads(1)
            .mip_gap(1e-7);
        if Highs::default().validate_model(&m, &opts).is_supported() {
            if let Ok(c) = guarded(|| Highs::default().solve(&m, &opts)) {
                out.push(("highs", c));
            }
        }
    }
    out
}

/// Points to try to disprove the claims with, all of them feasible up to [`STRICT`].
fn evidence(spec: &Spec, seen: &[Vec<f64>], seed: u64) -> Vec<Vec<f64>> {
    let mut dice = Dice::new(seed ^ 0x5eed);
    let mut out: Vec<Vec<f64>> = Vec::new();
    let sign = if spec.maximize { -1.0 } else { 1.0 };
    let value = |x: &[f64]| sign * spec.objective.at(x);
    let snap = |x: &[f64]| -> Vec<f64> {
        let round = |(t, v): (&f64, &spec::V)| match v.kind {
            k if k.is_whole() => t.round(),
            spec::Kind::Real => t.clamp(v.lo, v.hi),
            _ => *t,
        };
        x.iter().zip(&spec.vars).map(round).collect()
    };
    for x in spec.planted.iter().chain(seen) {
        if x.len() == spec.vars.len() && x.iter().all(|t| !t.is_nan()) {
            out.extend([x.clone(), snap(x)]);
        }
    }
    let draw = |dice: &mut Dice, v: &spec::V| {
        let (lo, hi) = (v.lo.max(-20.0).min(v.hi), v.hi.min(20.0).max(v.lo));
        let t = match dice.below(6) {
            0 => lo,
            1 => hi,
            _ => lo + (hi - lo) * dice.unit(),
        };
        let t = if v.kind.is_whole() { t.round() } else { t };
        match v.kind {
            spec::Kind::Semi(_) | spec::Kind::SemiInt(_) if dice.below(2) == 0 => 0.0,
            _ => t,
        }
    };
    for _ in 0..400 {
        out.push(spec.vars.iter().map(|v| draw(&mut dice, v)).collect());
    }
    out.retain(|x| spec.violation(x, true) <= STRICT);
    out.sort_by(|a, b| value(a).total_cmp(&value(b)));
    out.truncate(3);
    // Walk downhill from the best ones.
    for x in &mut out {
        let mut step = 1.0;
        let mut best = value(x);
        for _ in 0..250 {
            let mut y = x.clone();
            for _ in 0..=dice.below(2) {
                let k = dice.below(y.len() as u64) as usize;
                let v = &spec.vars[k];
                y[k] += step * (2.0 * dice.unit() - 1.0) * (1.0 + y[k].abs());
                y[k] = if v.kind.is_whole() {
                    y[k].round()
                } else {
                    y[k].clamp(v.lo, v.hi)
                };
            }
            if value(&y) < best && spec.violation(&y, true) <= STRICT {
                best = value(&y);
                *x = y;
                step = (step * 1.5_f64).min(4.0);
            } else {
                step = (step * 0.93_f64).max(1e-9);
            }
        }
    }
    out
}

/// Whether `x` is still `better` where its rows are missed the least.
///
/// A miss within [`STRICT`] can be worth much. Where `x^2 = 5e-16` is what a row leaves, 2.2e-8 is
/// right and 3e-7 misses the row by 9e-14, which is 9e-15 of a side of 10. A bound of -4e-8 on
/// `-x` is not wrong then. So each variable in turn is the first to move, by 1e-6 at most, to
/// where the miss is least. One of the ways that end at the least of all, or at a rounding, must
/// keep what makes `x` better. A point that no move improves counts as it is.
fn better_on_its_rows(spec: &Spec, x: &[f64], better: &dyn Fn(&[f64]) -> bool) -> bool {
    let n = x.len();
    let way = |first: usize| {
        let (mut at, mut miss) = (x.to_vec(), spec.violation(x, true));
        for k in (0..n).map(|j| (first + j) % n) {
            if spec.vars[k].kind.is_whole() {
                continue;
            }
            let mut step = 1e-6 * x[k].abs().max(1.0);
            for _ in 0..45 {
                for by in [step, -step] {
                    let mut y = at.clone();
                    y[k] += by;
                    let v = spec.violation(&y, true);
                    if v < miss {
                        (at, miss) = (y, v);
                    }
                }
                step *= 0.5;
            }
        }
        (miss, at)
    };
    let ways: Vec<(f64, Vec<f64>)> = (0..n).map(way).collect();
    let least = ways.iter().map(|w| w.0).fold(f64::INFINITY, f64::min);
    let least = least.max(4.0 * f64::EPSILON);
    ways.iter().any(|(miss, y)| *miss <= least && better(y))
}

/// Check what one solver claims.
fn audit(spec: &Spec, c: &Claim, gaps: (f64, f64), proof: &[Vec<f64>], out: &mut Vec<Finding>) {
    let sign = if spec.maximize { -1.0 } else { 1.0 };
    for x in &c.points {
        let off = spec.violation(x, false);
        // `8 / 3` is no number here, so the least `x` of `sqrt(1.5 x - 4)` has no value.
        let edge = || {
            let near = |k: usize, by: f64| {
                let mut y = x.clone();
                y[k] += by * f64::EPSILON * y[k].abs();
                spec.violation(&y, false) <= POINT
            };
            (0..x.len()).any(|k| near(k, 4.0) || near(k, -4.0))
        };
        // The solver keeps a point if a move of 1e-6 of itself repairs its rows, and next to the
        // end of a domain only the end may do: `asin(t) <= -1.5708` at `t = 1e-9 - 1`.
        let end = || {
            let after = |k: usize, by: f64| {
                let mut y = x.clone();
                y[k] += by * y[k].abs();
                spec.violation(&y, false)
            };
            let one = |k: usize, far: f64| {
                let (mut inside, mut outside) = (0.0, far);
                after(k, far) == f64::INFINITY
                    && (0..60).any(|_| {
                        let by = 0.5 * (inside + outside);
                        let v = after(k, by);
                        *(if v == f64::INFINITY {
                            &mut outside
                        } else {
                            &mut inside
                        }) = by;
                        v <= POINT
                    })
            };
            (0..x.len()).any(|k| one(k, 1e-6) || one(k, -1e-6))
        };
        let (weight, kind) = match spec.tells(x) {
            false => (Weight::Soft, "infeasible point past 1e12"),
            true if off == f64::INFINITY && edge() => (Weight::Soft, "a digit out of a domain"),
            true if POINT < off && off < 1e-3 && end() => (Weight::Soft, "at the end of a domain"),
            true => (Weight::Hard, "infeasible point"),
        };
        if off > POINT {
            out.push((weight, kind.into(), format!("{off:e} at {x:?}")));
        }
    }
    let mut hard = |kind: &str, text: String| out.push((Weight::Hard, kind.into(), text));
    if matches!(c.status, T::Optimal | T::Feasible) && c.point.is_none() {
        hard("no point", format!("{:?} without a point", c.status));
    }
    if let (Some(x), Some(v)) = (&c.point, c.objective) {
        let own = spec.objective.at(x);
        // What a few last digits of the point are worth: at `log(sin(x))` near a pole, much.
        let digits = (0..x.len()).map(|k| {
            let mut y = x.clone();
            y[k] += 8.0 * f64::EPSILON * y[k];
            (spec.objective.at(&y) - own).abs()
        });
        let room = digits.fold(0.0, |a, b| if b.is_nan() { f64::INFINITY } else { a + b });
        let known = !spec.objective.turns(x);
        if known && (own - v).abs() > 1e-6 * own.abs().max(1.0) + room {
            hard("wrong objective", format!("{v} for {own} at {x:?}"));
        }
    }
    if let (Some(v), Some(b)) = (c.objective, c.bound) {
        if sign * b > sign * v {
            hard("bound beyond the objective", format!("{b} and {v}"));
        }
        let gap = (v - b).abs();
        if c.status == T::Optimal && gap > gaps.0.max(gaps.1 * v.abs().max(b.abs())) * 1.01 + 1e-9 {
            hard("optimal with a gap", format!("{v}, bound {b}"));
        }
    }
    if c.status == T::Optimal && c.bound.is_none() {
        hard("optimal without a bound", format!("{:?}", c.objective));
    }
    if let Some(x) = proof.first() {
        if matches!(c.status, T::Infeasible | T::InfeasibleOrUnbounded) {
            let worst = spec.violation(x, true);
            hard(
                "false infeasible",
                format!("{x:?} is feasible, off by {worst:e}"),
            );
        }
        if let Some(b) = c.bound {
            let value = |x: &[f64]| sign * spec.objective.at(x);
            let better = |x: &[f64]| sign * b > value(x) + 1e-7 * value(x).abs().max(1.0);
            let mut beyond: Vec<&Vec<f64>> = proof.iter().filter(|x| better(x)).collect();
            beyond.sort_by(|x, y| value(x).total_cmp(&value(y)));
            let holds = beyond.iter().find(|x| better_on_its_rows(spec, x, &better));
            let (weight, kind) = match holds {
                Some(_) => (Weight::Hard, "false bound"),
                None => (Weight::Soft, "bound beyond a point off its rows"),
            };
            if let Some(x) = holds.or(beyond.first()) {
                let text = format!("{b}, but a point has {}", sign * value(x));
                out.push((weight, kind.into(), text));
            }
        }
    }
}

/// Compare a claim with that of another solver, unless a point disproves the other one.
fn compare(
    spec: &Spec,
    c: &Claim,
    name: &str,
    other: &Claim,
    proof: &[Vec<f64>],
    out: &mut Vec<Finding>,
) {
    let sign = if spec.maximize { -1.0 } else { 1.0 };
    let mut soft = |kind: &str, text: String| out.push((Weight::Soft, kind.into(), text));
    let ends = |s: &T| matches!(s, T::Infeasible | T::Unbounded | T::InfeasibleOrUnbounded);
    let good = |c: &Claim| {
        c.point
            .as_ref()
            .is_some_and(|x| spec.violation(x, false) <= POINT)
    };
    let known = proof
        .iter()
        .map(|x| sign * spec.objective.at(x))
        .fold(f64::INFINITY, f64::min);
    match (&c.status, &other.status) {
        (T::Optimal, T::Optimal) => {
            let (Some(v), Some(w)) = (c.objective, other.objective) else {
                return;
            };
            let off = sign * (v - w);
            let room = 2e-4 * v.abs().max(w.abs()).max(1.0);
            if off > room && good(other) {
                soft(
                    "worse than another solver",
                    format!("{v}, {name} {w} at {:?}", other.point),
                );
            } else if off < -room && known >= sign * w - room {
                soft(
                    "better than another solver",
                    format!("{v} at {:?}, {name} {w}", c.point),
                );
            }
        }
        (a, b) if a != b && (ends(a) || *a == T::Optimal) && (ends(b) || *b == T::Optimal) => {
            let either = T::InfeasibleOrUnbounded;
            let refuted = match b {
                T::Infeasible => !proof.is_empty(),
                T::Optimal => !good(other),
                _ => false,
            };
            let vague = (*a == either && ends(b)) || (*b == either && ends(a));
            if !refuted && !vague {
                soft(
                    "another status",
                    format!("{a:?}, {name} {b:?} {:?}", other.objective),
                );
            }
        }
        (T::TimeLimit | T::Feasible | T::Other(_), b) if ends(b) || *b == T::Optimal => {
            let text = format!("{:?}, {name} {b:?} {:?}", c.status, other.objective);
            soft("undecided", format!("{text} in {:.2} s", other.seconds));
        }
        _ => {}
    }
}

/// Whether every choice is made, so that the solution has multipliers.
fn is_smooth(spec: &Spec) -> bool {
    let real = spec.vars.iter().all(|v| v.kind == spec::Kind::Real);
    real && spec.sets.is_empty() && spec.switches.is_empty()
}

/// The conditions that multipliers of a solution fulfil, with slopes by differences: at `x` the
/// slope of the objective is the sum of those of the rows and cones times their multipliers and
/// of the reduced cost; each has the sign of the side it holds, and is 0 where it holds none.
fn audit_duals(spec: &Spec, x: &[f64], d: &Duals, out: &mut Vec<Finding>) -> bool {
    /// Of the largest term of a sum. A solution is not exactly one.
    const OFF: f64 = 1e-2;
    let sign = if spec.maximize { -1.0 } else { 1.0 };
    let slope = |e: &E, k: usize| -> Option<f64> {
        let h = 1e-6 * x[k].abs().max(1.0);
        let at = |t: f64| {
            let mut y = x.to_vec();
            y[k] += t;
            e.at(&y)
        };
        let (up, down) = ((at(h) - at(0.0)) / h, (at(0.0) - at(-h)) / h);
        // Not at a kink, nor at the end of a domain.
        let smooth = (up - down).abs() <= 1e-4 * up.abs().max(down.abs()).max(1.0);
        smooth.then_some((up + down) / 2.0)
    };
    let mut parts: Vec<(&E, f64)> = Vec::new();
    let mut found: Vec<String> = Vec::new();
    let side = |v: f64, lo: f64, hi: f64| {
        let near = |s: f64| (v - s).abs() <= 1e-4 * s.abs().max(1.0);
        (near(lo), near(hi))
    };
    // `y` as a minimum has it: up at the lower side, down at the upper one.
    let wrong = |y: f64, (low, high): (bool, bool), size: f64| {
        let y = sign * y;
        (y > OFF * size && !low) || (y < -OFF * size && !high)
    };
    let of_objective: Option<Vec<f64>> = (0..x.len()).map(|k| slope(&spec.objective, k)).collect();
    let Some(aim) = of_objective else {
        return false;
    };
    let size = aim.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    for (k, (r, &y)) in spec.rows.iter().zip(&d.rows).enumerate() {
        let v = r.body.at(x);
        let Some(steep) = (0..x.len())
            .map(|j| slope(&r.body, j))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let steep = steep.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-3);
        if y.is_nan() || wrong(y * steep, side(v, r.lo, r.hi), size) {
            found.push(format!("row {k} has {y} at {v}"));
        }
        parts.push((&r.body, y));
    }
    for ((terms, head), z) in spec.cones.iter().zip(&d.cones) {
        let Some(z) = z else { return false };
        let heads: Vec<&E> = match head {
            Head::One(t) => vec![t],
            Head::Two(u, v) => vec![u, v],
        };
        parts.extend(
            heads
                .into_iter()
                .chain(terms)
                .zip(z.iter().map(|z| sign * z)),
        );
    }
    for (k, v) in spec.vars.iter().enumerate() {
        let own = d.reduced[k];
        if own.is_nan() || (v.lo < v.hi && wrong(own, side(x[k], v.lo, v.hi), size)) {
            found.push(format!("x{k} = {} has {own}", x[k]));
        }
        let (mut sum, mut most) = (own, size.max(own.abs()));
        for &(e, y) in parts.iter().filter(|p| p.1 != 0.0) {
            let Some(g) = slope(e, k) else { return false };
            sum += g * y;
            most = most.max((g * y).abs());
        }
        if (sum - aim[k]).abs() > OFF * most {
            found.push(format!("slope {} of x{k}, multipliers make {sum}", aim[k]));
        }
    }
    if !found.is_empty() {
        out.push((
            Weight::Soft,
            "multipliers".into(),
            format!("{} at {x:?}: {d:?}", found.join("; ")),
        ));
    }
    true
}

fn gaps(seed: u64) -> (f64, f64) {
    match seed % 4 {
        0 => (1e-6, 1e-4),
        1 | 3 => (1e-6, 1e-6),
        _ => (1e-8, 1e-8),
    }
}

/// Everything there is to find out about one model, and discopt's claim.
fn examine(
    spec: &Spec,
    seed: u64,
    time: Duration,
    ask: Duration,
) -> (Vec<Finding>, Option<Claim>, usize) {
    let mut out = Vec::new();
    let (m, places) = build_with_places(spec);
    let mut opts = discopt_options(seed, time);
    let smooth = is_smooth(spec);
    if smooth {
        opts = opts.duals(true);
    }
    let mut duals = None;
    let mut found = guarded(|| {
        let r = Discopt::new().solve(&m, &opts)?;
        duals = Duals::of(&r, spec, &places);
        Ok(r)
    });
    if matches!(&found, Err(why) if why.contains("no finite bound") || why.contains("No finite")) {
        // A pool needs finite bounds.
        opts.solutions = None;
        found = guarded(|| Discopt::new().solve(&m, &opts));
    }
    let claim = match found {
        Ok(c) => Claim { duals, ..c },
        // A function of a constant outside its domain.
        Err(why) if why.contains("is not finite") => return (out, None, 0),
        Err(why) => {
            out.push((
                weight_of(&why),
                why.split(':').next().unwrap_or("").into(),
                why.clone(),
            ));
            return (out, None, 0);
        }
    };
    if claim.seconds > time.as_secs_f64() + 3.0 {
        out.push((
            Weight::Hard,
            "over time".into(),
            format!("{:.1} s", claim.seconds),
        ));
    }
    let others = if ask.is_zero() {
        Vec::new()
    } else {
        others(spec, ask)
    };
    let mut seen = claim.points.clone();
    seen.extend(others.iter().flat_map(|o| o.1.points.clone()));
    let proof = evidence(spec, &seen, seed);
    audit(spec, &claim, gaps(seed), &proof, &mut out);
    for (name, other) in &others {
        compare(spec, &claim, name, other, &proof, &mut out);
    }
    let mut count = usize::from(!proof.is_empty()) + others.len();
    if let (T::Optimal, Some(x), true) = (&claim.status, &claim.point, smooth) {
        match &claim.duals {
            Some(d) => count += usize::from(audit_duals(spec, x, d, &mut out)),
            None => out.push((Weight::Soft, "no multipliers".into(), format!("at {x:?}"))),
        }
    }
    (out, Some(claim), count)
}

/// Solve a chain of edits of one model on a resident solver: each must end as a new solve does.
fn examine_edits(
    spec: &Spec,
    seed: u64,
    time: Duration,
) -> (Vec<Finding>, Option<Claim>, usize, Vec<Spec>) {
    let mut out = Vec::new();
    let mut dice = Dice::new(seed ^ 0xed17);
    let m = Model::untyped("edits");
    let mut now = spec.clone();
    let mut chain = vec![now.clone()];
    let mut params = Vec::new();
    let xs = spec::write_vars(&now, &m);
    spec::write_bodies(&now, &m, &xs, &mut |v| {
        let p = m.__param(format!("p{}", params.len()), v);
        params.push(p);
        p.as_dynamic()
    });
    let mut kept = DiscoptPersistent::new();
    let opts = discopt_options(seed & !3, time);
    let mut last = None;
    let mut count = 0;
    for round in 0..5 {
        if round > 0 {
            now = generate::edited(&now, &mut dice);
            chain.push(now.clone());
            for ((p, new), old) in params
                .iter()
                .zip(now.numbers())
                .zip(chain[round - 1].numbers())
            {
                if new != old {
                    p.set_param_value(new).expect("a finite number");
                }
            }
            for (x, v) in xs.iter().zip(&now.vars) {
                m.set_bounds(x.clone(), v.lo, v.hi).expect("ordered bounds");
            }
        }
        let warm = guarded(|| kept.solve(&m, &opts));
        let warm = match warm {
            Ok(c) => c,
            Err(why) => {
                out.push((
                    weight_of(&why),
                    "resident error".into(),
                    format!("round {round}: {why}"),
                ));
                break;
            }
        };
        let fresh = build(&now);
        let cold = match guarded(|| Discopt::new().solve(&fresh, &opts)) {
            Ok(c) => c,
            Err(why) => {
                // The kept model has an answer for the same numbers.
                out.push((
                    weight_of(&why),
                    "new solve error".into(),
                    format!("round {round}: {why}"),
                ));
                break;
            }
        };
        let mut seen = warm.points.clone();
        seen.extend(cold.points.clone());
        let proof = evidence(&now, &seen, seed);
        if std::env::var_os("FUZZ_TRACE").is_some() {
            println!("round {round}\n  kept {warm:?}\n  new  {cold:?}");
        }
        let mut found = Vec::new();
        audit(&now, &warm, gaps(0), &proof, &mut found);
        compare(&now, &warm, "a new solve", &cold, &proof, &mut found);
        count += 1;
        let place = |(w, kind, text): Finding| {
            (
                w,
                format!("resident {kind}"),
                format!("round {round}: {text}"),
            )
        };
        let stop = !found.is_empty();
        out.extend(found.into_iter().map(place));
        last = Some(warm);
        if stop {
            break;
        }
    }
    (out, last, count, chain)
}

/// The smallest model found that still shows a finding of the kind `kind`.
fn shrink(spec: &Spec, seed: u64, time: Duration, kind: &str, ask: Duration) -> Spec {
    let mut best = spec.clone();
    let deadline = Instant::now() + 4 * time;
    'again: while Instant::now() < deadline {
        let mut tries = best.smaller();
        tries.sort_by_key(Spec::size);
        for t in tries {
            if Instant::now() > deadline {
                break 'again;
            }
            let mut t = t;
            let off = t.planted.as_ref().map_or(0.0, |p| t.violation(p, true));
            if off.is_nan() || off > STRICT {
                t.planted = None;
            }
            if examine(&t, seed, time.min(Duration::from_secs(5)), ask)
                .0
                .iter()
                .any(|f| f.1 == kind)
            {
                best = t;
                continue 'again;
            }
        }
        break;
    }
    best
}

fn show(spec: &Spec) -> String {
    let e = |e: &E| format!("{}", Text(e));
    let mut out = String::new();
    for (k, v) in spec.vars.iter().enumerate() {
        out += &format!("    x{k} {:?} in [{:?}, {:?}]\n", v.kind, v.lo, v.hi);
    }
    let sense = if spec.maximize { "max" } else { "min" };
    out += &format!("    {sense} {}\n", e(&spec.objective));
    for r in &spec.rows {
        out += &format!("    {:?} <= {} <= {:?}\n", r.lo, e(&r.body), r.hi);
    }
    for (terms, head) in &spec.cones {
        let terms: Vec<String> = terms.iter().map(e).collect();
        let head = match head {
            Head::One(t) => format!("<= {}", e(t)),
            Head::Two(u, v) => format!("^2 <= 2 ({}) ({})", e(u), e(v)),
        };
        out += &format!("    |{}| {head}\n", terms.join(", "));
    }
    for s in &spec.sets {
        out += &format!("    sos{} {:?}\n", s.0, s.1);
    }
    for (b, when, r) in &spec.switches {
        out += &format!(
            "    x{b} = {when:?} -> {:?} <= {} <= {:?}\n",
            r.lo,
            e(&r.body),
            r.hi
        );
    }
    if let Some(p) = &spec.planted {
        out += &format!("    planted {p:?}\n");
    }
    out
}

struct Text<'a>(&'a E);

impl std::fmt::Display for Text<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |f: &mut std::fmt::Formatter<'_>, p: &[E], by: &str| {
            write!(f, "(")?;
            for (k, e) in p.iter().enumerate() {
                write!(f, "{}{}", if k > 0 { by } else { "" }, Text(e))?;
            }
            write!(f, ")")
        };
        match self.0 {
            E::N(v) => write!(f, "{v:?}"),
            E::X(k) => write!(f, "x{k}"),
            E::Add(p) => list(f, p, " + "),
            E::Mul(p) => list(f, p, "*"),
            E::Div(a, b) => write!(f, "({}/{})", Text(a), Text(b)),
            E::Pow(a, p) => write!(f, "{}^{p:?}", Text(a)),
            E::PowOf(a, b) => write!(f, "{}^{}", Text(a), Text(b)),
            E::SignPow(a, p) => write!(f, "signpow({}, {p:?})", Text(a)),
            E::CEntropy(a, b) => write!(f, "centropy({}, {})", Text(a), Text(b)),
            E::Atan2(a, b) => write!(f, "atan2({}, {})", Text(a), Text(b)),
            E::Min(a, b) => write!(f, "min({}, {})", Text(a), Text(b)),
            E::Max(a, b) => write!(f, "max({}, {})", Text(a), Text(b)),
            E::F(g, a) => write!(f, "{}({})", format!("{g:?}").to_lowercase(), Text(a)),
        }
    }
}

fn arguments() -> Args {
    let mut a = Args {
        families: FAMILIES.iter().map(ToString::to_string).collect(),
        seeds: 0..100,
        time: Duration::from_secs(5),
        jobs: 4,
        shrink: true,
        show: false,
        soft: true,
        others: Duration::from_secs(1),
        budget: Duration::from_secs(60),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--family" => a.families = value().split(',').map(Into::into).collect(),
            "--seeds" => {
                let v = value();
                let (from, to) = v.split_once("..").expect("--seeds from..to");
                a.seeds = from.parse().expect("a number")..to.parse().expect("a number");
            }
            "--time" => a.time = Duration::from_secs_f64(value().parse().expect("seconds")),
            "--others" => a.others = Duration::from_secs_f64(value().parse().expect("seconds")),
            "--budget" => a.budget = Duration::from_secs_f64(value().parse().expect("seconds")),
            "--jobs" => a.jobs = value().parse().expect("a number"),
            "--no-shrink" => a.shrink = false,
            "--hard-only" => a.soft = false,
            "--show" => a.show = true,
            _ => panic!("no such flag: {flag}"),
        }
    }
    a
}

#[derive(Default)]
struct Tally {
    models: usize,
    comparisons: usize,
    decided: usize,
    seconds: f64,
    slowest: (f64, u64),
    kinds: BTreeMap<(Weight, String), usize>,
    statuses: BTreeMap<String, usize>,
}

fn main() {
    let args = arguments();
    // A panic of the solver is a finding, reported with its model; this is for one of ours.
    std::panic::set_hook(Box::new(|what| eprintln!("panic: {what}")));
    let begun = Instant::now();
    let next = AtomicU64::new(0);
    let tallies: Mutex<BTreeMap<String, Tally>> = Mutex::default();
    let work = || loop {
        if begun.elapsed() > args.budget {
            break;
        }
        // One seed after the other, each for all families.
        let k = next.fetch_add(1, Ordering::Relaxed);
        let families = args.families.len() as u64;
        let seed = args.seeds.start.saturating_add(k / families);
        if !args.seeds.contains(&seed) {
            break;
        }
        let family = &args.families[(k % families) as usize];
        let spec = generate::model(family, seed);
        if args.show {
            println!("{family} {seed}\n{}", show(&spec));
        }
        let edits = family == "edits";
        let (found, claim, count, chain) = if edits {
            examine_edits(&spec, seed, args.time)
        } else {
            let (a, b, c) = examine(&spec, seed, args.time, args.others);
            (a, b, c, Vec::new())
        };
        if args.show {
            let opts = discopt_options(seed, args.time).verbose(true);
            let _ = guarded(|| Discopt::new().solve(&build(&spec), &opts));
            println!("{claim:?}");
            for (name, c) in if edits {
                Vec::new()
            } else {
                others(&spec, args.time)
            } {
                println!("{name}: {c:?}");
            }
        }
        let mut text = String::new();
        for (weight, kind, why) in &found {
            if *weight == Weight::Hard || args.soft {
                text += &format!("{weight:?} {family} {seed}: {kind}: {why}\n");
            }
        }
        if !text.is_empty() {
            for (k, s) in chain.iter().enumerate() {
                text += &format!("  round {k}\n{}", show(s));
            }
            if args.shrink && !edits {
                let first = &found.iter().min().expect("one").1;
                let soft = found.iter().min().expect("one").0 == Weight::Soft;
                let ask = if soft { args.others } else { Duration::ZERO };
                let small = shrink(&spec, seed, args.time, first, ask);
                let again = examine(&small, seed, args.time, ask).0;
                let why = again
                    .iter()
                    .find(|f| f.1 == *first)
                    .map_or("gone", |f| &f.2);
                text += &format!("  as small as it gets ({first}: {why})\n{}", show(&small));
            }
            println!("{text}");
        }
        let mut all = tallies.lock().expect("no panic while held");
        let t = all.entry(family.clone()).or_default();
        t.models += 1;
        t.comparisons += count;
        for f in found {
            *t.kinds.entry((f.0, f.1)).or_default() += 1;
        }
        if let Some(c) = claim {
            let decided = [
                T::Optimal,
                T::Infeasible,
                T::Unbounded,
                T::InfeasibleOrUnbounded,
            ];
            t.decided += usize::from(decided.contains(&c.status));
            *t.statuses.entry(format!("{:?}", c.status)).or_default() += 1;
            t.seconds += c.seconds;
            if c.seconds > t.slowest.0 {
                t.slowest = (c.seconds, seed);
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..args.jobs {
            let big = std::thread::Builder::new().stack_size(64 << 20);
            big.spawn_scoped(s, work).expect("a thread");
        }
    });
    let all = tallies.into_inner().expect("no panic while held");
    let (mut hard, mut comparisons) = (0, 0);
    println!("family       models  compared  decided  mean s  slowest (seed)");
    for (family, t) in &all {
        println!(
            "{family:<12} {:>6} {:>9} {:>8} {:>7.3} {:>6.2} ({})  {:?}",
            t.models,
            t.comparisons,
            t.decided,
            t.seconds / t.models as f64,
            t.slowest.0,
            t.slowest.1,
            t.statuses
        );
        for ((weight, kind), n) in &t.kinds {
            println!("    {weight:?} {kind}: {n}");
            hard += if *weight == Weight::Hard { *n } else { 0 };
        }
        comparisons += t.comparisons;
    }
    println!("{comparisons} comparisons, {hard} hard findings");
    std::process::exit(if comparisons == 0 {
        2
    } else {
        i32::from(hard > 0)
    });
}
