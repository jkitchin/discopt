//! A solve that begins where the last one of the same `Model` ended (#2610).
//!
//! An answer holds for a model that lies within the one it is about, as
//! [`Shape::within`] sees: what had no point has none, and the bound stays a bound. Its
//! point is judged by the new model before it counts.

use crate::linear::gap_closed;
use discopt_core::bnb::point_check::{CheckedPoint, PointCheck};
use discopt_core::bnb::search_memory::{KeptAnswer, SearchMemory, Shape};
use discopt_core::bnb::spatial_build::BuildRefusal;
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::expr::{ModelRepr, ObjectiveSense};

/// `by` on `model`, unless `memory` has the answer; its bound and point help where they
/// still hold.
pub(crate) fn solve_again(
    model: &ModelRepr,
    opts: &SolveOptions,
    memory: &SearchMemory,
    by: impl FnOnce(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Result<Solution, BuildRefusal> {
    let check = |x: &[f64]| PointCheck::new(model).ok()?.check(x).ok();
    answer_again(model, opts, memory, &check, |opts| by(model, opts))
}

/// [`solve_again`] where `model` may only stand for what `by` solves: everything that the
/// points keep has to be in its rows, and `check` is the judge of a point.
pub(crate) fn answer_again<E>(
    model: &ModelRepr,
    opts: &SolveOptions,
    memory: &SearchMemory,
    check: &dyn Fn(&[f64]) -> Option<CheckedPoint>,
    by: impl FnOnce(&SolveOptions) -> Result<Solution, E>,
) -> Result<Solution, E> {
    let mut opts = SolveOptions {
        memory: Some(memory.clone()),
        ..opts.clone()
    };
    let old = memory.take_answer();
    let Some(shape) = Shape::of(model) else {
        return by(&opts);
    };
    let sign = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let (mut empty, mut bound, mut point) = (false, None, None);
    let mut holds = false;
    if let Some((column, old)) = old.and_then(|o| Some((o.shape.within(&shape)?, o))) {
        (holds, empty, bound) = (true, old.empty, old.bound);
        point = (old.point(&shape, &column, model)).and_then(|x| check(&x));
    }

    let known = |s: &Vec<f64>| {
        let same = |p: &CheckedPoint| s.iter().zip(&p.x).all(|(s, v)| s.is_nan() || s == v);
        point.as_ref().is_some_and(same)
    };

    opts.start = opts.start.take().filter(|s| !known(s));
    let whole = (opts.start.as_ref()).filter(|s| holds && s.iter().all(|v| v.is_finite()));
    let given = whole.and_then(|s| check(s));
    empty &= given.is_none();
    if given.is_some() || opts.start.is_none() {
        point = match (given, point) {
            (Some(g), Some(p)) if sign * p.objective < sign * g.objective => Some(p),
            (g, p) => g.or(p),
        };

        opts.start = point.as_ref().map(|p| p.x.clone());
    }

    let done = point.as_ref().zip(bound);
    let done = done.is_some_and(|(p, b)| gap_closed(p.objective, b, &opts));
    let found = if empty || done {
        if let Some(log) = &opts.log {
            log.line("the answer of the last solve still holds");
        }
        nothing(if empty {
            SolveStatus::Infeasible
        } else {
            SolveStatus::Optimal
        })
    } else {
        by(&opts)?
    };
    let found = joined(found, bound, point.filter(|_| !empty), sign, &opts);
    if found.warning.is_some() {
        return Ok(found); // not one to build on
    }
    memory.keep_answer(KeptAnswer {
        shape,
        empty: found.status == SolveStatus::Infeasible,
        bound: found.bound,
        x: found.x.clone(),
    });
    Ok(found)
}

fn nothing(status: SolveStatus) -> Solution {
    Solution {
        method: SolveMethod::Kept,
        status,
        x: None,
        objective: None,
        bound: None,
        nodes: 0,
        rejected_points: 0,
        local_calls: 0,
        local_improvements: 0,
        local_iterations: 0,
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: false,
        warning: None,
        solutions: 0,
    }
}

/// `found` with what was known before, where that is better.
fn joined(
    mut found: Solution,
    bound: Option<f64>,
    point: Option<CheckedPoint>,
    sign: f64,
    opts: &SolveOptions,
) -> Solution {
    if let Some(p) = point {
        let better = |v: f64| sign * p.objective < sign * v;
        if found.objective.is_none_or(better) {
            crate::withdraw_infeasible(&mut found, &p, opts);
            found.objective = Some(p.objective);
            found.x = Some(p.x);
            found.solutions = found.solutions.max(1);
        }
    }
    let open = !matches!(
        found.status,
        SolveStatus::Infeasible | SolveStatus::Unbounded | SolveStatus::InfeasibleOrUnbounded
    );
    if let Some(b) = bound.filter(|_| open) {
        let best = found.bound.map_or(b, |f| sign * (sign * f).max(sign * b));
        // Within the tolerances a point can beat the bound.
        let value = found.objective.map(|v| sign * v);
        found.bound = Some(sign * value.map_or(sign * best, |v| v.min(sign * best)));
        if found.objective.is_some_and(|v| gap_closed(v, best, opts)) {
            found.status = SolveStatus::Optimal;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use crate::{Constr, Expr, Model, ObjectiveSense, Outcome, SolveStatus, Var, VarType};
    use std::sync::Mutex;

    const INF: f64 = f64::INFINITY;

    fn searched(answer: (bool, Option<f64>, Option<f64>), start: Option<f64>) -> Option<Vec<f64>> {
        use super::{KeptAnswer, SearchMemory, Shape};
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, 0.0, 10.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 1.0 * x).unwrap();
        let model = crate::kept::Kept::of(&m, None).split().0;
        let memory = SearchMemory::default();
        memory.keep_answer(KeptAnswer {
            shape: Shape::of(&model).unwrap(),
            empty: answer.0,
            bound: answer.1,
            x: answer.2.map(|x| vec![x]),
        });
        let opts = crate::SolveOptions {
            start: start.map(|x| vec![x]),
            ..Default::default()
        };
        let mut seen = None;
        super::solve_again(&model, &opts, &memory, |_, opts| {
            seen = Some(opts.start.clone().unwrap_or_default());
            Ok(super::nothing(SolveStatus::Unresolved))
        })
        .unwrap();
        seen
    }

    #[test]
    fn a_start_does_not_undo_an_answer_but_may_contradict_it() {
        let proved = (false, Some(5.0), Some(5.0));
        for start in [None, Some(5.0), Some(7.0), Some(-3.0), Some(f64::NAN)] {
            assert_eq!(searched(proved, start), None, "{start:?}");
        }
        assert_eq!(searched(proved, Some(1.0)), Some(vec![1.0]));
        let empty = (true, None, None);
        for start in [None, Some(-3.0), Some(f64::NAN)] {
            assert_eq!(searched(empty, start), None, "{start:?}");
        }
        assert_eq!(searched(empty, Some(1.0)), Some(vec![1.0]));
    }

    #[test]
    fn an_open_search_begins_at_the_better_point() {
        let open = (false, Some(0.0), Some(5.0));
        assert_eq!(searched(open, None), Some(vec![5.0]));
        assert_eq!(searched(open, Some(7.0)), Some(vec![5.0]));
        assert_eq!(searched(open, Some(2.0)), Some(vec![2.0]));
        assert_eq!(searched(open, Some(-3.0)), Some(vec![-3.0]));
        assert_eq!(searched(open, Some(f64::NAN)), Some(vec![5.0]));
    }

    #[test]
    fn a_model_that_keeps_its_start_goes_on_all_the_same() {
        let (mut m, x, _) = hard(4);
        m.set_start(&[(x[0], 1.0)]).unwrap();
        let lines = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let log = crate::Log::new(move |line: &str| sink.lock().unwrap().push(line.into()));
        m.set_log(Some(log));
        let held = || {
            let lines = lines.lock().unwrap();
            lines.iter().filter(|l| l.contains("still holds")).count()
        };
        let first = m.solve().unwrap();
        assert_eq!(held(), 0);

        close(&first, &m.solve().unwrap());
        assert_eq!(held(), 1);
    }

    /// A point that passes stays, whatever the new search says.
    #[test]
    fn no_point_is_dropped_for_infeasible() {
        use discopt_core::bnb::point_check::CheckedPoint;
        let point = || CheckedPoint {
            x: vec![2.0],
            objective: 4.0,
            excess: 5e-7,
        };
        let opts = crate::SolveOptions::default();
        let run = |point| {
            let s = super::nothing(SolveStatus::Infeasible);
            super::joined(s, Some(1.0), point, 1.0, &opts)
        };
        let s = run(Some(point()));
        assert_eq!(
            (s.status, s.objective),
            (SolveStatus::Unresolved, Some(4.0))
        );
        assert_eq!((s.x, s.bound), (Some(vec![2.0]), Some(1.0)));
        assert_eq!(s.refuted, Some(s.method));
        let s = run(None);
        assert_eq!((s.status, s.bound), (SolveStatus::Infeasible, None));
    }

    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }

        fn half(&mut self, lo: i64, hi: i64) -> f64 {
            (lo + self.below((hi - lo + 1) as u64) as i64) as f64 / 2.0
        }
    }

    /// Trees and bases used so far.
    fn used(m: &Model) -> (usize, usize) {
        let memory = m.memory.lock().unwrap();
        memory.as_ref().map_or((0, 0), |k| k.used())
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Class {
        Linear,
        Convex,
        Spatial,
    }

    /// `sum a x + sum q x_i x_j` as numbers, so that a new model can be written from it.
    #[derive(Clone, Default)]
    struct Quad {
        a: Vec<(usize, f64)>,
        q: Vec<(usize, usize, f64)>,
    }

    impl Quad {
        fn random(class: Class, n: usize, d: &mut Dice) -> Quad {
            let a = (0..n).map(|j| (j, d.half(-8, 8))).collect();
            let q = match class {
                Class::Linear => Vec::new(),
                Class::Convex => (0..n).map(|j| (j, j, d.half(1, 4))).collect(),
                Class::Spatial => (0..2 * n)
                    .map(|_| {
                        let (i, j) = (d.below(n as u64), d.below(n as u64));
                        (i as usize, j as usize, d.half(-6, 6))
                    })
                    .collect(),
            };
            Quad { a, q }
        }

        fn on(&self, x: &[Var]) -> Expr {
            let line = self.a.iter().map(|&(j, a)| a * x[j]).sum::<Expr>();
            line + self
                .q
                .iter()
                .map(|&(i, j, q)| q * x[i] * x[j])
                .sum::<Expr>()
        }

        fn at(&self, x: &[f64]) -> f64 {
            let line: f64 = self.a.iter().map(|&(j, a)| a * x[j]).sum();
            line + (self.q.iter())
                .map(|&(i, j, q)| q * x[i] * x[j])
                .sum::<f64>()
        }
    }

    /// A model as numbers beside the same model in memory, edited together.
    struct Pair {
        class: Class,
        vars: Vec<(VarType, f64, f64)>,
        rows: Vec<Option<(Quad, f64, f64)>>,
        cost: Quad,
        live: Model,
        x: Vec<Var>,
        c: Vec<Constr>,
    }

    impl Pair {
        fn random(class: Class, n: usize, d: &mut Dice) -> Pair {
            let mut p = Pair {
                class,
                vars: Vec::new(),
                rows: Vec::new(),
                cost: Quad::random(class, n, d),
                live: Model::new(),
                x: Vec::new(),
                c: Vec::new(),
            };
            for j in 0..n {
                let lo = d.half(-6, 0);
                let kind = [VarType::Continuous, VarType::Integer][j % 2];
                p.vars.push((kind, lo, lo + 1.0 + d.half(0, 6)));
                let (kind, lo, hi) = p.vars[j];
                p.x.push(p.live.add_var(kind, lo, hi).unwrap());
            }
            for _ in 0..2 {
                p.add_row(d);
            }
            let cost = p.cost.on(&p.x);
            p.live
                .set_objective(ObjectiveSense::Minimize, cost)
                .unwrap();
            p.live.set_option("threads", 1.0).unwrap();
            p
        }

        fn add_row(&mut self, d: &mut Dice) {
            let body = Quad::random(self.class, self.vars.len(), d);
            let hi = d.half(-6, 30);
            let lo = match self.class {
                Class::Convex => -INF,
                _ => [-INF, hi - 3.0 - d.half(0, 20)][d.below(2) as usize],
            };
            let e = body.on(&self.x);
            self.c.push(self.live.add_constraint(lo, e, hi).unwrap());
            self.rows.push(Some((body, lo, hi)));
        }

        /// The same model, written from nothing.
        fn fresh(&self) -> Model {
            let mut m = Model::new();
            let x: Vec<Var> = (self.vars.iter())
                .map(|&(kind, lo, hi)| m.add_var(kind, lo, hi).unwrap())
                .collect();
            for (body, lo, hi) in self.rows.iter().flatten() {
                m.add_constraint(*lo, body.on(&x), *hi).unwrap();
            }
            m.set_objective(ObjectiveSense::Minimize, self.cost.on(&x))
                .unwrap();
            m.set_option("threads", 1.0).unwrap();
            m.set_option("keep_search", 0.0).unwrap();
            m
        }

        fn edit(&mut self, which: u64, d: &mut Dice) {
            let j = d.below(self.vars.len() as u64) as usize;
            let k = d.below(self.rows.len() as u64) as usize;
            let (kind, mut lo, mut hi) = self.vars[j];
            match which {
                0 | 1 => {
                    // A tighter box; whole numbers stay reachable.
                    if hi - lo >= 1.0 {
                        if d.below(2) == 0 {
                            hi -= 1.0;
                        } else {
                            lo += 1.0;
                        }
                    }
                    self.vars[j] = (kind, lo, hi);
                    self.live.set_bounds(self.x[j], lo, hi).unwrap();
                }
                2 => {
                    (lo, hi) = (lo - 1.0, hi + 0.5);
                    self.vars[j] = (kind, lo, hi);
                    self.live.set_bounds(self.x[j], lo, hi).unwrap();
                }
                3 | 4 | 5 => {
                    let by = [-1.0, -2.5, 2.0][which as usize - 3];
                    if let Some((_, l, u)) = self.rows[k].as_mut() {
                        *u = (*u + by).max(*l);
                        self.live.set_sides(self.c[k], *l, *u).unwrap();
                    }
                }
                6 | 7 => self.add_row(d),
                8 => {
                    if self.rows[k].take().is_some() {
                        self.live.delete_constraint(self.c[k]).unwrap();
                    }
                }
                9 => {
                    self.cost = Quad::random(self.class, self.vars.len(), d);
                    let cost = self.cost.on(&self.x);
                    (self.live.set_objective(ObjectiveSense::Minimize, cost)).unwrap();
                }
                10 => {
                    self.vars[j].0 = VarType::Integer;
                    self.live.set_type(self.x[j], VarType::Integer).unwrap();
                }
                11 => {
                    let v = self.live.add_var(VarType::Continuous, -1.0, 2.0).unwrap();
                    self.vars.push((VarType::Continuous, -1.0, 2.0));
                    self.x.push(v);
                    let a = d.half(-4, 4);
                    self.cost.a.push((self.x.len() - 1, a));
                    self.live.set_objective_coefficient(v, a).unwrap();
                }
                _ => {} // no edit
            }
        }

        /// Whether the point of `s` meets the numbers, and has the value it says.
        fn check(&self, s: &Outcome, what: &str) {
            let Some(v) = s.objective else { return };
            let x: Vec<f64> = self.x.iter().map(|&x| s.value(x).unwrap()).collect();
            for (&(kind, lo, hi), &x) in self.vars.iter().zip(&x) {
                assert!(lo - 1e-5 <= x && x <= hi + 1e-5, "{what}");
                assert!(kind == VarType::Continuous || x == x.round(), "{what}");
            }
            for (body, lo, hi) in self.rows.iter().flatten() {
                let y = body.at(&x);
                assert!(lo - 1e-4 <= y && y <= hi + 1e-4, "{what}: {y}");
            }
            assert!(
                (self.cost.at(&x) - v).abs() <= 1e-5 * v.abs().max(1.0),
                "{what}"
            );
        }
    }

    /// Random edits with solves between them, some cut short, against a new model solved
    /// from nothing. Returns (optimal, infeasible, cut short, trees, bases, by the answer).
    fn sequences(class: Class, n: usize, cases: u64, steps: u64) -> [usize; 6] {
        let mut count = [0; 6];
        for case in 0..cases {
            let d = &mut Dice(0x51ed + 7919 * case);
            let mut p = Pair::random(class, n, d);
            for step in 0..steps {
                // Mostly edits after which a tree may stay.
                let which = [0, 1, 3, 4, 6, 7, 10, 12, 12, 2, 5, 8, 9, 11][match d.below(4) {
                    0 => d.below(14) as usize,
                    _ => d.below(9) as usize,
                }];
                p.edit(if step == 0 { 12 } else { which }, d);
                let what = format!("{class:?} case {case} step {step} edit {which}");
                let truth = p.fresh().solve().unwrap();
                assert!(
                    matches!(truth.status, SolveStatus::Optimal | SolveStatus::Infeasible),
                    "{what}: {:?}",
                    truth.status
                );
                let tol = |v: f64| 3e-4 * v.abs().max(1.0);

                let few = [1.0, 2.0, 4.0][d.below(3) as usize];
                let short = d.below(2) == 0;
                p.live
                    .set_option("max_nodes", if short { few } else { INF })
                    .unwrap();
                let s = p.live.solve().unwrap();
                p.check(&s, &what);
                match (truth.objective, s.objective) {
                    (Some(v), found) => {
                        assert_ne!(s.status, SolveStatus::Infeasible, "{what}");
                        if let Some(b) = s.bound {
                            assert!(b <= v + tol(v), "{what}: bound {b} above {v}");
                        }
                        if let Some(w) = found {
                            assert!(w >= v - tol(v), "{what}: {w} beats {v}");
                        }
                        if s.status == SolveStatus::Optimal {
                            let w = found.unwrap();
                            assert!((v - w).abs() <= tol(v), "{what}: {w} for {v}");
                        }
                    }
                    (None, found) => assert_eq!(found, None, "{what}"),
                }
                match s.status {
                    SolveStatus::Optimal => count[0] += 1,
                    SolveStatus::Infeasible => count[1] += 1,
                    _ => {
                        assert!(short, "{what}: {:?}", s.status);
                        count[2] += 1;
                    }
                }
                if !short {
                    assert_eq!(s.status, truth.status, "{what}");
                    count[5] += usize::from(s.nodes == 0 && truth.nodes > 0);
                }
            }
            count[3] += used(&p.live).0;
            count[4] += used(&p.live).1;
        }
        eprintln!("{class:?} {count:?}");
        count
    }

    #[test]
    fn linear_sequences_agree_with_new_models() {
        let [optimal, infeasible, _, trees, bases, _] = sequences(Class::Linear, 6, 25, 8);
        assert!(optimal > 100 && infeasible > 20 && trees == 0 && bases > 30);
    }

    #[test]
    fn convex_sequences_agree_with_new_models() {
        let [optimal, infeasible, _, _, _, kept] = sequences(Class::Convex, 4, 15, 7);
        assert!(optimal > 30 && infeasible > 5 && kept > 5);
    }

    #[test]
    fn spatial_sequences_agree_with_new_models() {
        let [optimal, infeasible, short, trees, _, _] = sequences(Class::Spatial, 5, 20, 7);
        assert!(optimal > 57 && infeasible > 5 && short > 4 && trees > 17);
    }

    /// Minimise an indefinite quadratic over a box and one row, which takes many nodes.
    fn hard(seed: u64) -> (Model, Vec<Var>, Constr) {
        let d = &mut Dice(seed);
        let mut m = Model::new();
        let x: Vec<Var> = (0..6)
            .map(|_| m.add_var(VarType::Continuous, -2.0, 3.0).unwrap())
            .collect();
        let mut cost = Expr::from(0.0);
        for i in 0..x.len() {
            cost += d.half(-4, 4) * x[i];
            for j in i + 1..x.len() {
                cost += d.half(-6, 6) * x[i] * x[j];
            }
        }
        let sum = x.iter().map(|&v| 1.0 * v).sum::<Expr>();
        let row = m.add_constraint(-1.0, sum, 4.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        (m, x, row)
    }

    fn close(a: &Outcome, b: &Outcome) {
        assert_eq!(
            (a.status, b.status),
            (SolveStatus::Optimal, SolveStatus::Optimal)
        );
        let (v, w) = (a.objective.unwrap(), b.objective.unwrap());
        assert!((v - w).abs() <= 3e-4 * v.abs().max(1.0), "{v} {w}");
    }

    #[test]
    fn a_limited_solve_is_continued() {
        let (mut again, mut anew, mut went_on) = (0, 0, 0);
        for seed in 1..6 {
            let whole = hard(seed).0.solve().unwrap();
            let (mut m, ..) = hard(seed);
            let mut total = 0;
            let mut last = f64::NEG_INFINITY;
            let mut s = None;
            for part in 1..4 {
                m.set_option("max_nodes", (part * whole.nodes / 4).max(1) as f64)
                    .unwrap();
                let now = m.solve().unwrap();
                assert!(now.bound.unwrap() >= last, "the bound got worse");
                last = now.bound.unwrap();
                total += now.nodes;
                s = Some(now);
                if used(&m).0 > 0 {
                    break;
                }
            }
            assert!(total > 0 && s.is_some());
            m.set_option("max_nodes", INF).unwrap();
            let end = m.solve().unwrap();
            close(&end, &whole);
            went_on += used(&m).0;
            again += end.nodes;
            anew += whole.nodes;
            eprintln!("{seed}: {} then {} for {}", total, end.nodes, whole.nodes);
        }
        assert!(went_on >= 5, "{went_on}");
        assert!(
            3 * again < 2 * anew,
            "{again} nodes after a limit, {anew} at once"
        );
    }

    #[test]
    fn a_tree_is_dropped_by_an_edit_that_adds_points() {
        let edits: [(&str, bool, fn(&mut Model, &[Var], Constr)); 9] = [
            ("none", true, |_, _, _| {}),
            ("a tighter bound", true, |m, x, _| {
                m.set_bounds(x[0], -1.0, 3.0).unwrap()
            }),
            ("a tighter side", true, |m, _, c| {
                m.set_sides(c, -1.0, 3.0).unwrap()
            }),
            ("a new row", true, |m, x, _| {
                m.add_constraint(-INF, x[0] + x[1], 3.0).unwrap();
            }),
            ("a whole number", true, |m, x, _| {
                m.set_type(x[1], VarType::Integer).unwrap()
            }),
            ("a wider bound", false, |m, x, _| {
                m.set_bounds(x[0], -2.5, 3.0).unwrap()
            }),
            ("a wider side", false, |m, _, c| {
                m.set_sides(c, -1.0, 5.0).unwrap()
            }),
            ("no row", false, |m, _, c| m.delete_constraint(c).unwrap()),
            ("another cost", false, |m, x, _| {
                m.set_objective_coefficient(x[2], 9.0).unwrap()
            }),
        ];
        for (name, stays, edit) in edits {
            let (mut m, x, c) = hard(2);
            m.set_option("max_nodes", 12.0).unwrap();
            assert_eq!(m.solve().unwrap().status, SolveStatus::NodeLimit);
            edit(&mut m, &x, c);
            m.set_option("max_nodes", INF).unwrap();
            let s = m.solve().unwrap();
            assert_eq!(used(&m).0 > 0, stays, "{name}");

            let (mut fresh, x, c) = hard(2);
            fresh.set_option("keep_search", 0.0).unwrap();
            edit(&mut fresh, &x, c);
            close(&s, &fresh.solve().unwrap());
            assert_eq!(used(&fresh), (0, 0));
        }
    }

    /// The leaves that a point closed are open again when an edit forbids the point, once
    /// and once more, down to a model without any.
    #[test]
    fn a_forbidden_point_takes_its_leaves_along() {
        let (mut m, x, _) = hard(3);
        let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();
        for round in 0..6 {
            let s = m.solve().unwrap();
            let (mut fresh, y, _) = hard(3);
            fresh.set_option("keep_search", 0.0).unwrap();
            for (a, rhs) in &rows {
                let e = a.iter().zip(&y).map(|(&a, &v)| a * v).sum::<Expr>();
                fresh.add_constraint(-INF, e, *rhs).unwrap();
            }
            close(&s, &fresh.solve().unwrap());
            assert!(
                round == 0 || used(&m).0 >= round,
                "round {round}: {:?}",
                used(&m)
            );
            // Cut off the point and a good part of the box around it.
            let a: Vec<f64> = (x.iter())
                .map(|&v| (s.value(v).unwrap() - 0.5).signum())
                .collect();
            let at: f64 = a
                .iter()
                .zip(&x)
                .map(|(a, &v)| a * s.value(v).unwrap())
                .sum();
            let e = a.iter().zip(&x).map(|(&a, &v)| a * v).sum::<Expr>();
            m.add_constraint(-INF, e, at - 1.0).unwrap();
            rows.push((a, at - 1.0));
        }
        m.set_bounds(x[0], 3.0, 3.0).unwrap();
        let sum = x.iter().map(|&v| 1.0 * v).sum::<Expr>();
        m.add_constraint(20.0, sum, INF).unwrap();
        assert_eq!(m.solve().unwrap().status, SolveStatus::Infeasible);
        // Still so with a row more, and not any longer without the last ones.
        m.add_constraint(-INF, 1.0 * x[1], 2.0).unwrap();
        let s = m.solve().unwrap();
        assert_eq!((s.status, s.nodes), (SolveStatus::Infeasible, 0));
    }

    /// Near 1e6 a point half a unit outside a bound or a row is within the tolerances. The
    /// new answer is still not the old one.
    #[test]
    fn a_point_that_only_the_tolerances_allow_is_not_an_answer() {
        let far = 1e6;
        for by_row in [false, true] {
            for curved in [false, true] {
                let mut m = Model::new();
                let x = m
                    .add_var(VarType::Continuous, far - 9.0, far + 9.0)
                    .unwrap();
                let y = m.add_var(VarType::Continuous, 0.0, 100.0).unwrap();
                let d = || x - far;
                let y_is = if curved {
                    // Not convex, and one value of `y` for each `x`.
                    y - d() * d()
                } else {
                    y - 3.0 * d()
                };
                m.add_constraint(0.0, y_is, 0.0).unwrap();
                m.set_objective(ObjectiveSense::Maximize, y + far * far)
                    .unwrap();
                let first = m.solve().unwrap();
                assert_eq!(first.status, SolveStatus::Optimal);
                for at in [far + 2.0, far + 2.5, far + 2.25] {
                    if by_row {
                        m.set_bounds(x, far - 9.0, far + 9.0).unwrap();
                        m.add_constraint(at, 1.0 * x, at).unwrap();
                    } else {
                        m.set_bounds(x, at, at).unwrap();
                    }
                    let s = m.solve().unwrap();
                    let d = at - far;
                    let want = if curved { d * d } else { 3.0 * d };
                    assert_eq!(s.status, SolveStatus::Optimal);
                    let v = s.value(y).unwrap();
                    assert!((v - want).abs() < 1e-3, "{by_row} {curved} {at}: {v}");
                    if by_row {
                        break; // a second value for `x` leaves none
                    }
                }
            }
        }
    }

    #[test]
    fn forgetting_and_a_seed_start_from_nothing() {
        let (mut m, ..) = hard(4);
        let first = m.solve().unwrap();
        let s = m.solve().unwrap();
        assert_eq!(s.nodes, 0);
        close(&first, &s);
        m.forget();
        // Not the same number: searches near a point take a share of the time.
        assert!(m.solve().unwrap().nodes > 0);
        m.set_option("random_seed", 5.0).unwrap();
        assert!(m.solve().unwrap().nodes > 0);
        m.set_option("keep_search", 0.0).unwrap();
        assert!(m.solve().unwrap().nodes > 0 && m.solve().unwrap().nodes > 0);
        assert!(m.set_option("keep_search", 2.0).is_err());
    }

    #[test]
    #[cfg_attr(target_family = "wasm", ignore = "no threads")]
    fn solves_at_the_same_time_and_a_moved_model_agree() {
        let (mut m, x, _) = hard(5);
        let whole = m.solve().unwrap();
        m.forget();
        m.set_option("max_nodes", 10.0).unwrap();
        m.solve().unwrap();
        m.set_option("max_nodes", INF).unwrap();
        let all = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| all.lock().unwrap().push(m.solve()));
            }
        });
        for s in all.into_inner().unwrap() {
            close(&s.unwrap(), &whole);
        }
        let mut m = std::thread::spawn(move || m).join().unwrap();
        m.set_bounds(x[0], -2.0, 2.5).unwrap();
        let s = m.solve().unwrap();
        m.forget();
        close(&s, &m.solve().unwrap());
    }
}
