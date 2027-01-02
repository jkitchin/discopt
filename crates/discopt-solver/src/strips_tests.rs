//! Made-up functions against elimination ([`crate::boolean`]), and the parts of the method against all
//! points, one by one.

use super::*;
use crate::boolean::{solve_boolean, Answer};
use crate::nodes_tests::whole as plain;
use crate::{Expr, Model, ObjectiveSense as Sense, Var};
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::expr::VarType::Binary;

/// Pairs of variables that meet.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// Rows, columns, and if the diagonals are there too.
    Grid(usize, usize, bool),
    /// Cells of 4 by 4 in a square, as on a chip.
    Cells(usize),
    /// A grid that is closed in both directions.
    Torus(usize, usize),
}

impl Shape {
    fn pairs(self) -> (usize, Vec<(usize, usize)>) {
        let mut out = Vec::new();
        let n = match self {
            Shape::Grid(r, c, cross) => {
                for i in 0..r {
                    for j in 0..c {
                        let mut to = |a: usize, b: usize| {
                            if a < r && b < c {
                                out.push((i * c + j, a * c + b));
                            }
                        };
                        to(i + 1, j);
                        to(i, j + 1);
                        if cross {
                            to(i + 1, j + 1);
                            to(i + 1, j.wrapping_sub(1));
                        }
                    }
                }
                r * c
            }
            Shape::Torus(r, c) => {
                for i in 0..r {
                    for j in 0..c {
                        out.push((i * c + j, (i + 1) % r * c + j));
                        out.push((i * c + j, i * c + (j + 1) % c));
                    }
                }
                r * c
            }
            Shape::Cells(m) => {
                let at =
                    |i: usize, j: usize, side: usize, k: usize| ((i * m + j) * 2 + side) * 4 + k;
                for i in 0..m {
                    for j in 0..m {
                        for a in 0..4 {
                            (0..4).for_each(|b| out.push((at(i, j, 0, a), at(i, j, 1, b))));
                            if i + 1 < m {
                                out.push((at(i, j, 0, a), at(i + 1, j, 0, a)));
                            }
                            if j + 1 < m {
                                out.push((at(i, j, 1, a), at(i, j + 1, 1, a)));
                            }
                        }
                    }
                }
                8 * m * m
            }
        };
        (n, out)
    }
}

/// Coefficients: a whole number, a tenth of one, or any.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Whole,
    Tenths,
    /// Ten times as much.
    Ten,
    Any,
}

fn weight(dice: &mut Dice, kind: Kind) -> f64 {
    match kind {
        Kind::Whole => dice.below(2) as f64 * 2.0 - 1.0,
        Kind::Tenths => (dice.below(11) as f64 - 5.0) / 10.0,
        Kind::Ten => dice.below(11) as f64 - 5.0,
        Kind::Any => dice.below(1 << 20) as f64 / f64::from(1 << 19) - 1.0,
    }
}

/// `sum w_ij |x_i - x_j| + sum h_i x_i`, to be made large or small.
fn made(shape: Shape, kind: Kind, field: bool, large: bool, dice: &mut Dice) -> Model {
    let (n, pairs) = shape.pairs();
    let mut m = Model::new();
    let x: Vec<_> = (0..n).map(|_| one(&mut m)).collect();
    let mut f = Expr::from(0.0);
    for (i, j) in pairs {
        let (w, a, b) = (weight(dice, kind), x[i], x[j]);
        f = f + w * a + w * b - 2.0 * w * a * b;
    }
    for v in x.iter().filter(|_| field) {
        f = f + weight(dice, kind) * *v;
    }
    let sense = if large {
        Sense::Maximize
    } else {
        Sense::Minimize
    };
    m.set_objective(sense, f).unwrap();
    m
}

fn one(m: &mut Model) -> Var {
    m.add_var(Binary, 0.0, 1.0).unwrap()
}

fn options() -> SolveOptions {
    SolveOptions {
        time_limit: Some(Duration::from_secs(120)),
        rel_gap: 0.0,
        abs_gap: 1e-6,
        ..Default::default()
    }
}

/// The strips alone.
fn solve_by(m: &ModelRepr, widths: &[usize]) -> Option<Solution> {
    by_strips(m, &options(), &zero(m), &Plan::of(m, widths)?, widths, None)
}

fn zero(m: &ModelRepr) -> CheckedPoint {
    let x = vec![0.0; m.variables.len()];
    PointCheck::new(m).unwrap().check(&x).unwrap()
}

#[test]
fn small_graphs_have_the_value_that_elimination_gives() {
    let mut dice = Dice(0x51ED_270B);
    let shapes = [
        Shape::Grid(7, 8, false),
        Shape::Grid(4, 14, true),
        Shape::Cells(3),
        Shape::Torus(6, 7),
    ];
    let (mut checked, mut several) = (0, 0);
    for shape in shapes {
        for (kind, field, large) in [
            (Kind::Whole, false, true),
            (Kind::Tenths, true, false),
            (Kind::Any, true, true),
            (Kind::Tenths, false, true),
        ] {
            let m = plain(&made(shape, kind, field, large, &mut Dice(dice.0)));
            // Elimination needs whole numbers.
            let (same, by) = match kind {
                Kind::Tenths => (Kind::Ten, 0.1),
                _ => (kind, 1.0),
            };
            let same = plain(&made(shape, same, field, large, &mut dice));
            let Some(Answer::Solved(right)) = solve_boolean(&same, &options()) else {
                panic!("{shape:?} {kind:?}: elimination has no answer");
            };
            let right = by * right.objective.unwrap();
            // Narrow strips, so that one alone does not hold the whole graph.
            let function = Whole::of(&Net::of(&Case::of(&m).unwrap()).unwrap()).unwrap();
            let (_, cover, width) =
                covered(&function).unwrap_or_else(|| panic!("{shape:?} {kind:?}"));
            several += usize::from(cover.strips.len() > 2);
            let got = solve_by(&m, &[width, width + 3]).unwrap();
            let (value, bound) = (got.objective.unwrap(), got.bound.unwrap());
            let sign = if large { -1.0 } else { 1.0 };
            let name = format!("{shape:?} {kind:?} field {field} large {large}");
            assert!(
                sign * (bound - right) <= 1e-9,
                "{name}: bound {bound}, least {right}"
            );
            assert!(
                sign * (value - right) >= -1e-9,
                "{name}: {value} is below {right}"
            );
            if got.status == SolveStatus::Optimal {
                assert!(
                    (value - right).abs() <= 2e-6,
                    "{name}: {value}, not {right}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 14, "only {checked} of 16 were proved");
    assert!(
        several >= 12,
        "only {several} of 16 had more than two strips"
    );
}

/// Strips do not ask how a graph is drawn: both directions of each of these have narrow ones.
#[test]
fn graphs_of_several_shapes_have_narrow_strips() {
    let mut dice = Dice(0x77);
    for shape in [
        Shape::Grid(24, 24, false),
        Shape::Grid(22, 22, true),
        Shape::Grid(20, 31, true),
        Shape::Cells(9),
    ] {
        let m = plain(&made(shape, Kind::Whole, true, false, &mut dice));
        let plan = Plan::of(&m, &WIDTHS).unwrap_or_else(|| panic!("{shape:?} has no strips"));
        assert_eq!(plan.least, WIDTHS[0], "{shape:?}");
    }
}

/// An open answer of the strips goes to the tree with its point, and what both say is put together.
#[test]
fn the_tree_goes_on_from_the_strips() {
    let m = plain(&made(
        Shape::Cells(4),
        Kind::Tenths,
        false,
        true,
        &mut Dice(0x1234),
    ));
    let start = zero(&m);
    let calls = std::cell::Cell::new(0);
    let tree = |rest: &SolveOptions| {
        calls.set(calls.get() + 1);
        let given = rest.start.as_ref().expect("a point to go on from");
        let value = PointCheck::new(&m).unwrap().check(given).unwrap();
        assert!(value.objective >= start.objective);
        let mut none = crate::unstarted(&m, rest);
        none.status = SolveStatus::NodeLimit;
        Ok(none)
    };
    let free = solve(&m, &options(), &start, &tree).unwrap();
    assert_eq!((free.status, calls.get()), (SolveStatus::NodeLimit, 1));
    // No time for a proof, and none for the tree.
    let mut short = options();
    short.time_limit = Some(Duration::ZERO);
    let got = solve(&m, &short, &start, &tree).unwrap();
    assert_eq!((got.status, calls.get()), (SolveStatus::TimeLimit, 1));
    assert!(got.objective.unwrap() >= start.objective);
}

/// The function of a made-up model in whole numbers.
fn function(shape: Shape, kind: Kind, field: bool, dice: &mut Dice) -> Whole {
    let m = plain(&made(shape, kind, field, false, dice));
    Whole::of(&Net::of(&Case::of(&m).unwrap()).unwrap()).unwrap()
}

/// Strips with the narrowest front that holds the function, their cells, and that front.
fn covered(whole: &Whole) -> Option<(Cells, Cover, usize)> {
    for width in 2..=16 {
        for most in [CELL, CELL / 2] {
            let blocks = whole.blocks(most);
            let layers = layers(&blocks, whole);
            let mut cells = Cells::new(whole, &blocks, most);
            if let Some(cover) = Cover::of(whole, &blocks, &layers, &mut cells, width) {
                return Some((cells, cover, width));
            }
        }
    }
    None
}

/// Where the state of each cell of `s` is among its costs, at the point `x` of the variables inside.
fn states(s: &Strip, cells: &Cells, x: &dyn Fn(usize) -> bool) -> Vec<usize> {
    let one = |(k, c): (usize, &usize)| {
        let bits = cells.of[*c].iter().enumerate();
        s.at[k] + bits.map(|(i, &v)| usize::from(x(v)) << i).sum::<usize>()
    };
    s.cells.iter().enumerate().map(one).collect()
}

#[test]
fn a_strip_has_the_values_of_all_its_points() {
    let mut dice = Dice(0x7A31_99C5);
    let mut checked = 0;
    for shape in [
        Shape::Grid(3, 11, true),
        Shape::Grid(4, 9, false),
        Shape::Grid(7, 8, false),
    ] {
        let whole = function(shape, Kind::Any, true, &mut dice);
        let (cells, cover, _) = covered(&whole).unwrap();
        for s in cover.strips.iter().filter(|s| s.inside.len() <= 16) {
            let costs: Vec<f64> = (0..s.size).map(|_| dice.below(1000) as f64).collect();
            let (mut hard, mut soft) = (vec![0.0; s.size], vec![0.0; s.size]);
            let on = &mut Bench::default();
            let least = s.min(&costs, &mut hard, on);
            let t = 40.0;
            let weights: Vec<f64> = costs.iter().map(|c| (-c / t).exp()).collect();
            let log = s.sum(&weights, true, &mut soft, on);
            let (mut right, mut sum) = (f64::INFINITY, 0.0);
            let (mut each, mut share) = (vec![f64::INFINITY; s.size], vec![0.0; s.size]);
            for x in 0..1usize << s.inside.len() {
                let one = |v: usize| {
                    let i = s.inside.iter().position(|&u| u == v).unwrap();
                    x >> i & 1 == 1
                };
                let at = states(s, &cells, &one);
                let value: f64 = at.iter().map(|&k| costs[k]).sum();
                right = right.min(value);
                sum += (-value / t).exp();
                for k in at {
                    each[k] = each[k].min(value);
                    share[k] += (-value / t).exp();
                }
            }
            assert_eq!(least, right);
            assert_eq!(hard, each);
            assert!((log - sum.ln()).abs() < 1e-9, "{log} {}", sum.ln());
            for (k, &from) in s.at.iter().enumerate() {
                let end = s.at.get(k + 1).copied().unwrap_or(s.size);
                let all: f64 = soft[from..end].iter().sum();
                for (a, b) in soft[from..end].iter().zip(&share[from..end]) {
                    assert!((a / all - b / sum).abs() < 1e-9);
                }
            }
            let point = s.point(&costs, on, &mut dice).unwrap();
            let one = |v: usize| point[s.inside.iter().position(|&u| u == v).unwrap()];
            let at = states(s, &cells, &one);
            assert_eq!(at.iter().map(|&k| costs[k]).sum::<f64>(), right);
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked}");
}

/// The least value of a function with at most 20 variables.
fn least(whole: &Whole) -> (f64, Vec<bool>) {
    let n = whole.n();
    let of = |x: usize| (0..n).map(|i| x >> i & 1 == 1).collect::<Vec<bool>>();
    (0..1usize << n)
        .map(|x| (whole.value(&of(x)), of(x)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
}

/// The first `n` variables of a function, the others 0.
fn cut(whole: &Whole, n: usize) -> Whole {
    let tie = |v: usize| {
        if v < n {
            Tie::To(v, false)
        } else {
            Tie::Is(false)
        }
    };
    let ties: Vec<Tie> = (0..whole.n()).map(tie).collect();
    whole.tied(&ties, n).0
}

#[test]
fn bounds_hold_and_no_better_point_is_ruled_out() {
    let mut dice = Dice(0x3C6E_F372);
    let (mut ruled_out, mut met) = (0, 0);
    for round in 0..12 {
        let shape = [Shape::Grid(4, 8, false), Shape::Grid(4, 8, true)][round % 2];
        let whole = cut(&function(shape, Kind::Any, round % 3 > 0, &mut dice), 16);
        let (right, x) = least(&whole);
        let (cells, cover, _) = covered(&whole).unwrap();
        let mut open = vec![true; cover.own.len()];
        let mut climb = Climb {
            whole: &whole,
            cover: &cover,
            threads: 1,
            trade: vec![0.0; cover.size],
            open: &mut open,
            deadline: None,
            sweeps: 0,
            chance: Vec::new(),
        };
        for t in [0.3, 0.1, 0.03, 0.01] {
            // Any trade gives a bound, not only a good one.
            let mut any: Vec<f64> = (0..cover.size)
                .map(|_| dice.below(100) as f64 / 300.0)
                .collect();
            cover.centre(&mut any);
            climb
                .trade
                .iter_mut()
                .zip(&any)
                .for_each(|(a, b)| *a += t * b);
            for _ in 0..2 {
                let proof = climb.prove(right).unwrap();
                assert!(proof.bound <= right, "{} {right}", proof.bound);
                met += usize::from(proof.bound > right - 1e-3 * whole.mean);
                ruled_out += proof.ruled_out;
                climb.climb(t, 0.0);
            }
        }
        let has = |c: usize| {
            (cells.of[c].iter().enumerate())
                .map(|(i, &v)| usize::from(x[v]) << i)
                .sum::<usize>()
        };
        for c in (0..cover.of_cell.len()).filter(|&c| !cover.of_cell[c].is_empty()) {
            assert!(
                open[cover.cell_at[c] + has(c)],
                "the best point is ruled out"
            );
        }
        let (ties, left) = settled(whole.n(), &cover, &cells, &open).unwrap();
        // The smaller function has the same least value, at the same point.
        let (small, number) = whole.tied(&ties, left);
        assert_eq!(least(&small).0 + number, right);
        // Nothing is as good as what is below the least value.
        let none = climb_to_nothing(&whole, &cover, &cells, right - 0.5 * whole.mean);
        assert!(none, "a point better than the best one is left");
    }
    assert!(ruled_out > 500 && met > 10, "{ruled_out} {met}");
}

/// Whether the strips prove that nothing is at `goal` or below.
fn climb_to_nothing(whole: &Whole, cover: &Cover, cells: &Cells, goal: f64) -> bool {
    let mut open = vec![true; cover.own.len()];
    let mut climb = Climb {
        whole,
        cover,
        threads: 1,
        trade: vec![0.0; cover.size],
        open: &mut open,
        deadline: None,
        sweeps: 0,
        chance: Vec::new(),
    };
    [0.1, 0.03, 0.01].iter().any(|&t| {
        climb.climb(t, 0.0);
        climb.prove(goal).unwrap().bound > goal
            || settled(whole.n(), cover, cells, climb.open).is_none()
    })
}

#[test]
fn a_tied_function_has_the_same_values() {
    let mut dice = Dice(0x1F83_D9AB);
    for _ in 0..20 {
        let whole = function(Shape::Grid(5, 7, true), Kind::Any, true, &mut dice);
        let left = 9;
        let ties: Vec<Tie> = (0..whole.n())
            .map(|v| match dice.below(4) {
                _ if v < left => Tie::To(v, false),
                0 => Tie::Is(dice.chance(0.5)),
                _ => Tie::To(dice.below(left), dice.chance(0.5)),
            })
            .collect();
        let (small, number) = whole.tied(&ties, left);
        let now = Smaller {
            whole: small,
            number,
            ties,
        };
        for _ in 0..20 {
            let y: Vec<bool> = (0..left).map(|_| dice.chance(0.5)).collect();
            let x = now.up(&y);
            assert_eq!(whole.value(&x), now.whole.value(&y) + number);
            assert_eq!(now.down(&x), y);
        }
    }
}

#[test]
fn parts_of_a_point_are_taken_where_they_are_better() {
    let mut dice = Dice(0x5BE0_CD19);
    let mut better = 0;
    for _ in 0..30 {
        let whole = function(Shape::Grid(6, 9, false), Kind::Any, true, &mut dice);
        let (_, cover, _) = covered(&whole).unwrap();
        let seek = Seek::new(&whole, &cover, None);
        let mut any = || -> Vec<bool> { (0..whole.n()).map(|_| dice.chance(0.5)).collect() };
        let (x, y) = (any(), any());
        let (from, other) = (whole.value(&x), whole.value(&y));
        let mut p = (from, x);
        let found = seek.take(&mut p, &y, &mut Dice(5));
        assert_eq!(p.0, whole.value(&p.1));
        assert!(p.0 <= from.min(other));
        assert_eq!(found, p.0 < from);
        better += usize::from(p.0 < from.min(other));
    }
    assert!(better > 10, "{better}");
}

#[test]
fn what_does_not_fit_is_left_to_others() {
    let mut dice = Dice(0x9B05_688C);
    let none = |m: &Model| {
        let m = plain(m);
        solve_by(&m, &[13]).is_none()
    };
    // Few variables.
    assert!(none(&made(
        Shape::Grid(4, 5, false),
        Kind::Whole,
        true,
        true,
        &mut dice
    )));
    // A product of three.
    let mut m = made(Shape::Grid(6, 6, false), Kind::Whole, true, true, &mut dice);
    let more = one(&mut m);
    let (a, b) = (one(&mut m), one(&mut m));
    m.set_objective(Sense::Minimize, more * a * b - a - b)
        .unwrap();
    assert!(none(&m));
    // One that meets all others.
    let mut m = Model::new();
    let x: Vec<_> = (0..60).map(|_| one(&mut m)).collect();
    let mut f = -1.0 * x[0];
    for v in &x[1..] {
        f = f + weight(&mut dice, Kind::Any) * x[0] * *v;
    }
    m.set_objective(Sense::Minimize, f).unwrap();
    assert!(none(&m));
    // The option.
    let m = plain(&made(
        Shape::Grid(7, 7, false),
        Kind::Whole,
        true,
        true,
        &mut dice,
    ));
    let mut off = options();
    assert!(solve_by(&m, &[13]).is_some());
    off.extra.strips = false;
    assert!(solve(&m, &off, &zero(&m), &|_| unreachable!()).is_none());
}
