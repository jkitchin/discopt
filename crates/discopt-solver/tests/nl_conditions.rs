//! The logical constraints, `if`, remainder and counts of a `.nl` file, against a count of
//! all points.

use discopt_core::nl_parser::parse_nl_full;
use discopt_solver::{
    solve_nl, Function, ModelError, ModelFile, Operator, SolveOptions, SolveStatus,
};
use std::fmt::Write;
use std::path::PathBuf;

fn dice(state: &mut u64, n: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state % n
}

/// A number or a truth value (1 or 0), by opcode.
#[derive(Clone, Debug)]
enum Tree {
    N(i32),
    V(usize),
    Op(u32, Vec<Tree>),
}

/// The opcodes with a count of their operands.
const LISTS: [u32; 9] = [11, 12, 54, 59, 60, 70, 71, 74, 75];

impl Tree {
    fn write(&self, out: &mut String) {
        match self {
            Tree::N(c) => writeln!(out, "n{c}").unwrap(),
            Tree::V(j) => writeln!(out, "v{j}").unwrap(),
            Tree::Op(op, args) => {
                writeln!(out, "o{op}").unwrap();
                if LISTS.contains(op) {
                    writeln!(out, "{}", args.len()).unwrap();
                }
                args.iter().for_each(|a| a.write(out));
            }
        }
    }

    fn at(&self, x: &[f64]) -> f64 {
        let (op, args) = match self {
            Tree::N(c) => return f64::from(*c),
            Tree::V(j) => return x[*j],
            Tree::Op(op, args) => (*op, args),
        };
        let v: Vec<f64> = args.iter().map(|a| a.at(x)).collect();
        let yes = |b: bool| f64::from(u8::from(b));
        match op {
            0 => v[0] + v[1],
            1 => v[0] - v[1],
            2 => v[0] * v[1],
            4 => v[0] % v[1],
            11 => v.iter().copied().fold(f64::INFINITY, f64::min),
            12 => v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            15 => v[0].abs(),
            16 => -v[0],
            20 | 71 => yes(v.iter().any(|t| *t != 0.0)),
            21 | 70 => yes(v.iter().all(|t| *t != 0.0)),
            22 | 68 => yes(v[0] < v[1]),
            23 | 62 => yes(v[0] <= v[1]),
            24 | 66 => yes(v[0] == v[1]),
            28 | 63 => yes(v[0] >= v[1]),
            29 | 67 => yes(v[0] > v[1]),
            30 | 69 => yes(v[0] != v[1]),
            34 => yes(v[0] == 0.0),
            35 | 72 => v[if v[0] != 0.0 { 1 } else { 2 }],
            59 => v.iter().filter(|t| **t != 0.0).count() as f64,
            60 => v[1..].iter().filter(|t| **t == v[0]).count() as f64,
            73 => yes(v[0] == v[1]),
            74 | 75 => yes((1..v.len()).all(|i| !v[..i].contains(&v[i])) == (op == 74)),
            _ => unreachable!("o{op}"),
        }
    }
}

fn number(s: &mut u64, n: usize, depth: u32) -> Tree {
    use Tree::{Op, N, V};
    if depth == 0 || dice(s, 3) == 0 {
        return match dice(s, 4) {
            0 => N(dice(s, 5) as i32 - 2),
            _ => V(dice(s, n as u64) as usize),
        };
    }
    let d = depth - 1;
    match dice(s, 10) {
        0 | 1 => Op(0, vec![number(s, n, d), number(s, n, d)]),
        2 => Op(1, vec![number(s, n, d), number(s, n, d)]),
        3 => Op(2, vec![N(dice(s, 5) as i32 - 2), number(s, n, d)]),
        4 => Op(4, vec![number(s, n, d), N(2 + dice(s, 2) as i32)]),
        5 => Op(
            11 + dice(s, 2) as u32,
            vec![number(s, n, d), number(s, n, d)],
        ),
        6 => Op(15, vec![number(s, n, d)]),
        7 => Op(35, vec![truth(s, n, d), number(s, n, d), number(s, n, d)]),
        8 => Op(60, (0..3).map(|_| number(s, n, d)).collect()),
        _ => Op(59, (0..2).map(|_| truth(s, n, d)).collect()),
    }
}

fn truth(s: &mut u64, n: usize, depth: u32) -> Tree {
    use Tree::{Op, N};
    const COMPARE: [u32; 6] = [22, 23, 24, 28, 29, 30];
    let d = depth.saturating_sub(1);
    if depth == 0 || dice(s, 3) == 0 {
        let op = COMPARE[dice(s, 6) as usize];
        return Op(op, vec![number(s, n, d), number(s, n, d)]);
    }
    match dice(s, 8) {
        0 => Op(20, vec![truth(s, n, d), truth(s, n, d)]),
        1 => Op(21, vec![truth(s, n, d), truth(s, n, d)]),
        2 => Op(34, vec![truth(s, n, d)]),
        3 => Op(
            70 + dice(s, 2) as u32,
            (0..3).map(|_| truth(s, n, d)).collect(),
        ),
        4 => Op(72, (0..3).map(|_| truth(s, n, d)).collect()),
        5 => Op(73, vec![truth(s, n, d), truth(s, n, d)]),
        6 => Op(
            74 + dice(s, 2) as u32,
            (0..3).map(|_| number(s, n, d)).collect(),
        ),
        _ => {
            let op = [62, 63, 66, 67, 68, 69][dice(s, 6) as usize];
            let list = (0..3).map(|_| truth(s, n, d)).collect();
            Op(op, vec![N(dice(s, 4) as i32), Op(59, list)])
        }
    }
}

/// `min slope x` over the continuous and then the integer columns, under the conditions.
fn file(bounds: &[(f64, f64)], whole: usize, slope: &[f64], hold: &[Tree]) -> String {
    let (n, m) = (bounds.len(), hold.len());
    let mut out = format!(
        "g3 1 1 0\n {n} 0 1 0 0 {m}\n 0 0\n 0 0\n {n} 0 0\n 0 0 0 1\n 0 0 0 {whole} 0\n 0 {n}\n 0 0\n 0 0 0 0 0\n"
    );
    for (k, tree) in hold.iter().enumerate() {
        writeln!(out, "L{k}").unwrap();
        tree.write(&mut out);
    }
    out.push_str("O0 0\nn0\nb\n");
    for (lo, hi) in bounds {
        match (lo.is_finite(), hi.is_finite()) {
            (true, true) => writeln!(out, "0 {lo} {hi}"),
            (true, false) => writeln!(out, "2 {lo}"),
            (false, true) => writeln!(out, "1 {hi}"),
            (false, false) => writeln!(out, "3"),
        }
        .unwrap();
    }
    writeln!(out, "k{}", n - 1).unwrap();
    (1..n).for_each(|_| out.push_str("0\n"));
    writeln!(out, "G0 {n}").unwrap();
    for (j, c) in slope.iter().enumerate() {
        writeln!(out, "{j} {c}").unwrap();
    }
    out
}

struct Answer {
    status: SolveStatus,
    x: Option<Vec<f64>>,
    objective: Option<f64>,
    bound: Option<f64>,
}

/// By both readers.
fn answers(text: &str) -> [Answer; 2] {
    let mut opts = SolveOptions::default();
    opts.rel_gap = 1e-7;
    opts.time_limit = Some(std::time::Duration::from_secs(60));
    let a =
        solve_nl(&parse_nl_full(text).unwrap(), &opts).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let mut file = ModelFile::from_nl(text).unwrap();
    file.model.set_option("rel_gap", 1e-7).unwrap();
    file.model.set_option("time_limit", 60.0).unwrap();
    let b = file.model.solve().unwrap_or_else(|e| panic!("{e}\n{text}"));
    let x = b.objective.map(|_| {
        let value = |(_, v): &(String, _)| b.value(*v).unwrap();
        file.vars.iter().map(value).collect()
    });
    [
        Answer {
            status: a.status,
            x: a.x,
            objective: a.objective,
            bound: a.bound,
        },
        Answer {
            status: b.status,
            x,
            objective: b.objective,
            bound: b.bound,
        },
    ]
}

/// The best of all integer points, the continuous columns on a grid of `1/4`.
fn best(bounds: &[(f64, f64)], whole: usize, slope: &[f64], hold: &[Tree]) -> Option<f64> {
    let n = bounds.len();
    let mut best: Option<f64> = None;
    let mut x: Vec<f64> = bounds.iter().map(|b| b.0).collect();
    loop {
        if hold.iter().all(|t| t.at(&x) != 0.0) {
            let v: f64 = slope.iter().zip(&x).map(|(c, x)| c * x).sum();
            best = Some(best.map_or(v, |b| b.min(v)));
        }
        let mut j = 0;
        loop {
            if j == n {
                return best;
            }
            x[j] += if j < n - whole { 0.25 } else { 1.0 };
            if x[j] <= bounds[j].1 {
                break;
            }
            x[j] = bounds[j].0;
            j += 1;
        }
    }
}

#[test]
fn integer_conditions_agree_with_a_count_of_all_points() {
    let mut s = 0x2610_2610_2610_2611;
    let (mut with, mut without) = (0, 0);
    let bounds = [(-2.0, 3.0); 3];
    for case in 0..250 {
        let slope: Vec<f64> = (0..3).map(|_| dice(&mut s, 11) as f64 - 5.0).collect();
        let hold: Vec<Tree> = (0..1 + dice(&mut s, 3))
            .map(|_| truth(&mut s, 3, 3))
            .collect();
        let text = file(&bounds, 3, &slope, &hold);
        let best = best(&bounds, 3, &slope, &hold);
        for a in answers(&text) {
            let Some(best) = best else {
                assert_eq!(a.status, SolveStatus::Infeasible, "case {case}\n{text}");
                without += 1;
                continue;
            };
            assert_eq!(
                a.status,
                SolveStatus::Optimal,
                "case {case}, best {best}\n{text}"
            );
            let found = a.objective.unwrap();
            assert!(
                (found - best).abs() < 1e-5,
                "case {case}: {found}, not {best}\n{text}"
            );
            let x: Vec<f64> = a.x.unwrap().iter().map(|v| v.round()).collect();
            assert!(
                hold.iter().all(|t| t.at(&x) != 0.0),
                "case {case}: {x:?}\n{text}"
            );
            with += 1;
        }
    }
    println!("{with} solved, {without} infeasible");
    assert!(with > 200 && without > 10);
}

#[test]
fn a_strict_inequality_between_numbers_holds_in_the_answer() {
    let mut s = 0x5eed_2610;
    let (mut optimal, mut apart, mut without) = (0, 0, 0);
    let bounds = [(-2.0, 2.0), (-2.0, 2.0), (-1.0, 2.0)];
    for case in 0..150 {
        let slope: Vec<f64> = (0..3).map(|_| dice(&mut s, 11) as f64 - 5.0).collect();
        let hold: Vec<Tree> = (0..1 + dice(&mut s, 2))
            .map(|_| truth(&mut s, 3, 2))
            .collect();
        let text = file(&bounds, 1, &slope, &hold);
        let best = best(&bounds, 1, &slope, &hold);
        for a in answers(&text) {
            let about = || format!("case {case}, best {best:?}, {:?}\n{text}", a.status);
            if let (Some(best), Some(bound)) = (best, a.bound) {
                assert!(bound <= best + 1e-5, "bound {bound}: {}", about());
            }
            match a.status {
                SolveStatus::Optimal => optimal += 1,
                SolveStatus::Infeasible => without += 1,
                SolveStatus::Unresolved => apart += 1,
                _ => panic!("{}", about()),
            }
            assert!(
                best.is_none() || a.status != SolveStatus::Infeasible,
                "{}",
                about()
            );
            let Some(mut x) = a.x else { continue };
            x[2] = x[2].round();
            // An equality holds up to rounding or the tolerance, which its numbers are snapped to;
            // one that is strictly off a limit is further from it than rounding.
            let snapped = |by: f64| {
                let on = |v: &f64| Some((v * 48.0).round() / 48.0).filter(|w| (v - w).abs() < by);
                x.iter().map(|v| on(v).unwrap_or(*v)).collect::<Vec<f64>>()
            };
            let holds = |x: &[f64]| hold.iter().all(|t| t.at(x) != 0.0);
            let any = [0.0, 1e-9, 1e-5].iter().any(|&by| holds(&snapped(by)));
            assert!(any, "{x:?}: {}", about());
            if a.status == SolveStatus::Optimal {
                let best = best.unwrap_or(f64::INFINITY);
                assert!(a.objective.unwrap() <= best + 1e-5, "{}", about());
            }
        }
    }
    println!("{optimal} optimal, {apart} with their best value out of reach, {without} infeasible");
    assert!(optimal > 100 && apart > 5 && without > 5);
}

/// `x`, which a file has as its only number, with one condition.
fn one(lo: f64, hi: f64, slope: f64, hold: &str) -> [Answer; 2] {
    let text = file(&[(lo, hi)], 0, &[slope], &[Tree::N(1)]);
    assert!(text.contains("L0\nn1\n"));
    answers(&text.replace("L0\nn1\n", &format!("L0\n{hold}")))
}

#[test]
fn a_limit_that_no_point_reaches_is_not_certified() {
    // min x with x > 1.
    for a in one(0.0, 5.0, 1.0, "o29\nv0\nn1\n") {
        assert_eq!(a.status, SolveStatus::Unresolved);
        let (x, bound) = (a.x.unwrap()[0], a.bound.unwrap());
        assert!(x > 1.0 && x < 1.0 + 1e-4, "{x}");
        assert!(bound <= 1.0 && bound > 1.0 - 1e-4, "{bound}");
    }
    // max x with x > 1 is at 5.
    for a in one(0.0, 5.0, -1.0, "o29\nv0\nn1\n") {
        assert_eq!(a.status, SolveStatus::Optimal);
        assert!((a.x.unwrap()[0] - 5.0).abs() < 1e-5);
    }
    // x != 0 in [0, 0] has no point, which the closure alone cannot say.
    for a in one(0.0, 0.0, 1.0, "o30\nv0\nn0\n") {
        assert!(
            a.x.is_none() && a.status != SolveStatus::Optimal,
            "{:?}",
            a.status
        );
    }
}

#[test]
fn a_function_needs_a_value_only_in_its_branch() {
    // if x >= 1 then log(x) >= 1 else x <= -2, over all x, for the least x above -4.
    let both = "o35\no28\nv0\nn1\no43\nv0\no16\nv0\n";
    for (slope, best) in [(1.0, -4.0), (-1.0, 30.0)] {
        let hold = format!("o28\n{both}n1\n");
        for a in one(-4.0, 30.0, slope, &hold) {
            assert_eq!(a.status, SolveStatus::Optimal);
            assert!((a.x.unwrap()[0] - best).abs() < 1e-4);
        }
    }
    // x in [0, 2]: the first branch gives log(x) <= log(2) < 1, the second -x < 1.
    for a in one(0.0, 2.0, 1.0, &format!("o28\n{both}n1\n")) {
        assert_eq!(a.status, SolveStatus::Infeasible);
    }
}

#[test]
fn a_condition_needs_no_bounds() {
    // x >= 7 or x <= -3, and x is free but for a row of the objective's side.
    for (slope, lo, hi, best) in [
        (1.0, -2.0, f64::INFINITY, 7.0),
        (-1.0, f64::NEG_INFINITY, 6.0, -3.0),
    ] {
        for a in one(lo, hi, slope, "o20\no28\nv0\nn7\no23\nv0\nn-3\n") {
            assert_eq!(a.status, SolveStatus::Optimal);
            assert!((a.x.unwrap()[0] - best).abs() < 1e-5);
        }
    }
}

#[test]
fn a_strict_inequality_is_refused_outside_of_solve() {
    let text = file(
        &[(0.0, 5.0)],
        0,
        &[1.0],
        &[Tree::Op(29, vec![Tree::V(0), Tree::N(1)])],
    );
    let mut file = ModelFile::from_nl(&text).unwrap();
    assert_eq!(file.model.solve_lp().unwrap_err(), ModelError::Strict);
    assert!(matches!(
        file.model.delete_var(file.vars[0].1),
        Err(ModelError::InUse(_))
    ));
    // Taken out, its strict form goes with it.
    let c = file.constraints[0].1;
    file.model.delete_constraint(c).unwrap();
    let out = file.model.solve().unwrap();
    assert!(out.objective.unwrap().abs() < 1e-6);
}

/// The binary form of the text of [`file`].
fn binary(text: &str) -> Vec<u8> {
    let cut = text.match_indices('\n').nth(9).unwrap().0 + 1;
    let mut out = text[..cut].replacen('g', "b", 1).into_bytes();
    let int = |out: &mut Vec<u8>, v: &str| out.extend(v.parse::<i32>().unwrap().to_le_bytes());
    let real = |out: &mut Vec<u8>, v: &str| out.extend(v.parse::<f64>().unwrap().to_le_bytes());
    let mut segment = ' ';
    for line in text[cut..].lines() {
        let (first, rest) = line.split_at(1);
        let words: Vec<&str> = rest.split_whitespace().collect();
        let first = first.chars().next().unwrap();
        if "LOGbk".contains(first) {
            segment = first;
            out.push(first as u8);
            words.iter().for_each(|w| int(&mut out, w));
        } else if "nvo".contains(first) {
            out.push(first as u8);
            if first == 'n' {
                real(&mut out, rest)
            } else {
                int(&mut out, rest)
            }
        } else if segment == 'b' {
            out.push(first as u8);
            words.iter().for_each(|w| real(&mut out, w));
        } else if segment == 'G' {
            let (index, value) = line.split_once(' ').unwrap();
            int(&mut out, index);
            real(&mut out, value);
        } else {
            int(&mut out, line);
        }
    }
    out
}

fn temporary(name: &str) -> PathBuf {
    // WASI has neither of the two, and panics.
    let (folder, id) = match cfg!(target_family = "wasm") {
        true => (PathBuf::from("/tmp"), 0),
        false => (std::env::temp_dir(), std::process::id()),
    };
    folder.join(format!("discopt-conditions-{id}-{name}"))
}

#[test]
fn a_binary_file_is_the_same_model() {
    let mut s = 0xb1_2610;
    let path = temporary("binary.nl");
    for _ in 0..40 {
        let hold: Vec<Tree> = (0..2).map(|_| truth(&mut s, 3, 3)).collect();
        let text = file(&[(-2.0, 3.0); 3], 3, &[1.0, -2.0, 3.0], &hold);
        std::fs::write(&path, binary(&text)).unwrap();
        let of = |file: ModelFile| {
            let out = file.model.solve().unwrap();
            (out.status, out.objective, out.nodes)
        };
        let twin = of(ModelFile::read(&path).unwrap());
        assert_eq!(twin, of(ModelFile::from_nl(&text).unwrap()));
    }
    std::fs::remove_file(path).unwrap();
}

struct Square;

impl Operator for Square {
    fn value(&self, t: f64) -> f64 {
        t * t
    }
    fn derivative(&self, t: f64) -> f64 {
        2.0 * t
    }
    fn second_derivative(&self, _: f64) -> f64 {
        2.0
    }
    fn range(&self, lower: f64, upper: f64) -> (f64, f64) {
        let most = (lower * lower).max(upper * upper);
        let least = if lower <= 0.0 && upper >= 0.0 {
            0.0
        } else {
            (lower * lower).min(upper * upper)
        };
        (least, most)
    }
}

#[test]
fn an_imported_function_comes_from_the_caller() {
    // max x with square(x) <= 2.
    let text = file(&[(-3.0, 3.0)], 0, &[-1.0], &[Tree::N(1)]);
    let text = text.replace("L0\nn1\n", "F0 1 1 square\nL0\no23\nf0 1\nv0\nn2\n");
    let path = temporary("function.nl");
    std::fs::write(&path, &text).unwrap();
    let why = ModelFile::read(&path).unwrap_err().to_string();
    assert!(why.contains("square"), "{why}");
    let square = [("square", Function::new(Square))];
    let file = ModelFile::read_with(&path, &square).unwrap();
    std::fs::remove_file(path).unwrap();
    let out = file.model.solve().unwrap();
    assert_eq!(out.status, SolveStatus::Optimal);
    assert!((out.value(file.vars[0].1).unwrap() - 2f64.sqrt()).abs() < 1e-4);
}

#[test]
fn a_set_needs_no_bounds() {
    // Of x, y and z only one is off zero, or for SOS2 two neighbours; x and z are free above.
    let base = file(
        &[(0.0, f64::INFINITY), (0.0, 2.0), (0.0, f64::INFINITY)],
        0,
        &[-1.0, -9.0, -1.0],
        &[],
    );
    let base = base
        .replacen(" 3 0 1 0 0 0\n", " 3 2 1 0 0 0\n", 1)
        .replacen(" 0 3\n", " 4 3\n", 1);
    // x + y <= 12 and y + z <= 30.
    let rows = "r\n1 12\n1 30\nb\n";
    let rows = base.replace("\nb\n", &format!("\n{rows}"));
    let rows = rows + "J0 2\n0 1\n1 1\nJ1 2\n1 1\n2 1\n";
    let rows = rows.replace("O0 0\n", "C0\nn0\nC1\nn0\nO0 0\n");
    for (kind, best) in [(1, -30.0), (-1, -46.0)] {
        let sets = format!("S0 3 sosno\n0 {kind}\n1 {kind}\n2 {kind}\nS4 3 ref\n0 1\n1 2\n2 3\n");
        for a in answers(&rows.replace("O0 0\n", &format!("{sets}O0 0\n"))) {
            assert_eq!(a.status, SolveStatus::Optimal);
            assert!(
                (a.objective.unwrap() - best).abs() < 1e-3,
                "{kind}: {:?}",
                a.objective
            );
        }
    }
}
