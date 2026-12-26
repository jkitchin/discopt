//! #2895: `MilpOptions::convex_terms` against enumeration.
//!
//! Random programs over integer columns `x` with rows, equations and constraints
//! `sum w_k f_k(a_k . x + c_k) + l . x <= rhs` (and sometimes a convex objective), of
//! which the engine gets the epigraph columns and no tangent at all. Whatever it returns
//! as optimal must be the optimum of the enumeration, so a presolve reduction that reads
//! the rows alone (an epigraph column occurs in one row with one sign: dual fixing sets
//! it to its bound) fails here, as does a vertex taken without its tangents.

use discopt_core::bnb::convex_terms::{ColMap, ConvexTerms, Sum, Term, TermKind};
use discopt_core::bnb::milp_driver::{solve_milp, MilpOptions, MilpStatus};
use discopt_core::lp::crossover::LpView;

#[allow(dead_code)]
mod objlat_common;

const INF: f64 = 1e20;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// An integer in `lo..=hi`.
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + ((self.unit() * (hi - lo + 1) as f64) as i64).min(hi - lo)
    }
}

/// `cols . x  (<=|=)  rhs`
type Row = (Vec<(usize, f64)>, bool, f64);

struct Instance {
    /// Integer columns; the terms' columns follow.
    ni: usize,
    lb: Vec<f64>,
    ub: Vec<f64>,
    cost: Vec<f64>,
    rows: Vec<Row>,
    terms: ConvexTerms,
}

fn value(t: &Term, x: &[f64]) -> f64 {
    let u = t.arg.iter().map(|&(j, a)| a * x[j]).sum::<f64>() + t.cons;
    t.sign
        * match t.kind {
            TermKind::Power => u.powf(t.power),
            TermKind::Exp => u.exp(),
            TermKind::Log => u.ln(),
        }
}

fn sum_value(p: &ConvexTerms, s: &Sum, x: &[f64]) -> f64 {
    let f: f64 = s
        .terms
        .iter()
        .map(|&(k, w)| w * value(&p.terms[k], x))
        .sum();
    f + s.lin.iter().map(|&(j, a)| a * x[j]).sum::<f64>()
}

fn instance(seed: u64) -> Instance {
    let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    for _ in 0..4 {
        r.unit();
    }
    let ni = r.int(4, 6) as usize;
    let lb: Vec<f64> = (0..ni).map(|_| r.int(-2, 0) as f64).collect();
    let ub: Vec<f64> = lb.iter().map(|&l| l + r.int(1, 3) as f64).collect();
    let mut cost: Vec<f64> = (0..ni).map(|_| r.int(-6, 6) as f64 / 2.0).collect();
    let point: Vec<f64> = (0..ni)
        .map(|j| r.int(lb[j] as i64, ub[j] as i64) as f64)
        .collect();
    let (mut terms, mut sums): (Vec<Term>, Vec<Sum>) = (Vec::new(), Vec::new());
    let mut rows: Vec<Row> = Vec::new();
    for s in 0..r.int(1, 3) {
        let mut ks = Vec::new();
        for _ in 0..r.int(1, 3) {
            let mut arg: Vec<(usize, f64)> = Vec::new();
            for _ in 0..r.int(1, 2) {
                let j = r.int(0, ni as i64 - 1) as usize;
                if arg.iter().all(|e| e.0 != j) {
                    let a = r.int(1, 3) as f64 / 2.0;
                    arg.push((j, if r.unit() < 0.5 { a } else { -a }));
                }
            }
            let range = |lower: bool| {
                arg.iter()
                    .map(|&(j, a)| a * if (a > 0.0) == lower { lb[j] } else { ub[j] })
                    .sum::<f64>()
            };
            let (kind, power, sign, cons) = match r.int(0, 4) {
                0 | 1 => (TermKind::Power, 2.0, 1.0, r.int(-4, 4) as f64 / 4.0),
                2 => (TermKind::Exp, 0.0, 1.0, r.int(-4, 2) as f64 / 4.0),
                3 => (TermKind::Log, 0.0, -1.0, 0.5 - range(true)),
                _ => (TermKind::Power, -1.0, 1.0, 0.5 - range(true)),
            };
            let (lo, hi) = (range(true) + cons, range(false) + cons);
            ks.push((terms.len(), r.int(1, 8) as f64 / 4.0));
            terms.push(Term {
                kind,
                power,
                sign,
                cons,
                arg,
                lo,
                hi,
                mag: lo.abs().max(hi.abs()) + cons.abs(),
                t: None,
            });
        }
        let lin = if r.unit() < 0.5 {
            vec![(r.int(0, ni as i64 - 1) as usize, r.int(-3, 3) as f64 / 2.0)]
        } else {
            Vec::new()
        };
        let objective = s == 0 && r.unit() < 0.3;
        let folded = !objective && ks.len() == 1 && r.unit() < 0.6;
        sums.push(Sum {
            terms: ks,
            lin,
            rhs: (!objective).then_some(0.0),
        });
        if !folded {
            for &(k, _) in &sums[sums.len() - 1].terms {
                terms[k].t = Some(ColMap {
                    col: 0,
                    scale: 1.0,
                    off: 0.0,
                });
            }
        }
    }
    let with_t: Vec<usize> = (0..terms.len()).filter(|&k| terms[k].t.is_some()).collect();
    for (q, &k) in with_t.iter().enumerate() {
        terms[k].t.as_mut().unwrap().col = ni + q;
    }
    let n = ni + with_t.len();
    cost.resize(n, 0.0);
    let mut p = ConvexTerms {
        n,
        terms,
        sums: Vec::new(),
    };
    for mut s in sums {
        let cols: Vec<(usize, f64)> = s
            .lin
            .iter()
            .copied()
            .chain(
                s.terms
                    .iter()
                    .filter_map(|&(k, w)| p.terms[k].t.map(|m| (m.col, w))),
            )
            .collect();
        if s.rhs.is_none() {
            for &(j, a) in &cols {
                cost[j] += a;
            }
        } else {
            let slack = r.unit() * 1.5;
            let rhs = ((sum_value(&p, &s, &point) + slack) * 1e3).ceil() / 1e3;
            s.rhs = Some(rhs);
            if p.terms[s.terms[0].0].t.is_some() {
                rows.push((cols, false, rhs));
            }
        }
        p.sums.push(s);
    }
    for _ in 0..r.int(1, 3) {
        let equation = r.unit() < 0.3;
        let mut row: Vec<(usize, f64)> = Vec::new();
        for j in 0..ni {
            let a = r.int(-2, 2) as f64;
            if a != 0.0 && row.len() < if equation { 2 } else { ni } {
                row.push((j, a));
            }
        }
        if row.is_empty() {
            continue;
        }
        let at: f64 = row.iter().map(|&(j, a)| a * point[j]).sum();
        rows.push((
            row,
            equation,
            if equation {
                at
            } else {
                at + r.int(0, 2) as f64
            },
        ));
    }
    p.check().unwrap();
    Instance {
        ni,
        lb,
        ub,
        cost,
        rows,
        terms: p,
    }
}

impl Instance {
    /// The least objective over all integer points, the epigraph columns at their terms.
    fn enumerate(&self) -> f64 {
        let mut x = self.lb.clone();
        let mut best = f64::INFINITY;
        'points: loop {
            let ok = self
                .rows
                .iter()
                .filter(|r| r.0.iter().all(|e| e.0 < self.ni))
                .all(|(row, eq, rhs)| {
                    let v: f64 = row.iter().map(|&(j, a)| a * x[j]).sum();
                    v <= rhs + 1e-9 && (!eq || v >= rhs - 1e-9)
                })
                && self.terms.sums.iter().all(|s| {
                    s.rhs
                        .is_none_or(|r| sum_value(&self.terms, s, &x) <= r + 1e-9)
                });
            if ok {
                let mut v: f64 = (0..self.ni).map(|j| self.cost[j] * x[j]).sum();
                for t in &self.terms.terms {
                    if let Some(m) = t.t {
                        v += self.cost[m.col] * value(t, &x);
                    }
                }
                best = best.min(v);
            }
            for j in 0..self.ni {
                if x[j] < self.ub[j] {
                    x[j] += 1.0;
                    continue 'points;
                }
                x[j] = self.lb[j];
            }
            return best;
        }
    }

    /// Solve in the engine's form `A z = b`, one slack per row.
    fn solve(&self, presolve: bool, threads: usize) -> (MilpStatus, f64, f64, Vec<f64>) {
        let (ns, m) = (self.terms.n, self.rows.len());
        let n = ns + m;
        let mut a = vec![0.0; m * n];
        let mut b = vec![0.0; m];
        let (mut l, mut u) = (vec![-60.0; n], vec![INF; n]);
        l[..self.ni].copy_from_slice(&self.lb);
        u[..self.ni].copy_from_slice(&self.ub);
        for (i, (row, eq, rhs)) in self.rows.iter().enumerate() {
            for &(j, v) in row {
                a[i * n + j] = v;
            }
            a[i * n + ns + i] = 1.0;
            b[i] = *rhs;
            l[ns + i] = 0.0;
            u[ns + i] = if *eq { 0.0 } else { INF };
        }
        let mut c = self.cost.clone();
        c.resize(n, 0.0);
        let lp = LpView {
            a: &a,
            m,
            n,
            c: &c,
            l: &l,
            u: &u,
        };
        let opts = MilpOptions {
            n_struct: ns,
            integer_cols: (0..self.ni).collect(),
            gap_tol: 1e-7,
            root_cuts: 20,
            cut_rounds: 3,
            gmi_cuts: true,
            presolve,
            tree_threads: threads,
            convex_terms: Some(std::sync::Arc::new(self.terms.clone())),
            ..objlat_common::options()
        };
        let r = solve_milp(&lp, &b, 0.0, &opts);
        (r.status, r.obj, r.bound, r.x)
    }
}

/// Jobs on three machines, the least sum of `(load - shift)^2` and of the largest
/// `exp(load / 4)`. With equal shifts the machines are interchangeable; with different
/// ones only the rows still are.
#[test]
fn interchangeable_machines_match_enumeration() {
    let (machines, jobs) = (3, 5);
    let mut done = 0;
    for seed in 0..12u64 {
        let mut r = Rng(seed * 977 + 5);
        for _ in 0..4 {
            r.unit();
        }
        let size: Vec<f64> = (0..jobs).map(|_| r.int(2, 9) as f64 / 2.0).collect();
        let shift: Vec<f64> = (0..machines)
            .map(|k| if seed % 2 == 0 { 1.5 } else { k as f64 })
            .collect();
        let ni = machines * jobs;
        let load = |k: usize| -> Vec<(usize, f64)> {
            (0..jobs).map(|i| (i * machines + k, size[i])).collect()
        };
        let top: f64 = size.iter().sum();
        let mut terms = Vec::new();
        let mut sums = Vec::new();
        // Columns: x, one t per machine, and the largest exponential.
        let n = ni + machines + 1;
        for (k, &s) in shift.iter().enumerate() {
            terms.push(Term {
                kind: TermKind::Power,
                power: 2.0,
                sign: 1.0,
                cons: -s,
                arg: load(k),
                lo: -s,
                hi: top - s,
                mag: top + s,
                t: Some(ColMap {
                    col: ni + k,
                    scale: 1.0,
                    off: 0.0,
                }),
            });
        }
        sums.push(Sum {
            terms: (0..machines).map(|k| (k, 1.0)).collect(),
            lin: Vec::new(),
            rhs: None,
        });
        for k in 0..machines {
            let arg = load(k).into_iter().map(|(j, a)| (j, a / 4.0)).collect();
            sums.push(Sum {
                terms: vec![(terms.len(), 1.0)],
                lin: vec![(n - 1, -1.0)],
                rhs: Some(0.0),
            });
            terms.push(Term {
                kind: TermKind::Exp,
                power: 0.0,
                sign: 1.0,
                cons: 0.0,
                arg,
                lo: 0.0,
                hi: top / 4.0,
                mag: top / 4.0,
                t: None,
            });
        }
        let mut cost = vec![0.0; n];
        cost[ni..].fill(1.0);
        let p = Instance {
            ni,
            lb: vec![0.0; ni],
            ub: vec![1.0; ni],
            cost,
            rows: (0..jobs)
                .map(|i| {
                    let row = (0..machines).map(|k| (i * machines + k, 1.0)).collect();
                    (row, true, 1.0)
                })
                .collect(),
            terms: ConvexTerms { n, terms, sums },
        };
        p.terms.check().unwrap();
        let mut best = f64::INFINITY;
        for code in 0..machines.pow(jobs as u32) {
            let (mut loads, mut c) = (vec![0.0; machines], code);
            for s in &size {
                loads[c % machines] += s;
                c /= machines;
            }
            let squares: f64 = loads
                .iter()
                .zip(&shift)
                .map(|(l, s)| (l - s) * (l - s))
                .sum();
            let worst = loads.iter().fold(0.0f64, |m, l| m.max((l / 4.0).exp()));
            best = best.min(squares + worst);
        }
        for threads in [1, 2] {
            let (status, obj, bound, _) = p.solve(true, threads);
            let tag = format!("seed {seed} threads {threads}: {obj} {bound} best {best}");
            assert_eq!(status, MilpStatus::Optimal, "{tag}");
            assert!((obj - best).abs() < 1e-4 && bound < best + 1e-4, "{tag}");
            done += 1;
        }
    }
    assert_eq!(done, 24);
}

/// `max x` over `x` in `{0, 1}` with `exp(k x) <= 10`: only `x = 0` satisfies it. For
/// `k = 20` the tangent at `x = 1` has a slope of 4.9e8, more than a row may carry, so
/// nothing cuts that point off. The solve must not call it optimal, and its bound holds.
#[test]
fn a_point_no_tangent_cuts_off_is_not_optimal() {
    for (k, cuts) in [(10.0, true), (20.0, false)] {
        let p = Instance {
            ni: 1,
            lb: vec![0.0],
            ub: vec![1.0],
            cost: vec![-1.0],
            rows: vec![(vec![(0, 1.0)], false, 1.0)],
            terms: ConvexTerms {
                n: 1,
                terms: vec![Term {
                    kind: TermKind::Exp,
                    power: 0.0,
                    sign: 1.0,
                    cons: 0.0,
                    arg: vec![(0, k)],
                    lo: 0.0,
                    hi: k,
                    mag: k,
                    t: None,
                }],
                sums: vec![Sum {
                    terms: vec![(0, 1.0)],
                    lin: Vec::new(),
                    rhs: Some(10.0),
                }],
            },
        };
        p.terms.check().unwrap();
        for presolve in [true, false] {
            let (status, obj, bound, x) = p.solve(presolve, 1);
            let tag = format!("k {k} presolve {presolve}: {status:?} {obj} {bound} {x:?}");
            assert!(bound <= 1e-6, "{tag}");
            if cuts {
                assert_eq!(status, MilpStatus::Optimal, "{tag}");
                assert!(x[0].abs() < 1e-6, "{tag}");
            } else {
                assert_eq!(status, MilpStatus::Feasible, "{tag}");
                assert!((bound + 1.0).abs() < 1e-6, "{tag}");
            }
        }
    }
}

#[test]
fn random_programs_match_enumeration() {
    let (mut optimal, mut infeasible, mut curved) = (0, 0, 0);
    for seed in 0..200u64 {
        let p = instance(seed);
        let best = p.enumerate();
        for (presolve, threads) in [(true, 1), (false, 1), (true, 3)] {
            if threads > 1 && seed % 4 != 0 {
                continue;
            }
            let tag = format!("seed {seed} presolve {presolve} threads {threads}");
            let (status, obj, bound, x) = p.solve(presolve, threads);
            if !best.is_finite() {
                assert_eq!(status, MilpStatus::Infeasible, "{tag}: obj {obj}");
                infeasible += 1;
                continue;
            }
            assert_eq!(status, MilpStatus::Optimal, "{tag}: best {best}");
            let tol = 2e-5 * best.abs().max(1.0);
            assert!((obj - best).abs() <= tol, "{tag}: obj {obj} best {best}");
            assert!(bound <= best + tol, "{tag}: bound {bound} best {best}");
            for s in p.terms.sums.iter().filter(|s| s.rhs.is_some()) {
                let v = sum_value(&p.terms, s, &x) - s.rhs.unwrap();
                assert!(v <= 2e-6, "{tag}: a convex constraint is violated by {v}");
                curved += 1;
            }
            optimal += 1;
        }
    }
    assert!(
        optimal > 250 && curved > 250,
        "optimal {optimal} infeasible {infeasible} constraints {curved}"
    );
}
