//! Relaxations of a quadratic model over its products as variables (#2610).
//!
//! Every product `x_i x_j` that a row uses becomes a variable `X_ij`, and all rows are linear
//! in `x` and `X`. With `[[1, x'], [x, X]]` positive semidefinite this is the relaxation of
//! Shor (1987), without it a linear program that is only as good as the rows it is given.
//! POUNCE's conic interior-point method solves either.
//!
//! **Nothing here is trusted.** What is wanted are the multipliers of the rows, and a
//! point to take a tangent at; [`crate::certificate`] makes the proof from them.
//!
//! The matrix is asked to be semidefinite clique by clique, on a chordal extension of the graph
//! of the products, which is the same (Grone et al. 1984; Fukuda et al. 2001). A variable
//! in no product stays out of the cones. After `_relax/convexity/shor.py`.

use crate::certificate::near;
use crate::first_order::Program;
use crate::poly::Poly;
use discopt_core::clock::Instant;
use discopt_core::parallel;
use num_rational::BigRational;
use pounce_rs::convex::{solve_socp_ipm, ConeSpec, QpOptions, QpProblem, QpStatus, Triplet};
use pounce_rs::linsol::{backend, serial_backend};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::f64::consts::SQRT_2;
use std::time::Duration;

type Q = BigRational;

/// The place of the constant 1 in the matrix, after every variable.
pub(crate) const ONE: usize = usize::MAX;
/// Largest clique: a cone of order `k` puts a dense block of `k (k + 1) / 2` rows into the
/// linear system.
pub(crate) const MAX_CLIQUE: usize = 40;
/// Most entries in all those blocks together.
const MAX_ENTRIES: usize = 1_000_000;
/// Tolerances and iterations of the conic method. A tighter one costs the cones three
/// times the time for a bound better by 1e-6 (performance-plan section 240).
const CONE_TOL: f64 = 1e-5;
const LINEAR_TOL: f64 = 1e-8;
/// A linear relaxation with more rows is solved without factorizations.
const MANY_ROWS: usize = 10_000;
/// None of 282 models has a use for more than 32; `powerflow0118p` stalls, and 60 took it twice
/// the time for the same bound.
const CONE_STEPS: usize = 40;
const LINEAR_STEPS: usize = 200;

/// `lower <= body <= upper`, true of every point of the model. `body` is quadratic.
#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub(crate) body: Poly,
    pub(crate) lower: Option<Q>,
    pub(crate) upper: Option<Q>,
}

/// What a relaxation suggests, in doubles and unproved.
pub(crate) struct Suggestion {
    /// One multiplier per row, positive for the upper side.
    pub(crate) multipliers: Vec<f64>,
    /// The means of the variables, where the Lagrangian has its least value.
    pub(crate) means: Vec<f64>,
    /// A point recovered from the products.
    pub(crate) start: Vec<f64>,
    /// The relaxation has no point, and `multipliers` are a ray.
    pub(crate) infeasible: bool,
    /// The values of the products.
    pub(crate) products: HashMap<(usize, usize), f64>,
}

type Pair = (usize, usize);

/// The pair a monomial of degree 1 or 2 stands for.
pub(crate) fn pair(m: &[(usize, u32)]) -> Option<Pair> {
    match *m {
        [(j, 1)] => Some((j, ONE)),
        [(j, 2)] => Some((j, j)),
        [(i, 1), (j, 1)] => Some((i, j)),
        _ => None,
    }
}

/// The columns of a problem, one per pair, in the order they are asked for.
#[derive(Default)]
struct Columns(HashMap<Pair, usize>);

impl Columns {
    fn at(&mut self, (i, j): Pair) -> usize {
        let next = self.0.len();
        *self.0.entry((i.min(j), i.max(j))).or_insert(next)
    }
}

/// `body` without its constant, in the order of its pairs, and the constant.
fn listed(body: &Poly) -> (Vec<(Pair, f64)>, f64) {
    let mut out = Vec::with_capacity(body.0.len());
    let mut constant = 0.0;
    for (m, c) in &body.0 {
        match pair(m) {
            Some(p) => out.push((p, near(c))),
            None => constant = near(c),
        }
    }
    out.sort_by_key(|e| e.0);
    (out, constant)
}

/// An elimination order: each variable with the later ones it then is joined to.
type Order = Vec<(usize, BTreeSet<usize>)>;

/// Eliminate a variable of least degree, again and again, the constant last. A variable with
/// its later neighbours is a clique of a chordal extension. `None` past [`MAX_CLIQUE`].
fn eliminated(mut graph: BTreeMap<usize, BTreeSet<usize>>) -> Option<Order> {
    let key = |graph: &BTreeMap<usize, BTreeSet<usize>>, j: usize| {
        (j == ONE, graph.get(&j).map_or(0, BTreeSet::len), j)
    };
    let all: Vec<usize> = graph.keys().copied().collect();
    let mut heap: BinaryHeap<_> = all.iter().map(|&j| Reverse(key(&graph, j))).collect();
    let mut order = Vec::with_capacity(all.len());
    while let Some(Reverse(entry)) = heap.pop() {
        let j = entry.2;
        if !graph.contains_key(&j) || entry != key(&graph, j) {
            continue;
        }
        let later = graph.remove(&j).expect("it is there");
        if later.len() >= MAX_CLIQUE {
            return None;
        }
        for &a in &later {
            let near = graph.get_mut(&a).expect("not eliminated yet");
            near.extend(&later);
            near.remove(&a);
            near.remove(&j);
            heap.push(Reverse(key(&graph, a)));
        }
        order.push((j, later));
    }
    Some(order)
}

/// The cliques of `order` that no other one contains, each in increasing order.
fn cliques(order: &Order) -> Vec<Vec<usize>> {
    let place: HashMap<usize, usize> = order.iter().enumerate().map(|(k, e)| (e.0, k)).collect();
    let mut inside = vec![false; order.len()];
    for (_, later) in order {
        if let Some(parent) = later.iter().map(|j| place[j]).min() {
            inside[parent] |= later.len() == order[parent].1.len() + 1;
        }
    }
    (order.iter().zip(inside))
        .filter(|(e, inside)| !inside && (e.0 != ONE || !e.1.is_empty()))
        .map(|((j, later), _)| {
            let mut c: Vec<usize> = later.iter().copied().chain([*j]).collect();
            c.sort_unstable();
            c
        })
        .collect()
}

/// The matrix of the relaxation clique by clique, for `rows` and `objective`.
fn cones(bodies: &[(Vec<(Pair, f64)>, f64)]) -> Option<(Order, Vec<Vec<usize>>)> {
    let mut graph: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    graph.insert(ONE, BTreeSet::new());
    let mut linear = BTreeSet::new();
    for &((i, j), _) in bodies.iter().flat_map(|b| &b.0) {
        if j == ONE {
            linear.insert(i);
            continue;
        }
        graph.entry(i).or_default();
        graph.entry(j).or_default();
        if i != j {
            graph.entry(i).or_default().insert(j);
            graph.entry(j).or_default().insert(i);
        }
    }
    for &j in &linear {
        if let Some(near) = graph.get_mut(&j) {
            near.insert(ONE);
            graph.entry(ONE).or_default().insert(j);
        }
    }
    let order = eliminated(graph)?;
    let all = cliques(&order);
    let size = |c: &Vec<usize>| (c.len() * (c.len() + 1) / 2).pow(2);
    (all.iter().map(size).sum::<usize>() <= MAX_ENTRIES).then_some((order, all))
}

/// Solve the relaxation of `min objective` over `rows` and the box, semidefinite or linear.
/// `None` when it is too large, unbounded or not solved. `known` is the answer for the first
/// of these rows, where a large linear one starts.
pub(crate) fn suggested(
    objective: &Poly,
    rows: &[Row],
    lo: &[f64],
    hi: &[f64],
    semidefinite: bool,
    time: Option<Duration>,
    known: Option<&Suggestion>,
) -> Option<Suggestion> {
    let n = lo.len();
    if !semidefinite && rows.len() > MANY_ROWS {
        if let Some(found) = without_factors(objective, rows, lo, hi, time, known) {
            return Some(found);
        }
    }
    let mut bodies = vec![listed(objective)];
    bodies.extend(rows.iter().map(|r| listed(&r.body)));
    let cones = match semidefinite {
        true => Some(cones(&bodies)?),
        false => None,
    };
    // Each variable is measured in the largest value it can take: a slope that the solver
    // leaves costs the bound that slope times the range.
    let unit = |j: usize| {
        if j == ONE {
            return 1.0;
        }
        let size = lo[j].abs().max(hi[j].abs());
        if size > 0.0 && size < 1e10 {
            size
        } else {
            1.0
        }
    };
    let mut columns = Columns::default();
    let mut problem = QpProblem {
        n: 0,
        p_lower: vec![],
        c: vec![],
        a: vec![],
        b: vec![],
        g: vec![],
        h: vec![],
        lb: vec![],
        ub: vec![],
    };
    // Which row each one of the problem is, and what its multiplier counts for.
    let mut equal: Vec<(usize, f64)> = Vec::new();
    let mut below: Vec<(usize, f64)> = Vec::new();
    let mut add = |terms: &[(Pair, f64)], low: f64, high: f64, tag: usize, cols: &mut Columns| {
        let scaled: Vec<(usize, f64)> = (terms.iter())
            .map(|&((i, j), c)| (cols.at((i, j)), c * unit(i) * unit(j)))
            .collect();
        let most = scaled.iter().fold(0.0f64, |m, t| m.max(t.1.abs()));
        if most == 0.0 || !most.is_finite() {
            return;
        }
        let mut put = |upper: bool, side: f64| {
            let sign = if upper { 1.0 } else { -1.0 };
            let r = problem.h.len();
            let entry = |&(c, v): &(usize, f64)| Triplet::new(r, c, sign * v / most);
            problem.g.extend(scaled.iter().map(entry));
            problem.h.push(sign * side / most);
            below.push((tag, sign * most));
        };
        if low == high {
            let r = problem.b.len();
            let entry = |&(c, v): &(usize, f64)| Triplet::new(r, c, v / most);
            problem.a.extend(scaled.iter().map(entry));
            problem.b.push(low / most);
            equal.push((tag, most));
            return;
        }
        if high < f64::INFINITY {
            put(true, high);
        }
        if low > f64::NEG_INFINITY {
            put(false, low);
        }
    };
    let mut linear = BTreeSet::new();
    for (k, (row, (terms, constant))) in rows.iter().zip(&bodies[1..]).enumerate() {
        let side = |s: &Option<Q>, open: f64| s.as_ref().map_or(open, |v| near(v) - constant);
        let low = side(&row.lower, f64::NEG_INFINITY);
        add(terms, low, side(&row.upper, f64::INFINITY), k, &mut columns);
    }
    for &((i, j), _) in bodies.iter().flat_map(|b| &b.0) {
        if j == ONE {
            linear.insert(i);
        }
    }
    for &j in &linear {
        let end = |v: f64| {
            if v.abs() < 1e20 {
                v
            } else {
                v.signum() * f64::INFINITY
            }
        };
        let one = [((j, ONE), 1.0)];
        add(&one, end(lo[j]), end(hi[j]), usize::MAX, &mut columns);
    }
    let mut cost: Vec<(usize, f64)> = Vec::new();
    for &((i, j), c) in &bodies[0].0 {
        cost.push((columns.at((i, j)), c * unit(i) * unit(j)));
    }
    let sides = problem.h.len();
    let mut specs = Vec::new();
    if sides > 0 {
        specs.push(ConeSpec::Nonneg(sides));
    }
    // The lower triangle column by column, with sqrt(2) times what is off the diagonal.
    for clique in cones.iter().flat_map(|c| &c.1) {
        for (b, &j) in clique.iter().enumerate() {
            for &i in &clique[b..] {
                let r = problem.h.len();
                if j == ONE {
                    problem.h.push(1.0);
                    continue;
                }
                let v = if i == j { -1.0 } else { -SQRT_2 };
                problem.g.push(Triplet::new(r, columns.at((j, i)), v));
                problem.h.push(0.0);
            }
        }
        specs.push(ConeSpec::Psd(clique.len()));
    }
    if columns.0.is_empty() {
        return None;
    }
    problem.n = columns.0.len();
    let size = cost.iter().fold(0.0f64, |m, c| m.max(c.1.abs()));
    let mut size = if size > 0.0 { size } else { 1.0 };
    problem.c = vec![0.0; problem.n];
    for (c, v) in cost {
        problem.c[c] = v / size;
    }
    let fine = |v: &[f64]| v.iter().all(|v| v.is_finite());
    if !(fine(&problem.c) && fine(&problem.b) && fine(&problem.h)) {
        return None;
    }
    let how = QpOptions {
        time_limit: time,
        tol: if semidefinite { CONE_TOL } else { LINEAR_TOL },
        max_iter: if semidefinite {
            CONE_STEPS
        } else {
            LINEAR_STEPS
        },
        ..QpOptions::default()
    };
    let began = Instant::now();
    // Its linear systems have a row for each variable, equation and row of a cone (#3029).
    let order = problem.n + problem.b.len() + problem.h.len();
    let alone = parallel::factors_alone(order);
    let backend = if alone { serial_backend } else { backend };
    let got = parallel::contained(|| solve_socp_ipm(&problem, &specs, &how, backend));
    discopt_core::tally::nlp(got.iters, began.elapsed());
    if !(fine(&got.x) && fine(&got.y) && fine(&got.z)) || got.x.len() != problem.n {
        return None;
    }
    let infeasible = match got.status {
        QpStatus::DualInfeasible => return None,
        QpStatus::PrimalInfeasible => true,
        _ => false,
    };
    if infeasible {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let worth = -dot(&problem.b, &got.y) - dot(&problem.h, &got.z);
        if worth.is_nan() || worth <= 0.0 {
            return None;
        }
        size = 1.0 / worth;
    }
    let mut multipliers = vec![0.0; rows.len()];
    let both = equal.iter().zip(&got.y).map(|(t, &v)| (t, v));
    for (&(k, scale), v) in both.chain(below.iter().zip(&got.z).map(|(t, &v)| (t, v.max(0.0)))) {
        if k != usize::MAX {
            multipliers[k] += v * size / scale;
        }
    }
    let inside = |v: f64, j: usize| v.max(lo[j]).min(hi[j]);
    let mut means: Vec<f64> = (0..n).map(|j| inside(0.0, j)).collect();
    let mut products = HashMap::with_capacity(columns.0.len());
    for (&(i, j), &c) in &columns.0 {
        let v = got.x[c] * unit(i) * unit(j);
        products.insert((i, j), v);
        if j == ONE {
            means[i] = inside(v, i);
        }
    }
    let mut start = means.clone();
    if let (Some((order, _)), false) = (&cones, infeasible) {
        let entry = |i: usize, j: usize| {
            let at = columns.0.get(&(i.min(j), i.max(j)));
            at.map_or(0.0, |&c| got.x[c])
        };
        for (j, v) in recovered(order, &entry) {
            start[j] = inside(v * unit(j), j);
        }
    }
    Some(Suggestion {
        multipliers,
        means,
        start,
        infeasible,
        products,
    })
}

/// The linear relaxation by [`crate::first_order`]. `None` unless each variable has two
/// bounds.
fn without_factors(
    objective: &Poly,
    rows: &[Row],
    lo: &[f64],
    hi: &[f64],
    time: Option<Duration>,
    known: Option<&Suggestion>,
) -> Option<Suggestion> {
    let deadline = time.and_then(|t| Instant::now().checked_add(t));
    let mut columns = Columns::default();
    let mut written = |body: &Poly| -> (Vec<(usize, f64)>, f64) {
        let (terms, constant) = listed(body);
        let place = |(p, c): (Pair, f64)| (columns.at(p), c);
        (terms.into_iter().map(place).collect(), constant)
    };
    let (cost, _) = written(objective);
    let (mut equal, mut below) = (Vec::new(), Vec::new());
    let mut bounds: HashMap<usize, (f64, f64)> = HashMap::new();
    for (k, row) in rows.iter().enumerate() {
        let (terms, constant) = written(&row.body);
        let side = |s: &Option<Q>| s.as_ref().map(|v| near(v) - constant);
        let (low, high) = (side(&row.lower), side(&row.upper));
        // One term is a bound; `crate::relaxation` finds its multiplier.
        if let [(c, v)] = terms[..] {
            let (mut l, mut h) = (low.map(|s| s / v), high.map(|s| s / v));
            if v < 0.0 {
                (l, h) = (h, l);
            }
            let b = bounds
                .entry(c)
                .or_insert((f64::NEG_INFINITY, f64::INFINITY));
            *b = (l.map_or(b.0, |l| b.0.max(l)), h.map_or(b.1, |h| b.1.min(h)));
            continue;
        }
        match (low, high) {
            (Some(l), Some(h)) if l == h => equal.push((k, 1.0, terms, l)),
            _ => {
                if let Some(h) = high {
                    below.push((k, 1.0, terms.clone(), h));
                }
                if let Some(l) = low {
                    let away = terms.iter().map(|&(c, v)| (c, -v)).collect();
                    below.push((k, -1.0, away, -l));
                }
            }
        }
    }
    let count = columns.0.len();
    let mut program = Program {
        cost: vec![0.0; count],
        rows: vec![],
        side: vec![],
        equal: equal.len(),
        lo: vec![0.0; count],
        hi: vec![0.0; count],
    };
    cost.iter().for_each(|&(c, v)| program.cost[c] += v);
    for (&(i, j), &c) in &columns.0 {
        let ends = if j == ONE { [1.0; 2] } else { [lo[j], hi[j]] };
        let all = [
            lo[i] * ends[0],
            lo[i] * ends[1],
            hi[i] * ends[0],
            hi[i] * ends[1],
        ];
        let own = bounds
            .get(&c)
            .copied()
            .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        let l = all.iter().fold(f64::INFINITY, |a, b| a.min(*b)).max(own.0);
        let h = all
            .iter()
            .fold(f64::NEG_INFINITY, |a, b| a.max(*b))
            .min(own.1);
        if !(l.abs() < 1e10 && h.abs() < 1e10) || l > h {
            return None;
        }
        (program.lo[c], program.hi[c]) = (l, h);
    }
    let mut from = Vec::with_capacity(equal.len() + below.len());
    let mut tags = Vec::with_capacity(from.capacity());
    for (k, sign, terms, side) in equal.into_iter().chain(below) {
        let old = known.and_then(|s| s.multipliers.get(k)).copied();
        from.push(sign * old.unwrap_or(0.0));
        tags.push((k, sign));
        program.rows.push(terms);
        program.side.push(side);
    }
    let start = known.map(|s| {
        let mut x = vec![0.0; count];
        for (p, &c) in &columns.0 {
            x[c] = s.products.get(p).copied().unwrap_or(0.0);
        }
        (x, from)
    });
    let (x, y) = program.solve(start, deadline);
    let mut multipliers = vec![0.0; rows.len()];
    for ((k, sign), y) in tags.into_iter().zip(y) {
        multipliers[k] += sign * y;
    }
    let products: HashMap<Pair, f64> = columns.0.iter().map(|(&p, &c)| (p, x[c])).collect();
    let mean = |j: usize| products.get(&(j, ONE)).copied().unwrap_or(0.0);
    let means: Vec<f64> = (0..lo.len())
        .map(|j| mean(j).max(lo[j]).min(hi[j]))
        .collect();
    Some(Suggestion {
        multipliers,
        start: means.clone(),
        means,
        infeasible: false,
        products,
    })
}

/// A point `v` with `v v'` close to the matrix, on the variables of the cones.
///
/// Where these enter through squares and products only, `v` and `-v` are alike and the means
/// are 0; the voltages of a power network can even be turned together, and the matrix
/// has rank two. So each connected part starts from the leading eigenvector of its last
/// clique, which picks one of these points. The others follow, last eliminated first,
/// as their means given those already set. The means, where there are any, decide the
/// sign.
fn recovered(order: &Order, entry: &dyn Fn(usize, usize) -> f64) -> BTreeMap<usize, f64> {
    let without =
        |s: &BTreeSet<usize>| -> Vec<usize> { s.iter().copied().filter(|&j| j != ONE).collect() };
    let todo: Vec<(usize, Vec<usize>)> = (order.iter().rev())
        .filter(|e| e.0 != ONE)
        .map(|(j, later)| (*j, without(later)))
        .collect();
    let mut out: BTreeMap<usize, f64> = BTreeMap::new();
    let mut part: BTreeMap<usize, usize> = BTreeMap::new();
    let mut agree: Vec<f64> = Vec::new();
    let mut at = 0;
    while at < todo.len() {
        let (j, near) = &todo[at];
        at += 1;
        if !near.is_empty() {
            let k = near.len();
            let gram: Vec<f64> = (near.iter())
                .flat_map(|&a| near.iter().map(move |&b| entry(a, b)))
                .collect();
            let (values, vectors) = eigen(gram, k);
            let most = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            // The row of `j` times the inverse of the block, times what is known.
            let mut v = 0.0;
            for (e, &value) in values.iter().enumerate() {
                if value.abs() > 1e-6 * most {
                    let along = |f: &dyn Fn(usize) -> f64| -> f64 {
                        (0..k).map(|i| vectors[i * k + e] * f(near[i])).sum()
                    };
                    v += along(&|b| entry(*j, b)) * along(&|b| out[&b]) / value;
                }
            }
            out.insert(*j, v);
            part.insert(*j, part[&near[0]]);
            continue;
        }
        let mut core = vec![*j];
        while at < todo.len() && todo[at].1.len() == core.len() {
            let same: BTreeSet<_> = todo[at].1.iter().collect();
            if !core.iter().all(|c| same.contains(c)) {
                break;
            }
            core.push(todo[at].0);
            at += 1;
        }
        let k = core.len();
        let gram: Vec<f64> = (core.iter())
            .flat_map(|&a| core.iter().map(move |&b| entry(a, b)))
            .collect();
        let trace: f64 = (0..k).map(|i| gram[i * k + i]).sum();
        let (values, vectors) = eigen(gram, k);
        let lead = (0..k)
            .max_by(|&a, &b| values[a].total_cmp(&values[b]))
            .expect("not empty");
        for (i, &c) in core.iter().enumerate() {
            out.insert(c, vectors[i * k + lead] * trace.max(0.0).sqrt());
            part.insert(c, agree.len());
        }
        agree.push(0.0);
    }
    for (&j, v) in &out {
        agree[part[&j]] += v * entry(j, ONE);
    }
    for (j, v) in &mut out {
        if agree[part[j]] < 0.0 {
            *v = -*v;
        }
    }
    out
}

/// The eigenvalues of a symmetric matrix and its eigenvectors, by column, with Jacobi's
/// rotations.
pub(crate) fn eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    let size: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..50 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                let b = a[p * n + q];
                off += b * b;
                if b == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * b);
                let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                    let (x, y) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
        }
        if off <= 1e-28 * size {
            break;
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every edge is in a clique, none contains another, and what a clique shares with the
    /// later ones lies in one of them: the last is what makes the split exact.
    #[test]
    fn cliques_cover_the_graph_and_form_a_tree() {
        let mut state = 7u64;
        let mut draw = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let mut checked = 0;
        for _ in 0..40 {
            let n = 2 + draw(12) as usize;
            let mut graph: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
            let names: Vec<usize> = (0..n).chain([ONE]).collect();
            for &j in &names {
                graph.insert(j, BTreeSet::new());
            }
            let mut edges = Vec::new();
            for (a, &i) in names.iter().enumerate() {
                for &j in &names[a + 1..] {
                    if draw(10) < 3 {
                        graph.get_mut(&i).unwrap().insert(j);
                        graph.get_mut(&j).unwrap().insert(i);
                        edges.push((i, j));
                    }
                }
            }
            let order = eliminated(graph).unwrap();
            assert_eq!(order.last().unwrap().0, ONE);
            let all: Vec<BTreeSet<usize>> = (cliques(&order).into_iter())
                .map(|c| c.into_iter().collect())
                .collect();
            for (i, j) in edges {
                assert!(all.iter().any(|c| c.contains(&i) && c.contains(&j)));
                checked += 1;
            }
            for (k, c) in all.iter().enumerate() {
                assert!(!all
                    .iter()
                    .enumerate()
                    .any(|(l, d)| l != k && c.is_subset(d)));
                let later: BTreeSet<usize> = all[k + 1..].iter().flatten().copied().collect();
                let shared: BTreeSet<usize> = c.intersection(&later).copied().collect();
                assert!(shared.is_empty() || all[k + 1..].iter().any(|d| shared.is_subset(d)));
                checked += 1;
            }
        }
        assert!(checked > 200, "{checked}");
    }

    /// The two ways to solve a linear relaxation find the same least value, from an earlier
    /// answer too.
    #[test]
    fn both_methods_agree_on_a_linear_relaxation() {
        let one = |v: f64| crate::poly::exact(v).unwrap();
        let n = 6;
        let (lo, hi) = (vec![-1.0; n], vec![2.0; n]);
        for case in 0..3 {
            let mut cost = Poly::default();
            let mut rows = Vec::new();
            for i in 0..n {
                cost.add(vec![(i, 1)], one(((i + case) % 3) as f64 - 1.0));
                for j in i + 1..n {
                    let c = ((3 * i + 5 * j + case) % 7) as f64 - 3.0;
                    cost.add(vec![(i, 1), (j, 1)], one(c));
                    rows.extend(crate::valid::envelopes((i, j), &lo, &hi, true));
                }
            }
            let mut sum = Poly::default();
            (0..n).for_each(|j| sum.add(vec![(j, 1)], one(1.0)));
            rows.push(Row {
                body: sum,
                lower: Some(one(2.5)),
                upper: Some(one(2.5)),
            });
            let value = |s: &Suggestion| -> f64 {
                let part = |(m, c): (&crate::poly::Monomial, &Q)| {
                    let (i, j) = pair(m).unwrap();
                    near(c) * s.products[&(i.min(j), i.max(j))]
                };
                cost.0.iter().map(part).sum()
            };
            let a = suggested(&cost, &rows, &lo, &hi, false, None, None).unwrap();
            let b = without_factors(&cost, &rows, &lo, &hi, None, None).unwrap();
            let c = without_factors(&cost, &rows, &lo, &hi, None, Some(&b)).unwrap();
            let want = value(&a);
            assert!((value(&b) - want).abs() < 1e-3 * (1.0 + want.abs()));
            assert!((value(&c) - want).abs() < 1e-3 * (1.0 + want.abs()));
        }
    }

    #[test]
    fn eigenvectors_give_the_matrix_back() {
        let a = vec![2.0, 1.0, 0.0, 1.0, 3.0, -1.0, 0.0, -1.0, 0.5];
        let (d, v) = eigen(a.clone(), 3);
        for i in 0..3 {
            for j in 0..3 {
                let sum: f64 = (0..3).map(|k| v[i * 3 + k] * d[k] * v[j * 3 + k]).sum();
                assert!((sum - a[i * 3 + j]).abs() < 1e-12);
            }
        }
    }
}
