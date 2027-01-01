//! Where the streams into a pool go (#3013).
//!
//! A pool mixes streams `x_i` and sends out `y_j >= 0`, all of one quality `p`. A model that
//! has a variable for the quality (the `p` form, Haverly 1978) says so by two equations,
//! `sum_i x_i = sum_j y_j` and `sum_i c_i x_i = sum_j p y_j`, and a relaxation of each product
//! by itself lets every `y_j` have a mixture of its own that is no part of the one that came in.
//!
//! What a row says of the whole outflow holds for each part of it. Take a solution, let
//! `Y = sum_j y_j`, and let `s_j = y_j / Y` be the shares (any that sum to 1 where `Y` is 0). A row
//! that reads the `y_j` and the products `p y_j` only by their sums,
//!
//! ```text
//! sum_i a_i x_i + b sum_j y_j + sum_k d_k sum_j p_k y_j <= 0,
//! ```
//!
//! times `s_j` is `sum_i a_i v_ij + b y_j + sum_k d_k p_k y_j <= 0` with `v_ij = x_i s_j`, the
//! part of stream `i` that goes to `j`: every `p_k` is the same for all `j`, so `p_k Y s_j` is
//! `p_k y_j`. The new columns `v_ij` have `sum_j v_ij = x_i` and lie between 0 and the ends of
//! `x_i`. All of it is linear, and every solution of the model has such `v_ij`. Nothing here
//! asks for a pooling model: a row counts by its coefficients.
//!
//! With the shares of the streams as variables in place of the qualities (the `q` form, Ben-Tal
//! et al. 1994) the relaxation has these flows already, as its products.

use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// There are at most this many new columns for each one the relaxation has. In MINLPLib
/// `genpooling_meyer10` asks for the most, 3.7.
const MOST: usize = 4;

/// `DISCOPT_POOL_FLOWS` (default ON, `=0` opts out): [`add`].
fn enabled() -> bool {
    match std::env::var("DISCOPT_POOL_FLOWS") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// The coefficients of a row, each column once.
type Row = BTreeMap<usize, f64>;

/// The rows without a right-hand side, and those that read each column.
struct Rows {
    all: Vec<Row>,
    of: HashMap<usize, Vec<usize>>,
}

impl Rows {
    fn new(spec: &SpatialKernelSpec) -> Self {
        let mut all = Vec::new();
        let mut of: HashMap<usize, Vec<usize>> = HashMap::new();
        for r in spec.fixed_rows.iter().filter(|r| r.rhs == 0.0) {
            let mut sum = Row::new();
            for (&j, &a) in r.cols.iter().zip(&r.coeffs) {
                *sum.entry(j).or_insert(0.0) += a;
            }
            sum.retain(|_, a| *a != 0.0);
            for &j in sum.keys() {
                of.entry(j).or_default().push(all.len());
            }
            all.push(sum);
        }
        Rows { all, of }
    }

    fn reading(&self, j: usize) -> &[usize] {
        self.of.get(&j).map_or(&[], |rows| &rows[..])
    }
}

/// The products of `spec` without a coefficient that have a factor of one column.
#[derive(Default)]
struct Products {
    /// The two factors, one column and a sum of others, of each of these columns.
    of: HashMap<usize, (usize, Vec<usize>)>,
    /// The product of two columns, both ways.
    at: HashMap<(usize, usize), usize>,
}

impl Products {
    fn new(spec: &SpatialKernelSpec) -> Self {
        let mut out = Products::default();
        for t in &spec.terms {
            if let EnvTerm::Bilinear { i, j, w } = *t {
                out.add(&[i], &[j], w);
            }
        }
        for t in spec.blf_terms.iter().filter(|t| !t.square) {
            let one = |c: &[f64], cst: f64| cst == 0.0 && c.iter().all(|&c| c == 1.0);
            if one(&t.a_coeffs, t.a_const) && one(&t.b_coeffs, t.b_const) {
                out.add(&t.a_cols, &t.b_cols, t.w);
            }
        }
        out
    }

    fn add(&mut self, a: &[usize], b: &[usize], w: usize) {
        match (a, b) {
            (&[p], y) | (y, &[p]) if !y.contains(&p) => {
                if let &[y] = y {
                    self.at.entry((p, y)).or_insert(w);
                    self.at.entry((y, p)).or_insert(w);
                }
                let mut y = y.to_vec();
                y.sort_unstable();
                self.of.entry(w).or_insert((p, y));
            }
            _ => {}
        }
    }

    /// For each set of two or more columns, none of them negative, whose products with one
    /// other are in a row by their sum: that other, and the product with the sum itself.
    fn pools(&self, spec: &SpatialKernelSpec, rows: &Rows) -> Vec<Pool> {
        let mut sets: BTreeMap<Vec<usize>, BTreeMap<usize, Option<usize>>> = BTreeMap::new();
        let mut add = |out: Vec<usize>, p: usize, whole: Option<usize>| {
            let different = out.windows(2).all(|w| w[0] < w[1]);
            if different && out.len() > 1 && out.iter().all(|&j| spec.global_lo[j] >= 0.0) {
                let at = sets.entry(out).or_default().entry(p).or_default();
                *at = at.or(whole);
            }
        };
        for row in &rows.all {
            // What each column multiplies in this row, `None` if not all by one coefficient.
            let mut by: BTreeMap<usize, (Vec<usize>, Option<f64>)> = BTreeMap::new();
            for (w, &a) in row {
                match self.of.get(w) {
                    Some((p, y)) if y.len() == 1 => {
                        for (p, y) in [(*p, y[0]), (y[0], *p)] {
                            let (all, one) = by.entry(p).or_insert((Vec::new(), Some(a)));
                            all.push(y);
                            *one = one.filter(|&b| a == b);
                        }
                    }
                    Some((p, y)) => add(y.clone(), *p, Some(*w)),
                    None => {}
                }
            }
            for (p, (mut out, one)) in by {
                if one.is_some() {
                    out.sort_unstable();
                    add(out, p, None);
                }
            }
        }
        let of = |(out, factors): (Vec<usize>, BTreeMap<usize, Option<usize>>)| {
            let each = |p: usize| out.iter().map(|&j| self.at.get(&(p, j)).copied()).collect();
            let factors = factors.into_iter().map(|(col, whole)| Factor {
                col,
                each: each(col),
                whole,
            });
            Pool {
                factors: factors.collect(),
                out,
            }
        };
        sets.into_iter().map(of).collect()
    }
}

/// The outflows of one pool, and what multiplies all of them.
struct Pool {
    out: Vec<usize>,
    factors: Vec<Factor>,
}

/// The products of a column that every outflow of a pool is multiplied by.
struct Factor {
    col: usize,
    /// With each outflow, where the relaxation has it.
    each: Vec<Option<usize>>,
    /// With their sum.
    whole: Option<usize>,
}

/// A row that reads the outflows by their sums: the other columns, and the coefficients of the
/// sum of the outflows and of each sum of products.
struct Whole {
    streams: Vec<(usize, f64)>,
    out: f64,
    products: Vec<f64>,
}

impl Whole {
    fn reads_a_product(&self) -> bool {
        self.products.iter().any(|&d| d != 0.0)
    }
}

impl Pool {
    fn whole(&self, row: &Row) -> Option<Whole> {
        // The parts of a factor are its products again, if the outflows add up to 1.
        if self.factors.iter().any(|f| row.contains_key(&f.col)) {
            return None;
        }
        let at = |j: usize| row.get(&j).copied().unwrap_or(0.0);
        let same = |a: Vec<f64>| a.iter().all(|&b| b == a[0]).then_some(a[0]);
        let out = same(self.out.iter().map(|&j| at(j)).collect())?;
        let products = self.factors.iter().map(|f| {
            // One of the two ways to write the sum, so that nothing is added up.
            let whole = f.whole.map_or(0.0, at);
            let each = same(f.each.iter().map(|w| w.map_or(0.0, at)).collect())?;
            (whole == 0.0 || each == 0.0).then_some(whole + each)
        });
        let products = products.collect::<Option<_>>()?;
        let own = self
            .factors
            .iter()
            .flat_map(|f| f.each.iter().chain([&f.whole]));
        let own: BTreeSet<usize> = own.flatten().chain(&self.out).copied().collect();
        let streams = row.iter().filter(|e| !own.contains(e.0));
        Some(Whole {
            streams: streams.map(|(&j, &a)| (j, a)).collect(),
            out,
            products,
        })
    }

    /// The rows that say what the pool mixes: those that read a product, and those of the
    /// outflows and the same streams. Without one of the first kind the split of the point of
    /// the relaxation itself keeps all the others, so they say nothing new.
    fn mixes(&self, rows: &Rows) -> Vec<Whole> {
        let first = self.factors.iter().flat_map(|f| [f.each[0], f.whole]);
        let read: BTreeSet<usize> = (first.flatten())
            .flat_map(|w| rows.reading(w).iter().copied())
            .collect();
        let whole = |r: &usize| self.whole(&rows.all[*r]);
        let mut out: Vec<Whole> = (read.iter().filter_map(whole))
            .filter(Whole::reads_a_product)
            .collect();
        if out.is_empty() {
            return out;
        }
        let streams: BTreeSet<usize> = (out.iter())
            .flat_map(|r| r.streams.iter().map(|e| e.0))
            .collect();
        let others = rows.reading(self.out[0]).iter();
        let others = others.filter(|r| !read.contains(r)).filter_map(whole);
        out.extend(others.filter(|r| r.streams.iter().any(|e| streams.contains(&e.0))));
        out
    }

    /// The part of `row` that goes to the outflow `part`, where `flows` has the first of the
    /// columns that split each stream. `None` if the relaxation lacks a product of it.
    fn part(&self, row: &Whole, part: usize, flows: &BTreeMap<usize, usize>) -> Option<FixedRow> {
        let own = (row.streams.iter()).map(|&(i, a)| (Some(flows[&i] + part), a));
        let products = self.factors.iter().zip(&row.products);
        let products = products.map(|(f, &d)| (f.each[part], d));
        let all = own.chain([(Some(self.out[part]), row.out)]).chain(products);
        let all: Vec<_> = all.filter(|e| e.1 != 0.0).collect();
        Some(FixedRow {
            cols: all.iter().map(|e| e.0).collect::<Option<_>>()?,
            coeffs: all.iter().map(|e| e.1).collect(),
            rhs: 0.0,
        })
    }
}

/// Add to `spec` the columns and rows of the flows through its pools. Returns how many columns.
pub(super) fn add(spec: &mut SpatialKernelSpec) -> usize {
    if !enabled() {
        return 0;
    }
    let rows = Rows::new(spec);
    let (before, most) = (spec.n_cols, (1 + MOST) * spec.n_cols);
    for pool in Products::new(spec).pools(spec, &rows) {
        let mixes = pool.mixes(&rows);
        let streams: BTreeSet<usize> = (mixes.iter())
            .flat_map(|r| r.streams.iter().map(|e| e.0))
            .collect();
        let parts = pool.out.len();
        // One stream goes everywhere in the shares of the outflows.
        if streams.len() < 2 || spec.n_cols + streams.len() * parts > most {
            continue;
        }
        let first = (spec.n_cols..).step_by(parts);
        let flows: BTreeMap<usize, usize> = streams.into_iter().zip(first).collect();
        let split = |r| (0..parts).filter_map(|j| pool.part(r, j, &flows)).collect();
        let split: Vec<Vec<FixedRow>> = mixes.iter().map(split).collect();
        let mut both = mixes.iter().zip(&split);
        if !both.any(|(r, split)| r.reads_a_product() && !split.is_empty()) {
            continue;
        }
        for (&i, &first) in &flows {
            spec.n_cols += parts;
            for _ in 0..parts {
                spec.c.push(0.0);
                spec.integrality.push(false);
                spec.global_lo.push(spec.global_lo[i].clamp(-LP_INF, 0.0));
                spec.global_hi.push(spec.global_hi[i].clamp(0.0, LP_INF));
            }
            for sign in [1.0, -1.0] {
                spec.fixed_rows.push(FixedRow {
                    cols: (first..first + parts).chain([i]).collect(),
                    coeffs: [vec![sign; parts], vec![-sign]].concat(),
                    rhs: 0.0,
                });
            }
        }
        spec.fixed_rows.extend(split.into_iter().flatten());
    }
    spec.n_cols - before
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_build::build_spatial_spec;
    use crate::bnb::spatial_kernel::BlfTerm;
    use crate::bnb::spatial_solve::root_box;
    use crate::nl_parser::parse_nl_file;

    struct Dice(u64);

    impl Dice {
        fn up_to(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }

        /// A multiple of 1/4 in `-most..=most`.
        fn quarter(&mut self, most: usize) -> f64 {
            self.up_to(8 * most + 1) as f64 / 4.0 - most as f64
        }
    }

    /// A pool with `streams`, `out` and `factors`, a product of each of the last two, and the
    /// sums of them for the first factor if `summed`; and a point of it. The streams are first,
    /// then the outflows, the factors, the products by factor, and the products of the sum.
    fn pool(
        dice: &mut Dice,
        (streams, out, factors): (usize, usize, usize),
        summed: bool,
    ) -> (SpatialKernelSpec, Vec<f64>) {
        let n = streams + out + factors;
        let empty = dice.up_to(4) == 0;
        let mut x: Vec<f64> = Vec::new();
        for j in 0..n {
            x.push(match j {
                j if j < streams => dice.quarter(5),
                j if j < streams + out => match empty {
                    true => 0.0,
                    false => dice.quarter(5).max(0.0),
                },
                _ => dice.quarter(3),
            });
        }
        let mut terms = Vec::new();
        let mut blf_terms = Vec::new();
        let single = |a: usize, b: Vec<usize>, w: usize| BlfTerm {
            a_cols: vec![a],
            a_coeffs: vec![1.0],
            a_const: 0.0,
            b_coeffs: vec![1.0; b.len()],
            b_cols: b,
            b_const: 0.0,
            w,
            square: false,
            form_ranges: [(f64::NEG_INFINITY, f64::INFINITY); 2],
            clip_by_aux: false,
        };
        for p in streams + out..n {
            for j in streams..streams + out {
                // One that only the sum has.
                if summed && p == streams + out && j == streams + 1 && dice.up_to(2) == 0 {
                    continue;
                }
                let w = x.len();
                x.push(x[p] * x[j]);
                match dice.up_to(2) {
                    0 => terms.push(EnvTerm::Bilinear { i: j, j: p, w }),
                    _ => blf_terms.push(single(p, vec![j], w)),
                }
            }
        }
        if summed {
            let all: Vec<usize> = (streams..streams + out).collect();
            let sum: f64 = all.iter().map(|&j| x[j]).sum();
            blf_terms.push(single(streams + out, all, x.len()));
            x.push(x[streams + out] * sum);
        }
        let n_cols = x.len();
        let spec = SpatialKernelSpec {
            n_cols,
            n_orig: n,
            c: vec![0.0; n_cols],
            integrality: vec![false; n_cols],
            global_lo: (0..n_cols)
                .map(|j| match j {
                    j if (streams..streams + out).contains(&j) => 0.0,
                    // Of a stream it can be above 0, and that of its parts is not.
                    j if j < streams => x[j] - 1.0,
                    // Below 0, so that only the outflows can be split.
                    j => x[j].min(0.0) - 1.0,
                })
                .collect(),
            global_hi: x.iter().map(|v| v + 1.0).collect(),
            fixed_rows: vec![],
            terms,
            blf_terms,
            uni_terms: vec![],
            norm_terms: vec![],
            complements: vec![],
            zeros: vec![],
            obbt_candidates: vec![],
            obj_floor: None,
        };
        (spec, x)
    }

    fn body(row: &FixedRow, x: &[f64]) -> f64 {
        row.cols
            .iter()
            .zip(&row.coeffs)
            .map(|(&j, a)| a * x[j])
            .sum()
    }

    /// Whatever the rows are, a point that keeps them keeps those of the flows as well, with
    /// each stream split as the outflows are.
    #[test]
    fn every_point_has_its_flows() {
        let mut dice = Dice(3013);
        let (mut made, mut empty, mut summed, mut rows) = (0, 0, 0, 0);
        for case in 0..4000 {
            let size = (1 + dice.up_to(3), 1 + dice.up_to(4), 1 + dice.up_to(3));
            let (streams, out, factors) = size;
            let sums = case % 3 == 0;
            let (mut spec, mut x) = pool(&mut dice, size, sums);
            let all: Vec<usize> = (streams..streams + out).collect();
            // The products by factor, one by one.
            let mut each = vec![Vec::new(); factors];
            let terms = spec.terms.iter().map(|t| match *t {
                EnvTerm::Bilinear { j: p, w, .. } => (p, w),
                _ => unreachable!(),
            });
            let single = spec.blf_terms.iter().filter(|t| t.b_cols.len() == 1);
            for (p, w) in terms.chain(single.map(|t| (t.a_cols[0], t.w))) {
                each[p - streams - out].push(w);
            }
            for _ in 0..1 + dice.up_to(5) {
                let mut row = FixedRow {
                    cols: (0..streams).collect(),
                    coeffs: (0..streams).map(|_| dice.quarter(2)).collect(),
                    rhs: 0.0,
                };
                let mut put = |cols: &[usize], a: f64| {
                    row.cols.extend(cols);
                    row.coeffs.extend(cols.iter().map(|_| a));
                };
                put(&all, dice.quarter(1));
                for (f, each) in each.iter().enumerate() {
                    match sums && f == 0 && (each.len() < out || dice.up_to(2) == 0) {
                        true => put(&[spec.n_cols - 1], dice.quarter(1)),
                        false => put(each, dice.quarter(1)),
                    }
                }
                // One that treats an outflow differently says nothing of the others.
                if dice.up_to(5) == 0 {
                    put(&all[..1], 1.0);
                }
                if dice.up_to(5) == 0 {
                    put(&[0], dice.quarter(1));
                }
                // The quality itself may be read too.
                if dice.up_to(5) == 0 {
                    put(&[streams + out], dice.quarter(1));
                }
                let value = body(&row, &x);
                if value > 0.0 {
                    match dice.up_to(3) {
                        // It says nothing of the parts: their own shares of it are not known.
                        0 => row.rhs = value,
                        _ => row.coeffs.iter_mut().for_each(|a| *a = -*a),
                    }
                }
                spec.fixed_rows.push(row);
            }
            let before = (spec.n_cols, spec.fixed_rows.len());
            let added = add(&mut spec);
            assert_eq!(spec.n_cols, before.0 + added);
            for v in [&spec.c, &spec.global_lo, &spec.global_hi] {
                assert_eq!(v.len(), spec.n_cols);
            }
            assert_eq!(spec.integrality.len(), spec.n_cols);
            if added == 0 {
                assert_eq!(spec.fixed_rows.len(), before.1);
                continue;
            }
            assert_eq!(added % out, 0);
            let sum: f64 = x[streams..streams + out].iter().sum();
            // The first rows are the two for each stream, in order.
            let rows_of = spec.fixed_rows[before.1..].chunks(2).take(added / out);
            let of: Vec<usize> = rows_of.map(|r| r[0].cols[out]).collect();
            for &i in &of {
                for j in 0..out {
                    let share = match sum > 0.0 {
                        true => x[streams + j] / sum,
                        false => f64::from(u8::from(j == case % out)), // any that sum to 1
                    };
                    x.push(x[i] * share);
                }
            }
            for (k, row) in spec.fixed_rows.iter().enumerate() {
                let over = body(row, &x) - row.rhs;
                assert!(
                    over < 1e-9,
                    "case {case}, row {k} by {over}: {row:?} at {x:?}"
                );
            }
            for j in before.0..spec.n_cols {
                assert!(spec.global_lo[j] <= x[j] + 1e-12 && x[j] <= spec.global_hi[j] + 1e-12);
            }
            made += 1;
            empty += usize::from(sum == 0.0);
            summed += usize::from(sums);
            rows += spec.fixed_rows.len() - before.1 - 2 * of.len();
        }
        let counts = [made, empty, summed, rows];
        assert!(
            made > 1000 && empty > 200 && summed > 200 && rows > 3000,
            "{counts:?}"
        );
    }

    /// The pool of `haverly.nl` (Haverly 1978) has two streams and two outflows. Its equation for
    /// the quality reads the product with the sum of the outflows, its limits the single ones.
    #[test]
    fn haverly_has_the_flows_of_two_streams() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl/haverly.nl"
        );
        let m = parse_nl_file(path).unwrap();
        let (lo, hi) = root_box(&m, None).unwrap();
        let mut spec = build_spatial_spec(&m, &lo, &hi, None).unwrap().spec;
        let before = (spec.n_cols, spec.fixed_rows.len());
        assert_eq!(add(&mut spec), 4);
        // Two equations for the streams, and for each outflow the two of the pool.
        let new = &spec.fixed_rows[before.1..];
        assert_eq!(new.len(), 2 * 2 + 2 * 2 * 2, "{new:?}");
        assert!(new.iter().all(|r| r.rhs == 0.0));
        assert!((spec.global_lo[before.0..].iter()).all(|&l| l == 0.0));
        // A debugger says of them that the streams are split.
        let names: Vec<String> = m.variables.iter().map(|v| v.name.clone()).collect();
        let own = spec.lifted(&names);
        let texts: Vec<&str> = own.iter().map(|o| &o.text[..]).collect();
        let parts = [
            "part 1 of x5",
            "part 2 of x5",
            "part 1 of x6",
            "part 2 of x6",
        ];
        assert_eq!(texts[texts.len() - 4..], parts);
    }
}
