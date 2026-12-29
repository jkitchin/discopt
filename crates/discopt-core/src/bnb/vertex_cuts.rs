//! Cuts for several products at once, from the vertices of their box (#2610).
//!
//! The relaxation bounds each product by its own envelope, and a longer product as a chain of
//! two factors each. A sum `q` of products of different variables, and of `-x^2`, is linear or
//! concave in each variable alone. So `q(x) - a'x` has its least value on a box at a vertex, for
//! any `a` (Rikun 1997; Tardella 2004), and `q(x) >= a'x + b` holds with `b` the least of the
//! `2^n` values there. Written in the columns of the products this is a cut.
//!
//! Where `a` comes from does not matter for that. It is taken from
//!
//! - the envelope of `q` at the point to cut off, by a small LP over the vertices, for the
//!   products in one row, and for one product of three factors or more;
//! - the cycle inequalities of the Boolean quadric polytope (Barahona and Mahjoub 1986; for
//!   boxes Burer and Letchford 2009): around a cycle of 0/1 variables the value changes an even
//!   number of times.
//!
//! After `_relax/edge_concave.py`, `multilinear_separation.py` and `cycle_cuts.py`, which need
//! a method each. The edge-concave form is not limited to three variables here.

use crate::bnb::spatial_build::{iv_add, iv_mul, Iv};
use crate::bnb::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec};
use crate::lp::simplex::primal::solve_lp_cols;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{LpStatus, SimplexOptions};
use crate::presolve::directed::next_down;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Most variables of one cut from an LP: `2^n` vertices.
const MAX_VARS: usize = 8;
/// Most products read, rows cut per round, and cycles listed.
const MAX_PRODUCTS: usize = 20_000;
const MAX_BLOCKS: usize = 300;
const MAX_CYCLES: usize = 20_000;

/// `column = scale * product of the variables`; twice the same variable is its square.
#[derive(Clone, Debug, PartialEq)]
pub struct Product {
    /// Column of the value.
    pub column: usize,
    /// The number in front.
    pub scale: f64,
    /// Columns of the factors, in order.
    pub of: Vec<usize>,
}

/// `sum weights * columns` over products of a few variables.
struct Block {
    parts: Vec<(f64, usize)>,
    vars: Vec<usize>,
}

/// What can be cut, collected once.
pub(super) struct Vertices {
    products: Vec<Product>,
    blocks: Vec<Block>,
    cycles: Vec<Vec<usize>>,
    /// The product of two variables.
    pair: HashMap<(usize, usize), usize>,
}

/// The products of `spec`, long ones multiplied out.
fn products(spec: &SpatialKernelSpec) -> Vec<Product> {
    let mut all: BTreeMap<usize, Product> = BTreeMap::new();
    let mut open: Vec<(usize, f64, usize, usize)> = Vec::new();
    for t in &spec.terms {
        match *t {
            EnvTerm::Bilinear { i, j, w } => open.push((w, 1.0, i, j)),
            EnvTerm::Monomial { i, s, p: 2, .. } => open.push((s, 1.0, i, i)),
            _ => {}
        }
    }
    for t in &spec.blf_terms {
        if let ([i], [j], [a], [b]) = (
            &t.a_cols[..],
            &t.b_cols[..],
            &t.a_coeffs[..],
            &t.b_coeffs[..],
        ) {
            let scale = a * b;
            // Only where the number is exact.
            let exact = a.abs() == 1.0 || b.abs() == 1.0;
            if t.a_const == 0.0 && t.b_const == 0.0 && exact && scale != 0.0 {
                open.push((t.w, scale, *i, *j));
            }
        }
    }
    open.truncate(MAX_PRODUCTS);
    let written: BTreeSet<usize> = open.iter().map(|o| o.0).collect();
    // A factor that is itself a product comes first; what never gets its factors is dropped.
    while !open.is_empty() {
        let before = open.len();
        open.retain(|&(column, scale, i, j)| {
            let part = |c: usize| match all.get(&c) {
                Some(p) => Some((p.scale, p.of.clone())),
                None if written.contains(&c) => None,
                None => Some((1.0, vec![c])),
            };
            let (Some(a), Some(b)) = (part(i), part(j)) else {
                return true;
            };
            let mut of = [a.1, b.1].concat();
            of.sort_unstable();
            // At most one number that is not a sign: the scale is then exact.
            let plain = |v: f64| v.abs() == 1.0;
            let exact = [scale, a.0, b.0].iter().filter(|v| !plain(**v)).count() <= 1;
            let own = match exact && of.len() <= MAX_VARS {
                true => Product {
                    column,
                    scale: scale * a.0 * b.0,
                    of,
                },
                // Taken as a variable.
                false => Product {
                    column,
                    scale: 1.0,
                    of: vec![column],
                },
            };
            all.insert(column, own);
            false
        });
        if open.len() == before {
            break;
        }
    }
    all.into_values().filter(|p| p.of.len() > 1).collect()
}

fn distinct(of: &[usize]) -> bool {
    of.windows(2).all(|w| w[0] != w[1])
}

impl Vertices {
    pub(super) fn of_spec(spec: &SpatialKernelSpec) -> Self {
        Self::new(spec, products(spec))
    }

    /// For columns that are known to be `products`.
    pub(super) fn new(spec: &SpatialKernelSpec, products: Vec<Product>) -> Self {
        let bounded = |j: usize| {
            let (l, u) = (spec.global_lo[j], spec.global_hi[j]);
            l.abs() < 1e6 && u.abs() < 1e6 && u - l > 1e-9
        };
        let products: Vec<Product> = (products.into_iter())
            .filter(|p| p.of.iter().all(|&j| bounded(j)))
            .collect();
        let at: HashMap<usize, usize> = products.iter().map(|p| p.column).zip(0..).collect();
        let mut blocks = Vec::new();
        let sum = |cols: &[usize], coeffs: &[f64], blocks: &mut Vec<Block>| {
            // A square only where its weight makes it concave.
            let mut parts: Vec<(f64, usize)> = (cols.iter().zip(coeffs))
                .filter_map(|(j, &c)| at.get(j).map(|&k| (c, k)))
                .filter(|&(c, k)| {
                    let of = &products[k].of;
                    c != 0.0 && (distinct(of) || of.len() == 2 && c * products[k].scale < 0.0)
                })
                .collect();
            while let Some(first) = parts.pop() {
                let mut own = Block {
                    vars: products[first.1].of.clone(),
                    parts: vec![first],
                };
                own.vars.dedup();
                loop {
                    let touches =
                        |p: &(f64, usize)| products[p.1].of.iter().any(|j| own.vars.contains(j));
                    let Some(k) = parts.iter().position(touches) else {
                        break;
                    };
                    let p = parts.swap_remove(k);
                    own.vars.extend(&products[p.1].of);
                    own.vars.sort_unstable();
                    own.vars.dedup();
                    own.parts.push(p);
                }
                if own.parts.len() > 1 && own.vars.len() <= MAX_VARS && blocks.len() < MAX_BLOCKS {
                    blocks.push(own);
                }
            }
        };
        for r in &spec.fixed_rows {
            sum(&r.cols, &r.coeffs, &mut blocks);
        }
        let cost: Vec<usize> = (0..spec.c.len()).filter(|&j| spec.c[j] != 0.0).collect();
        let weights: Vec<f64> = cost.iter().map(|&j| spec.c[j]).collect();
        sum(&cost, &weights, &mut blocks);
        let long = (0..products.len())
            .filter(|&k| products[k].of.len() > 2 && distinct(&products[k].of))
            .take(MAX_BLOCKS);
        for k in long {
            for sign in [1.0, -1.0] {
                blocks.push(Block {
                    parts: vec![(sign, k)],
                    vars: products[k].of.clone(),
                });
            }
        }
        let pair: HashMap<(usize, usize), usize> = (products.iter().enumerate())
            .filter(|(_, p)| p.of.len() == 2 && p.of[0] != p.of[1])
            .map(|(k, p)| ((p.of[0], p.of[1]), k))
            .collect();
        let cycles = cycles(&pair);
        Vertices {
            products,
            blocks,
            cycles,
            pair,
        }
    }

    /// Cuts of `x`, each with how far it takes the point off.
    pub(super) fn cuts(
        &self,
        spec: &SpatialKernelSpec,
        x: &[f64],
        lp: &SimplexOptions,
        out: &mut Vec<(f64, FixedRow)>,
    ) {
        for b in &self.blocks {
            if crate::clock::over(lp.deadline) {
                return;
            }
            out.extend(self.block(spec, b, x, lp));
        }
        for c in &self.cycles {
            out.extend(self.cycle(spec, c, x));
        }
    }

    /// `sum parts >= slopes x + b` for the greatest `b` that the vertices allow, rounded down.
    fn cut(
        &self,
        spec: &SpatialKernelSpec,
        parts: &[(f64, usize)],
        slopes: &[(usize, f64)],
        x: &[f64],
    ) -> Option<(f64, FixedRow)> {
        let n = slopes.len();
        let mut least = f64::INFINITY;
        let mut size = 1e-3f64;
        // The largest number that is added up, for the rounding.
        let mut largest = size;
        for v in 0..1usize << n {
            let at = |j: usize| -> Iv {
                let k = slopes.iter().position(|s| s.0 == j).expect("a variable");
                let bounds = [spec.global_lo[j], spec.global_hi[j]];
                let e = bounds[v >> k & 1];
                (e, e)
            };
            let mut sum: Iv = (0.0, 0.0);
            for &(c, k) in parts {
                let p = &self.products[k];
                let value = (p.of.iter()).fold((p.scale, p.scale), |a, &j| iv_mul(a, at(j)));
                let value = iv_mul((c, c), value);
                largest = largest.max(value.0.abs());
                sum = iv_add(sum, value);
            }
            size = size.max(sum.0.abs());
            for &(j, a) in slopes {
                let value = iv_mul((-a, -a), at(j));
                largest = largest.max(value.0.abs());
                sum = iv_add(sum, value);
            }
            least = least.min(sum.0);
        }
        let mut terms: BTreeMap<usize, f64> = BTreeMap::new();
        let columns = parts.iter().map(|&(c, k)| (self.products[k].column, -c));
        for (j, a) in slopes.iter().copied().chain(columns) {
            // A product may be a factor of nothing here, so no column comes twice.
            if a != 0.0 && terms.insert(j, a).is_some() {
                return None;
            }
        }
        let left: f64 = terms.iter().map(|(&j, a)| a * x[j]).sum();
        // Room for a point that misses its rows by a rounding.
        let rhs = -next_down(least - 1e-9 * largest);
        let short = (left - rhs) / size;
        let (cols, coeffs) = terms.into_iter().unzip();
        (rhs.is_finite() && short > 0.0).then_some((short, FixedRow { cols, coeffs, rhs }))
    }

    /// The slopes of the envelope at `x`: `min sum l_v q(v)` over `sum l_v v = x`,
    /// `sum l_v = 1`, in the box scaled to `[0, 1]`.
    fn block(
        &self,
        spec: &SpatialKernelSpec,
        b: &Block,
        x: &[f64],
        lp: &SimplexOptions,
    ) -> Option<(f64, FixedRow)> {
        let n = b.vars.len();
        let ends = |j: usize| (spec.global_lo[j], spec.global_hi[j]);
        let count = 1usize << n;
        let mut a = vec![0.0; (n + 1) * count];
        let mut cost = vec![0.0; count];
        for v in 0..count {
            for k in 0..n {
                a[k * count + v] = f64::from(v as u32 >> k & 1);
            }
            a[n * count + v] = 1.0;
            let at = |j: usize| {
                let k = b.vars.iter().position(|&i| i == j).expect("a variable");
                if v >> k & 1 == 1 {
                    ends(j).1
                } else {
                    ends(j).0
                }
            };
            cost[v] = (b.parts.iter())
                .map(|&(c, k)| {
                    let p = &self.products[k];
                    c * p.scale * p.of.iter().map(|&j| at(j)).product::<f64>()
                })
                .sum();
        }
        let size = cost.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        if !(size > 0.0 && size.is_finite()) {
            return None;
        }
        cost.iter_mut().for_each(|c| *c /= size);
        let mut rhs: Vec<f64> = (b.vars.iter())
            .map(|&j| ((x[j] - ends(j).0) / (ends(j).1 - ends(j).0)).clamp(0.0, 1.0))
            .collect();
        rhs.push(1.0);
        let cols = SparseCols::from_dense(&a, n + 1, count);
        let (l, u) = (vec![0.0; count], vec![1.0; count]);
        let sol = solve_lp_cols(cols, n + 1, count, &cost, &l, &u, &rhs, lp);
        if sol.status != LpStatus::Optimal || sol.dual.len() != n + 1 {
            return None;
        }
        let now: f64 = (b.parts.iter())
            .map(|&(c, k)| c * x[self.products[k].column])
            .sum();
        if sol.obj * size <= now + 1e-7 * size {
            return None;
        }
        let slopes: Vec<(usize, f64)> = (b.vars.iter().zip(&sol.dual))
            .map(|(&j, y)| (j, y * size / (ends(j).1 - ends(j).0)))
            .collect();
        self.cut(spec, &b.parts, &slopes, x)
    }

    /// The inequality of a cycle for the set of edges that `x` violates most.
    ///
    /// With `u` the variables scaled to `[0, 1]` and `t = u_i + u_j - 2 u_i u_j` (1 where two
    /// binaries differ), `sum_F (1 - t) + sum_rest t >= 1` for every odd set `F` of its edges.
    fn cycle(&self, spec: &SpatialKernelSpec, c: &[usize], x: &[f64]) -> Option<(f64, FixedRow)> {
        let width = |j: usize| spec.global_hi[j] - spec.global_lo[j];
        let low = |j: usize| spec.global_lo[j];
        let unit = |j: usize| (x[j] - low(j)) / width(j);
        let edges: Vec<(usize, usize, usize)> = (0..c.len())
            .map(|k| {
                let (i, j) = (c[k], c[(k + 1) % c.len()]);
                let (i, j) = (i.min(j), i.max(j));
                (i, j, self.pair[&(i, j)])
            })
            .collect();
        let changes: Vec<f64> = (edges.iter())
            .map(|&(i, j, k)| {
                let p = &self.products[k];
                let both = x[p.column] / p.scale - low(i) * x[j] - low(j) * x[i] + low(i) * low(j);
                unit(i) + unit(j) - 2.0 * both / (width(i) * width(j))
            })
            .collect();
        let mut odd: Vec<bool> = changes.iter().map(|&t| t > 0.5).collect();
        if odd.iter().filter(|o| **o).count() % 2 == 0 {
            // The edge that costs least to move.
            let near = |k: &usize| (changes[*k] - 0.5).abs();
            let k = (0..odd.len()).min_by(|a, b| near(a).total_cmp(&near(b)))?;
            odd[k] = !odd[k];
        }
        let left: f64 = (changes.iter().zip(&odd))
            .map(|(&t, &f)| if f { 1.0 - t } else { t })
            .sum();
        if left > 1.0 - 1e-6 {
            return None;
        }
        // `sum sign t >= ..` in the products and the variables.
        let mut parts = Vec::with_capacity(c.len());
        let mut slopes: BTreeMap<usize, f64> = BTreeMap::new();
        for (&(i, j, k), &f) in edges.iter().zip(&odd) {
            let sign = if f { -1.0 } else { 1.0 };
            let weight = -2.0 * sign / (width(i) * width(j));
            parts.push((weight / self.products[k].scale, k));
            *slopes.entry(j).or_default() += weight * low(i) - sign / width(j);
            *slopes.entry(i).or_default() += weight * low(j) - sign / width(i);
        }
        let slopes: Vec<(usize, f64)> = slopes.into_iter().collect();
        self.cut(spec, &parts, &slopes, x)
    }
}

/// Triangles, and cycles of four with no chord: with one, the triangles say it all.
fn cycles(pair: &HashMap<(usize, usize), usize>) -> Vec<Vec<usize>> {
    let mut near: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &(i, j) in pair.keys() {
        near.entry(i).or_default().insert(j);
        near.entry(j).or_default().insert(i);
    }
    let mut out = Vec::new();
    for (&i, all) in &near {
        for &j in all.range(i + 1..) {
            for &k in near[&j].range(j + 1..).filter(|k| all.contains(k)) {
                out.push(vec![i, j, k]);
                if out.len() >= MAX_CYCLES {
                    return out;
                }
            }
        }
    }
    // `i` is the least of the four, and `j < l` its neighbours.
    for (&i, all) in &near {
        let above: Vec<usize> = all.range(i + 1..).copied().collect();
        for (p, &j) in above.iter().enumerate() {
            for &l in &above[p + 1..] {
                if near[&j].contains(&l) {
                    continue;
                }
                for &k in near[&j].range(i + 1..) {
                    if near[&l].contains(&k) && !all.contains(&k) {
                        out.push(vec![i, j, k, l]);
                        if out.len() >= MAX_CYCLES {
                            return out;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_kernel::merged_form;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = (self.0.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn within(&mut self, l: f64, u: f64) -> f64 {
            l + (u - l) * self.unit()
        }
    }

    fn blank() -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols: 0,
            n_orig: 0,
            c: Vec::new(),
            integrality: Vec::new(),
            global_lo: Vec::new(),
            global_hi: Vec::new(),
            fixed_rows: Vec::new(),
            terms: Vec::new(),
            blf_terms: Vec::new(),
            uni_terms: Vec::new(),
            norm_terms: Vec::new(),
            complements: Vec::new(),
            zeros: vec![],
            obbt_candidates: Vec::new(),
            obj_floor: None,
        }
    }

    /// Cuts at points off the products never cut a point that is on them, some are violated
    /// where the envelope of each product alone holds, and the hull of a product is reached.
    #[test]
    fn points_on_the_products_stay() {
        let mut r = Rng(3);
        let (mut made, mut checked, mut near) = (0, 0, 0);
        for case in 0..60 {
            // Four variables, all pairs, one triple as a chain, two squares.
            let n = 4;
            let mut spec = blank();
            let mut terms = Vec::new();
            let mut w = n;
            for i in 0..n {
                for j in i + 1..n {
                    terms.push(EnvTerm::Bilinear { i, j, w });
                    w += 1;
                }
            }
            terms.push(EnvTerm::Bilinear { i: 4, j: 2, w });
            terms.push(EnvTerm::Bilinear {
                i: 0,
                j: 0,
                w: w + 1,
            });
            terms.push(EnvTerm::Bilinear {
                i: 3,
                j: 3,
                w: w + 2,
            });
            let all = w + 3;
            spec.terms = terms;
            spec.n_orig = n;
            spec.n_cols = all;
            spec.c = vec![0.0; all];
            let lo: Vec<f64> = (0..n).map(|_| (4.0 * r.unit()).floor() - 2.0).collect();
            let hi: Vec<f64> = lo
                .iter()
                .map(|l| l + 1.0 + (3.0 * r.unit()).floor())
                .collect();
            let lift = |x: &[f64]| {
                let mut x = x.to_vec();
                for i in 0..n {
                    for j in i + 1..n {
                        x.push(x[i] * x[j]);
                    }
                }
                x.extend([x[0] * x[1] * x[2], x[0] * x[0], x[3] * x[3]]);
                x
            };
            spec.global_lo = lo.iter().copied().chain(vec![-1e20; all - n]).collect();
            spec.global_hi = hi.iter().copied().chain(vec![1e20; all - n]).collect();
            let coeffs: Vec<f64> = (n..all)
                .map(|j| r.within(-3.0, 3.0) - if j >= all - 2 { 2.0 } else { 0.0 })
                .collect();
            spec.fixed_rows = vec![FixedRow {
                cols: (n..all).collect(),
                coeffs,
                rhs: 0.0,
            }];
            let v = Vertices::of_spec(&spec);
            assert_eq!(v.products.len(), 9);
            assert_eq!((v.cycles.len(), v.blocks.len()), (4, 3), "{case}");
            for _ in 0..4 {
                // A point on them, moved off.
                let x: Vec<f64> = (0..n).map(|j| r.within(lo[j], hi[j])).collect();
                let mut x = lift(&x);
                x[n..].iter_mut().for_each(|w| *w += r.within(-2.0, 2.0));
                let mut cuts = Vec::new();
                v.cuts(&spec, &x, &SimplexOptions::default(), &mut cuts);
                made += cuts.len();
                for (_, cut) in &cuts {
                    assert_eq!(merged_form(&cut.cols, &cut.coeffs).len(), cut.cols.len());
                    let mut least = f64::INFINITY;
                    for k in 0..60 {
                        // Vertices, edges and the inside.
                        let p: Vec<f64> = (0..n)
                            .map(|j| match (r.unit() * 4.0) as usize {
                                _ if k % 3 == 0 => r.within(lo[j], hi[j]),
                                0 | 1 => lo[j],
                                2 => hi[j],
                                _ if k % 3 == 1 => hi[j],
                                _ => r.within(lo[j], hi[j]),
                            })
                            .collect();
                        let p = lift(&p);
                        let left: f64 = cut
                            .cols
                            .iter()
                            .zip(&cut.coeffs)
                            .map(|(&j, a)| a * p[j])
                            .sum();
                        assert!(left <= cut.rhs + 1e-12, "{case} {cut:?} {p:?}");
                        least = least.min(cut.rhs - left);
                        checked += 1;
                    }
                    near += usize::from(least < 1e-6);
                }
            }
        }
        assert!(
            made > 400 && checked > 20_000 && 2 * near > made,
            "{made} {checked} {near}"
        );
    }

    /// Three binaries at 1/2 with `x y = y z = 1/2` and `x z = 0` pass every envelope of two
    /// and no cycle.
    #[test]
    fn a_frustrated_triangle_is_cut() {
        let mut spec = SpatialKernelSpec {
            terms: vec![
                EnvTerm::Bilinear { i: 0, j: 1, w: 3 },
                EnvTerm::Bilinear { i: 1, j: 2, w: 4 },
                EnvTerm::Bilinear { i: 0, j: 2, w: 5 },
            ],
            n_orig: 3,
            n_cols: 6,
            c: vec![0.0; 6],
            ..blank()
        };
        spec.global_lo = vec![0.0; 6];
        spec.global_hi = vec![1.0; 6];
        let x = [0.5, 0.5, 0.5, 0.5, 0.5, 0.0];
        let mut cuts = Vec::new();
        Vertices::of_spec(&spec).cuts(&spec, &x, &SimplexOptions::default(), &mut cuts);
        assert_eq!(cuts.len(), 1);
        // `2 xy + 2 yz - 2 xz <= 2 y`, off by 1.
        let cut = &cuts[0].1;
        let left: f64 = cut
            .cols
            .iter()
            .zip(&cut.coeffs)
            .map(|(&j, a)| a * x[j])
            .sum();
        assert!((left - cut.rhs - 1.0).abs() < 1e-6, "{cut:?}");
    }
}
