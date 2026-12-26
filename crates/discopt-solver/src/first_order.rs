//! Multipliers for a large linear program without a factorization (#2610).
//!
//! The products of the rows of an assignment problem make linear programs with tens of
//! thousands of degenerate rows, on which neither the simplex nor the interior-point
//! method ends in useful time. A primal-dual gradient method needs two products with the
//! matrix per step, and its multipliers are good long before they are exact. Any
//! multipliers will do here ([`crate::certificate`]).
//!
//! Written from the papers: the iteration of Chambolle and Pock (2011) with the scaling, step
//! sizes, restarts and primal weight of Applegate et al. (2021), restarted by the error in
//! the optimality conditions as in Lu and Yang (2023).

use discopt_core::clock;
use discopt_core::clock::Instant;

/// `min c'x`, `A x = b` in the first `equal` rows and `A x <= b` in the others, and `lo <= x
/// <= hi`, which is a finite box.
pub(crate) struct Program {
    pub(crate) cost: Vec<f64>,
    pub(crate) rows: Vec<Vec<(usize, f64)>>,
    pub(crate) side: Vec<f64>,
    pub(crate) equal: usize,
    pub(crate) lo: Vec<f64>,
    pub(crate) hi: Vec<f64>,
}

const STEPS: usize = 40_000;
const EVERY: usize = 64;
const TOL: f64 = 1e-5;

/// A sparse matrix by rows.
struct Matrix {
    start: Vec<usize>,
    entries: Vec<(u32, f64)>,
}

impl Matrix {
    fn new(rows: &[Vec<(usize, f64)>]) -> Self {
        let mut start = vec![0];
        let mut entries = Vec::new();
        for r in rows {
            entries.extend(r.iter().map(|&(j, v)| (j as u32, v)));
            start.push(entries.len());
        }
        Matrix { start, entries }
    }

    fn times(&self, x: &[f64], out: &mut [f64]) {
        for (o, w) in out.iter_mut().zip(self.start.windows(2)) {
            let row = &self.entries[w[0]..w[1]];
            *o = row.iter().map(|&(j, v)| v * x[j as usize]).sum();
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// A pair of iterates with their products with the matrix.
#[derive(Clone)]
struct Pair {
    x: Vec<f64>,
    y: Vec<f64>,
    ax: Vec<f64>,
    aty: Vec<f64>,
}

/// How far a pair is from optimal, and the value that its multipliers prove but for
/// rounding.
struct Error {
    primal: f64,
    dual: f64,
    value: f64,
}

impl Program {
    /// Values and multipliers, from `start` on. The multipliers are the best seen.
    pub(crate) fn solve(
        &self,
        start: Option<(Vec<f64>, Vec<f64>)>,
        deadline: Option<Instant>,
    ) -> (Vec<f64>, Vec<f64>) {
        let (n, m) = (self.cost.len(), self.rows.len());
        // Rows and columns with entries of like size.
        let (mut by_row, mut by_col) = (vec![1.0f64; m], vec![1.0f64; n]);
        for round in 0..11 {
            let last = round == 10;
            let (mut r, mut c) = (vec![0.0f64; m], vec![0.0f64; n]);
            for (i, row) in self.rows.iter().enumerate() {
                for &(j, v) in row {
                    let v = (v * by_row[i] * by_col[j]).abs();
                    let join = |a: f64| if last { a + v } else { a.max(v) };
                    (r[i], c[j]) = (join(r[i]), join(c[j]));
                }
            }
            let shrink = |s: &mut f64, v: f64| {
                if v > 0.0 {
                    *s /= v.sqrt();
                }
            };
            by_row.iter_mut().zip(r).for_each(|(s, v)| shrink(s, v));
            by_col.iter_mut().zip(c).for_each(|(s, v)| shrink(s, v));
        }
        let rows: Vec<Vec<(usize, f64)>> = (self.rows.iter().zip(&by_row))
            .map(|(row, s)| row.iter().map(|&(j, v)| (j, v * s * by_col[j])).collect())
            .collect();
        let mut columns = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            row.iter().for_each(|&(j, v)| columns[j].push((i, v)));
        }
        let (a, at) = (Matrix::new(&rows), Matrix::new(&columns));
        let scaled =
            |v: &[f64], s: &[f64]| -> Vec<f64> { v.iter().zip(s).map(|(v, s)| v * s).collect() };
        let over =
            |v: &[f64], s: &[f64]| -> Vec<f64> { v.iter().zip(s).map(|(v, s)| v / s).collect() };
        let (c, b) = (scaled(&self.cost, &by_col), scaled(&self.side, &by_row));
        let (lo, hi) = (over(&self.lo, &by_col), over(&self.hi, &by_col));
        let (size_c, size_b) = (1.0 + norm(&c), 1.0 + norm(&b));

        let within = |v: f64, j: usize| v.max(lo[j]).min(hi[j]);
        let allowed = |v: f64, i: usize| if i < self.equal { v } else { v.max(0.0) };
        let complete = |x: Vec<f64>, y: Vec<f64>| {
            let (mut ax, mut aty) = (vec![0.0; m], vec![0.0; n]);
            a.times(&x, &mut ax);
            at.times(&y, &mut aty);
            Pair { x, y, ax, aty }
        };
        let judge = |p: &Pair| -> Error {
            let broken = (p.ax.iter().zip(&b).enumerate()).map(|(i, (v, b))| {
                if i < self.equal {
                    v - b
                } else {
                    (v - b).max(0.0)
                }
            });
            let primal = broken.map(|v| v * v).sum::<f64>().sqrt();
            let mut value = -p.y.iter().zip(&b).map(|(y, b)| y * b).sum::<f64>();
            let mut cost = 0.0;
            for j in 0..n {
                let slope = c[j] + p.aty[j];
                value += slope * if slope > 0.0 { lo[j] } else { hi[j] };
                cost += c[j] * p.x[j];
            }
            Error {
                primal,
                dual: (cost - value).abs(),
                value,
            }
        };

        let (x, y) = start.unwrap_or_else(|| (vec![0.0; n], vec![0.0; m]));
        let x = over(&x, &by_col)
            .into_iter()
            .enumerate()
            .map(|(j, v)| within(v, j));
        let y = over(&y, &by_row)
            .into_iter()
            .enumerate()
            .map(|(i, v)| allowed(v, i));
        let mut now = complete(x.collect(), y.collect());
        let mut anchor = now.clone();
        let mut sum = Pair {
            x: vec![0.0; n],
            y: vec![0.0; m],
            ax: vec![0.0; m],
            aty: vec![0.0; n],
        };
        let mut total = 0.0;
        let mut weight = if norm(&c) > 0.0 && norm(&b) > 0.0 {
            norm(&c) / norm(&b)
        } else {
            1.0
        };
        // The largest entry is at most 1 now.
        let mut step = 1.0;
        let merit =
            |e: &Error, w: f64| (w * e.primal).hypot(e.dual / size_c).max(f64::MIN_POSITIVE);
        let first = judge(&now);
        let mut at_restart = merit(&first, weight);
        let mut before = at_restart;
        let mut best = (first.value, now.y.clone());
        let mut since = 0usize;
        let (mut next_x, mut next_y) = (vec![0.0; n], vec![0.0; m]);
        let (mut next_ax, mut next_aty) = (vec![0.0; m], vec![0.0; n]);
        for k in 1..=STEPS {
            // One step, shorter until it is within what the matrix allows.
            loop {
                for j in 0..n {
                    let v = now.x[j] - step / weight * (c[j] + now.aty[j]);
                    next_x[j] = within(v, j);
                }
                a.times(&next_x, &mut next_ax);
                for i in 0..m {
                    let v = now.y[i] + step * weight * (2.0 * next_ax[i] - now.ax[i] - b[i]);
                    next_y[i] = allowed(v, i);
                }
                at.times(&next_y, &mut next_aty);
                let (mut dx, mut dy, mut cross) = (0.0, 0.0, 0.0);
                for j in 0..n {
                    let d = next_x[j] - now.x[j];
                    dx += d * d;
                    cross += d * (next_aty[j] - now.aty[j]);
                }
                for (p, q) in next_y.iter().zip(&now.y) {
                    dy += (p - q) * (p - q);
                }
                let most = if cross == 0.0 {
                    f64::INFINITY
                } else {
                    0.5 * (weight * dx + dy / weight) / f64::abs(cross)
                };
                let used = step;
                let t = k as f64 + 1.0;
                step = ((1.0 - t.powf(-0.3)) * most).min((1.0 + t.powf(-0.6)) * step);
                if used <= most {
                    total += used;
                    let add = |s: &mut [f64], v: &[f64]| {
                        s.iter_mut().zip(v).for_each(|(s, v)| *s += used * v);
                    };
                    add(&mut sum.x, &next_x);
                    add(&mut sum.y, &next_y);
                    add(&mut sum.ax, &next_ax);
                    add(&mut sum.aty, &next_aty);
                    break;
                }
            }
            std::mem::swap(&mut now.x, &mut next_x);
            std::mem::swap(&mut now.y, &mut next_y);
            std::mem::swap(&mut now.ax, &mut next_ax);
            std::mem::swap(&mut now.aty, &mut next_aty);
            since += 1;
            if k % EVERY != 0 {
                continue;
            }
            let mean = |v: &[f64]| -> Vec<f64> { v.iter().map(|v| v / total).collect() };
            let average = Pair {
                x: mean(&sum.x),
                y: mean(&sum.y),
                ax: mean(&sum.ax),
                aty: mean(&sum.aty),
            };
            let (mut e, other) = (judge(&now), judge(&average));
            for (e, p) in [(&e, &now), (&other, &average)] {
                if e.value > best.0 {
                    best = (e.value, p.y.clone());
                }
            }
            let averaged = merit(&other, weight) < merit(&e, weight);
            if averaged {
                e = other;
            }
            let error = merit(&e, weight);
            let close = e.primal <= TOL * size_b && e.dual <= TOL * (1.0 + e.value.abs());
            if close || clock::over(deadline) || clock::raised() {
                if averaged {
                    now = average;
                }
                break;
            }
            let restart = error <= 0.2 * at_restart
                || (error <= 0.8 * at_restart && error > before)
                || since as f64 >= 0.36 * k as f64;
            before = error;
            if restart {
                if averaged {
                    now = complete(average.x, average.y);
                }
                let far = |p: &[f64], q: &[f64]| {
                    p.iter()
                        .zip(q)
                        .map(|(p, q)| (p - q) * (p - q))
                        .sum::<f64>()
                        .sqrt()
                };
                let (dx, dy) = (far(&now.x, &anchor.x), far(&now.y, &anchor.y));
                if dx > 1e-10 && dy > 1e-10 {
                    weight = (0.5 * (dy / dx).ln() + 0.5 * weight.ln()).exp();
                }
                anchor = now.clone();
                for v in [&mut sum.x, &mut sum.y, &mut sum.ax, &mut sum.aty] {
                    v.fill(0.0);
                }
                total = 0.0;
                since = 0;
                at_restart = merit(&judge(&now), weight);
                before = at_restart;
            }
        }
        (scaled(&now.x, &by_col), scaled(&best.1, &by_row))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Programs built from a pair that is optimal: the multipliers found prove its value.
    #[test]
    fn multipliers_reach_the_least_value() {
        let mut state = 5u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..10 {
            let (n, m, equal) = (12, 8, 3);
            let x: Vec<f64> = (0..n)
                .map(|j| if j % 3 == 0 { draw() } else { (j % 2) as f64 })
                .collect();
            let y: Vec<f64> = (0..m)
                .map(|i| {
                    if i < equal {
                        draw() - 0.5
                    } else {
                        (i % 2) as f64 * draw()
                    }
                })
                .collect();
            let scale = 10f64.powi(case % 3);
            let rows: Vec<Vec<(usize, f64)>> = (0..m)
                .map(|_| {
                    (0..n)
                        .map(|j| (j, scale * (2.0 * draw() - 1.0)))
                        .filter(|t| t.0 % 5 != 1)
                        .collect()
                })
                .collect();
            let ax: Vec<f64> = rows
                .iter()
                .map(|r| r.iter().map(|t| t.1 * x[t.0]).sum())
                .collect();
            let side = (0..m).map(|i| {
                if i < equal || y[i] > 0.0 {
                    ax[i]
                } else {
                    ax[i] + draw()
                }
            });
            let side: Vec<f64> = side.collect();
            let mut cost: Vec<f64> = (0..n)
                .map(|j| {
                    if j % 3 == 0 {
                        0.0
                    } else if j % 2 == 0 {
                        draw()
                    } else {
                        -draw()
                    }
                })
                .collect();
            for (r, y) in rows.iter().zip(&y) {
                r.iter().for_each(|t| cost[t.0] -= y * t.1);
            }
            let want: f64 = cost.iter().zip(&x).map(|(c, x)| c * x).sum();
            let p = Program {
                cost,
                rows,
                side,
                equal,
                lo: vec![0.0; n],
                hi: vec![1.0; n],
            };
            let (_, y) = p.solve(None, None);
            let mut value = -y.iter().zip(&p.side).map(|(y, b)| y * b).sum::<f64>();
            let mut slope = p.cost.clone();
            for (i, (r, y)) in p.rows.iter().zip(&y).enumerate() {
                assert!(i < equal || *y >= 0.0);
                r.iter().for_each(|t| slope[t.0] += y * t.1);
            }
            value += slope.iter().map(|s| s.min(0.0)).sum::<f64>();
            assert!(
                (value - want).abs() < 1e-3 * (1.0 + want.abs()),
                "{case}: {value} {want}"
            );
        }
    }
}
