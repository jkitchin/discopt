//! An NLP with the caller's own operators (#2610) and the functions POUNCE does not have.
//!
//! POUNCE's expressions have no place for them. Each use `op(t)` becomes two columns, `t`
//! and `y`, and two rows: `argument - t = 0`, which POUNCE's expressions hold in full, and
//! `y - op(t) = 0`, whose second half is added here. So the derivatives stay exact.

use crate::kinks::Kink;
use discopt_core::bnb::elementary::Elementary::LogNormCdf;
use discopt_core::bnb::spatial_build::Func;
use discopt_core::expr::MathFunc;
use discopt_core::operator::Held;
use discopt_core::signed_power::SignedPower;
use pounce_nl::nl_reader::NlTnlp;
use pounce_rs::pounce_nlp::tnlp::{
    BoundsInfo, IpoptCq, IpoptData, IterStats, NlpInfo, Solution, SparsityRequest, StartingPoint,
};
use pounce_rs::{Index, Number, TNLP};

/// A function that POUNCE does not have.
#[derive(Clone)]
pub(crate) enum Foreign {
    Own(Held),
    LogNormCdf,
    SignedPower(SignedPower),
}

/// Least distance from 0 at which a signed power is differentiated: one of its derivatives has a
/// pole there, which a solver that takes steps cannot use.
const OFF_POLE: f64 = 1e-12;

impl Foreign {
    pub(crate) fn of(func: MathFunc) -> Option<Self> {
        match Func::of(func)? {
            Func::Custom(op) => Some(Foreign::Own(op.get())),
            Func::Elementary(LogNormCdf) => Some(Foreign::LogNormCdf),
            Func::SignedPower(f) => Some(Foreign::SignedPower(f)),
            _ => None,
        }
    }

    fn value(&self, t: f64) -> f64 {
        match self {
            Foreign::Own(op) => op.value(t),
            Foreign::LogNormCdf => LogNormCdf.f(t),
            Foreign::SignedPower(f) => f.value(t),
        }
    }

    fn derivative(&self, t: f64) -> f64 {
        match self {
            Foreign::Own(op) => op.derivative(t),
            Foreign::LogNormCdf => LogNormCdf.fp(t),
            Foreign::SignedPower(f) if f.exponent() < 1.0 => f.derivative(t.abs().max(OFF_POLE)),
            Foreign::SignedPower(f) => f.derivative(t),
        }
    }

    /// Whether the derivative at `t` is that at some distance from a pole.
    pub(crate) fn is_steep(&self, t: f64) -> bool {
        matches!(self, Foreign::SignedPower(f) if f.exponent() < 1.0) && t.abs() < OFF_POLE
    }

    fn second_derivative(&self, t: f64) -> f64 {
        match self {
            Foreign::Own(op) => op.second_derivative(t),
            Foreign::LogNormCdf => {
                let slope = LogNormCdf.fp(t);
                -slope * (t + slope)
            }
            Foreign::SignedPower(f) if t != 0.0 && f.exponent() < 2.0 => {
                f.second_derivative(t.signum() * t.abs().max(OFF_POLE))
            }
            Foreign::SignedPower(f) => f.second_derivative(t),
        }
    }
}

/// One use of such a function.
#[derive(Clone)]
pub(crate) struct Use {
    pub(crate) op: Foreign,
    /// The column of `t`; that of `y` is the next one.
    pub(crate) t: usize,
    /// The row `argument - t = 0`; `y - op(t) = 0` is the next one.
    pub(crate) row: usize,
    /// How many added columns stand one inside the other here, this one counted.
    pub(crate) depth: usize,
}

/// What has columns of its own.
pub(crate) enum Extra {
    Use(Use),
    Kink(Kink),
}

/// Fill the added columns of `x`, whose other columns are given, one evaluation for all of
/// the same depth.
pub(crate) fn complete(nlp: &mut NlTnlp, extra: &[Extra], x: &mut [f64], rows: usize) {
    let mut g = vec![0.0; rows];
    let depth = |e: &Extra| match e {
        Extra::Use(u) => u.depth,
        Extra::Kink(k) => k.depth,
    };
    for level in 1..=extra.iter().map(depth).max().unwrap_or(0) {
        let here = || extra.iter().filter(|e| depth(e) == level);
        for e in here() {
            match e {
                Extra::Use(u) => x[u.t] = 0.0,
                Extra::Kink(k) => x[k.t] = 0.0,
            }
        }
        // A row reads as its argument, then.
        let known = nlp.eval_g(x, true, &mut g);
        let read = |v: f64| if known && v.is_finite() { v } else { 0.0 };
        for e in here() {
            match e {
                Extra::Use(u) => {
                    x[u.t] = read(g[u.row]);
                    let v = u.op.value(x[u.t]);
                    x[u.t + 1] = if v.is_finite() { v } else { 0.0 };
                }
                Extra::Kink(k) => x[k.t] = read(k.value(&g)),
            }
        }
    }
}

pub(crate) struct Lifted {
    pub(crate) inner: NlTnlp,
    pub(crate) uses: Vec<Use>,
}

impl Lifted {
    /// Split the entries of a sparse matrix into POUNCE's and one per use, which
    /// `place` gives as (row, column) and `value` as a number. An entry given twice
    /// counts as the sum.
    fn split(
        &mut self,
        mode: SparsityRequest<'_>,
        inner: impl FnOnce(&mut NlTnlp, SparsityRequest<'_>) -> bool,
        place: impl Fn(&Use) -> (usize, usize),
        value: impl Fn(&Use) -> f64,
    ) -> bool {
        match mode {
            SparsityRequest::Structure { irow, jcol } => {
                let k = irow.len() - self.uses.len();
                let (irow, rows) = irow.split_at_mut(k);
                let (jcol, cols) = jcol.split_at_mut(k);
                for ((r, c), u) in rows.iter_mut().zip(cols).zip(&self.uses) {
                    let (row, col) = place(u);
                    (*r, *c) = (row as Index, col as Index);
                }
                inner(&mut self.inner, SparsityRequest::Structure { irow, jcol })
            }
            SparsityRequest::Values { values } => {
                let k = values.len() - self.uses.len();
                let (values, own) = values.split_at_mut(k);
                for (v, u) in own.iter_mut().zip(&self.uses) {
                    *v = value(u);
                }
                inner(&mut self.inner, SparsityRequest::Values { values })
                    && own.iter().all(|v| v.is_finite())
            }
        }
    }
}

impl TNLP for Lifted {
    fn get_nlp_info(&mut self) -> Option<NlpInfo> {
        let mut info = self.inner.get_nlp_info()?;
        // Positions are counted from 0 on both sides, as `NlTnlp` does.
        info.nnz_jac_g += self.uses.len() as Index;
        info.nnz_h_lag += self.uses.len() as Index;
        Some(info)
    }

    fn get_bounds_info(&mut self, b: BoundsInfo<'_>) -> bool {
        self.inner.get_bounds_info(b)
    }

    fn get_starting_point(&mut self, sp: StartingPoint<'_>) -> bool {
        self.inner.get_starting_point(sp)
    }

    fn eval_f(&mut self, x: &[Number], new_x: bool) -> Option<Number> {
        self.inner.eval_f(x, new_x)
    }

    fn eval_grad_f(&mut self, x: &[Number], new_x: bool, grad_f: &mut [Number]) -> bool {
        self.inner.eval_grad_f(x, new_x, grad_f)
    }

    fn eval_g(&mut self, x: &[Number], new_x: bool, g: &mut [Number]) -> bool {
        let done = self.inner.eval_g(x, new_x, g);
        for u in &self.uses {
            g[u.row + 1] -= u.op.value(x[u.t]);
        }
        done && self.uses.iter().all(|u| g[u.row + 1].is_finite())
    }

    fn eval_jac_g(&mut self, x: Option<&[Number]>, new_x: bool, mode: SparsityRequest<'_>) -> bool {
        self.split(
            mode,
            |nlp, mode| nlp.eval_jac_g(x, new_x, mode),
            |u| (u.row + 1, u.t),
            |u| x.map_or(f64::NAN, |x| -u.op.derivative(x[u.t])),
        )
    }

    fn eval_h(
        &mut self,
        x: Option<&[Number]>,
        new_x: bool,
        obj_factor: Number,
        lambda: Option<&[Number]>,
        new_lambda: bool,
        mode: SparsityRequest<'_>,
    ) -> bool {
        self.split(
            mode,
            |nlp, mode| nlp.eval_h(x, new_x, obj_factor, lambda, new_lambda, mode),
            |u| (u.t, u.t),
            |u| match (x, lambda) {
                (Some(x), Some(l)) => -l[u.row + 1] * u.op.second_derivative(x[u.t]),
                _ => f64::NAN,
            },
        )
    }

    fn finalize_solution(&mut self, sol: Solution<'_>, ip_data: &IpoptData, ip_cq: &IpoptCq) {
        self.inner.finalize_solution(sol, ip_data, ip_cq);
    }

    // Both only pass on the stop check of `NlTnlp`.
    fn wants_intermediate_callback(&self) -> bool {
        self.inner.wants_intermediate_callback()
    }

    fn intermediate_callback(
        &mut self,
        stats: IterStats,
        ip_data: &IpoptData,
        ip_cq: &IpoptCq,
    ) -> bool {
        self.inner.intermediate_callback(stats, ip_data, ip_cq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each derivative against a difference of the one before, on both sides of 0 and far out.
    #[test]
    fn the_derivatives_are_those_of_the_values() {
        let power = |p| Foreign::SignedPower(SignedPower::new(p).unwrap());
        let all = [
            Foreign::LogNormCdf,
            power(0.54),
            power(1.852),
            power(2.0),
            power(3.3),
        ];
        let mut compared = 0;
        for (i, op) in all.iter().enumerate() {
            for t in [-35.0, -8.0, -1.0, -0.2, 0.2, 1.0, 5.0] {
                let h = 1e-5 * f64::abs(t);
                let rate = |f: &dyn Fn(f64) -> f64| (f(t + h) - f(t - h)) / (2.0 * h);
                let first = rate(&|t| op.value(t));
                let second = rate(&|t| op.derivative(t));
                let (a, b) = (op.derivative(t), op.second_derivative(t));
                assert!(
                    (a - first).abs() <= 1e-7 * (1.0 + a.abs()),
                    "{i} {t}: {a} {first}"
                );
                assert!(
                    (b - second).abs() <= 1e-7 * (1.0 + b.abs()),
                    "{i} {t}: {b} {second}"
                );
                compared += 1;
            }
            // A solver that takes steps gets numbers at 0 too.
            assert!(op.derivative(0.0).is_finite() && op.second_derivative(0.0).is_finite());
        }
        assert_eq!(compared, 35);
    }
}
