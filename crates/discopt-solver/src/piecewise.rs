//! Piecewise linear functions in a model, by their points (#2610).
//!
//! For points `(b_i, f_i)`, `i = 0..n`, with `b` increasing, "`y` is the value at `x`" is one of
//!
//! ```text
//! convex combination   x = sum t_i b_i,  y = sum t_i f_i,  sum t_i = 1,  t >= 0
//!   sos2               at most two t_i, neighbours, are not 0 (Beale and Tomlin 1970)
//!   log                log2(n) binaries: for each bit of a Gray code over the segments, the
//!                      points that only touch segments with a 0 have t_i = 0 where it is 1, and
//!                      the other way round (Vielma and Nemhauser 2011)
//! disaggregated        l_s + r_s = z_s, sum z_s = 1,  x = sum l_s b_s + r_s b_(s+1), y likewise
//! incremental          x = b_0 + sum d_s (b_(s+1) - b_s), y likewise,  d_(s+1) <= z_s <= d_s <= 1
//!                      (Markowitz and Manne 1957)
//! ```
//!
//! All but `sos2` have the convex hull of the pieces as their relaxation. The rows are written in distances from `b_0` and from the middle of the values, so that a function
//! far from 0 does not lose digits in a sum of large numbers.
//!
//! After `modeling/_piecewise.py`.

use crate::VarType::{Binary, Continuous};
use crate::{Expr, Model, ModelError, Var};

/// How [`Model::add_piecewise`] writes the function. All mean the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Piecewise {
    /// A weight per point, and a set of type 2 of them.
    #[default]
    Sos2,
    /// A weight per point, and a 0/1 variable per bit of the number of the segment. The fewest
    /// of them.
    Log,
    /// Two weights and a 0/1 variable per segment.
    Disaggregated,
    /// How far each segment is filled, and a 0/1 variable between neighbours.
    Incremental,
}

impl Model {
    /// Add a variable that is the piecewise linear function through `points` at `x`: pairs of
    /// place and value, two or more, with the places increasing. The function has no value
    /// outside its points, so `x` is held between the first and the last place.
    ///
    /// ```
    /// use discopt_solver::{Model, ObjectiveSense, Piecewise, VarType};
    ///
    /// let mut m = Model::new();
    /// let x = m.add_var(VarType::Continuous, 0.0, 10.0)?;
    /// let y = m.add_piecewise(x, &[(0.0, 0.0), (4.0, 6.0), (8.0, 2.0)], Piecewise::Log)?;
    /// m.set_objective(ObjectiveSense::Maximize, 2.0 * y + x)?;
    /// let s = m.solve()?;
    /// assert_eq!((s.objective, s.value(x)?, s.value(y)?), (Some(16.0), 4.0, 6.0));
    /// # Ok::<(), discopt_solver::ModelError>(())
    /// ```
    pub fn add_piecewise(
        &mut self,
        x: impl Into<Expr>,
        points: &[(f64, f64)],
        how: Piecewise,
    ) -> Result<Var, ModelError> {
        let x = x.into();
        self.checked_body(f64::NEG_INFINITY, &x, f64::INFINITY)?;
        let bad = |why: &str| Err(ModelError::BadNumber(format!("a piecewise function {why}")));
        if points.len() < 2 {
            return bad("needs two points");
        }
        if points.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
            return bad("needs finite points");
        }
        if points.windows(2).any(|p| p[0].0 >= p[1].0) {
            return bad("needs places that increase");
        }
        let (last, segments) = (points[points.len() - 1].0, points.len() - 1);
        let values = points.iter().map(|p| p.1);
        let low = values.clone().fold(f64::INFINITY, f64::min);
        let high = values.fold(f64::NEG_INFINITY, f64::max);
        if [points[0].0, last, low, high, last - points[0].0, high - low]
            .iter()
            .any(|v| v.abs() >= 1e20)
        {
            return bad("needs points below 1e20");
        }
        let (from, middle) = (points[0].0, low + (high - low) / 2.0);

        // Nothing below is refused: all columns are new and all numbers finite.
        let y = self.add_var(Continuous, low, high)?;
        let mut place: Vec<(Var, f64)> = Vec::new();
        let mut value: Vec<(Var, f64)> = Vec::new();
        let mut start = 0.0;
        match how {
            Piecewise::Sos2 | Piecewise::Log => {
                let t = self.several(Continuous, points.len())?;
                self.add_constraint(1.0, sum(t.iter().map(|&t| (t, 1.0))), 1.0)?;
                place.extend(t.iter().zip(points).map(|(&t, p)| (t, p.0 - from)));
                value.extend(t.iter().zip(points).map(|(&t, p)| (t, p.1 - middle)));
                if how == Piecewise::Sos2 {
                    self.add_sos2(&t)?;
                } else {
                    self.add_code(&t)?;
                }
            }
            Piecewise::Disaggregated => {
                let z = self.several(Binary, segments)?;
                self.add_constraint(1.0, sum(z.iter().map(|&z| (z, 1.0))), 1.0)?;
                for (&z, ends) in z.iter().zip(points.windows(2)) {
                    let t = self.several(Continuous, 2)?;
                    let own = [(t[0], 1.0), (t[1], 1.0), (z, -1.0)];
                    self.add_constraint(0.0, sum(own), 0.0)?;
                    place.extend(t.iter().zip(ends).map(|(&t, p)| (t, p.0 - from)));
                    value.extend(t.iter().zip(ends).map(|(&t, p)| (t, p.1 - middle)));
                }
            }
            Piecewise::Incremental => {
                let d = self.several(Continuous, segments)?;
                for own in d.windows(2) {
                    let z = self.several(Binary, 1)?[0];
                    self.add_constraint(0.0, own[0] - z, f64::INFINITY)?;
                    self.add_constraint(0.0, z - own[1], f64::INFINITY)?;
                }
                start = points[0].1 - middle;
                for (&d, ends) in d.iter().zip(points.windows(2)) {
                    place.push((d, ends[1].0 - ends[0].0));
                    value.push((d, ends[1].1 - ends[0].1));
                }
            }
        }
        self.add_constraint(from, x - sum(place), from)?;
        self.add_constraint(middle + start, y - sum(value), middle + start)?;
        Ok(y)
    }

    fn several(&mut self, kind: crate::VarType, n: usize) -> Result<Vec<Var>, ModelError> {
        (0..n).map(|_| self.add_var(kind, 0.0, 1.0)).collect()
    }

    /// Two neighbours of `t` at most are not 0, by a code of the pairs. Neighbouring pairs
    /// differ in one bit, so a point that two pairs share is only bound by the other bits; a
    /// code that no pair has leaves no point.
    fn add_code(&mut self, t: &[Var]) -> Result<(), ModelError> {
        let pairs = t.len() - 1;
        let gray = |s: usize| s ^ (s >> 1);
        let mut bit = 0;
        while pairs > 1 << bit {
            let z = self.several(Binary, 1)?[0];
            for on in [true, false] {
                let is = |s: usize| (gray(s) >> bit) & 1 == usize::from(on);
                let only = |&i: &usize| (i.saturating_sub(1)..=i.min(pairs - 1)).all(is);
                let own = sum((0..t.len()).filter(only).map(|i| (t[i], 1.0)));
                let (side, by) = if on { (0.0, 1.0) } else { (1.0, -1.0) };
                self.add_constraint(f64::NEG_INFINITY, own - by * z, side)?;
            }
            bit += 1;
        }
        Ok(())
    }
}

fn sum(terms: impl IntoIterator<Item = (Var, f64)>) -> Expr {
    (terms.into_iter())
        .filter(|t| t.1 != 0.0)
        .map(|(v, a)| a * v)
        .sum()
}
