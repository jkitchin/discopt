//! Arrays of variables, numbers and expressions (#2610).
//!
//! An [`Array`] has a shape, as in numpy, and its entries in row-major order. The operators
//! work entry by entry, and an axis of length 1, or one that is missing in front, goes with
//! any length. What reaches the solver is one scalar expression per entry.
//!
//! ```
//! use discopt_solver::{Array, Model, ObjectiveSense, VarType};
//! let mut m = Model::new();
//! let a = Array::matrix([[1.0, 2.0], [3.0, 1.0]]);
//! let x = m.add_vars(VarType::Continuous, 0.0, 10.0, &[2])?;
//! m.add_constraints(f64::NEG_INFINITY, &(&a.matmul(&x) - &Array::vector([4.0, 6.0])), 0.0)?;
//! m.set_objective(ObjectiveSense::Maximize, x.sum())?;
//! let s = m.solve()?;
//! assert!((s.objective.unwrap() - 2.8).abs() < 1e-6);
//! assert!((s.values(&x)?[0] - 1.6).abs() < 1e-6);
//! # Ok::<(), discopt_solver::ModelError>(())
//! ```

use crate::model::{Constr, Expr, Model, ModelError, Outcome, Var};
use discopt_core::expr::VarType;
use std::ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub};

/// Entries in row-major order, with a shape. One of shape `[]` has one entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Array<T> {
    shape: Vec<usize>,
    items: Vec<T>,
}

impl<T> Array<T> {
    /// An array of `shape` with `items` in row-major order.
    ///
    /// # Panics
    /// If there is not one item per entry.
    pub fn new(shape: &[usize], items: impl IntoIterator<Item = T>) -> Self {
        let items: Vec<T> = items.into_iter().collect();
        let size: usize = shape.iter().product();
        assert_eq!(items.len(), size, "{shape:?} has {size} entries");
        Array {
            shape: shape.to_vec(),
            items,
        }
    }

    /// An array with one axis.
    pub fn vector(items: impl IntoIterator<Item = T>) -> Self {
        let items: Vec<T> = items.into_iter().collect();
        Array {
            shape: vec![items.len()],
            items,
        }
    }

    /// An array with two axes.
    pub fn matrix<const M: usize, const N: usize>(rows: [[T; N]; M]) -> Self {
        Array {
            shape: vec![M, N],
            items: rows.into_iter().flatten().collect(),
        }
    }

    /// The length of each axis.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether there is no entry.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The entries in row-major order.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.items.iter()
    }

    /// The array of `f` of each entry.
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Array<U> {
        Array {
            shape: self.shape.clone(),
            items: self.items.iter().map(f).collect(),
        }
    }

    /// Where `at` is in row-major order.
    fn place(&self, at: &[usize]) -> usize {
        assert_eq!(at.len(), self.shape.len(), "one index per axis");
        at.iter().zip(&self.shape).fold(0, |k, (&i, &n)| {
            assert!(i < n, "index {i} of an axis of length {n}");
            k * n + i
        })
    }

    /// Its columns and rows, `[n]` read as one row or one column.
    fn sides(&self, one_row: bool) -> (usize, usize) {
        match self.shape[..] {
            [n] if one_row => (1, n),
            [n] => (n, 1),
            [m, n] => (m, n),
            _ => panic!(
                "a product of matrices takes one or two axes, not {:?}",
                self.shape
            ),
        }
    }
}

impl<T: Clone> Array<T> {
    /// The same entries in another shape.
    ///
    /// # Panics
    /// If the number of entries is another.
    pub fn reshape(&self, shape: &[usize]) -> Self {
        Array::new(shape, self.items.iter().cloned())
    }

    /// The array with its axes in reverse order.
    pub fn transpose(&self) -> Self {
        let shape: Vec<usize> = self.shape.iter().rev().copied().collect();
        let items = (0..self.len()).map(|k| {
            let mut at = position(k, &shape);
            at.reverse();
            self.items[self.place(&at)].clone()
        });
        Array {
            items: items.collect(),
            shape,
        }
    }

    /// Entry `i` of the first axis: a row of a matrix.
    ///
    /// # Panics
    /// If there is no such entry.
    pub fn row(&self, i: usize) -> Self {
        assert!(i < *self.shape.first().expect("an axis"), "row {i}");
        let shape = self.shape[1..].to_vec();
        let size = shape.iter().product::<usize>();
        Array {
            items: self.items[i * size..(i + 1) * size].to_vec(),
            shape,
        }
    }
}

/// Row-major place `k` by axis.
fn position(mut k: usize, shape: &[usize]) -> Vec<usize> {
    let mut at = vec![0; shape.len()];
    for (at, &n) in at.iter_mut().zip(shape).rev() {
        (*at, k) = (k % n, k / n);
    }
    at
}

impl<T: Clone + Into<Expr>> Array<T> {
    /// The entries as expressions.
    pub fn exprs(&self) -> Array<Expr> {
        self.map(|v| v.clone().into())
    }

    /// The sum of the entries.
    pub fn sum(&self) -> Expr {
        self.items.iter().cloned().sum()
    }

    /// The sums along one axis.
    ///
    /// # Panics
    /// If there is no such axis.
    pub fn sum_axis(&self, axis: usize) -> Array<Expr> {
        let mut shape = self.shape.clone();
        let n = shape.remove(axis);
        let size: usize = shape.iter().product();
        let items = (0..size).map(|k| {
            let mut at = position(k, &shape);
            at.insert(axis, 0);
            let of = (0..n).map(|i| {
                at[axis] = i;
                self.items[self.place(&at)].clone()
            });
            of.sum()
        });
        Array {
            items: items.collect(),
            shape,
        }
    }

    /// The square root of the sum of the squares. [`Model::add_norm`] adds a bound on it.
    pub fn norm(&self) -> Expr {
        let squares: Expr = (self.items.iter()).map(|v| v.clone().into().pow(2.0)).sum();
        squares.sqrt()
    }

    /// The matrix product, with an array of one axis as a row on the left and as a column on
    /// the right. A factor that is the number 0 leaves no term.
    ///
    /// # Panics
    /// If the lengths differ, or an array has not one or two axes.
    pub fn matmul<U: Clone + Into<Expr>>(&self, other: &Array<U>) -> Array<Expr> {
        let ((m, k), (l, n)) = (self.sides(true), other.sides(false));
        assert_eq!(k, l, "{:?} times {:?}", self.shape, other.shape);
        let (a, b) = (self.exprs(), other.exprs());
        let entry = |i: usize, j: usize| -> Expr {
            (0..k)
                .map(|p| (&a.items[i * k + p], &b.items[p * n + j]))
                .filter(|(a, b)| !(a.is_zero() || b.is_zero()))
                .map(|(a, b)| a.clone() * b)
                .sum()
        };
        let mut items = Vec::with_capacity(m * n);
        for i in 0..m {
            items.extend((0..n).map(|j| entry(i, j)));
        }
        let mut shape = Vec::new();
        shape.extend((self.shape.len() == 2).then_some(m));
        shape.extend((other.shape.len() == 2).then_some(n));
        Array { shape, items }
    }

    /// The sum of the products of the entries of two arrays of one shape.
    ///
    /// # Panics
    /// If the shapes differ.
    pub fn dot<U: Clone + Into<Expr>>(&self, other: &Array<U>) -> Expr {
        assert_eq!(self.shape, other.shape);
        let flat = [self.len()];
        let mut all = self.reshape(&flat).matmul(&other.reshape(&flat));
        all.items.remove(0)
    }

    fn with<U: Clone + Into<Expr>>(
        &self,
        other: &Array<U>,
        f: impl Fn(Expr, Expr) -> Expr,
    ) -> Array<Expr> {
        let (a, b) = (&self.shape, &other.shape);
        let axes = a.len().max(b.len());
        let length = |s: &[usize], k: usize| (k + s.len()).checked_sub(axes).map_or(1, |k| s[k]);
        let shape: Vec<usize> = (0..axes)
            .map(|k| match (length(a, k), length(b, k)) {
                (p, q) if p == q || q == 1 => p,
                (1, q) => q,
                _ => panic!("the shapes {a:?} and {b:?} do not go together"),
            })
            .collect();
        // The entry of `s` that goes with the one at `at`.
        let place = |s: &[usize], at: &[usize]| {
            let own = at[axes - s.len()..].iter().zip(s);
            own.fold(0, |k, (&i, &n)| k * n + if n == 1 { 0 } else { i })
        };
        let size: usize = shape.iter().product();
        let items = (0..size).map(|k| {
            let at = position(k, &shape);
            let left = self.items[place(a, &at)].clone().into();
            f(left, other.items[place(b, &at)].clone().into())
        });
        Array {
            items: items.collect(),
            shape,
        }
    }
}

fn alone<T>(item: T) -> Array<T> {
    Array {
        shape: vec![],
        items: vec![item],
    }
}

macro_rules! entrywise {
    ($($trait:ident $method:ident;)*) => {$(
        impl<T: Clone + Into<Expr>, U: Clone + Into<Expr>> $trait<&Array<U>> for &Array<T> {
            type Output = Array<Expr>;
            fn $method(self, right: &Array<U>) -> Array<Expr> {
                self.with(right, |a, b| a.$method(b))
            }
        }
        entrywise!(@one $trait $method f64);
        entrywise!(@one $trait $method Var);
        entrywise!(@one $trait $method Expr);
    )*};
    (@one $trait:ident $method:ident $one:ty) => {
        impl<T: Clone + Into<Expr>> $trait<$one> for &Array<T> {
            type Output = Array<Expr>;
            fn $method(self, right: $one) -> Array<Expr> {
                self.with(&alone(right), |a, b| a.$method(b))
            }
        }
        impl<T: Clone + Into<Expr>> $trait<&Array<T>> for $one {
            type Output = Array<Expr>;
            fn $method(self, right: &Array<T>) -> Array<Expr> {
                alone(self).with(right, |a, b| a.$method(b))
            }
        }
    };
}

entrywise! {
    Add add;
    Sub sub;
    Mul mul;
    Div div;
}

impl<T: Clone + Into<Expr>> Neg for &Array<T> {
    type Output = Array<Expr>;
    fn neg(self) -> Array<Expr> {
        self.map(|v| -v.clone().into())
    }
}

impl<T> Index<usize> for Array<T> {
    type Output = T;
    /// An entry by its place in row-major order, which is its index in a vector.
    fn index(&self, k: usize) -> &T {
        &self.items[k]
    }
}

impl<T> IndexMut<usize> for Array<T> {
    fn index_mut(&mut self, k: usize) -> &mut T {
        &mut self.items[k]
    }
}

impl<T, const N: usize> Index<[usize; N]> for Array<T> {
    type Output = T;
    /// An entry by one index per axis.
    fn index(&self, at: [usize; N]) -> &T {
        &self.items[self.place(&at)]
    }
}

impl<T, const N: usize> IndexMut<[usize; N]> for Array<T> {
    fn index_mut(&mut self, at: [usize; N]) -> &mut T {
        let k = self.place(&at);
        &mut self.items[k]
    }
}

impl<'a, T> IntoIterator for &'a Array<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T> IntoIterator for Array<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl Model {
    /// Add an array of variables, each with `lower <= x <= upper`.
    /// [`set_bounds`](Self::set_bounds) gives one of them others.
    pub fn add_vars(
        &mut self,
        kind: VarType,
        lower: f64,
        upper: f64,
        shape: &[usize],
    ) -> Result<Array<Var>, ModelError> {
        let size: usize = shape.iter().product();
        let items: Result<Vec<Var>, _> = (0..size)
            .map(|_| self.add_var(kind, lower, upper))
            .collect();
        Ok(Array {
            shape: shape.to_vec(),
            items: items?,
        })
    }

    /// Add `lower <= entry <= upper` for every entry of `body`; none if one is refused.
    /// Sides that differ go into the body: `&a.matmul(&x) - &b`.
    pub fn add_constraints<E: Clone + Into<Expr>>(
        &mut self,
        lower: f64,
        body: &Array<E>,
        upper: f64,
    ) -> Result<Array<Constr>, ModelError> {
        let all = body.iter().map(|e| (lower, e.clone().into(), upper));
        Ok(Array {
            shape: body.shape.clone(),
            items: self.add_rows(all)?,
        })
    }
}

impl Outcome {
    /// The values of `vars` at the best point.
    pub fn values(&self, vars: &Array<Var>) -> Result<Array<f64>, ModelError> {
        let items: Result<Vec<f64>, _> = vars.iter().map(|&v| self.value(v)).collect();
        Ok(Array {
            shape: vars.shape.clone(),
            items: items?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ObjectiveSense, SolveStatus, VarType::*};

    /// The values of expressions of numbers only.
    fn numbers(a: &Array<Expr>) -> Vec<f64> {
        let mut m = Model::new();
        m.set_objective(ObjectiveSense::Minimize, 0.0).unwrap();
        let s = m.solve().unwrap();
        a.iter().map(|e| s.evaluate(e).unwrap()).collect()
    }

    #[test]
    fn shapes_go_together_as_in_numpy() {
        let a = Array::matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let row = Array::vector([10.0, 20.0, 30.0]);
        let column = Array::new(&[2, 1], [1.0, 2.0]);
        let sum = &a + &row;
        assert_eq!(sum.shape(), [2, 3]);
        assert_eq!(numbers(&sum), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
        assert_eq!(numbers(&(&a * &column)), [1.0, 2.0, 3.0, 8.0, 10.0, 12.0]);
        let wide = &column - &row;
        assert_eq!(wide.shape(), [2, 3]);
        assert_eq!(numbers(&wide), [-9.0, -19.0, -29.0, -8.0, -18.0, -28.0]);
        assert_eq!(numbers(&(1.0 / &column)), [1.0, 0.5]);
        assert_eq!(numbers(&-&column), [-1.0, -2.0]);
        assert_eq!(numbers(&a.sum_axis(0)), [5.0, 7.0, 9.0]);
        assert_eq!(numbers(&a.sum_axis(1)), [6.0, 15.0]);
        assert_eq!(a.transpose()[[2, 1]], a[[1, 2]]);
        assert_eq!(a.transpose().shape(), [3, 2]);
        assert_eq!(a.row(1), Array::vector([4.0, 5.0, 6.0]));
        assert_eq!(numbers(&a.matmul(&row)), [140.0, 320.0]);
        assert_eq!(numbers(&column.transpose().matmul(&a)), [9.0, 12.0, 15.0]);
        assert_eq!(numbers(&alone(row.dot(&row))), [1400.0]);
        assert_eq!(numbers(&alone(Array::vector([3.0, 4.0]).norm())), [5.0]);
        // Three axes against two.
        let b = Array::new(&[2, 2, 1], [1.0, 2.0, 3.0, 4.0]);
        let c = &b * &Array::matrix([[1.0, 10.0], [100.0, 1000.0]]);
        assert_eq!(c.shape(), [2, 2, 2]);
        let all = [1.0, 10.0, 200.0, 2000.0, 3.0, 30.0, 400.0, 4000.0];
        assert_eq!(numbers(&c), all);
        assert_eq!((&Array::<f64>::vector([]) + &column).shape(), [2, 0]);
    }

    #[test]
    #[should_panic(expected = "do not go together")]
    fn other_lengths_are_refused() {
        let _ = &Array::vector([1.0, 2.0]) + &Array::vector([1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_zero_leaves_no_term() {
        let mut m = Model::new();
        let x = m.add_vars(Continuous, 0.0, 1.0, &[2]).unwrap();
        let y = Array::matrix([[1.0, 0.0], [0.0, 2.0]]).matmul(&x);
        assert!(y.iter().all(|e| e.tokens.len() == 5), "{y:?}"); // `0 + a x`
    }

    /// The model written by hand and by arrays is one model.
    #[test]
    fn arrays_say_what_a_loop_says() {
        let a = Array::matrix([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]]);
        let b = Array::vector([5.0, 7.0]);
        let mut m = Model::new();
        let x = m.add_vars(Integer, 0.0, 4.0, &[3]).unwrap();
        let rows = m
            .add_constraints(f64::NEG_INFINITY, &(&a.matmul(&x) - &b), 0.0)
            .unwrap();
        assert_eq!(rows.shape(), [2]);
        let cost = (&x - 3.3).norm() + (&x * &x).sum() * 0.01;
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        let s = m.solve().unwrap();

        let mut own = Model::new();
        let y: Vec<Var> = (0..3)
            .map(|_| own.add_var(Integer, 0.0, 4.0).unwrap())
            .collect();
        let low = f64::NEG_INFINITY;
        own.add_constraint(low, 2.0 * y[0] + y[1], 5.0).unwrap();
        own.add_constraint(low, 3.0 * y[1] + y[2], 7.0).unwrap();
        let square = |p: f64| -> Expr { y.iter().map(|&y| (y - p).pow(2.0)).sum() };
        let cost = square(3.3).sqrt() + square(0.0) * 0.01;
        own.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        let t = own.solve().unwrap();
        assert_eq!(
            (s.status, t.status),
            (SolveStatus::Optimal, SolveStatus::Optimal)
        );
        assert!((s.objective.unwrap() - t.objective.unwrap()).abs() < 1e-6);
        let point: Vec<f64> = y.iter().map(|&y| t.value(y).unwrap()).collect();
        assert_eq!(s.values(&x).unwrap(), Array::vector(point));
    }

    #[test]
    fn one_refused_entry_adds_no_row() {
        let (mut m, mut other) = (Model::new(), Model::new());
        let x = m.add_vars(Continuous, 0.0, 1.0, &[2]).unwrap();
        let far = other.add_var(Continuous, 0.0, 1.0).unwrap();
        let mixed = Array::vector([x[0], far]);
        assert!(m.add_constraints(1.0, &mixed, 1.0).is_err());
        m.set_objective(ObjectiveSense::Minimize, x.sum()).unwrap();
        assert_eq!(m.solve().unwrap().objective, Some(0.0));
    }
}
