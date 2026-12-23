//! `price_knapsack_py`: marshals `discopt_core::knapsack_cuts` (#2793).

use discopt_core::knapsack_cuts::{price, KnapsackProblem, Penalty};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Cheapest 0-1 knapsack choices under forced items, excluded pairs and rank-1 cuts, each
/// cut given as `([(item, multiplier)], den, penalty)`: a list of `(cost, items)`, the first
/// one optimal, empty when nothing is feasible, `None` when a limit was hit. Released GIL.
#[pyfunction]
#[pyo3(signature = (weight, cost, must, capacity, apart, cuts, keep=5,
                    max_labels=20_000, max_work=50_000_000))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn price_knapsack_py(
    py: Python<'_>,
    weight: Vec<usize>,
    cost: Vec<f64>,
    must: Vec<bool>,
    capacity: usize,
    apart: Vec<(usize, usize)>,
    cuts: Vec<(Vec<(usize, u32)>, u32, f64)>,
    keep: usize,
    max_labels: usize,
    max_work: usize,
) -> PyResult<Option<Vec<(f64, Vec<usize>)>>> {
    let n = weight.len();
    let bad = cost.len() != n
        || must.len() != n
        || cost.iter().any(|c| !c.is_finite())
        || apart.iter().any(|&(a, b)| a >= n || b >= n || a == b)
        || cuts
            .iter()
            .any(|(q, den, s)| *den == 0 || !(*s >= 0.0) || q.iter().any(|&(j, _)| j >= n));
    if bad {
        return Err(PyValueError::new_err("price_knapsack: invalid data"));
    }
    let cuts = cuts
        .into_iter()
        .map(|(items, den, sigma)| Penalty { items, den, sigma })
        .collect();
    let p = KnapsackProblem {
        weight,
        cost,
        must,
        capacity,
        apart,
        cuts,
    };
    Ok(py
        .allow_threads(|| price(&p, keep, max_labels, max_work))
        .ok())
}
