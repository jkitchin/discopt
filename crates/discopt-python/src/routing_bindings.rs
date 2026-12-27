//! `price_routes_py`: marshals `discopt_core::routing` and `routing_ng` (#2793).

use discopt_core::clock::Instant;
use std::time::Duration;

use discopt_core::routing::{price_routes, RouteCut, RouteProblem};
use discopt_core::routing_ng::{enumerate, price_exact};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A cut from Python: `(num per node, den, penalty, memory nodes or None)`.
type PyCut = (Vec<u32>, u32, f64, Option<Vec<usize>>);

fn mask(nodes: &[usize], n: usize) -> PyResult<u128> {
    let mut m = 0u128;
    for &v in nodes {
        if v >= n {
            return Err(PyValueError::new_err(
                "price_routes: node index out of range",
            ));
        }
        m |= 1u128 << v;
    }
    Ok(m)
}

/// `(routes, bound, labels, near)`: `routes` as `(cost, customers)`, cheapest first.
type PyRoutes = (Vec<(f64, Vec<usize>)>, Option<f64>, usize, Vec<Vec<usize>>);

/// Cheap elementary routes `0 -> ... -> 0` under capacity and time windows:
/// `(routes, bound, labels, near)` with `routes` a list of `(cost, customers)`, cheapest
/// first. Every route visits all of `required`, and both or neither customer of each pair
/// in `together`. With `exact`, only routes cheaper than `cutoff` are returned, and no
/// elementary route is cheaper than `bound` (`None` when a limit was hit); with an infinite
/// `cutoff` the first route is the cheapest. `near` gives each node's starting memory for
/// the ng-route relaxation; the enlarged memories come back. With `all_below = k`, every
/// route that costs at most `cutoff` is returned and `bound` is `cutoff`, or none and `None`
/// when there are more than `k` or a limit was hit. Released GIL.
#[pyfunction]
#[pyo3(signature = (n, cost, time, demand, capacity, open, close, conflicts, cuts, keep=5,
                    exact=true, max_labels=20_000_000, time_limit_s=None, required=Vec::new(),
                    together=Vec::new(), cutoff=f64::INFINITY, near=Vec::new(),
                    all_below=None))]
#[allow(clippy::too_many_arguments)]
pub fn price_routes_py(
    py: Python<'_>,
    n: usize,
    cost: PyReadonlyArray1<'_, f64>,
    time: PyReadonlyArray1<'_, f64>,
    demand: PyReadonlyArray1<'_, f64>,
    capacity: f64,
    open: PyReadonlyArray1<'_, f64>,
    close: PyReadonlyArray1<'_, f64>,
    conflicts: Vec<(usize, usize)>,
    cuts: Vec<PyCut>,
    keep: usize,
    exact: bool,
    max_labels: usize,
    time_limit_s: Option<f64>,
    required: Vec<usize>,
    together: Vec<(usize, usize)>,
    cutoff: f64,
    near: Vec<Vec<usize>>,
    all_below: Option<usize>,
) -> PyResult<PyRoutes> {
    if n == 0 || n > 128 {
        return Err(PyValueError::new_err("price_routes: 1 to 128 nodes"));
    }
    let mut conflict = vec![0u128; n];
    for (i, j) in conflicts {
        if i >= n || j >= n {
            return Err(PyValueError::new_err(
                "price_routes: node index out of range",
            ));
        }
        conflict[i] |= 1u128 << j;
        conflict[j] |= 1u128 << i;
    }
    let p = RouteProblem {
        n,
        cost: cost.as_slice()?.to_vec(),
        time: time.as_slice()?.to_vec(),
        demand: demand.as_slice()?.to_vec(),
        capacity,
        open: open.as_slice()?.to_vec(),
        close: close.as_slice()?.to_vec(),
        conflict,
        required: mask(&required, n)?,
        together,
        cuts: cuts
            .into_iter()
            .map(|(num, den, penalty, memory)| {
                Ok(RouteCut {
                    num,
                    den,
                    penalty,
                    memory: match memory {
                        None => u128::MAX,
                        Some(v) => mask(&v, n)?,
                    },
                })
            })
            .collect::<PyResult<_>>()?,
    };
    if !p.valid() {
        return Err(PyValueError::new_err(
            "price_routes: arrays must have n (or n*n) entries, costs may not be NaN, and \
             times, demands and penalties must be >= 0",
        ));
    }
    if cutoff.is_nan() || !(near.is_empty() || near.len() == n) {
        return Err(PyValueError::new_err(
            "price_routes: cutoff may not be NaN, and near must be empty or have n entries",
        ));
    }
    let mut memory = vec![0u128; n];
    for (m, v) in memory.iter_mut().zip(&near) {
        *m = mask(v, n)?;
    }
    let end = time_limit_s
        .filter(|t| t.is_finite())
        .map(|t| Instant::now() + Duration::from_secs_f64(t.clamp(0.0, 1e9)));
    let stop = || end.is_some_and(|e| Instant::now() >= e);
    let (routes, bound, labels) = py.allow_threads(|| {
        if let Some(most) = all_below {
            match enumerate(&p, cutoff, &memory, max_labels, most, &stop) {
                Some(all) => (all, Some(cutoff), 0),
                None => (Vec::new(), None, 0),
            }
        } else if exact {
            let r = price_exact(&p, keep, cutoff, &mut memory, max_labels, &stop);
            (r.routes, r.bound, r.labels)
        } else {
            let r = price_routes(&p, keep.max(1), max_labels, &stop);
            (r.routes, None, r.labels)
        }
    });
    let near = memory
        .iter()
        .map(|m| (0..n).filter(|&v| m >> v & 1 == 1).collect())
        .collect();
    Ok((routes, bound, labels, near))
}
