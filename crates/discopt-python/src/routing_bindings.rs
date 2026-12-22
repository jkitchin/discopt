//! `price_routes_py`: marshals `discopt_core::routing::price_routes` (#2793).

use std::time::{Duration, Instant};

use discopt_core::routing::{price_routes, RouteCut, RouteProblem};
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

/// The cheapest elementary routes `0 -> ... -> 0` under capacity and time windows:
/// `(routes, complete, labels)` with `routes` a list of `(cost, customers)`, cheapest
/// first. Every route visits all of `required`, and both or neither customer of each pair
/// in `together`. `complete` says the first one is proven the cheapest. Released GIL.
#[pyfunction]
#[pyo3(signature = (n, cost, time, demand, capacity, open, close, conflicts, cuts, keep=5,
                    exact=true, max_labels=20_000_000, time_limit_s=None, required=Vec::new(),
                    together=Vec::new()))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
) -> PyResult<(Vec<(f64, Vec<usize>)>, bool, usize)> {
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
    let end = time_limit_s
        .filter(|t| t.is_finite())
        .map(|t| Instant::now() + Duration::from_secs_f64(t.clamp(0.0, 1e9)));
    let res = py.allow_threads(|| {
        price_routes(&p, keep.max(1), exact, max_labels, &|| {
            end.is_some_and(|e| Instant::now() >= e)
        })
    });
    Ok((res.routes, res.complete, res.labels))
}
