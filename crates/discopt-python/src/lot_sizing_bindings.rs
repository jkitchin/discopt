//! `price_lot_sizing_py`: marshals `discopt_core::lot_sizing` (#2793).

use discopt_core::lot_sizing::{cheapest, choices, Period};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `(demand, lo, hi, least, most, stock, make, setup, idle, open)`.
type PyPeriod = (i64, i64, i64, i64, i64, f64, f64, f64, bool, bool);

fn read(periods: Vec<PyPeriod>) -> PyResult<Vec<Period>> {
    const TOP: i64 = 1 << 50;
    let bad = periods.iter().any(|p| {
        [p.0, p.1, p.2, p.3, p.4].iter().any(|v| v.abs() > TOP)
            || p.3 < 0
            || ![p.5, p.6, p.7].iter().all(|v| v.is_finite())
    });
    if bad {
        return Err(PyValueError::new_err("price_lot_sizing: invalid data"));
    }
    Ok(periods
        .into_iter()
        .map(|p| Period {
            demand: p.0,
            lo: p.1,
            hi: p.2,
            least: p.3,
            most: p.4,
            stock: p.5,
            make: p.6,
            setup: p.7,
            idle: p.8,
            open: p.9,
        })
        .collect())
}

/// The cheapest single-item plan on an integral grid: `(cost, [(production, level)])` with
/// production -1 in an idle period, or `None` when there is no plan. Released GIL.
#[pyfunction]
pub fn price_lot_sizing_py(
    py: Python<'_>,
    periods: Vec<PyPeriod>,
) -> PyResult<Option<(f64, Vec<(i64, i64)>)>> {
    let ps = read(periods)?;
    Ok(py
        .allow_threads(|| cheapest(&ps))
        .map(|p| (p.cost, p.periods)))
}

/// Per period the least cost with the period idle and with it producing (`inf` without a
/// plan). Released GIL.
#[pyfunction]
pub fn probe_lot_sizing_py(py: Python<'_>, periods: Vec<PyPeriod>) -> PyResult<Vec<(f64, f64)>> {
    let ps = read(periods)?;
    Ok(py.allow_threads(|| choices(&ps)))
}
