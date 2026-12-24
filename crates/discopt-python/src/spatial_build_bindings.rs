//! PyO3 binding for the Rust producer of the spatial kernel's input
//! (`discopt_core::bnb::spatial_build`, #2610).
//!
//! The solver does not call this: `Model.solve()` still takes its input from
//! `discopt/_relax/spatial_producer.py`. It exists so the tests can compare the two
//! producers array for array, in the encoding `solve_spatial_tree_py` reads.

use crate::expr_bindings::PyModelRepr;
use discopt_core::bnb::mccormick_patch::Univariate;
use discopt_core::bnb::spatial_build::{build_spatial_spec, SpatialBuild};
use discopt_core::bnb::spatial_kernel::EnvTerm;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::{Duration, Instant};

/// Build the kernel input for `repr` over `[lb, ub]` (one entry per scalar column).
///
/// Returns `(spec, None)` with the keys of the Python producer's dict, or
/// `(None, "kind: detail")` when the model is not covered.
#[pyfunction]
#[pyo3(signature = (repr, lb, ub, time_limit_s=None))]
pub fn build_spatial_spec_py<'py>(
    py: Python<'py>,
    repr: &PyModelRepr,
    lb: PyReadonlyArray1<'py, f64>,
    ub: PyReadonlyArray1<'py, f64>,
    time_limit_s: Option<f64>,
) -> PyResult<(Option<Bound<'py, PyDict>>, Option<String>)> {
    if repr.has_complementarities() {
        return Ok((None, Some("complementarity: not covered".into())));
    }
    let deadline = time_limit_s.map(|s| Instant::now() + Duration::from_secs_f64(s.max(0.0)));
    match build_spatial_spec(repr.model(), lb.as_slice()?, ub.as_slice()?, deadline) {
        Ok(build) => Ok((Some(encode(py, build)?), None)),
        Err(why) => Ok((None, Some(why.to_string()))),
    }
}

/// CSR arrays of a list of sparse rows.
#[derive(Default)]
struct Csr {
    ptr: Vec<i64>,
    cols: Vec<i64>,
    coeffs: Vec<f64>,
}

impl Csr {
    fn new() -> Self {
        Csr {
            ptr: vec![0],
            ..Csr::default()
        }
    }
    fn push(&mut self, cols: &[usize], coeffs: &[f64]) {
        self.cols.extend(cols.iter().map(|&c| c as i64));
        self.coeffs.extend_from_slice(coeffs);
        self.ptr.push(self.cols.len() as i64);
    }
    fn set(self, d: &Bound<'_, PyDict>, prefix: &str, ptr: &str) -> PyResult<()> {
        let py = d.py();
        d.set_item(format!("{prefix}{ptr}"), PyArray1::from_vec(py, self.ptr))?;
        d.set_item(format!("{prefix}cols"), PyArray1::from_vec(py, self.cols))?;
        d.set_item(
            format!("{prefix}coeffs"),
            PyArray1::from_vec(py, self.coeffs),
        )
    }
}

fn encode(py: Python<'_>, build: SpatialBuild) -> PyResult<Bound<'_, PyDict>> {
    let s = build.spec;
    let d = PyDict::new(py);
    let ints = |v: Vec<i64>| PyArray1::from_vec(py, v);
    let floats = |v: Vec<f64>| PyArray1::from_vec(py, v);
    d.set_item("n_cols", s.n_cols)?;
    d.set_item("n_orig", s.n_orig)?;
    d.set_item("c", floats(s.c))?;
    d.set_item(
        "integrality",
        ints(s.integrality.iter().map(|&b| i64::from(b)).collect()),
    )?;
    d.set_item("global_lo", floats(s.global_lo))?;
    d.set_item("global_hi", floats(s.global_hi))?;

    let mut rows = Csr::new();
    for r in &s.fixed_rows {
        rows.push(&r.cols, &r.coeffs);
    }
    rows.set(&d, "fixed_", "row_ptr")?;
    d.set_item(
        "fixed_rhs",
        floats(s.fixed_rows.iter().map(|r| r.rhs).collect()),
    )?;

    let nt = s.terms.len();
    let mut kind = Vec::with_capacity(nt);
    let (mut ti, mut out, mut pw) = (kind.clone(), kind.clone(), kind.clone());
    let (mut coeff, mut cst) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
    for t in &s.terms {
        let (k, i, w, p, a, b) = match *t {
            EnvTerm::Monomial { i, s, p, .. } => (1, i, s, p, 0.0, 0.0),
            EnvTerm::AffineSquare { j, w, coeff, cst } => (2, j, w, 0, coeff, cst),
            ref other => {
                return Err(PyRuntimeError::new_err(format!(
                    "the Rust builder does not emit {other:?}"
                )))
            }
        };
        kind.push(k);
        ti.push(i as i64);
        out.push(w as i64);
        pw.push(i64::from(p));
        coeff.push(a);
        cst.push(b);
    }
    d.set_item("term_kind", ints(kind))?;
    d.set_item("term_i", ints(ti))?;
    d.set_item("term_j", ints(vec![-1; nt]))?;
    d.set_item("term_out", ints(out))?;
    d.set_item("term_p", ints(pw))?;
    d.set_item("term_pexp", floats(vec![f64::NAN; nt]))?;
    d.set_item("term_coeff", floats(coeff))?;
    d.set_item("term_cst", floats(cst))?;

    let (mut a, mut b) = (Csr::new(), Csr::new());
    for t in &s.blf_terms {
        a.push(&t.a_cols, &t.a_coeffs);
        b.push(&t.b_cols, &t.b_coeffs);
    }
    a.set(&d, "blf_a_", "ptr")?;
    b.set(&d, "blf_b_", "ptr")?;
    let blf = &s.blf_terms;
    d.set_item("blf_w", ints(blf.iter().map(|t| t.w as i64).collect()))?;
    d.set_item(
        "blf_a_const",
        floats(blf.iter().map(|t| t.a_const).collect()),
    )?;
    d.set_item(
        "blf_b_const",
        floats(blf.iter().map(|t| t.b_const).collect()),
    )?;
    d.set_item(
        "blf_square",
        ints(blf.iter().map(|t| i64::from(t.square)).collect()),
    )?;

    let mut uni = Csr::new();
    let mut meta = Vec::with_capacity(4 * s.uni_terms.len());
    for t in &s.uni_terms {
        let Univariate::Pow(p) = t.atom else {
            return Err(PyRuntimeError::new_err(format!(
                "the Rust builder does not emit {:?}",
                t.atom
            )));
        };
        uni.push(&t.cols, &t.coeffs);
        meta.extend([t.w as f64, 0.0, p, t.cst]);
    }
    uni.set(&d, "uni_", "ptr")?;
    d.set_item("uni_meta", floats(meta))?;
    d.set_item("uni_branch_through", true)?;

    d.set_item(
        "obbt_candidates",
        ints(s.obbt_candidates.iter().map(|&j| j as i64).collect()),
    )?;
    if let Some(f) = &s.obj_floor {
        let mut flat = vec![f.constant, f.offset, f.terms.len() as f64];
        for (j, q) in &f.terms {
            flat.extend([*j as f64, q.len() as f64]);
            flat.extend(q);
        }
        d.set_item("obj_floor", floats(flat))?;
    }
    d.set_item("meta_obj_sense_sign", build.sense_sign)?;
    d.set_item("meta_obj_offset", build.offset)?;
    Ok(d)
}
