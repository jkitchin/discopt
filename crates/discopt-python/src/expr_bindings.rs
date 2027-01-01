//! PyO3 bindings for the Expression IR.
//!
//! Converts Python `discopt.modeling.Model` objects to Rust `ModelRepr`,
//! and exposes evaluation functions for round-trip verification.

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PySequence, PySlice, PyString, PyTuple};

use discopt_core::expr::{
    BinOp, ComplementarityRepr, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode,
    IndexElem, IndexSpec, MathFunc, ModelBuilder, ModelRepr, ObjectiveSense, UnOp, VarInfo,
    VarType,
};

// ─────────────────────────────────────────────────────────────
// PyModelRepr — opaque wrapper around ModelRepr
// ─────────────────────────────────────────────────────────────

/// One `.nl` suffix segment as handed to Python: `(kind, name, [(index, value), ...])`.
type NlSuffixEntry = (i32, String, Vec<(usize, f64)>);

#[pyclass]
pub struct PyModelRepr {
    inner: ModelRepr,
    /// Complementarity relations recovered from a `.nl` file (empty for models
    /// built any other way). Their `body` ids reference `inner.arena` (#658).
    complementarities: Vec<ComplementarityRepr>,
    /// How many LEADING entries of `inner.constraints` came from the Rust model
    /// builder. `model_to_repr` clones the builder's constraints first and
    /// appends the expression rows after, so builder rows lead the arena while
    /// every Python writer emits them last; `write_nl` needs the boundary to put
    /// the rows back in the writers' order. Zero everywhere else, which makes
    /// that reordering the identity — the right default for a repr that came
    /// from a `.nl` parse or from a pass that rebuilt the constraint list.
    n_builder_constraints: usize,
    /// `(column, value)` starting-point entries from a `.nl` file's `x` segment
    /// (empty for models built any other way, and for every model a transform
    /// below produces). Indexed **by column**, which is why it sits out here
    /// rather than in `ModelRepr`: every presolve transform may remove, fix or
    /// renumber columns, so a transform's output must start from empty instead
    /// of inheriting indices that no longer mean anything (#1225).
    initial_point: Vec<(usize, f64)>,
    /// `.nl` suffix segments `(kind, name, [(index, value), ...])`, verbatim and in
    /// file order (#1921). Indexed by the file's numbering, so — like
    /// `initial_point` — empty for every repr a transform produces.
    suffixes: Vec<NlSuffixEntry>,
    /// The #1568 expanded array-row FBBT view, built on the first
    /// `in_tree_presolve` call that wants it and reused at every later node.
    /// Keyed on the repr's structure, never its bounds (the node box overrides
    /// those), so `tighten_var_bounds` leaves it valid.
    array_row_cache: discopt_core::bnb::ArrayRowViewCache,
}

impl PyModelRepr {
    /// The wrapped model (crate-internal, read-only).
    pub(crate) fn model(&self) -> &ModelRepr {
        &self.inner
    }

    /// Whether a `.nl` parse left complementarity relations outside the model.
    pub(crate) fn has_complementarities(&self) -> bool {
        !self.complementarities.is_empty()
    }

    /// Create a PyModelRepr from a `.nl` parse, carrying the recovered
    /// complementarity relations and `x`-segment starting point (crate-internal).
    pub(crate) fn from_parsed_nl(parsed: discopt_core::nl_parser::ParsedNl) -> Self {
        Self {
            inner: parsed.model,
            complementarities: parsed.complementarities,
            initial_point: parsed.initial_point,
            suffixes: parsed
                .suffixes
                .into_iter()
                .map(|sfx| (sfx.kind, sfx.name, sfx.entries))
                .collect(),
            array_row_cache: Default::default(),
            // A repr recovered from a `.nl` parse has no builder rows.
            n_builder_constraints: 0,
        }
    }
}

#[pymethods]
impl PyModelRepr {
    /// Number of expression nodes in the arena.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.arena.len()
    }

    /// Total number of scalar variables.
    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    /// Number of constraints.
    #[getter]
    fn n_constraints(&self) -> usize {
        self.inner.constraints.len()
    }

    /// Number of variable blocks.
    #[getter]
    fn n_var_blocks(&self) -> usize {
        self.inner.variables.len()
    }

    /// Objective sense as string.
    #[getter]
    fn objective_sense(&self) -> &str {
        match self.inner.objective_sense {
            ObjectiveSense::Minimize => "minimize",
            ObjectiveSense::Maximize => "maximize",
        }
    }

    /// Variable names.
    fn var_names(&self) -> Vec<String> {
        self.inner
            .variables
            .iter()
            .map(|v| v.name.clone())
            .collect()
    }

    /// Variable types as strings.
    fn var_types(&self) -> Vec<String> {
        self.inner
            .variables
            .iter()
            .map(|v| match v.var_type {
                VarType::Continuous => "continuous".to_string(),
                VarType::Binary => "binary".to_string(),
                VarType::Integer => "integer".to_string(),
            })
            .collect()
    }

    /// Variable shapes.
    fn var_shapes(&self) -> Vec<Vec<usize>> {
        self.inner
            .variables
            .iter()
            .map(|v| v.shape.clone())
            .collect()
    }

    /// Variable lower bounds (flat).
    fn var_lb(&self, index: usize) -> Vec<f64> {
        self.inner.variables[index].lb.clone()
    }

    /// Variable upper bounds (flat).
    fn var_ub(&self, index: usize) -> Vec<f64> {
        self.inner.variables[index].ub.clone()
    }

    /// `.nl` `x`-segment starting point as `[(column, value), ...]`, sorted by
    /// column, one entry per column.
    ///
    /// A *partial* map, deliberately: the segment names only the columns the
    /// file gave a starting value for, and a dense vector could not tell
    /// "starting value 0.0" from "no starting value". Empty for a model that
    /// did not come from a `.nl` file and for every model a transform on this
    /// class produces — those renumber columns, so inheriting the entries would
    /// mean inheriting stale indices (#1225).
    fn initial_point(&self) -> Vec<(usize, f64)> {
        self.initial_point.clone()
    }

    /// `.nl` suffix segments as `[(kind, name, [(index, value), ...]), ...]`, in
    /// file order (#1921). `kind & 3` is the entity (0 variable, 1 constraint,
    /// 2 objective, 3 problem) and `kind & 4` marks real values. Empty for a
    /// model that did not come from a `.nl` file and for every transformed repr.
    fn suffixes(&self) -> Vec<NlSuffixEntry> {
        self.suffixes.clone()
    }

    /// Tighten variable block `block_idx`'s element-wise bounds by
    /// intersection with the supplied `lb`/`ub` vectors. Element `k`
    /// of the stored block satisfies
    ///     `new_lb[k] = max(stored_lb[k], lb[k])`
    ///     `new_ub[k] = min(stored_ub[k], ub[k])`.
    /// Returns the number of endpoint updates that strictly tightened.
    /// Used by the A3 Rust↔Python presolve handshake.
    fn tighten_var_bounds(
        &mut self,
        block_idx: usize,
        lb: Vec<f64>,
        ub: Vec<f64>,
    ) -> PyResult<usize> {
        if block_idx >= self.inner.variables.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "block_idx {} out of range (n_blocks = {})",
                block_idx,
                self.inner.variables.len()
            )));
        }
        let v = &mut self.inner.variables[block_idx];
        if lb.len() != v.lb.len() || ub.len() != v.ub.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "bound length mismatch: block has {} elements, got lb={} ub={}",
                v.lb.len(),
                lb.len(),
                ub.len()
            )));
        }
        let mut count: usize = 0;
        for i in 0..v.lb.len() {
            if lb[i] > v.lb[i] + 1e-12 {
                v.lb[i] = lb[i];
                count += 1;
            }
            if ub[i] < v.ub[i] - 1e-12 {
                v.ub[i] = ub[i];
                count += 1;
            }
        }
        Ok(count)
    }

    /// Whether every row and the objective are built from scalars: each array block is
    /// read one element at a time. `model_from_repr` rebuilds such a model faithfully;
    /// it has no form for slices, reductions and array arithmetic.
    fn is_scalar_dag(&self) -> bool {
        use discopt_core::expr::{ExprId, ExprNode, IndexSpec};
        let arena = &self.inner.arena;
        let mut seen: std::collections::HashSet<ExprId> = std::collections::HashSet::new();
        let mut stack: Vec<ExprId> = self.inner.constraints.iter().map(|c| c.body).collect();
        stack.push(self.inner.objective);
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match arena.get(id) {
                ExprNode::Constant(_) => {}
                ExprNode::ConstantArray(_, shape)
                | ExprNode::Variable { shape, .. }
                | ExprNode::Parameter { shape, .. } => {
                    if !shape.is_empty() {
                        return false;
                    }
                }
                ExprNode::Index { base, index } => {
                    let rank = match arena.get(*base) {
                        ExprNode::Variable { shape, .. } => shape.len(),
                        _ => return false,
                    };
                    let full = match index {
                        IndexSpec::Scalar(_) => rank == 1,
                        IndexSpec::Tuple(v) => v.len() == rank,
                        IndexSpec::Multi(_) | IndexSpec::Gather { .. } => false,
                    };
                    if !full {
                        return false;
                    }
                }
                ExprNode::BinaryOp { left, right, .. } => stack.extend([*left, *right]),
                ExprNode::UnaryOp { operand, .. } => stack.push(*operand),
                ExprNode::FunctionCall { args, .. } => stack.extend(args.iter().copied()),
                ExprNode::SumOver { terms } => stack.extend(terms.iter().copied()),
                ExprNode::MatMul { .. } | ExprNode::Sum { .. } => return false,
            }
        }
        true
    }

    /// Is the objective linear?
    fn is_objective_linear(&self) -> bool {
        self.inner.arena.is_linear(self.inner.objective)
    }

    /// Is the objective quadratic?
    fn is_objective_quadratic(&self) -> bool {
        self.inner.arena.is_quadratic(self.inner.objective)
    }

    /// Is the objective bilinear?
    fn is_objective_bilinear(&self) -> bool {
        self.inner.arena.is_bilinear(self.inner.objective)
    }

    /// The objective as an exact sparse quadratic form, or `None` to decline.
    ///
    /// Returns `(qi, qj, qd, ci, cd, constant)`: the quadratic coefficients as
    /// a COO triplet with `qi <= qj`, the linear coefficients as
    /// `(index, value)` arrays, and the constant -- the same layout
    /// `set_quadratic_objective` consumes in the other direction. Indices are
    /// in this repr's flat variable space (`n_vars`).
    ///
    /// `qd[k]` is the FULL coefficient of `x[qi[k]] * x[qj[k]]`, not a
    /// symmetric-matrix half: a caller assembling `Q` under the `0.5 x' Q x`
    /// convention must double the off-diagonals.
    ///
    /// `None` means the walk declined -- the body is not a quadratic form, it
    /// uses a construct the walk does not represent, or it would need more
    /// than `max_terms` live coefficients (which is how a would-be dense `Q`
    /// is refused before it is materialized). It is never an approximation, so
    /// a caller may use the result directly without a verification pass.
    ///
    /// This exists because the Python QP extractor previously recovered these
    /// coefficients by finite-difference probing at O(|support|^2) model
    /// evaluations -- 71,330 s over the 150-instance MINLPLib MIQP family,
    /// 28,288 s on `unitcommit_200_100_1_mod_8` alone, whose objective DAG has
    /// only 56,299 nodes.
    ///
    /// Raises `TimeoutError` if the walk is not done after `time_limit_s` seconds.
    #[pyo3(signature = (max_terms = 20_000_000, time_limit_s = None))]
    #[allow(clippy::type_complexity)]
    fn objective_quadratic_form(
        &self,
        max_terms: usize,
        time_limit_s: Option<f64>,
    ) -> PyResult<Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<usize>, Vec<f64>, f64)>> {
        use discopt_core::clock::{past, Instant};
        let deadline = time_limit_s
            .map(|s| Instant::now() + std::time::Duration::from_secs_f64(s.clamp(0.0, 1e9)));
        let form = self
            .inner
            .arena
            .quadratic_form_until(self.inner.objective, max_terms, deadline);
        if form.is_none() && deadline.is_some_and(past) {
            return Err(PyErr::new::<pyo3::exceptions::PyTimeoutError, _>(
                "the objective was not read within its time limit",
            ));
        }
        Ok(form.map(|q| q.to_coo()))
    }

    /// Constraint `i`'s body as an exact sparse quadratic form, or `None`.
    ///
    /// Same layout and same decline semantics as
    /// [`Self::objective_quadratic_form`].
    #[pyo3(signature = (i, max_terms = 20_000_000))]
    #[allow(clippy::type_complexity)]
    fn constraint_quadratic_form(
        &self,
        i: usize,
        max_terms: usize,
    ) -> PyResult<Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<usize>, Vec<f64>, f64)>> {
        let c = self.inner.constraints.get(i).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "constraint index {i} out of range (model has {})",
                self.inner.constraints.len()
            ))
        })?;
        Ok(self
            .inner
            .arena
            .quadratic_form(c.body, max_terms)
            .map(|q| q.to_coo()))
    }

    /// Every constraint row as one sparse linear block, or `None` (#2706).
    ///
    /// Returns `(indptr, indices, data, g0, sense, rhs)`: row `i`'s linear
    /// coefficients in CSR (columns ascending, exact zeros dropped), its body's
    /// value at zero `g0[i]`, its sense (`0` for `==`, `1` for `<=`, `2` for
    /// `>=`) and its right-hand side. Each row is exactly
    /// [`Self::constraint_quadratic_form`]'s linear part and constant, read in
    /// one call instead of one Python round trip per row.
    ///
    /// `None` when any row is not linear (its walk declines or has a quadratic
    /// term): the caller then uses the per-row path, which names the row. With
    /// `exact`, `None` too when adding up the like terms of a row loses digits
    /// that it needs ([`QuadForm::keeps_its_digits`]).
    ///
    /// [`QuadForm::keeps_its_digits`]: discopt_core::expr::QuadForm::keeps_its_digits
    #[pyo3(signature = (max_terms = 20_000_000, exact = false))]
    #[allow(clippy::type_complexity)]
    fn constraint_linear_rows<'py>(
        &self,
        py: Python<'py>,
        max_terms: usize,
        exact: bool,
    ) -> Option<(
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<i8>>,
        Bound<'py, numpy::PyArray1<f64>>,
    )> {
        use numpy::PyArray1;
        let m = self.inner.constraints.len();
        let mut indptr: Vec<i64> = Vec::with_capacity(m + 1);
        let mut indices: Vec<i64> = Vec::new();
        let mut data: Vec<f64> = Vec::new();
        let mut g0: Vec<f64> = Vec::with_capacity(m);
        let mut sense: Vec<i8> = Vec::with_capacity(m);
        let mut rhs: Vec<f64> = Vec::with_capacity(m);
        indptr.push(0);
        // How far each flat column goes from 0.
        let far = |(l, u): (&f64, &f64)| l.abs().max(u.abs());
        let ends = |v: &VarInfo| v.lb.iter().zip(&v.ub).map(far).collect::<Vec<f64>>();
        let reach: Vec<f64> = if exact {
            self.inner.variables.iter().flat_map(ends).collect()
        } else {
            Vec::new()
        };
        for c in &self.inner.constraints {
            let q = self.inner.arena.quadratic_form(c.body, max_terms)?;
            if !q.quadratic.is_empty() {
                return None;
            }
            if exact {
                let of = |j: &usize| reach.get(*j).copied().unwrap_or(f64::INFINITY);
                if !q.keeps_its_digits(q.linear.keys().map(of).fold(0.0, f64::max)) {
                    return None;
                }
            }
            let (_, _, _, ci, cd, constant) = q.to_coo();
            indices.extend(ci.iter().map(|&j| j as i64));
            data.extend_from_slice(&cd);
            indptr.push(indices.len() as i64);
            g0.push(constant);
            sense.push(match c.sense {
                ConstraintSense::Eq => 0,
                ConstraintSense::Le => 1,
                ConstraintSense::Ge => 2,
            });
            rhs.push(c.rhs);
        }
        Some((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, data),
            PyArray1::from_vec(py, g0),
            PyArray1::from_vec(py, sense),
            PyArray1::from_vec(py, rhs),
        ))
    }

    /// Is constraint i linear?
    fn is_constraint_linear(&self, i: usize) -> bool {
        self.inner.arena.is_linear(self.inner.constraints[i].body)
    }

    /// Is constraint i quadratic?
    fn is_constraint_quadratic(&self, i: usize) -> bool {
        self.inner
            .arena
            .is_quadratic(self.inner.constraints[i].body)
    }

    /// Constraint name (or None).
    fn constraint_name(&self, i: usize) -> Option<String> {
        self.inner.constraints[i].name.clone()
    }

    /// Constraint sense as string ("<=", "==", or ">=").
    fn constraint_sense(&self, i: usize) -> &str {
        match self.inner.constraints[i].sense {
            ConstraintSense::Le => "<=",
            ConstraintSense::Eq => "==",
            ConstraintSense::Ge => ">=",
        }
    }

    /// Constraint right-hand side.
    fn constraint_rhs(&self, i: usize) -> f64 {
        self.inner.constraints[i].rhs
    }

    /// Number of nodes in the expression arena (alias for arena access).
    fn arena_len(&self) -> usize {
        self.inner.arena.len()
    }

    /// Return a Python dict describing arena node at `idx`.
    fn get_node(&self, py: Python<'_>, idx: usize) -> PyResult<PyObject> {
        if idx >= self.inner.arena.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "node index {idx} out of range (arena has {} nodes)",
                self.inner.arena.len()
            )));
        }
        let node = self.inner.arena.get(ExprId(idx));
        let dict = PyDict::new(py);
        match node {
            ExprNode::Constant(v) => {
                dict.set_item("type", "constant")?;
                dict.set_item("value", *v)?;
            }
            ExprNode::ConstantArray(data, shape) => {
                dict.set_item("type", "constant_array")?;
                dict.set_item("value", data.clone())?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::Variable {
                name,
                index,
                size,
                shape,
            } => {
                dict.set_item("type", "variable")?;
                dict.set_item("name", name.clone())?;
                dict.set_item("index", *index)?;
                dict.set_item("size", *size)?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::Parameter { name, value, shape } => {
                dict.set_item("type", "parameter")?;
                dict.set_item("name", name.clone())?;
                dict.set_item("value", value.clone())?;
                dict.set_item("shape", shape.clone())?;
            }
            ExprNode::BinaryOp { op, left, right } => {
                dict.set_item("type", "binary_op")?;
                dict.set_item(
                    "op",
                    match op {
                        BinOp::Add => "+",
                        BinOp::Sub => "-",
                        BinOp::Mul => "*",
                        BinOp::Div => "/",
                        BinOp::Pow => "**",
                    },
                )?;
                dict.set_item("left", left.0)?;
                dict.set_item("right", right.0)?;
            }
            ExprNode::UnaryOp { op, operand } => {
                dict.set_item("type", "unary_op")?;
                dict.set_item(
                    "op",
                    match op {
                        UnOp::Neg => "neg",
                        UnOp::Abs => "abs",
                    },
                )?;
                dict.set_item("arg", operand.0)?;
            }
            ExprNode::FunctionCall { func, args } => {
                dict.set_item("type", "function_call")?;
                let func_name: String = if let MathFunc::NormP(p) = func {
                    format!("norm{p}")
                } else if let MathFunc::SignedPower(f) = func {
                    format!("signpow{}", f.exponent())
                } else {
                    match func {
                        MathFunc::Exp => "exp",
                        MathFunc::Log => "log",
                        MathFunc::Log2 => "log2",
                        MathFunc::Log10 => "log10",
                        MathFunc::Sqrt => "sqrt",
                        MathFunc::Sin => "sin",
                        MathFunc::Cos => "cos",
                        MathFunc::Tan => "tan",
                        MathFunc::Atan => "atan",
                        MathFunc::Sinh => "sinh",
                        MathFunc::Cosh => "cosh",
                        MathFunc::Asin => "asin",
                        MathFunc::Acos => "acos",
                        MathFunc::Tanh => "tanh",
                        MathFunc::Abs => "abs",
                        MathFunc::Sign => "sign",
                        MathFunc::Min => "min",
                        MathFunc::Max => "max",
                        MathFunc::Prod => "prod",
                        MathFunc::Norm2 => "norm2",
                        MathFunc::Asinh => "asinh",
                        MathFunc::Acosh => "acosh",
                        MathFunc::Atanh => "atanh",
                        MathFunc::Erf => "erf",
                        MathFunc::NormCdf => "normcdf",
                        MathFunc::LogNormCdf => "lognormcdf",
                        MathFunc::Custom(_) => "custom",
                        MathFunc::Log1p => "log1p",
                        MathFunc::Expm1 => "expm1",
                        MathFunc::Sigmoid => "sigmoid",
                        MathFunc::Softplus => "softplus",
                        MathFunc::Entropy => "entropy",
                        MathFunc::Centropy => "centropy",
                        MathFunc::Atan2 => "atan2",
                        MathFunc::Norm1 => "norm1",
                        MathFunc::NormInf => "norminf",
                        MathFunc::NormP(_) | MathFunc::SignedPower(_) => unreachable!(),
                    }
                    .to_string()
                };
                dict.set_item("func", func_name)?;
                let arg_indices: Vec<usize> = args.iter().map(|a| a.0).collect();
                dict.set_item("args", arg_indices)?;
            }
            ExprNode::Index { base, index } => {
                dict.set_item("type", "index")?;
                dict.set_item("base", base.0)?;
                match index {
                    IndexSpec::Scalar(i) => dict.set_item("index_spec", *i)?,
                    IndexSpec::Tuple(indices) => dict.set_item("index_spec", indices.clone())?,
                    IndexSpec::Multi(elems) => {
                        // Encode each axis as either an int (scalar) or a
                        // string slice spec like ":" / "1:3" / "::2".
                        let parts = pyo3::types::PyList::empty(py);
                        for e in elems {
                            match e {
                                IndexElem::Scalar(i) => parts.append(*i)?,
                                IndexElem::Slice { start, stop, step } => {
                                    parts.append(format_slice(*start, *stop, *step))?
                                }
                                IndexElem::NewAxis => parts.append(py.None())?,
                                IndexElem::Ellipsis => parts.append(py.Ellipsis())?,
                            }
                        }
                        dict.set_item("index_spec", parts)?;
                    }
                    IndexSpec::Gather { slots, shape } => {
                        dict.set_item("gather_slots", slots.clone())?;
                        dict.set_item("gather_shape", shape.clone())?;
                    }
                }
            }
            ExprNode::MatMul { left, right } => {
                dict.set_item("type", "matmul")?;
                dict.set_item("left", left.0)?;
                dict.set_item("right", right.0)?;
            }
            ExprNode::Sum { operand, axis } => {
                dict.set_item("type", "sum")?;
                dict.set_item("operand", operand.0)?;
                dict.set_item("axis", *axis)?;
            }
            ExprNode::SumOver { terms } => {
                dict.set_item("type", "sum_over")?;
                let term_indices: Vec<usize> = terms.iter().map(|t| t.0).collect();
                dict.set_item("terms", term_indices)?;
            }
        }
        Ok(dict.into())
    }

    /// ExprId (index) of the objective expression root.
    fn objective_id(&self) -> usize {
        self.inner.objective.0
    }

    /// Flat "tape program" for the whole arena, in one call.
    ///
    /// Lowering the arena to POUNCE's AD tape was measured at 93-94% of the tape
    /// build, and that cost is the *reading*, not POUNCE: `get_node` materializes
    /// a Python dict per node, so a 12 000-row model pays ~470 000 dict
    /// round-trips. This returns the same information as parallel arrays instead,
    /// so the caller indexes numpy rather than allocating a dict per node.
    ///
    /// POUNCE ships as a Python extension and is not a Rust dependency here, so
    /// the tape nodes themselves must still be constructed on the Python side;
    /// what moves into Rust is the arena walk and the variable-slot arithmetic.
    ///
    /// Returns `(op, a, b, k, args_flat, args_ptr)`:
    ///   * `op[i]`   opcode for node `i` (see the OP_* constants below)
    ///   * `a[i]`,`b[i]`  operand node ids, or -1 when unused
    ///   * `k[i]`    literal payload: the value for CONST, the **flat variable
    ///               slot** for VAR (already offset-resolved here, so the caller
    ///               never redoes block arithmetic and cannot alias a variable)
    ///   * `args_flat[args_ptr[i]..args_ptr[i+1]]`  operands of n-ary nodes
    ///
    /// Nodes this encoding does not cover (constant arrays, matmul, axis sums,
    /// non-integer indexing) are emitted as `OP_UNSUPPORTED` rather than skipped,
    /// so a caller that roots a row at one fails loudly instead of building a
    /// DIFFERENT tape than the Python path.
    ///
    /// Opcodes: 0 unsupported, 1 const, 2 var, 3 add, 4 sub, 5 mul, 6 div,
    /// 7 pow, 8 neg, 9 abs, 10 sumover, 20+ MathFunc in declaration order.
    #[allow(clippy::type_complexity)]
    fn tape_program<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray1<i32>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
    )> {
        use numpy::PyArray1;

        const OP_UNSUPPORTED: i32 = 0;
        const OP_CONST: i32 = 1;
        const OP_VAR: i32 = 2;
        const OP_SUMOVER: i32 = 10;
        const OP_FUNC_BASE: i32 = 20;

        // Flat offset of each variable block, matching `ExprArena::add_variable`
        // (`offset = n_vars`, advanced by the block size).
        let mut offsets: Vec<usize> = Vec::with_capacity(self.inner.variables.len());
        let mut run = 0usize;
        for v in &self.inner.variables {
            offsets.push(v.offset.max(run.min(v.offset)));
            run = v.offset + v.size;
        }

        let n = self.inner.arena.len();
        let mut op = vec![OP_UNSUPPORTED; n];
        let mut a = vec![-1i64; n];
        let mut b = vec![-1i64; n];
        let mut k = vec![0.0f64; n];
        let mut args_flat: Vec<i64> = Vec::new();
        let mut args_ptr: Vec<i64> = Vec::with_capacity(n + 1);
        // Which variable block a node denotes, so an Index above it resolves.
        let mut block_of: Vec<i64> = vec![-1; n];
        // A PARTIAL all-integer index of a variable block -- `x[k]` on a 2-D `x`
        // -- as `(block, leading subscripts)`, so a further all-integer index
        // above it (`x[k][s]`, the `y = x[k]; y[s]` idiom of every time-stepped
        // transcription) resolves to the one slot `x[k, s]` names (#2283).
        // Concatenating the parts is exact: an all-integer index of length `r`
        // selects the leading `r` axes and leaves the rest, so the next one
        // continues on axis `r`. Each part is range-checked on its own axis.
        // Without this the chained leaf was `OP_UNSUPPORTED`, which refused the
        // whole model's arena tape.
        let mut prefix_of: std::collections::HashMap<usize, (usize, Vec<usize>)> =
            std::collections::HashMap::new();

        for i in 0..n {
            args_ptr.push(args_flat.len() as i64);
            match self.inner.arena.get(ExprId(i)) {
                ExprNode::Constant(v) => {
                    op[i] = OP_CONST;
                    k[i] = *v;
                }
                ExprNode::Parameter { value, .. } if value.len() == 1 => {
                    op[i] = OP_CONST;
                    k[i] = value[0];
                }
                ExprNode::Variable { index, size, .. } => {
                    block_of[i] = *index as i64;
                    if *size == 1 {
                        op[i] = OP_VAR;
                        k[i] = offsets[*index] as f64;
                    }
                }
                ExprNode::Index { base, index } => {
                    let blk = block_of[base.0];
                    if blk >= 0 {
                        let vi = &self.inner.variables[blk as usize];
                        if let Some(flat) = flat_slot(&vi.shape, index) {
                            if flat < vi.size {
                                op[i] = OP_VAR;
                                k[i] = (vi.offset + flat) as f64;
                            }
                        } else if let Some(idxs) = scalar_subscripts(index) {
                            if !idxs.is_empty()
                                && idxs.len() < vi.shape.len()
                                && idxs.iter().zip(vi.shape.iter()).all(|(j, d)| j < d)
                            {
                                prefix_of.insert(i, (blk as usize, idxs));
                            }
                        }
                    } else if let Some((pblk, prefix)) = prefix_of.get(&base.0) {
                        if let Some(rest) = scalar_subscripts(index) {
                            let vi = &self.inner.variables[*pblk];
                            let mut idxs = prefix.clone();
                            idxs.extend(rest);
                            if idxs.len() == vi.shape.len() {
                                if let Some(flat) = flat_slot(&vi.shape, &IndexSpec::Tuple(idxs)) {
                                    if flat < vi.size {
                                        op[i] = OP_VAR;
                                        k[i] = (vi.offset + flat) as f64;
                                    }
                                }
                            } else if idxs.len() < vi.shape.len()
                                && idxs.iter().zip(vi.shape.iter()).all(|(j, d)| j < d)
                            {
                                let entry = (*pblk, idxs);
                                prefix_of.insert(i, entry);
                            }
                        }
                    }
                }
                ExprNode::BinaryOp { op: o, left, right } => {
                    op[i] = match o {
                        BinOp::Add => 3,
                        BinOp::Sub => 4,
                        BinOp::Mul => 5,
                        BinOp::Div => 6,
                        BinOp::Pow => 7,
                    };
                    a[i] = left.0 as i64;
                    b[i] = right.0 as i64;
                }
                ExprNode::UnaryOp { op: o, operand } => {
                    op[i] = match o {
                        UnOp::Neg => 8,
                        UnOp::Abs => 9,
                    };
                    a[i] = operand.0 as i64;
                }
                ExprNode::FunctionCall { func, args } if args.len() == 1 => {
                    op[i] = OP_FUNC_BASE + math_func_code(*func);
                    a[i] = args[0].0 as i64;
                }
                ExprNode::SumOver { terms } => {
                    op[i] = OP_SUMOVER;
                    for t in terms {
                        args_flat.push(t.0 as i64);
                    }
                }
                _ => {}
            }
        }
        args_ptr.push(args_flat.len() as i64);

        Ok((
            PyArray1::from_vec(py, op),
            PyArray1::from_vec(py, a),
            PyArray1::from_vec(py, b),
            PyArray1::from_vec(py, k),
            PyArray1::from_vec(py, args_flat),
            PyArray1::from_vec(py, args_ptr),
        ))
    }

    /// The whole model as a fully SCALAR program, with array bodies fanned out.
    ///
    /// `tape_program` refuses an array-valued body -- one `Constraint`, many
    /// rows -- because its encoding has one slot per arena node and cannot
    /// expand. That refusal sent every vectorised model back to the Python DAG
    /// walk, which is the shape that reaches solve-ready 36x faster
    /// (`docs/dev/performance-plan.md` §41), so the fast models were paying the
    /// slow path. This does the fan-out in Rust instead.
    ///
    /// Returns `(op, a, b, k, args_flat, args_ptr, objective_root, row_roots,
    /// rows_per_constraint)` in the same opcode encoding `tape_program` uses.
    /// `row_roots` is one instruction index per constraint ROW, in constraint
    /// order; `rows_per_constraint` says how many rows each source constraint
    /// produced, which is what a caller needs to attribute duals, row maps and
    /// feasibility reports back to the `Constraint` they came from.
    ///
    /// Raises rather than returning a partial program: an expansion that cannot
    /// be done exactly is a different model, and unlike a refusal it would not
    /// announce itself.
    #[allow(clippy::type_complexity)]
    fn tape_program_expanded<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray1<i32>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
        i64,
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
    )> {
        use numpy::PyArray1;

        let prog = discopt_core::expand::expand(&self.inner).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("cannot expand model: {e}"))
        })?;
        let rows: Vec<i64> = prog.rows_per_constraint.iter().map(|v| *v as i64).collect();
        Ok((
            PyArray1::from_vec(py, prog.op),
            PyArray1::from_vec(py, prog.a),
            PyArray1::from_vec(py, prog.b),
            PyArray1::from_vec(py, prog.k),
            PyArray1::from_vec(py, prog.args_flat),
            PyArray1::from_vec(py, prog.args_ptr),
            prog.objective_root,
            PyArray1::from_vec(py, prog.row_roots),
            PyArray1::from_vec(py, rows),
        ))
    }

    /// Rows at `x` in twice the precision of a double: `(residual, error, decimals)`, one
    /// entry per row, NaN where a row is not known that well
    /// (`discopt_core::exact_rows::exact_rows`).
    ///
    /// Row `i` is row `element[i]` of the `of[i]` that constraint `constraint[i]` has. `data`
    /// says of each scalar variable whether its value is data of the model.
    #[allow(clippy::type_complexity)]
    fn exact_rows<'py>(
        &self,
        py: Python<'py>,
        x: numpy::PyReadonlyArray1<'py, f64>,
        data: numpy::PyReadonlyArray1<'py, bool>,
        constraint: numpy::PyReadonlyArray1<'py, i64>,
        element: numpy::PyReadonlyArray1<'py, i64>,
        of: numpy::PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<f64>>,
        Bound<'py, numpy::PyArray1<f64>>,
    )> {
        use discopt_core::exact_rows::{exact_rows, RowAt};
        use numpy::PyArray1;

        let (constraint, element, of) =
            (constraint.as_slice()?, element.as_slice()?, of.as_slice()?);
        let n = constraint.len();
        if [element.len(), of.len()] != [n; 2] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "one constraint, element and number of rows per row",
            ));
        }
        // A negative number is an index past every end.
        let at = |v: i64| usize::try_from(v).unwrap_or(usize::MAX);
        let rows: Vec<RowAt> = (0..n)
            .map(|i| RowAt {
                constraint: at(constraint[i]),
                element: at(element[i]),
                of: at(of[i]),
            })
            .collect();
        let found = exact_rows(&self.inner, x.as_slice()?, data.as_slice()?, &rows);
        let get = |of: fn(&discopt_core::exact_rows::ExactRow) -> f64| {
            let all = found.iter().map(|r| r.as_ref().map_or(f64::NAN, of));
            PyArray1::from_vec(py, all.collect())
        };
        Ok((get(|r| r.residual), get(|r| r.error), get(|r| r.decimals)))
    }

    /// The model as AMPL `.nl` text, written in Rust.
    ///
    /// The inverse of `nl_parser`, and the counterpart of `export/nl.py`, which
    /// it is diffed byte-for-byte against. It exists because writing `.nl` was
    /// the whole remaining external-solver performance gap: the Python writer
    /// costs 16.17 us/row of a 16.21 us/row model-to-file pipeline against
    /// oximo's 0.86 (`docs/dev/performance-plan.md` §43).
    ///
    /// Raises rather than returning partial text for any model the arena cannot
    /// expand; the Python writer stays as the fallback for those.
    /// `initial_point` is `(column, value)` in THIS repr's column numbering.
    /// Passed in rather than read off `self.initial_point`, because that field
    /// is only populated for a repr parsed from a `.nl` file -- a repr built
    /// from a Python `Model` carries the point on the Model, and the caller is
    /// the one that can resolve its `(name, element)` keys to columns.
    #[pyo3(signature = (model_name, initial_point=Vec::new()))]
    fn write_nl(&self, model_name: &str, initial_point: Vec<(usize, f64)>) -> PyResult<String> {
        // The builder-row boundary travels with the repr rather than being
        // passed in, so a caller cannot supply a count that does not match the
        // constraint list it is describing.
        discopt_core::nl_writer::write_nl(
            &self.inner,
            model_name,
            self.n_builder_constraints,
            &initial_point,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("cannot write .nl: {e}")))
    }

    /// `write_nl`, plus the file's row map: `order[i]` is the model scalar row
    /// written as `.nl` row `i` (#1562). `export/nl.py::nl_row_order` takes the
    /// map from here so it describes the file this writer actually produced.
    #[pyo3(signature = (model_name, initial_point=Vec::new()))]
    fn write_nl_with_row_order(
        &self,
        model_name: &str,
        initial_point: Vec<(usize, f64)>,
    ) -> PyResult<(String, Vec<usize>)> {
        discopt_core::nl_writer::write_nl_with_row_order(
            &self.inner,
            model_name,
            self.n_builder_constraints,
            &initial_point,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("cannot write .nl: {e}")))
    }

    /// How many leading constraints came from the Rust model builder.
    ///
    /// Exposed so a test can assert the boundary the `.nl` writer reorders on,
    /// rather than inferring it from row names.
    #[getter]
    fn n_builder_constraints(&self) -> usize {
        self.n_builder_constraints
    }

    /// ExprId (index) of each constraint expression root.
    fn constraint_ids(&self) -> Vec<usize> {
        self.inner.constraints.iter().map(|c| c.body.0).collect()
    }

    /// (expr_id, sense, rhs) for constraint i.
    fn constraint_info(&self, i: usize) -> (usize, String, f64) {
        let c = &self.inner.constraints[i];
        let sense = match c.sense {
            ConstraintSense::Le => "<=".to_string(),
            ConstraintSense::Eq => "==".to_string(),
            ConstraintSense::Ge => ">=".to_string(),
        };
        (c.body.0, sense, c.rhs)
    }

    /// Number of complementarity relations recovered from a `.nl` file (#658).
    /// Zero for models built any other way.
    #[getter]
    fn n_complementarities(&self) -> usize {
        self.complementarities.len()
    }

    /// (body_expr_id, complementary_var_index, flag) for complementarity `i`.
    ///
    /// `body_expr_id` indexes the expression arena (walk it with `get_node`);
    /// `complementary_var_index` is the 0-based variable the body is
    /// complementary to; `flag` is the raw AMPL MP `ComplInfo` bound flag
    /// (bit 0 ⇒ variable lower bound finite, body upper bound `+inf`; bit 1 ⇒
    /// variable upper bound finite, body lower bound `-inf`; #2056).
    fn complementarity_info(&self, i: usize) -> PyResult<(usize, usize, usize)> {
        let c = self.complementarities.get(i).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!(
                "complementarity index {i} out of range (have {})",
                self.complementarities.len()
            ))
        })?;
        Ok((c.body.0, c.var_index, c.flag))
    }

    /// Evaluate the objective at a given point x.
    ///
    /// Accepts non-contiguous input (e.g. a strided/sliced or transposed numpy
    /// view): the values are materialized into a contiguous buffer rather than
    /// requiring a zero-copy slice. `as_slice()` returns `None` for a
    /// non-contiguous array, and unwrapping it panicked across the FFI boundary
    /// (Rust-2); collecting the elements evaluates the point instead.
    fn evaluate_objective(&self, x: numpy::PyReadonlyArray1<f64>) -> f64 {
        let x_vec: Vec<f64> = x.as_array().iter().copied().collect();
        self.inner.evaluate_objective(&x_vec)
    }

    /// Evaluate constraint body at a given point x.
    ///
    /// Accepts non-contiguous input by materializing a contiguous buffer (see
    /// [`Self::evaluate_objective`]); Rust-2.
    fn evaluate_constraint(&self, i: usize, x: numpy::PyReadonlyArray1<f64>) -> f64 {
        let x_vec: Vec<f64> = x.as_array().iter().copied().collect();
        self.inner
            .evaluate_expr(self.inner.constraints[i].body, &x_vec)
    }

    /// Run FBBT (Feasibility-Based Bound Tightening) on the model.
    ///
    /// `time_limit_ms` caps wall time (None / 0 = unlimited). FBBT is anytime: it
    /// only ever tightens, and each constraint's inference is independently valid, so
    /// on expiry it returns whatever it has contracted so far -- a valid, merely
    /// looser box. Without a cap this runs `max_iter` full sweeps over every
    /// constraint: on watercontamination0202 (106,711 vars / 107,209 rows) the root
    /// call from `tighten_root_bounds_with_fbbt` ran for **>10 minutes** against a
    /// 30 s solve budget with no way to interrupt it (issue #863).
    ///
    /// Returns (lower_bounds, upper_bounds) as numpy arrays, one element per
    /// variable block (not per scalar variable).
    #[pyo3(signature = (max_iter, tol, time_limit_ms=None))]
    fn fbbt(
        &self,
        py: Python<'_>,
        max_iter: usize,
        tol: f64,
        time_limit_ms: Option<u64>,
    ) -> PyResult<(PyObject, PyObject)> {
        use discopt_core::presolve::fbbt::fbbt_until;
        let deadline = match time_limit_ms {
            Some(ms) if ms > 0 => {
                Some(discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms))
            }
            _ => None,
        };
        let bounds = fbbt_until(&self.inner, max_iter, tol, deadline);
        let lbs: Vec<f64> = bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<f64> = bounds.iter().map(|b| b.hi).collect();
        let lb_arr = numpy::PyArray1::from_vec(py, lbs);
        let ub_arr = numpy::PyArray1::from_vec(py, ubs);
        Ok((lb_arr.into_any().unbind(), ub_arr.into_any().unbind()))
    }

    /// Worklist FBBT from the box `(lb, ub)` (one entry per variable block) to a
    /// fixpoint (#2491). Returns the propagated `(lb, ub)`, or `None` when propagation
    /// proves the box empty. Integer blocks are snapped to integral bounds.
    ///
    /// `time_limit_ms` stops the worklist after that many milliseconds (checked every
    /// 256 row visits) and returns the box reached so far: a valid tightening, never
    /// `None` on account of the limit. One call on a gastrans582_mild11 box ran
    /// 7.85-9.55 s before proving it empty. `None` (the default) runs to a fixpoint
    /// or the visit cap, as before.
    #[pyo3(signature = (lb, ub, time_limit_ms=None))]
    fn propagate_box(
        &self,
        py: Python<'_>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
        time_limit_ms: Option<u64>,
    ) -> PyResult<Option<(PyObject, PyObject)>> {
        use discopt_core::presolve::fbbt::Interval;
        use discopt_core::presolve::nl_dive::{NlDiveStats, Propagator};
        let n = self.inner.variables.len();
        let (lb, ub) = (lb.as_array(), ub.as_array());
        if lb.len() != n || ub.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "propagate_box: lb/ub must have {n} entries"
            )));
        }
        let mut b: Vec<Interval> = (0..n).map(|i| Interval::new(lb[i], ub[i])).collect();
        let mut st = NlDiveStats::default();
        let deadline = time_limit_ms
            .map(|ms| discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms));
        let live = py.allow_threads(|| {
            Propagator::new(&self.inner)
                .propagate_until(&mut b, None, &mut st, 10_000_000, deadline)
        });
        if !live {
            return Ok(None);
        }
        let l: Vec<f64> = b.iter().map(|x| x.lo).collect();
        let u: Vec<f64> = b.iter().map(|x| x.hi).collect();
        Ok(Some((
            numpy::PyArray1::from_vec(py, l).into_any().unbind(),
            numpy::PyArray1::from_vec(py, u).into_any().unbind(),
        )))
    }

    /// Nonlinear fix-and-propagate dive over the integer blocks (#2491).
    ///
    /// Starts from the box `(lb, ub)` (one entry per variable block), propagates every
    /// fixing through all rows with worklist FBBT, and returns up to `max_leaves`
    /// boxes in which every scalar integer block is fixed, plus a stats dict. A leaf
    /// is a candidate only: the caller must solve the continuous problem on it and
    /// verify the point. `guide` (one value per block) orders the probe candidates.
    #[pyo3(signature = (lb, ub, guide=None, k=6, max_backtracks=1000, max_leaves=4, time_limit_ms=None, shave_rounds=0, shave_nodes=false))]
    #[allow(clippy::too_many_arguments)]
    fn nl_dive(
        &self,
        py: Python<'_>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
        guide: Option<numpy::PyReadonlyArray1<f64>>,
        k: usize,
        max_backtracks: usize,
        max_leaves: usize,
        time_limit_ms: Option<u64>,
        shave_rounds: usize,
        shave_nodes: bool,
    ) -> PyResult<(PyObject, PyObject)> {
        use discopt_core::presolve::fbbt::Interval;
        use discopt_core::presolve::nl_dive::{nl_dive, NlDiveOptions};
        let n = self.inner.variables.len();
        let lb = lb.as_array();
        let ub = ub.as_array();
        if lb.len() != n || ub.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "nl_dive: lb/ub must have one entry per variable block ({n}), got {} / {}",
                lb.len(),
                ub.len()
            )));
        }
        let guide_vec: Option<Vec<f64>> = match guide {
            Some(g) => {
                let g: Vec<f64> = g.as_array().iter().copied().collect();
                if g.len() != n {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "nl_dive: guide must have {n} entries, got {}",
                        g.len()
                    )));
                }
                Some(g)
            }
            None => None,
        };
        let seed: Vec<Interval> = (0..n).map(|i| Interval::new(lb[i], ub[i])).collect();
        let opts = NlDiveOptions {
            k,
            max_backtracks,
            max_leaves,
            shave_rounds,
            shave_nodes,
            deadline: match time_limit_ms {
                Some(ms) if ms > 0 => {
                    Some(discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms))
                }
                _ => None,
            },
            ..Default::default()
        };
        let (leaves, st) = nl_dive(&self.inner, seed, guide_vec.as_deref(), &opts);
        let out = pyo3::types::PyList::empty(py);
        for leaf in leaves {
            let l: Vec<f64> = leaf.iter().map(|b| b.lo).collect();
            let u: Vec<f64> = leaf.iter().map(|b| b.hi).collect();
            out.append((
                numpy::PyArray1::from_vec(py, l),
                numpy::PyArray1::from_vec(py, u),
            ))?;
        }
        let d = PyDict::new(py);
        d.set_item("propagations", st.propagations)?;
        d.set_item("row_visits", st.row_visits)?;
        d.set_item("nodes", st.nodes)?;
        d.set_item("forced", st.forced)?;
        d.set_item("backtracks", st.backtracks)?;
        d.set_item("min_free", st.min_free)?;
        d.set_item("root_infeasible", st.root_infeasible)?;
        d.set_item("timed_out", st.timed_out)?;
        d.set_item("shave_tests", st.shave_tests)?;
        d.set_item("shaved", st.shaved)?;
        d.set_item("shave_refuted", st.shave_refuted)?;
        d.set_item("deadline_stops", st.deadline_stops)?;
        Ok((out.into_any().unbind(), d.into()))
    }

    /// The fixing loop of SCIP's `locks` heuristic (#2492): fix ``cols[k]`` to
    /// ``values[k]`` in order, propagating with the worklist FBBT where
    /// ``propagate[k]``, one flip on a refuted fixing (see
    /// `discopt_core::presolve::nl_dive::lock_fixings`). ``lb``/``ub`` and ``cols``
    /// are per variable block. Returns ``(box, stats)`` where ``box`` is
    /// ``(lb, ub)`` or ``None`` at a dead end. The box is a candidate, never a bound.
    #[pyo3(signature = (lb, ub, cols, values, propagate, time_limit_ms=None, max_row_visits=200_000))]
    #[allow(clippy::too_many_arguments)]
    fn lock_fixings(
        &self,
        py: Python<'_>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
        cols: Vec<usize>,
        values: Vec<f64>,
        propagate: Vec<bool>,
        time_limit_ms: Option<u64>,
        max_row_visits: usize,
    ) -> PyResult<(PyObject, PyObject)> {
        use discopt_core::presolve::fbbt::Interval;
        use discopt_core::presolve::nl_dive::lock_fixings;
        let n = self.inner.variables.len();
        let (lb, ub) = (lb.as_array(), ub.as_array());
        if lb.len() != n || ub.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "lock_fixings: lb/ub must have one entry per variable block ({n}), got {} / {}",
                lb.len(),
                ub.len()
            )));
        }
        if values.len() != cols.len() || propagate.len() != cols.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "lock_fixings: cols, values and propagate must have the same length",
            ));
        }
        if let Some(&bad) = cols.iter().find(|&&c| c >= n) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "lock_fixings: column {bad} out of range ({n} blocks)"
            )));
        }
        let seed: Vec<Interval> = (0..n).map(|i| Interval::new(lb[i], ub[i])).collect();
        let deadline = time_limit_ms
            .map(|ms| discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms));
        let (bx, st) = py.allow_threads(|| {
            lock_fixings(
                &self.inner,
                seed,
                &cols,
                &values,
                &propagate,
                max_row_visits,
                deadline,
            )
        });
        let d = PyDict::new(py);
        d.set_item("fixed", st.fixed)?;
        d.set_item("already_fixed", st.already_fixed)?;
        d.set_item("propagations", st.propagations)?;
        d.set_item("flips", st.flips)?;
        d.set_item("dropped", st.dropped)?;
        d.set_item("cutoff", st.cutoff)?;
        d.set_item("timed_out", st.timed_out)?;
        let out = match bx {
            None => py.None(),
            Some(b) => {
                let l: Vec<f64> = b.iter().map(|x| x.lo).collect();
                let u: Vec<f64> = b.iter().map(|x| x.hi).collect();
                (
                    numpy::PyArray1::from_vec(py, l),
                    numpy::PyArray1::from_vec(py, u),
                )
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            }
        };
        Ok((out, d.into()))
    }

    /// FBBT from the caller's box ``[lb, ub]`` (one entry per variable block),
    /// leaving the repr's own bounds untouched (#2492). The same propagation as
    /// :meth:`fbbt` on a repr whose bounds were tightened to that box
    /// (`fbbt_until` seeds `fbbt_from_until` with the declared bounds), so a caller
    /// that fixes and unfixes columns can share one repr instead of rebuilding it.
    /// Returns ``(lb, ub)`` numpy arrays.
    #[pyo3(signature = (lb, ub, max_iter=20, tol=1e-9, time_limit_ms=None))]
    fn fbbt_from(
        &self,
        py: Python<'_>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
        max_iter: usize,
        tol: f64,
        time_limit_ms: Option<u64>,
    ) -> PyResult<(PyObject, PyObject)> {
        use discopt_core::presolve::fbbt::fbbt_from_until;
        use discopt_core::presolve::fbbt::Interval;
        let lb = lb.as_slice()?;
        let ub = ub.as_slice()?;
        let n = self.inner.variables.len();
        if lb.len() != n || ub.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "fbbt_from: box has {} / {} entries, the repr has {} variable blocks",
                lb.len(),
                ub.len(),
                n
            )));
        }
        let deadline = match time_limit_ms {
            Some(ms) if ms > 0 => {
                Some(discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms))
            }
            _ => None,
        };
        let seed: Vec<Interval> = lb
            .iter()
            .zip(ub)
            .map(|(&a, &b)| Interval::new(a, b))
            .collect();
        let bounds = fbbt_from_until(&self.inner, seed, max_iter, tol, deadline);
        let lbs: Vec<f64> = bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<f64> = bounds.iter().map(|b| b.hi).collect();
        Ok((
            numpy::PyArray1::from_vec(py, lbs).into_any().unbind(),
            numpy::PyArray1::from_vec(py, ubs).into_any().unbind(),
        ))
    }

    /// Curtis-Reid equilibration diagnostics for the linear part of the
    /// model, without running the presolve orchestrator.
    ///
    /// Returns a dict with `linear_rows_sampled`, `worst_row_dynamic_range`,
    /// `worst_col_dynamic_range`, `worst_row_index`, `worst_col_index`,
    /// `worst_row_name`, `worst_col_name` (`worst_col_index` is a flat column;
    /// its name carries the element, `x[2]`). The two ranges are the
    /// single-number "is this model badly scaled?" answer; the indices and
    /// names say which row and column attain them.
    ///
    /// The names are resolved here rather than by the caller because the
    /// indices are positions in *this* `ModelRepr`, and a Python `Model`'s
    /// constraint list does not index the same way once blocks are
    /// flattened -- handing back a raw index would invite a caller to name
    /// the wrong row.
    ///
    /// `ScalingPass` has computed these since it was written, but the pass
    /// is off by default and its delta had nowhere to go, so no caller ever
    /// saw them. This accessor is the cheap read-only route for the
    /// once-per-solve model-health check, which wants the numbers and not
    /// the scale factors.
    ///
    /// `rows_over_budget` (#1686) counts rows whose polynomial expansion
    /// exceeded `compute_equilibration`'s operation-count budget and were
    /// skipped like non-polynomial rows; the ranges cover the others.
    fn scaling_diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        use discopt_core::presolve::scaling::compute_equilibration;
        let (_factors, stats) = compute_equilibration(&self.inner);
        let dict = PyDict::new(py);
        dict.set_item("linear_rows_sampled", stats.linear_rows_sampled)?;
        dict.set_item("worst_row_dynamic_range", stats.worst_row_dynamic_range)?;
        dict.set_item("worst_col_dynamic_range", stats.worst_col_dynamic_range)?;
        dict.set_item("worst_row_index", stats.worst_row_index)?;
        dict.set_item("worst_col_index", stats.worst_col_index)?;
        // #1686: rows the deterministic expansion budget declined to examine.
        dict.set_item("rows_over_budget", stats.rows_over_budget)?;
        let row_name = stats
            .worst_row_index
            .and_then(|i| self.inner.constraints.get(i))
            .and_then(|c| c.name.clone());
        // `worst_col_index` is a flat column: name the element, `x[1, 2]`,
        // so a vector variable's offending entry is identifiable.
        let col_name = stats.worst_col_index.and_then(|j| {
            let v = self
                .inner
                .variables
                .iter()
                .find(|v| v.offset <= j && j < v.offset + v.size)?;
            if v.shape.is_empty() {
                return Some(v.name.clone());
            }
            let mut rem = j - v.offset;
            let mut idx = vec![0usize; v.shape.len()];
            for (k, &d) in v.shape.iter().enumerate().rev() {
                idx[k] = rem % d.max(1);
                rem /= d.max(1);
            }
            let parts: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
            Some(format!("{}[{}]", v.name, parts.join(", ")))
        });
        dict.set_item("worst_row_name", row_name)?;
        dict.set_item("worst_col_name", col_name)?;
        Ok(dict.into())
    }

    /// Eliminate continuous scalar variables uniquely determined by a
    /// singleton equality constraint (M10 of #51).
    ///
    /// Returns a new `PyModelRepr` plus a stats dict with keys
    /// `variables_fixed`, `constraints_removed`, `candidates_examined`.
    fn eliminate_variables(&self, py: Python<'_>) -> PyResult<(PyModelRepr, PyObject)> {
        use discopt_core::presolve::eliminate::eliminate_variables;
        let (new_model, stats) = eliminate_variables(&self.inner);
        let dict = PyDict::new(py);
        dict.set_item("variables_fixed", stats.variables_fixed)?;
        dict.set_item("constraints_removed", stats.constraints_removed)?;
        dict.set_item("candidates_examined", stats.candidates_examined)?;
        Ok((
            PyModelRepr {
                n_builder_constraints: 0,
                inner: new_model,
                complementarities: Vec::new(),
                initial_point: Vec::new(),
                suffixes: Vec::new(),
                array_row_cache: Default::default(),
            },
            dict.into(),
        ))
    }

    /// Reformulate polynomial monomials of degree > 2 into bilinear
    /// auxiliary products (M4 of #51), and derive McCormick-style aux
    /// variable bounds from forward-interval propagation (M5).
    ///
    /// Returns a new `PyModelRepr` plus a stats dict with keys
    /// `constraints_rewritten`, `constraints_skipped`,
    /// `aux_variables_introduced`, `aux_constraints_introduced`,
    /// `aux_bounds_derived`.
    fn reformulate_polynomial(&self, py: Python<'_>) -> PyResult<(PyModelRepr, PyObject)> {
        use discopt_core::presolve::polynomial::reformulate_polynomial;
        let (new_model, stats) = reformulate_polynomial(&self.inner);
        let dict = PyDict::new(py);
        dict.set_item("constraints_rewritten", stats.constraints_rewritten)?;
        dict.set_item("constraints_skipped", stats.constraints_skipped)?;
        dict.set_item("aux_variables_introduced", stats.aux_variables_introduced)?;
        dict.set_item(
            "aux_constraints_introduced",
            stats.aux_constraints_introduced,
        )?;
        dict.set_item("aux_bounds_derived", stats.aux_bounds_derived)?;
        Ok((
            PyModelRepr {
                n_builder_constraints: 0,
                inner: new_model,
                complementarities: Vec::new(),
                initial_point: Vec::new(),
                suffixes: Vec::new(),
                array_row_cache: Default::default(),
            },
            dict.into(),
        ))
    }

    /// Run FBBT with an optional incumbent cutoff bound.
    ///
    /// When `incumbent_bound` is provided, an additional synthetic constraint
    /// is injected: `objective <= bound` (minimize) or `objective >= bound`
    /// (maximize), allowing tighter bounds without LP solves.
    ///
    /// Returns (lower_bounds, upper_bounds) as numpy arrays, one element per
    /// variable block.
    #[pyo3(signature = (max_iter, tol, incumbent_bound=None, time_limit_ms=None))]
    fn fbbt_with_cutoff(
        &self,
        py: Python<'_>,
        max_iter: usize,
        tol: f64,
        incumbent_bound: Option<f64>,
        time_limit_ms: Option<u64>,
    ) -> PyResult<(PyObject, PyObject)> {
        use discopt_core::presolve::fbbt::fbbt_with_cutoff_until;
        let deadline = match time_limit_ms {
            Some(ms) if ms > 0 => {
                Some(discopt_core::clock::Instant::now() + std::time::Duration::from_millis(ms))
            }
            _ => None,
        };
        let bounds = fbbt_with_cutoff_until(&self.inner, max_iter, tol, incumbent_bound, deadline);
        let lbs: Vec<f64> = bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<f64> = bounds.iter().map(|b| b.hi).collect();
        let lb_arr = numpy::PyArray1::from_vec(py, lbs);
        let ub_arr = numpy::PyArray1::from_vec(py, ubs);
        Ok((lb_arr.into_any().unbind(), ub_arr.into_any().unbind()))
    }

    /// Classify AMP nonlinear product terms using the Rust expression arena.
    fn classify_nonlinear_terms(&self, py: Python<'_>) -> PyResult<PyObject> {
        let terms = discopt_core::term_classifier::classify_nonlinear_terms(&self.inner);
        let dict = PyDict::new(py);

        dict.set_item("bilinear", terms.bilinear)?;
        dict.set_item("trilinear", terms.trilinear)?;
        dict.set_item("multilinear", terms.multilinear)?;
        dict.set_item("monomial", terms.monomial)?;
        dict.set_item("general_nl_count", terms.general_nl_count)?;
        dict.set_item("partition_candidates", terms.partition_candidates)?;

        let incidence = PyDict::new(py);
        for (var_idx, term_ids) in terms.term_incidence {
            let ids: Vec<usize> = term_ids.into_iter().collect();
            incidence.set_item(var_idx, ids)?;
        }
        dict.set_item("term_incidence", incidence)?;

        Ok(dict.into())
    }

    /// Detect candidate variable permutation orbits (item D4 of issue #51).
    ///
    /// Returns a list of dicts, each `{"vars": [int, ...]}` listing
    /// variable-block indices that are exchangeable under the model's
    /// constraint and objective structure. Sound for fully-linear
    /// models; reported as candidates for nonlinear models.
    ///
    /// Returns an empty list if the objective or any constraint is
    /// not expressible as a polynomial (the kernel abstains rather
    /// than risk an unsound orbit emission).
    fn detect_symmetries(&self, py: Python<'_>) -> PyResult<PyObject> {
        use discopt_core::presolve::detect_symmetries;
        let (orbits, stats) = detect_symmetries(&self.inner);
        let result = PyDict::new(py);
        let orbit_list = pyo3::types::PyList::empty(py);
        for orb in &orbits {
            let d = PyDict::new(py);
            d.set_item("vars", orb.vars.clone())?;
            orbit_list.append(d)?;
        }
        result.set_item("orbits", orbit_list)?;
        result.set_item("variables_examined", stats.variables_examined)?;
        result.set_item("orbits_found", stats.orbits_found)?;
        result.set_item("total_orbit_members", stats.total_orbit_members)?;
        Ok(result.into_any().unbind())
    }

    /// Run persistent in-tree FBBT at a B&B node (item B3 of issue #51).
    ///
    /// `node_lb` / `node_ub` override the model's declared variable
    /// bounds with the node's branched-on bounds. They are PER SCALAR
    /// variable (length `n_vars`, the flat B&B node box), not per block
    /// (#1513): an array block's elements are propagated individually through a
    /// per-scalar view of the model, so `x[i]` reads and tightens element `i`.
    /// For a model whose blocks are all scalars the two layouts coincide and
    /// the kernel is exactly the per-block one. A box of any other length, or a
    /// repr whose variable layout is not contiguous, raises `ValueError`.
    /// The pass is gated by
    /// `depth_stride`: it runs only when `node_depth % depth_stride == 0`,
    /// or skips and echoes the input bounds back unchanged. Setting
    /// `depth_stride = 0` disables the pass entirely.
    ///
    /// When `probing = True`, a P3 branch-and-reduce probing pass runs after
    /// FBBT: it tentatively fixes each discrete variable at a bound, re-runs
    /// cutoff-aware FBBT, and contracts the domain on any proven-infeasible
    /// fixing (binaries forced, integer endpoints peeled). At most
    /// `probe_max_vars` discrete variables are probed per node. Sound —
    /// contracts only on proven infeasibility, never loosens.
    ///
    /// Returns a dict with keys:
    /// - `lb`, `ub`: numpy arrays of post-tightening per-variable bounds.
    /// - `bounds_tightened`: int — number of half-bounds that tightened.
    /// - `subtol_repaired`: int — sub-`FEAS_TOL` bound crossings repaired (#907).
    /// - `infeasible`: bool — `True` if the kernel detected emptiness.
    /// - `ran`: bool — `True` if the schedule actually fired at this depth.
    /// - `array_rows`: str or None — how array-valued rows were seen (#1568):
    ///   `"expanded"`, `"partial: <first refusal>"`, `"declined: <why>"`, or
    ///   `None` for a scalar layout or with the expansion off.
    /// - `array_rows_added`: int — scalar rows that replaced array-structured
    ///   constraints at this call (0 when off, declined or skipped).
    /// - `array_rows_on_hull`: int — array-structured constraints left in their
    ///   proxy (hull) form at this call.
    ///
    /// `expand_array_rows` turns the #1568 elementwise row expansion on or off
    /// for this call; `None` (the default) reads `DISCOPT_IN_TREE_ARRAY_ROWS`
    /// (default ON; `=0` opts out). The expanded view is built once per repr and cached.
    #[pyo3(signature = (
        node_lb,
        node_ub,
        node_depth=0,
        depth_stride=4,
        max_iter=8,
        tol=1e-6,
        incumbent=None,
        probing=false,
        probe_max_vars=32,
        expand_array_rows=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn in_tree_presolve(
        &self,
        py: Python<'_>,
        node_lb: Vec<f64>,
        node_ub: Vec<f64>,
        node_depth: usize,
        depth_stride: u32,
        max_iter: usize,
        tol: f64,
        incumbent: Option<f64>,
        probing: bool,
        probe_max_vars: usize,
        expand_array_rows: Option<bool>,
    ) -> PyResult<PyObject> {
        use discopt_core::bnb::{
            run_in_tree_presolve_scalar_cached, ArrayRowsOutcome, InTreePresolveOptions,
        };
        let opts = InTreePresolveOptions {
            depth_stride,
            max_iter,
            tol,
            probing,
            probe_max_vars,
            expand_array_rows,
        };
        // #1513: per-SCALAR box (length `n_vars`), the B&B node box as-is. A
        // wrong length or an unscalarizable repr is a loud ValueError.
        // #1568: the expanded array-row view is built once per repr and reused
        // at every node (the cache rebuilds if the structure ever differs).
        let delta = run_in_tree_presolve_scalar_cached(
            &self.inner,
            &self.array_row_cache,
            &node_lb,
            &node_ub,
            node_depth,
            incumbent,
            &opts,
        )
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("in_tree_presolve: {e}")))?;
        let out = PyDict::new(py);
        out.set_item(
            "lb",
            numpy::PyArray1::from_vec(py, delta.lb).into_any().unbind(),
        )?;
        out.set_item(
            "ub",
            numpy::PyArray1::from_vec(py, delta.ub).into_any().unbind(),
        )?;
        out.set_item("bounds_tightened", delta.bounds_tightened)?;
        out.set_item("infeasible", delta.infeasible)?;
        // #907: surfaced, not absorbed — a rising count is a numerical smell,
        // and each of these events could previously have fathomed a live node.
        out.set_item("subtol_repaired", delta.subtol_repaired)?;
        out.set_item("ran", delta.ran)?;
        // #1568: "expanded" / "partial: <first refusal>" / "declined: <why>" /
        // None (scalar layout or expansion off), so a row left in proxy form or
        // a decline back to the proxy view is counted, not silent.
        let array_rows: Option<String> = match &delta.array_rows {
            None => None,
            Some(ArrayRowsOutcome::Expanded) => Some("expanded".to_string()),
            Some(ArrayRowsOutcome::Partial(why)) => Some(format!("partial: {why}")),
            Some(ArrayRowsOutcome::Declined(why)) => Some(format!("declined: {why}")),
        };
        out.set_item("array_rows", array_rows)?;
        out.set_item("array_rows_added", delta.array_rows_added)?;
        out.set_item("array_rows_on_hull", delta.array_rows_on_hull)?;
        Ok(out.into_any().unbind())
    }

    /// Run the presolve orchestrator (item A1 of issue #53) to a fixed
    /// point and return the tightened model plus a structured stats dict.
    ///
    /// `passes`, when given, is a list of pass identifiers controlling
    /// which kernels run and in what order. Recognised identifiers:
    /// `"eliminate"`, `"aggregate"`, `"redundancy"`,
    /// `"polynomial_reform"`, `"simplify"`, `"implied_bounds"`,
    /// `"fbbt"`, `"fbbt_fixed_point"`, `"probing"`, `"scaling"`,
    /// `"cliques"`, `"reduced_cost_fixing"`.
    ///
    /// `reduced_cost_info`, when given, is a dict with keys
    /// `lp_value: float`, `cutoff: float`, `reduced_costs: list[float]`
    /// (one per variable block) and `reduced_cost_errors: list[float]`
    /// (same length; an absolute error bound on each reduced cost —
    /// `gamma(nnz_j + 2) * S_j` where `S_j = |c_j| + sum_i |a_ij y_i|`, #1409).
    /// All four keys are required; a missing one raises. Required for the
    /// `"reduced_cost_fixing"` pass to do anything; otherwise that pass
    /// is a no-op.
    /// Default order matches the historical
    /// `_relax/presolve_pipeline.py:run_root_presolve` behaviour:
    /// `["eliminate", "simplify", "fbbt", "probing"]`. Polynomial
    /// reformulation is opt-in (it changes variable indexing).
    ///
    /// `max_iterations` caps the number of full sweeps over the pass
    /// list. `time_limit_ms` and `work_unit_budget` cap wall time and
    /// pass-defined work units; 0 disables a budget.
    ///
    /// Returns `(new_repr, stats)` where `stats` carries:
    /// - `terminated_by`: one of `"NoProgress"`, `"IterationCap"`,
    ///   `"TimeBudget"`, `"WorkBudget"`, `"Infeasible"`.
    /// - `iterations`: number of full sweeps run.
    /// - `bounds_lo`, `bounds_hi`: numpy arrays of final tightened
    ///   per-block variable bounds.
    /// - `deltas`: list of per-pass dicts (chronological).
    #[pyo3(signature = (
        passes=None,
        max_iterations=16,
        time_limit_ms=0,
        work_unit_budget=0,
        fbbt_max_iter=20,
        fbbt_tol=1e-8,
        reduced_cost_info=None,
    ))]
    fn presolve(
        &self,
        py: Python<'_>,
        passes: Option<Vec<String>>,
        max_iterations: u32,
        time_limit_ms: u64,
        work_unit_budget: u64,
        fbbt_max_iter: usize,
        fbbt_tol: f64,
        reduced_cost_info: Option<Bound<'_, PyDict>>,
    ) -> PyResult<(PyModelRepr, PyObject)> {
        use discopt_core::presolve::{
            run_orchestrator, OrchestratorOptions, PresolvePass, ReducedCostInfo,
        };

        // Parse the optional reduced-cost-fixing info dict once, up
        // front, so that every "reduced_cost_fixing" pass instance
        // shares the same input.
        let rc_info: Option<ReducedCostInfo> = match reduced_cost_info {
            Some(d) => {
                let lp_value: f64 = d
                    .get_item("lp_value")?
                    .ok_or_else(|| {
                        pyo3::exceptions::PyKeyError::new_err(
                            "reduced_cost_info missing 'lp_value'",
                        )
                    })?
                    .extract()?;
                let cutoff: f64 = d
                    .get_item("cutoff")?
                    .ok_or_else(|| {
                        pyo3::exceptions::PyKeyError::new_err("reduced_cost_info missing 'cutoff'")
                    })?
                    .extract()?;
                let reduced_costs: Vec<f64> = d
                    .get_item("reduced_costs")?
                    .ok_or_else(|| {
                        pyo3::exceptions::PyKeyError::new_err(
                            "reduced_cost_info missing 'reduced_costs'",
                        )
                    })?
                    .extract()?;
                // #1409: the error bound is a required input, not an optional extra.
                // `c̄_j = c_j − A_jᵀy` is a cancelling difference, so dividing the gap
                // by an over-stated `|c̄_j|` can write a bound that excludes an
                // improving point. Only the producer of `c̄_j` can bound it, so refuse
                // at the boundary with the formula rather than assume exactness.
                let reduced_cost_errors: Vec<f64> = d
                    .get_item("reduced_cost_errors")?
                    .ok_or_else(|| {
                        pyo3::exceptions::PyKeyError::new_err(
                            "reduced_cost_info missing 'reduced_cost_errors': an absolute \
                             error bound per reduced cost is required (#1409). The reduced \
                             cost c_j - A_j^T y is a cancelling difference whose round-off \
                             is governed by S_j = |c_j| + sum_i |a_ij y_i|, not by |c_j-bar|; \
                             supply gamma(nnz_j + 2) * S_j with gamma(k) = k*eps/(1 - k*eps) \
                             and eps = 2**-52. Pass zeros only for exact literal reduced \
                             costs.",
                        )
                    })?
                    .extract()?;
                if reduced_cost_errors.len() != reduced_costs.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "reduced_cost_info: 'reduced_cost_errors' has length {} but \
                         'reduced_costs' has length {}; one error bound per reduced cost \
                         is required (#1409)",
                        reduced_cost_errors.len(),
                        reduced_costs.len()
                    )));
                }
                Some(ReducedCostInfo {
                    lp_value,
                    cutoff,
                    reduced_costs,
                    reduced_cost_errors,
                })
            }
            None => None,
        };

        let pass_names: Vec<String> = passes.unwrap_or_else(|| {
            vec![
                "eliminate".to_string(),
                "factorable_elim".to_string(),
                "simplify".to_string(),
                "coefficient_strengthening".to_string(),
                "fbbt".to_string(),
                "probing".to_string(),
            ]
        });

        let build =
            |name: &str| build_presolve_pass(name, fbbt_max_iter, fbbt_tol, rc_info.clone());
        // Unknown names are refused here, with the GIL held; the passes are then
        // built again and run below with it released (#2507).
        if let Some(other) = pass_names.iter().find(|n| build(n.as_str()).is_none()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown presolve pass: {}",
                other
            )));
        }
        let inner = self.inner.clone();
        // #2507: presolve is pure Rust over an owned copy of the model, and probing
        // can run for the whole presolve budget on a large model. Holding the GIL
        // for that long stops every other Python thread (the heuristic threads
        // started before it), so it is released for the run.
        let result = py.allow_threads(move || {
            let pass_objs: Vec<Box<dyn PresolvePass>> = pass_names
                .iter()
                .map(|n| build(n.as_str()).expect("presolve pass name checked above"))
                .collect();
            let opts = OrchestratorOptions {
                max_iterations,
                time_limit_ms,
                work_unit_budget,
                pass_order: pass_objs,
            };
            run_orchestrator(inner, opts)
        });

        // Build stats dict.
        let stats = PyDict::new(py);
        stats.set_item("terminated_by", format!("{:?}", result.terminated_by))?;
        stats.set_item(
            "subtol_crossings_repaired",
            result.subtol_crossings_repaired,
        )?;
        stats.set_item("iterations", result.iterations)?;
        let lbs: Vec<f64> = result.bounds.iter().map(|b| b.lo).collect();
        let ubs: Vec<f64> = result.bounds.iter().map(|b| b.hi).collect();
        let lb_arr = numpy::PyArray1::from_vec(py, lbs);
        let ub_arr = numpy::PyArray1::from_vec(py, ubs);
        stats.set_item("bounds_lo", lb_arr.into_any().unbind())?;
        stats.set_item("bounds_hi", ub_arr.into_any().unbind())?;

        let deltas_list = pyo3::types::PyList::empty(py);
        for d in &result.deltas {
            let dd = PyDict::new(py);
            dd.set_item("pass_name", d.pass_name)?;
            dd.set_item("pass_iter", d.pass_iter)?;
            dd.set_item("bounds_tightened", d.bounds_tightened)?;
            dd.set_item("aux_vars_introduced", d.aux_vars_introduced)?;
            dd.set_item("aux_constraints_introduced", d.aux_constraints_introduced)?;
            dd.set_item("constraints_removed", d.constraints_removed.clone())?;
            dd.set_item("constraints_rewritten", d.constraints_rewritten.clone())?;
            dd.set_item("vars_fixed", d.vars_fixed.clone())?;
            let aggs = pyo3::types::PyList::empty(py);
            for a in &d.vars_aggregated {
                let ad = PyDict::new(py);
                ad.set_item("target", a.target)?;
                ad.set_item("sources", a.sources.clone())?;
                ad.set_item("coeffs", a.coeffs.clone())?;
                ad.set_item("constant", a.constant)?;
                aggs.append(ad)?;
            }
            dd.set_item("vars_aggregated", aggs)?;
            if let Some(rs) = &d.row_scales {
                dd.set_item("row_scales", rs.clone())?;
            }
            if let Some(cs) = &d.col_scales {
                dd.set_item("col_scales", cs.clone())?;
            }
            if let Some(r) = d.worst_row_dynamic_range {
                dd.set_item("worst_row_dynamic_range", r)?;
            }
            if let Some(c) = d.worst_col_dynamic_range {
                dd.set_item("worst_col_dynamic_range", c)?;
            }
            if !d.structure.cliques.is_empty() {
                let edges: Vec<(usize, usize)> = d.structure.cliques.clone();
                dd.set_item("cliques", edges)?;
            }
            if !d.structure.convex_constraints.is_empty() {
                dd.set_item("convex_constraints", d.structure.convex_constraints.clone())?;
            }
            // #1053: rows proved redundant but NOT removed (a BoundsOnly
            // pass cannot remove one). Distinct from `constraints_removed`
            // above, which reports rows that are actually gone.
            if !d.structure.redundant_constraints.is_empty() {
                dd.set_item(
                    "redundant_constraints",
                    d.structure.redundant_constraints.clone(),
                )?;
            }
            dd.set_item("work_units", d.work_units)?;
            dd.set_item("wall_time_ms", d.wall_time_ms)?;
            if let Some(ps) = &d.probe_stats {
                // #2507: what the probing pass did: candidates, probes, useful probes.
                let pd = PyDict::new(py);
                pd.set_item("candidates", ps.candidates)?;
                pd.set_item("probed", ps.probed)?;
                pd.set_item("useful", ps.useful)?;
                pd.set_item("last_useful", ps.last_useful)?;
                pd.set_item("worklist_row_visits", ps.worklist_row_visits)?;
                dd.set_item("probe_stats", pd)?;
            }
            deltas_list.append(dd)?;
        }
        stats.set_item("deltas", deltas_list)?;

        Ok((
            PyModelRepr {
                n_builder_constraints: 0,
                inner: result.model,
                complementarities: Vec::new(),
                initial_point: Vec::new(),
                suffixes: Vec::new(),
                array_row_cache: Default::default(),
            },
            stats.into(),
        ))
    }

    /// Run the batch substitution-graph aggregator (issue #844, P2(a′)).
    ///
    /// Returns `(reduced_repr, chain)`. `chain` is a [`PySubstitutionChain`]
    /// that owns every intermediate model and knows how to lift a reduced
    /// point back to the original variable space via `chain.postsolve(x)`.
    ///
    /// Refuses (returns the model unchanged, `chain.n_sweeps == 0`, with
    /// `chain.refused` set) when the model carries complementarity relations:
    /// those reference variable indices outside `ModelRepr`, which this pass
    /// renumbers.
    ///
    /// `time_limit` (seconds) bounds the build: a sweep that would start after it
    /// does not run, and the chain so far is returned (an exact reduction too).
    ///
    /// `nonlinear_affine` also eliminates, by an affine map, a column that occurs
    /// inside a nonlinear term, and `bound_fixed` a column whose bounds coincide
    /// (`SubstOptions`). Both are exact; the first widens interval enclosures, so
    /// pass it only for a model that is evaluated, never relaxed: the continuous
    /// NLP of a MINLP with its integers fixed.
    #[pyo3(signature = (max_sweeps=4, time_limit=None, nonlinear_affine=false, bound_fixed=false))]
    fn substitute(
        &self,
        py: Python<'_>,
        max_sweeps: usize,
        time_limit: Option<f64>,
        nonlinear_affine: bool,
        bound_fixed: bool,
    ) -> PyResult<(PyModelRepr, PySubstitutionChain)> {
        use discopt_core::presolve::{substitute_to_fixpoint_with, SubstOptions};

        let opts = SubstOptions {
            nonlinear_affine,
            bound_fixed,
            ..SubstOptions::default()
        };

        if !self.complementarities.is_empty() {
            return Ok((
                PyModelRepr {
                    // Refusal path: the model is returned unchanged, columns and
                    // all, so the starting point is still valid and is kept.
                    // The builder-row boundary does not survive a repr rebuilt
                    // here, so it stays 0 as everywhere off `model_to_repr`.
                    n_builder_constraints: 0,
                    inner: self.inner.clone(),
                    complementarities: self.complementarities.clone(),
                    initial_point: self.initial_point.clone(),
                    suffixes: self.suffixes.clone(),
                    array_row_cache: Default::default(),
                },
                PySubstitutionChain {
                    models: vec![self.inner.clone()],
                    chain: Vec::new(),
                    refused: Some("model carries complementarity relations".to_string()),
                },
            ));
        }

        let deadline = time_limit
            .filter(|t| t.is_finite() && *t >= 0.0)
            .map(|t| discopt_core::clock::Instant::now() + std::time::Duration::from_secs_f64(t));
        let inner = &self.inner;
        let (mut models, chain) =
            py.allow_threads(|| substitute_to_fixpoint_with(inner, max_sweeps, deadline, opts));
        // Postsolve reads only each model's variable table (`postsolve_point`):
        // the intermediates come back slim, and the chain keeps a slim copy of the
        // final model too, so no model is held whole twice (MINLPLib
        // acopf_caseactivsg25k_qcqp peaked at 5.7 GB this way, 3.9 GB unreduced).
        let reduced = models.pop().expect("seeded with the input model");
        models.push(variable_table(&reduced));
        Ok((
            PyModelRepr {
                n_builder_constraints: 0,
                inner: reduced,
                complementarities: Vec::new(),
                initial_point: Vec::new(),
                suffixes: Vec::new(),
                array_row_cache: Default::default(),
            },
            PySubstitutionChain {
                models,
                chain,
                refused: None,
            },
        ))
    }

    /// Shrink the model (`discopt_core::presolve::shrink`, #2892): bound propagation,
    /// implied and parallel rows, substitution and integer probing, to a fixed point.
    ///
    /// Returns `(reduced_repr, chain, stats)`, `chain` as in :meth:`substitute` and
    /// `stats` a dict of counts plus `infeasible`. Refuses like :meth:`substitute`.
    /// `probe=False` skips the probing.
    #[pyo3(signature = (time_limit=None, probe=true))]
    fn shrink(
        &self,
        py: Python<'_>,
        time_limit: Option<f64>,
        probe: bool,
    ) -> PyResult<(PyModelRepr, PySubstitutionChain, PyObject)> {
        use discopt_core::presolve::{shrink_model, ShrinkOptions, ShrinkStats};

        let (reduced, chain, st) = if self.complementarities.is_empty() {
            let mut opts = ShrinkOptions {
                deadline: time_limit.filter(|t| t.is_finite() && *t >= 0.0).map(|t| {
                    discopt_core::clock::Instant::now() + std::time::Duration::from_secs_f64(t)
                }),
                ..ShrinkOptions::default()
            };
            if !probe {
                opts.max_probe_rounds = 0;
            }
            let inner = &self.inner;
            let (mut models, chain, st) = py.allow_threads(|| shrink_model(inner, opts));
            let reduced = models.pop().expect("the result is the last model");
            models.push(variable_table(&reduced));
            let chain = PySubstitutionChain {
                models,
                chain,
                refused: None,
            };
            (reduced, chain, st)
        } else {
            let chain = PySubstitutionChain {
                models: vec![variable_table(&self.inner)],
                chain: Vec::new(),
                refused: Some("model carries complementarity relations".to_string()),
            };
            (self.inner.clone(), chain, ShrinkStats::default())
        };
        let d = PyDict::new(py);
        d.set_item("rounds", st.rounds)?;
        d.set_item("rows_implied", st.rows_implied)?;
        d.set_item("rows_parallel", st.rows_parallel)?;
        d.set_item("equalities_merged", st.equalities_merged)?;
        d.set_item("probed", st.probed)?;
        d.set_item("probe_fixed", st.probe_fixed)?;
        d.set_item("probe_equivalences", st.probe_equivalences)?;
        d.set_item("infeasible", st.infeasible)?;
        let repr = PyModelRepr {
            n_builder_constraints: 0,
            inner: reduced,
            complementarities: self.complementarities.clone(),
            initial_point: Vec::new(),
            suffixes: Vec::new(),
            array_row_cache: Default::default(),
        };
        Ok((repr, chain, d.into_any().unbind()))
    }

    /// Evaluate the objective and the maximum constraint/bound violation of a
    /// flat scalar point against **this** model. Used to feasibility-verify a
    /// postsolved incumbent against the pristine model.
    ///
    /// Returns `(objective, max_constraint_violation, max_bound_violation)`.
    fn evaluate_point(&self, x: Vec<f64>) -> PyResult<(f64, f64, f64)> {
        use discopt_core::expr::ConstraintSense;
        if x.len() != self.inner.n_vars {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "point has {} entries, model has {} scalar vars",
                x.len(),
                self.inner.n_vars
            )));
        }
        let obj = self.inner.evaluate_objective(&x);
        let mut max_con = 0.0f64;
        for c in &self.inner.constraints {
            let v = self.inner.evaluate_expr(c.body, &x);
            let viol = match c.sense {
                ConstraintSense::Eq => (v - c.rhs).abs(),
                ConstraintSense::Le => (v - c.rhs).max(0.0),
                ConstraintSense::Ge => (c.rhs - v).max(0.0),
            };
            if viol.is_nan() {
                return Ok((obj, f64::NAN, f64::NAN));
            }
            max_con = max_con.max(viol);
        }
        let mut max_bnd = 0.0f64;
        for v in &self.inner.variables {
            for k in 0..v.size {
                let xi = x[v.offset + k];
                let lo = *v.lb.get(k).unwrap_or(&f64::NEG_INFINITY);
                let hi = *v.ub.get(k).unwrap_or(&f64::INFINITY);
                max_bnd = max_bnd.max((lo - xi).max(0.0)).max((xi - hi).max(0.0));
            }
        }
        Ok((obj, max_con, max_bnd))
    }
}

/// `model`'s variable table alone, all that a postsolve reads of it.
fn variable_table(model: &ModelRepr) -> ModelRepr {
    ModelRepr {
        arena: discopt_core::expr::ExprArena::new(),
        objective: discopt_core::expr::ExprId(0),
        objective_sense: model.objective_sense,
        constraints: Vec::new(),
        variables: model.variables.clone(),
        n_vars: model.n_vars,
    }
}

/// The rows of a model near its poles, judged together
/// (`discopt_core::bnb::point_check::PointCheck::undecided`).
#[pyclass(name = "PoleCheck")]
pub struct PyPoleCheck {
    /// With one variable per scalar and one constraint per row.
    model: ModelRepr,
}

#[pymethods]
impl PyPoleCheck {
    /// The check of `repr`, or `None` if no value in it can be infinite. Raises `ValueError`
    /// naming what the check cannot evaluate.
    #[staticmethod]
    fn of(repr: &PyModelRepr) -> PyResult<Option<Self>> {
        use discopt_core::bnb::{in_tree_presolve::one_per_scalar, point_check};
        if !point_check::has_pole(&repr.inner) {
            return Ok(None);
        }
        let refused = pyo3::exceptions::PyValueError::new_err;
        let model = match one_per_scalar(&repr.inner) {
            Some(expanded) => expanded.map_err(refused)?,
            None => repr.inner.clone(),
        };
        point_check::PointCheck::new(&model).map_err(refused)?;
        Ok(Some(PyPoleCheck { model }))
    }

    /// The number of rows, and of scalar variables.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.model.constraints.len(), self.model.n_vars)
    }

    /// Why the rows that each hold at `x` within the tolerance say nothing together, or `None`:
    /// what some are missed by decides the value of another one near a pole. Only the rows that
    /// have `True` in `on` count, or all without it.
    #[pyo3(signature = (x, lb, ub, on=None))]
    fn undecided(
        &self,
        x: numpy::PyReadonlyArray1<'_, f64>,
        lb: numpy::PyReadonlyArray1<'_, f64>,
        ub: numpy::PyReadonlyArray1<'_, f64>,
        on: Option<numpy::PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Option<String>> {
        let (x, lb, ub) = (x.as_slice()?, lb.as_slice()?, ub.as_slice()?);
        let n = self.model.n_vars;
        if [x.len(), lb.len(), ub.len()] != [n; 3] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a point and bounds of {n} columns are wanted"
            )));
        }
        let on = on.as_ref().map(|on| on.as_slice()).transpose()?;
        let rows = self.model.constraints.len();
        if on.is_some_and(|on| on.len() != rows) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a flag for each of {rows} rows is wanted"
            )));
        }
        let mut check = discopt_core::bnb::point_check::PointCheck::new(&self.model)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(check.undecided(x, lb, ub, on))
    }
}

/// Postsolve payload for [`PyModelRepr::substitute`].
///
/// Owns every intermediate model produced by the substitution sweeps so that a
/// reduced-space point can be lifted back to the original variable space
/// without the caller having to keep them alive or re-derive the mapping.
#[pyclass(name = "SubstitutionChain")]
pub struct PySubstitutionChain {
    models: Vec<ModelRepr>,
    chain: Vec<discopt_core::presolve::SubstitutionStats>,
    refused: Option<String>,
}

#[pymethods]
impl PySubstitutionChain {
    /// Number of substitution sweeps applied.
    #[getter]
    fn n_sweeps(&self) -> usize {
        self.chain.len()
    }

    /// Why the pass declined to run at all, if it did.
    #[getter]
    fn refused(&self) -> Option<String> {
        self.refused.clone()
    }

    /// Total variable blocks eliminated across all sweeps.
    #[getter]
    fn variables_eliminated(&self) -> usize {
        self.chain.iter().map(|s| s.variables_eliminated).sum()
    }

    /// Per-sweep counter dicts, oldest first.
    fn sweep_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let out = pyo3::types::PyList::empty(py);
        for st in &self.chain {
            let d = PyDict::new(py);
            d.set_item("variables_eliminated", st.variables_eliminated)?;
            d.set_item("equalities_dropped", st.equalities_dropped)?;
            d.set_item("candidate_rows", st.candidate_rows)?;
            d.set_item("cycles_rejected", st.cycles_rejected)?;
            d.set_item("pivots_rejected", st.pivots_rejected)?;
            d.set_item("growth_rejected", st.growth_rejected)?;
            d.set_item("ineligible_rejected", st.ineligible_rejected)?;
            d.set_item("residuals_dropped", st.residuals_dropped)?;
            d.set_item("rows_cancelled", st.rows_cancelled)?;
            d.set_item("infeasible_detected", st.infeasible_detected)?;
            d.set_item("aborted", st.aborted.clone())?;
            out.append(d)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Definition records for sweep `i`, as
    /// `{"eliminated_block", "kind", ...}` dicts.
    fn records(&self, py: Python<'_>, sweep: usize) -> PyResult<PyObject> {
        let st = self
            .chain
            .get(sweep)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err(format!("no sweep {sweep}")))?;
        let out = pyo3::types::PyList::empty(py);
        for r in &st.records {
            let rd = PyDict::new(py);
            rd.set_item("eliminated_block", r.eliminated_block)?;
            match r.def {
                discopt_core::presolve::SubstDef::Fixed(v) => {
                    rd.set_item("kind", "fixed")?;
                    rd.set_item("value", v)?;
                }
                discopt_core::presolve::SubstDef::Affine {
                    source_block,
                    coeff,
                    offset,
                } => {
                    rd.set_item("kind", "affine")?;
                    rd.set_item("source_block", source_block)?;
                    rd.set_item("coeff", coeff)?;
                    rd.set_item("offset", offset)?;
                }
                discopt_core::presolve::SubstDef::Linear { ref terms, offset } => {
                    rd.set_item("kind", "linear")?;
                    rd.set_item("terms", terms.clone())?;
                    rd.set_item("offset", offset)?;
                }
            }
            out.append(rd)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Lift a reduced-space flat point back to the original variable space.
    ///
    /// Raises `ValueError` when the point cannot be inverted — a solution that
    /// cannot be recovered must be discarded, never reported.
    fn postsolve(&self, x: Vec<f64>) -> PyResult<Vec<f64>> {
        discopt_core::presolve::postsolve_chain(&self.models, &self.chain, &x)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

// ─────────────────────────────────────────────────────────────
// model_to_repr: Convert Python Model -> Rust ModelRepr
// ─────────────────────────────────────────────────────────────

/// Rows `model_to_repr` converts between two polls of the solve's set-up clock.
const SETUP_POLL_ROWS: usize = 4096;

/// Convert a Python Model object to a Rust ModelRepr.
///
/// When `builder` is provided, starts from the builder's pre-populated arena
/// (fast-API constraints) and merges in any expression-based constraints.
#[pyfunction]
#[pyo3(signature = (model, builder=None))]
pub fn model_to_repr(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    builder: Option<&mut PyModelBuilder>,
) -> PyResult<PyModelRepr> {
    // Determine whether we're in hybrid mode (builder provided) or pure-expression mode.
    // Clone (not take) from builder so it can be reused across multiple calls.
    let (
        mut arena,
        mut variables,
        mut constraints,
        builder_objective,
        builder_sense,
        n_vars_init,
        builder_var_expr_ids,
    ) = if let Some(b) = builder {
        let a = b.inner.arena.clone();
        let v = b.inner.variables.clone();
        let c = b.inner.constraints.clone();
        // Remember where the builder's rows end: they lead `constraints`, and the
        // expression rows are appended after. `write_nl` reorders on this
        // boundary so its output matches the Python writers'.
        let obj = b.inner.objective;
        let sense = b.inner.objective_sense;
        let nv = b.inner.n_vars;
        let ve = b.inner.var_expr_ids.clone();
        (a, v, c, obj, Some(sense), nv, ve)
    } else {
        (
            ExprArena::new(),
            Vec::new(),
            Vec::new(),
            None,
            None,
            0usize,
            Vec::new(),
        )
    };

    // Where the builder's rows end. They lead `constraints`; the expression rows
    // are appended below. `write_nl` reorders on this boundary so the Rust
    // writer's row order matches every Python writer's (expression rows first,
    // builder rows after) -- row order is how a solver's `.sol` duals map back.
    let n_builder_constraints = constraints.len();

    // Build variable info from model._variables for the expression path.
    let py_vars = model.getattr("_variables")?;
    let py_vars_list: Vec<Bound<'_, PyAny>> = py_vars.extract()?;

    // Map from Python Variable object id -> ExprId.
    let mut var_expr_ids: std::collections::HashMap<isize, ExprId> =
        std::collections::HashMap::new();

    if !builder_var_expr_ids.is_empty() {
        // Builder mode: variables already registered in arena. Map Python objects
        // to the builder's ExprIds using _builder_idx.
        for py_var in &py_vars_list {
            let py_id = py_var.as_ptr() as isize;
            // Try to get _builder_idx — if the variable was registered via the builder
            if let Ok(idx) = py_var.getattr("_builder_idx") {
                if let Ok(bidx) = idx.extract::<usize>() {
                    if bidx < builder_var_expr_ids.len() {
                        var_expr_ids.insert(py_id, builder_var_expr_ids[bidx]);
                    }
                    // Refresh the variable box from the LIVE Python bounds
                    // (correctness issue C-41). The builder records lb/ub once, at
                    // registration — `Model._register_variable`, and for every
                    // pre-existing variable when the builder is lazily created in
                    // `Model._get_builder`. Cloning `b.inner.variables` above
                    // therefore carries a box that is stale the moment any caller
                    // mutates `var.lb` / `var.ub`, which is not misuse: `lb = ub` is
                    // the only fixing route and in-tree code relies on it
                    // (`estimate.py` fixing design variables, and the presolve /
                    // node-reduce / root-reduce passes restoring boxes). Root
                    // presolve then ran FBBT on the stale box and could return a
                    // *certified* `infeasible` for a model whose true answer is
                    // `optimal`.
                    //
                    // The pure-expression arm below has always read the live bounds;
                    // this makes the two arms agree. It also removes an accidental
                    // dependence on `_materialize_builder_linear_rows`, which masked
                    // the defect for any model carrying a linear block by rebuilding
                    // the builder (and so re-reading bounds) as a side effect.
                    //
                    // A length mismatch means the Python variable's shape no longer
                    // matches its registration, which is a real inconsistency rather
                    // than something to paper over, so it is refused loudly.
                    if bidx < variables.len() {
                        let expected = variables[bidx].size;
                        let lb_obj = py_var.getattr("lb")?;
                        let lb = extract_flat_f64(&lb_obj)?;
                        let ub_obj = py_var.getattr("ub")?;
                        let ub = extract_flat_f64(&ub_obj)?;
                        if lb.len() != expected || ub.len() != expected {
                            let name = &variables[bidx].name;
                            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                                "Variable '{name}' was registered with size \
                                     {expected} but its bounds now have lengths \
                                     ({}, {}); a variable's shape must not change \
                                     after it is added to the model.",
                                lb.len(),
                                ub.len()
                            )));
                        }
                        variables[bidx].lb = lb;
                        variables[bidx].ub = ub;
                    }
                }
            }
        }
    } else {
        // Pure-expression mode: build VarInfo and arena nodes from scratch.
        let mut offset = 0usize;
        for py_var in &py_vars_list {
            let name: String = py_var.getattr("name")?.extract()?;
            let shape_tuple: Vec<usize> = py_var.getattr("shape")?.extract()?;
            let size: usize = py_var.getattr("size")?.extract()?;

            let var_type_obj = py_var.getattr("var_type")?;
            let var_type_str: String = var_type_obj.getattr("value")?.extract()?;
            let var_type = match var_type_str.as_str() {
                "continuous" => VarType::Continuous,
                "binary" => VarType::Binary,
                "integer" => VarType::Integer,
                _ => {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                        "Unknown VarType: {var_type_str}"
                    )));
                }
            };

            let lb_obj = py_var.getattr("lb")?;
            let lb = extract_flat_f64(&lb_obj)?;
            let ub_obj = py_var.getattr("ub")?;
            let ub = extract_flat_f64(&ub_obj)?;

            let vi_idx = variables.len();
            variables.push(VarInfo {
                name: name.clone(),
                var_type,
                offset,
                size,
                shape: shape_tuple.clone(),
                lb,
                ub,
            });

            let expr_id = arena.add(ExprNode::Variable {
                name,
                index: vi_idx,
                size,
                shape: shape_tuple,
            });
            let py_id = py_var.as_ptr() as isize;
            var_expr_ids.insert(py_id, expr_id);

            offset += size;
        }
    }

    let n_vars = if n_vars_init > 0 {
        n_vars_init
    } else {
        variables.iter().map(|v| v.size).sum()
    };

    // Register parameters.
    let py_params = model.getattr("_parameters")?;
    let py_params_list: Vec<Bound<'_, PyAny>> = py_params.extract()?;
    let mut param_expr_ids: std::collections::HashMap<isize, ExprId> =
        std::collections::HashMap::new();
    for py_param in &py_params_list {
        let name: String = py_param.getattr("name")?.extract()?;
        let value_obj = py_param.getattr("value")?;
        let value = extract_flat_f64(&value_obj)?;
        let shape: Vec<usize> = py_param.getattr("shape")?.extract()?;

        let expr_id = arena.add(ExprNode::Parameter { name, value, shape });
        let py_id = py_param.as_ptr() as isize;
        param_expr_ids.insert(py_id, expr_id);
    }

    // Phase 4 CSE (hash-consing): intern nodes built by `convert_expr` for the
    // objective and constraints so that structurally-identical subexpressions
    // (repeated products, shared nonlinear terms, common constants) collapse to a
    // single arena node instead of being duplicated per occurrence. Seeded from the
    // variable/parameter/builder nodes already in the arena. Semantic-preserving by
    // construction (see `ExprArena::intern`); disabled before the model leaves this
    // function so downstream passes keep plain append semantics.
    arena.enable_interning();
    // Shared by the objective and every constraint: a subexpression reused across
    // them is converted once.
    let mut memo: ExprMemo<'_> = std::collections::HashMap::new();

    // Determine objective: builder's objective takes priority, fall back to model._objective.
    let py_objective = model.getattr("_objective")?;
    let (objective, objective_sense) = if let Some(obj_id) = builder_objective {
        // Builder has an objective. Check if model also has one (expression-based override).
        if py_objective.is_none() {
            // No Python objective — use builder's
            (obj_id, builder_sense.unwrap_or(ObjectiveSense::Minimize))
        } else {
            // Python objective exists — check if it's a placeholder (from fast API)
            let is_placeholder: bool = py_objective
                .getattr("_is_placeholder")
                .and_then(|v| v.extract())
                .unwrap_or(false);
            if is_placeholder {
                (obj_id, builder_sense.unwrap_or(ObjectiveSense::Minimize))
            } else {
                // Expression-based objective overrides builder
                let py_obj_expr = py_objective.getattr("expression")?;
                let obj = convert_expr(
                    py,
                    &py_obj_expr,
                    &mut arena,
                    &var_expr_ids,
                    &param_expr_ids,
                    &mut memo,
                )?;
                let sense_obj = py_objective.getattr("sense")?;
                let sense_str: String = sense_obj.getattr("value")?.extract()?;
                let os = match sense_str.as_str() {
                    "minimize" => ObjectiveSense::Minimize,
                    "maximize" => ObjectiveSense::Maximize,
                    _ => {
                        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                            "Unknown ObjectiveSense: {sense_str}"
                        )));
                    }
                };
                (obj, os)
            }
        }
    } else {
        // No builder objective — must come from Python model.
        let py_obj_expr = py_objective.getattr("expression")?;
        let obj = convert_expr(
            py,
            &py_obj_expr,
            &mut arena,
            &var_expr_ids,
            &param_expr_ids,
            &mut memo,
        )?;
        let sense_obj = py_objective.getattr("sense")?;
        let sense_str: String = sense_obj.getattr("value")?.extract()?;
        let os = match sense_str.as_str() {
            "minimize" => ObjectiveSense::Minimize,
            "maximize" => ObjectiveSense::Maximize,
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown ObjectiveSense: {sense_str}"
                )));
            }
        };
        (obj, os)
    };

    // Convert expression-based constraints (only standard Constraint objects)
    let py_constraints = model.getattr("_constraints")?;
    let py_constraints_list: Vec<Bound<'_, PyAny>> = py_constraints.extract()?;
    // A million rows take seconds here, so a solve past its time limit has to be able to
    // stop (#2921). Nothing outlives the error: the arena and the rows are local.
    let poll = py.import("discopt._setup_clock")?.getattr("poll")?;
    for (row, py_con) in py_constraints_list.iter().enumerate() {
        if row > 0 && row % SETUP_POLL_ROWS == 0 {
            poll.call1((SETUP_POLL_ROWS,))?;
        }
        let class_name = get_class_name(py_con)?;
        if class_name != "Constraint" {
            continue;
        }
        let body_expr = py_con.getattr("body")?;
        let body = convert_expr(
            py,
            &body_expr,
            &mut arena,
            &var_expr_ids,
            &param_expr_ids,
            &mut memo,
        )?;
        let sense_str: String = py_con.getattr("sense")?.extract()?;
        let sense = match sense_str.as_str() {
            "<=" => ConstraintSense::Le,
            "==" => ConstraintSense::Eq,
            ">=" => ConstraintSense::Ge,
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown constraint sense: {sense_str}"
                )));
            }
        };
        let rhs: f64 = py_con.getattr("rhs")?.extract()?;
        let name: Option<String> = py_con.getattr("name")?.extract()?;
        constraints.push(ConstraintRepr {
            body,
            sense,
            rhs,
            name,
        });
    }
    // Construction complete: drop the intern table so downstream mutating passes
    // (presolve/reformulation) see plain, unshared append semantics.
    arena.disable_interning();

    let inner = ModelRepr {
        arena,
        objective,
        objective_sense,
        constraints,
        variables,
        n_vars,
    };

    Ok(PyModelRepr {
        inner,
        complementarities: Vec::new(),
        n_builder_constraints,
        // Built from a Python Model, not parsed from a `.nl` file: no `x` segment.
        initial_point: Vec::new(),
        suffixes: Vec::new(),
        array_row_cache: Default::default(),
    })
}

// ─────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────

/// Extract a numpy array (any dimension) into a flat Vec<f64>.
fn extract_flat_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    // Try extracting as a numpy array first, then fall back to list/scalar.
    let arr: numpy::PyReadonlyArrayDyn<f64> = obj.extract()?;
    let view = arr.as_array();
    Ok(view.iter().copied().collect())
}

/// Get the Python class name of an object.
fn get_class_name(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    obj.getattr("__class__")?.getattr("__name__")?.extract()
}

/// Converted nodes keyed by Python object identity. Each entry holds a reference to
/// its object, so no address in the map can be freed and reused while it is alive.
type ExprMemo<'py> = std::collections::HashMap<(isize, bool), (Bound<'py, PyAny>, ExprId)>;

fn parse_binop(s: &str) -> PyResult<BinOp> {
    Ok(match s {
        "+" => BinOp::Add,
        "-" => BinOp::Sub,
        "*" => BinOp::Mul,
        "/" => BinOp::Div,
        "**" => BinOp::Pow,
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown BinOp: {s}"
            )))
        }
    })
}

fn parse_math_func(func_str: &str) -> PyResult<MathFunc> {
    Ok(match func_str {
        "exp" => MathFunc::Exp,
        "log" => MathFunc::Log,
        "log2" => MathFunc::Log2,
        "log10" => MathFunc::Log10,
        "sqrt" => MathFunc::Sqrt,
        "sin" => MathFunc::Sin,
        "cos" => MathFunc::Cos,
        "tan" => MathFunc::Tan,
        "atan" => MathFunc::Atan,
        "sinh" => MathFunc::Sinh,
        "cosh" => MathFunc::Cosh,
        "asin" => MathFunc::Asin,
        "acos" => MathFunc::Acos,
        "tanh" => MathFunc::Tanh,
        "abs" => MathFunc::Abs,
        "sign" => MathFunc::Sign,
        "min" => MathFunc::Min,
        "max" => MathFunc::Max,
        "prod" => MathFunc::Prod,
        "norm2" => MathFunc::Norm2,
        "asinh" => MathFunc::Asinh,
        "acosh" => MathFunc::Acosh,
        "atanh" => MathFunc::Atanh,
        "erf" => MathFunc::Erf,
        "log1p" => MathFunc::Log1p,
        "expm1" => MathFunc::Expm1,
        "sigmoid" => MathFunc::Sigmoid,
        "softplus" => MathFunc::Softplus,
        "entropy" => MathFunc::Entropy,
        "centropy" => MathFunc::Centropy,
        "norm1" => MathFunc::Norm1,
        "norminf" => MathFunc::NormInf,
        // General integer-order p-norm "norm{p}" (p != 1, 2, inf).
        other if other.starts_with("norm") => match other["norm".len()..].parse::<u32>() {
            Ok(p) if p >= 1 => MathFunc::NormP(p),
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown MathFunc: {func_str}"
                )));
            }
        },
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown MathFunc: {func_str}"
            )));
        }
    })
}

/// Convert a Python Expression to ExprNode(s) in the arena.
///
/// Iterative post-order walk with an explicit stack, so neither a left-deep chain
/// (#654: qap's objective is 42849 levels) nor a right-deep one (`x + (x + (...))`)
/// recurses on the thread stack — a deep enough chain used to overflow it and kill
/// the interpreter. Children are visited left to right exactly as the recursive
/// build did, so `intern` sees the same sequence and the arena is identical.
///
/// `memo` maps an already-converted Python node to its id. Without it a DAG that
/// reuses a subexpression (single shooting, `e = e + h*(u - e**2)`) was walked once
/// per *path*, exponential in depth; interning made the result right but the walk
/// still visited every path. The memo is shared across the objective and all
/// constraints of one model.
fn convert_expr<'py>(
    _py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    arena: &mut ExprArena,
    var_ids: &std::collections::HashMap<isize, ExprId>,
    param_ids: &std::collections::HashMap<isize, ExprId>,
    memo: &mut ExprMemo<'py>,
) -> PyResult<ExprId> {
    // What to build once a node's `n` children are on the value stack.
    enum Pending {
        Bin(BinOp),
        Un(UnOp),
        Func(MathFunc),
        Index(IndexSpec),
        MatMul,
        Sum(Option<Vec<usize>>),
        SumOver,
    }
    // The flag: whether the node's rank decides what one above it stands for.
    enum Task<'py> {
        Visit(Bound<'py, PyAny>, bool),
        Build(Bound<'py, PyAny>, bool, Pending, usize),
    }

    let mut tasks: Vec<Task<'py>> = vec![Task::Visit(obj.clone(), false)];
    let mut values: Vec<ExprId> = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(node, ranked) => {
                let key = node.as_ptr() as isize;
                if let Some((_, id)) = memo.get(&(key, ranked)) {
                    values.push(*id);
                    continue;
                }
                let class_name = get_class_name(&node)?;
                // Children in left-to-right order; pushed reversed so they pop in order.
                let (pending, children): (Pending, Vec<Bound<'py, PyAny>>) =
                    match class_name.as_str() {
                        "Variable" => {
                            let Some(&id) = var_ids.get(&key) else {
                                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                                    "Variable not found in model",
                                ));
                            };
                            values.push(id);
                            continue;
                        }
                        "Parameter" => {
                            let Some(&id) = param_ids.get(&key) else {
                                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                                    "Parameter not found in model",
                                ));
                            };
                            values.push(id);
                            continue;
                        }
                        "Constant" => {
                            let value_obj = node.getattr("value")?;
                            let data = extract_flat_f64(&value_obj)?;
                            let arr: numpy::PyReadonlyArrayDyn<f64> = value_obj.extract()?;
                            let shape: Vec<usize> = arr.as_array().shape().to_vec();
                            // One element broadcasts as a scalar does, but for the rank: below
                            // an axis sum, a product or an index it stays an array.
                            // `sum([[2.0]] * y, axis=0)` was the sum of all of `y`.
                            let id = if data.len() == 1 && !(ranked && !shape.is_empty()) {
                                arena.intern(ExprNode::Constant(data[0]))
                            } else {
                                arena.intern(ExprNode::ConstantArray(data, shape))
                            };
                            memo.insert((key, ranked), (node, id));
                            values.push(id);
                            continue;
                        }
                        "BinaryOp" => {
                            let op = parse_binop(&node.getattr("op")?.extract::<String>()?)?;
                            let (left, right) = (node.getattr("left")?, node.getattr("right")?);
                            (Pending::Bin(op), vec![left, right])
                        }
                        "UnaryOp" => {
                            let op_str: String = node.getattr("op")?.extract()?;
                            let op = match op_str.as_str() {
                                "neg" => UnOp::Neg,
                                "abs" => UnOp::Abs,
                                _ => {
                                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                                        format!("Unknown UnOp: {op_str}"),
                                    ));
                                }
                            };
                            (Pending::Un(op), vec![node.getattr("operand")?])
                        }
                        "FunctionCall" => {
                            let func_str: String = node.getattr("func_name")?.extract()?;
                            let func = parse_math_func(&func_str)?;
                            let args: Vec<Bound<'py, PyAny>> = node.getattr("args")?.extract()?;
                            (Pending::Func(func), args)
                        }
                        "IndexExpression" => {
                            let base = node.getattr("base")?;
                            let py_index = node.getattr("index")?;
                            // The base's shape is needed to normalize Python's negative
                            // indices (`x[-1]`), which `IndexSpec` cannot represent -- its
                            // scalar arms are `usize`. Without it every negative index
                            // overflowed the extraction and aborted the whole conversion
                            // (#944).
                            let base_shape = python_shape(&base)?;
                            let index_spec = convert_index_spec(&py_index, base_shape.as_deref())?;
                            (Pending::Index(index_spec), vec![base])
                        }
                        "MatMulExpression" => {
                            let (left, right) = (node.getattr("left")?, node.getattr("right")?);
                            (Pending::MatMul, vec![left, right])
                        }
                        "SumExpression" => {
                            let axes = sum_axes(&node.getattr("axis")?)?;
                            (Pending::Sum(axes), vec![node.getattr("operand")?])
                        }
                        "SumOverExpression" => {
                            let terms: Vec<Bound<'py, PyAny>> = node.getattr("terms")?.extract()?;
                            (Pending::SumOver, terms)
                        }
                        other => {
                            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                                "Unknown expression type: {other}"
                            )))
                        }
                    };
                let below = match &pending {
                    Pending::Index(_) | Pending::MatMul => true,
                    Pending::Sum(axes) => axes.is_some(),
                    _ => ranked,
                };
                tasks.push(Task::Build(node, ranked, pending, children.len()));
                let visit = |c| Task::Visit(c, below);
                tasks.extend(children.into_iter().rev().map(visit));
            }
            Task::Build(node, ranked, pending, n) => {
                let mut kids = values.split_off(values.len() - n);
                let id = match pending {
                    Pending::Bin(op) => arena.intern(ExprNode::BinaryOp {
                        op,
                        left: kids[0],
                        right: kids[1],
                    }),
                    Pending::Un(op) => arena.intern(ExprNode::UnaryOp {
                        op,
                        operand: kids[0],
                    }),
                    Pending::Func(func) => {
                        // The core evaluates and bounds `centropy` from exactly two
                        // operands; any other arity is a malformed model, refused here
                        // rather than read as NaN downstream (#1661).
                        if func == MathFunc::Centropy && kids.len() != 2 {
                            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                                "centropy takes 2 arguments, got {}",
                                kids.len()
                            )));
                        }
                        arena.intern(ExprNode::FunctionCall {
                            func,
                            args: std::mem::take(&mut kids),
                        })
                    }
                    Pending::Index(index) => arena.intern(ExprNode::Index {
                        base: kids[0],
                        index,
                    }),
                    Pending::MatMul => arena.intern(ExprNode::MatMul {
                        left: kids[0],
                        right: kids[1],
                    }),
                    Pending::Sum(None) => arena.intern(ExprNode::Sum {
                        operand: kids[0],
                        axis: None,
                    }),
                    // One node per axis, the last one first: the others keep their places.
                    Pending::Sum(Some(axes)) => axes.iter().rev().fold(kids[0], |operand, &a| {
                        arena.intern(ExprNode::Sum {
                            operand,
                            axis: Some(a),
                        })
                    }),
                    Pending::SumOver => arena.intern(ExprNode::SumOver {
                        terms: std::mem::take(&mut kids),
                    }),
                };
                memo.insert((node.as_ptr() as isize, ranked), (node, id));
                values.push(id);
            }
        }
    }
    debug_assert_eq!(values.len(), 1);
    Ok(values[0])
}

// ─────────────────────────────────────────────────────────────
// PyModelBuilder — fast construction without Python expression objects
// ─────────────────────────────────────────────────────────────

/// Fast model builder that constructs the Rust ExprArena directly,
/// bypassing Python expression objects for linear/quadratic models.
#[pyclass]
pub struct PyModelBuilder {
    inner: ModelBuilder,
    /// Bumped by every method that can change `inner` (#2684), *before* it
    /// changes anything, so a call that fails half way still reads as a change.
    /// `discopt._repr_cache` keys a builder model's repr on it: the builder's
    /// arena, rows and objective live only here, outside any Python state.
    generation: u64,
}

#[pymethods]
impl PyModelBuilder {
    /// Create a new empty model builder.
    #[new]
    fn new() -> Self {
        Self {
            inner: ModelBuilder::new(),
            generation: 0,
        }
    }

    /// Mutation counter: changes whenever the builder may have (#2684).
    #[getter]
    fn generation(&self) -> u64 {
        self.generation
    }

    /// Register a variable block. Returns the block index.
    fn add_variable(
        &mut self,
        name: String,
        var_type: &str,
        shape: Vec<usize>,
        lb: numpy::PyReadonlyArray1<f64>,
        ub: numpy::PyReadonlyArray1<f64>,
    ) -> PyResult<usize> {
        self.generation += 1;
        let vt = match var_type {
            "continuous" => VarType::Continuous,
            "binary" => VarType::Binary,
            "integer" => VarType::Integer,
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown VarType: {var_type}"
                )));
            }
        };
        let lb_vec: Vec<f64> = lb.as_array().iter().copied().collect();
        let ub_vec: Vec<f64> = ub.as_array().iter().copied().collect();
        Ok(self.inner.add_variable(name, vt, shape, lb_vec, ub_vec))
    }

    /// Add linear constraints from CSR sparse data.
    ///
    /// Parameters:
    ///   indptr — CSR row pointers (int64)
    ///   indices — CSR column indices (int64)
    ///   data — CSR nonzero values (float64)
    ///   var_idx — Variable block index
    ///   sense — "<=" / "==" / ">="
    ///   rhs — Right-hand side vector (float64)
    ///   name_prefix — Optional name prefix
    #[pyo3(signature = (indptr, indices, data, var_idx, sense, rhs, name_prefix=None))]
    fn add_linear_constraints(
        &mut self,
        indptr: numpy::PyReadonlyArray1<i64>,
        indices: numpy::PyReadonlyArray1<i64>,
        data: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        sense: &str,
        rhs: numpy::PyReadonlyArray1<f64>,
        name_prefix: Option<String>,
    ) -> PyResult<()> {
        self.generation += 1;
        let cs = parse_constraint_sense(sense)?;

        let indptr_usize: Vec<usize> = indptr.as_array().iter().map(|&v| v as usize).collect();
        let indices_usize: Vec<usize> = indices.as_array().iter().map(|&v| v as usize).collect();
        let data_slice: Vec<f64> = data.as_array().iter().copied().collect();
        let rhs_slice: Vec<f64> = rhs.as_array().iter().copied().collect();

        self.inner.add_linear_constraints_csr(
            &indptr_usize,
            &indices_usize,
            &data_slice,
            var_idx,
            cs,
            &rhs_slice,
            name_prefix.as_deref(),
        );
        Ok(())
    }

    /// Add linear constraints whose columns span several variable blocks: column `k`
    /// is element `col_local[k]` of block `col_var[k]` (see the core method).
    #[pyo3(signature = (indptr, indices, data, col_var, col_local, sense, rhs, name_prefix=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_linear_constraints_cols(
        &mut self,
        indptr: numpy::PyReadonlyArray1<i64>,
        indices: numpy::PyReadonlyArray1<i64>,
        data: numpy::PyReadonlyArray1<f64>,
        col_var: numpy::PyReadonlyArray1<i64>,
        col_local: numpy::PyReadonlyArray1<i64>,
        sense: &str,
        rhs: numpy::PyReadonlyArray1<f64>,
        name_prefix: Option<String>,
    ) -> PyResult<()> {
        self.generation += 1;
        let cs = parse_constraint_sense(sense)?;
        let u = |a: &numpy::PyReadonlyArray1<i64>| -> Vec<usize> {
            a.as_array().iter().map(|&v| v as usize).collect()
        };
        let (ip, ix, cv, cl) = (u(&indptr), u(&indices), u(&col_var), u(&col_local));
        if cv.len() != cl.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "col_var and col_local differ in length",
            ));
        }
        if let Some(&bad) = cv.iter().find(|&&v| v >= self.inner.variables.len()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "column refers to variable block {bad}, which is not in the builder"
            )));
        }
        if ix.iter().any(|&k| k >= cv.len()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a column index is outside the column maps",
            ));
        }
        let data_v: Vec<f64> = data.as_array().iter().copied().collect();
        let rhs_v: Vec<f64> = rhs.as_array().iter().copied().collect();
        self.inner.add_linear_constraints_cols(
            &ip,
            &ix,
            &data_v,
            &cv,
            &cl,
            cs,
            &rhs_v,
            name_prefix.as_deref(),
        );
        Ok(())
    }

    /// Set a linear objective: c'x + constant.
    #[pyo3(signature = (c, var_idx, constant=0.0, sense="minimize"))]
    fn set_linear_objective(
        &mut self,
        c: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        constant: f64,
        sense: &str,
    ) -> PyResult<()> {
        self.generation += 1;
        let os = parse_objective_sense(sense)?;
        let c_vec: Vec<f64> = c.as_array().iter().copied().collect();
        self.inner
            .set_linear_objective(&c_vec, var_idx, constant, os);
        Ok(())
    }

    /// Set a quadratic objective: 0.5 x'Qx + c'x + constant.
    ///
    /// Q is provided in CSR format.
    #[pyo3(signature = (q_indptr, q_indices, q_data, c, var_idx, constant=0.0, sense="minimize"))]
    fn set_quadratic_objective(
        &mut self,
        q_indptr: numpy::PyReadonlyArray1<i64>,
        q_indices: numpy::PyReadonlyArray1<i64>,
        q_data: numpy::PyReadonlyArray1<f64>,
        c: numpy::PyReadonlyArray1<f64>,
        var_idx: usize,
        constant: f64,
        sense: &str,
    ) -> PyResult<()> {
        self.generation += 1;
        let os = parse_objective_sense(sense)?;
        let qi: Vec<usize> = q_indptr.as_array().iter().map(|&v| v as usize).collect();
        let qj: Vec<usize> = q_indices.as_array().iter().map(|&v| v as usize).collect();
        let qd: Vec<f64> = q_data.as_array().iter().copied().collect();
        let cv: Vec<f64> = c.as_array().iter().copied().collect();
        self.inner
            .set_quadratic_objective(&qi, &qj, &qd, &cv, var_idx, constant, os);
        Ok(())
    }

    /// Number of constraints built so far.
    #[getter]
    fn n_constraints(&self) -> usize {
        self.inner.constraints.len()
    }

    /// Number of nodes in the arena.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.arena.len()
    }
}

/// Parse a constraint sense string.
fn parse_constraint_sense(s: &str) -> PyResult<ConstraintSense> {
    match s {
        "<=" => Ok(ConstraintSense::Le),
        "==" => Ok(ConstraintSense::Eq),
        ">=" => Ok(ConstraintSense::Ge),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown constraint sense: '{s}'. Expected '<=', '==', or '>='."
        ))),
    }
}

/// Parse an objective sense string.
fn parse_objective_sense(s: &str) -> PyResult<ObjectiveSense> {
    match s {
        "minimize" => Ok(ObjectiveSense::Minimize),
        "maximize" => Ok(ObjectiveSense::Maximize),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown objective sense: '{s}'. Expected 'minimize' or 'maximize'."
        ))),
    }
}

/// The axes of a `SumExpression` in ascending order, or `None` for a full reduction. The
/// modelling layer counts them from the front wherever it knows the operand's shape.
fn sum_axes(axis: &Bound<'_, PyAny>) -> PyResult<Option<Vec<usize>>> {
    if axis.is_none() {
        return Ok(None);
    }
    let axes: Vec<isize> = match axis.extract::<isize>() {
        Ok(a) => vec![a],
        Err(_) => axis.extract()?,
    };
    let mut axes = axes
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "sum(axis={axis}) of an expression whose shape is not known"
            ))
        })?;
    axes.sort_unstable();
    if axes.windows(2).any(|a| a[0] == a[1]) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "sum(axis={axis}) names an axis twice"
        )));
    }
    Ok(Some(axes))
}

/// The shape of a Python expression, or `None` where it is not known.
///
/// `.shape` answers for a variable, a parameter and the element-wise nodes; a matrix
/// product or a reduction has none, and `static_shape` works it out.
fn python_shape(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<usize>>> {
    if let Ok(shape) = obj.getattr("shape") {
        return Ok(Some(shape.extract()?));
    }
    obj.py()
        .import("discopt._relax.scalarize")?
        .call_method1("static_shape", (obj,))?
        .extract()
}

/// Normalize one scalar subscript against the length of the axis it indexes.
///
/// Python/numpy semantics: a negative `i` means `i + len`, and the result must
/// land in `[0, len)`. Out-of-range is an `IndexError` -- refused, never clamped
/// or wrapped, because a wrong-but-in-range slot names a different variable and
/// is silently accepted by everything downstream (the #941 failure mode).
///
/// `axis_len` is `None` when the base's shape could not be read; a non-negative
/// index passes through unchanged and a negative one is refused with a message
/// naming the real cause instead of an integer-conversion overflow.
fn normalize_scalar_index(item: &Bound<'_, PyAny>, axis_len: Option<usize>) -> PyResult<usize> {
    // bool is a subclass of int in Python, but numpy reads `x[True]` as a mask,
    // not as `x[1]`; refuse rather than silently disagree with the evaluator.
    if item.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
            "boolean index is not supported in an expression subscript",
        ));
    }
    // Only a Python/numpy integer is a scalar subscript. Anything else -- an
    // integer or boolean array (numpy advanced indexing), a float, an
    // expression -- has no `IndexSpec` form and is refused by name rather than
    // with pyo3's bare integer-conversion error (#1516).
    let raw: isize = item.extract().map_err(|_| {
        let tname = item
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "?".to_string());
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
            "unsupported index component of type '{tname}' in an expression subscript: \
             only integers, slices, None (np.newaxis) and '...' are representable"
        ))
    })?;
    if raw >= 0 {
        return Ok(raw as usize);
    }
    let len = axis_len.ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
            "negative index {raw} cannot be resolved: the indexed expression has no shape"
        ))
    })?;
    let shifted = raw + len as isize;
    if shifted < 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
            "index {raw} is out of bounds for axis of length {len}"
        )));
    }
    Ok(shifted as usize)
}

/// Whether numpy reads `index`, or a component of it, as an array.
fn is_gather(index: &Bound<'_, PyAny>) -> PyResult<bool> {
    fn is_array(item: &Bound<'_, PyAny>) -> PyResult<bool> {
        if item.is_exact_instance_of::<PyInt>() || item.is_instance_of::<PySlice>() {
            return Ok(false);
        }
        // A bare `True` is refused by `normalize_scalar_index`.
        if item.is_instance_of::<PyBool>()
            || item.is_none()
            || item.is_instance_of::<PyString>()
            || item.extract::<isize>().is_ok()
        {
            return Ok(false);
        }
        Ok(item.hasattr("__array__")? || item.downcast::<PySequence>().is_ok())
    }
    let Ok(parts) = index.downcast::<PyTuple>() else {
        return is_array(index);
    };
    for part in parts.iter() {
        if is_array(&part)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Convert a Python index (int, slice, `None`/`np.newaxis`, `...`, an array, or a
/// tuple of those) to an IndexSpec.
///
/// `base_shape` is the shape of the expression being subscripted, used to turn
/// Python's negative indices into the non-negative ones `IndexSpec` stores.
///
/// Every form numpy's *basic* indexing admits is represented exactly, and an
/// integer or boolean array, list or range (numpy's advanced indexing) becomes a
/// [`IndexSpec::Gather`] when the base has a known shape. Anything else (floats,
/// strings, expressions) is refused with a `TypeError` naming the offending
/// component. Before #1516 a `None` reached `isize` extraction and failed with
/// `'NoneType' object cannot be interpreted as an integer`, which every caller
/// read as "no Rust repr for this model" -- so presolve and FBBT silently never
/// ran on any collocation model with a control (`u[:, None]`).
fn convert_index_spec(obj: &Bound<'_, PyAny>, base_shape: Option<&[usize]>) -> PyResult<IndexSpec> {
    if let Some(shape) = base_shape {
        if is_gather(obj)? {
            let (slots, shape) = obj
                .py()
                .import("discopt._flat_index")?
                .call_method1("gathered_slots", (obj, PyTuple::new(obj.py(), shape)?))?
                .extract()?;
            return Ok(IndexSpec::Gather { slots, shape });
        }
    }
    let axis_len = |axis: usize| base_shape.and_then(|s| s.get(axis).copied());
    let is_tuple = obj.is_instance_of::<PyTuple>();
    let items: Vec<Bound<'_, PyAny>> = if is_tuple {
        let tuple: &Bound<'_, PyTuple> = obj.downcast()?;
        tuple.iter().collect()
    } else {
        vec![obj.clone()]
    };
    let ellipsis = obj.py().Ellipsis();
    let is_ellipsis = |item: &Bound<'_, PyAny>| item.is(&ellipsis);

    if items.iter().filter(|it| is_ellipsis(it)).count() > 1 {
        return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
            "an index can only have a single ellipsis ('...')",
        ));
    }
    // Elements that address a base axis: everything but `None` and `...`.
    let n_base_addressing = items
        .iter()
        .filter(|it| !it.is_none() && !is_ellipsis(it))
        .count();

    let mut elems: Vec<IndexElem> = Vec::with_capacity(items.len());
    let mut all_scalar = true;
    // The BASE axis the next element addresses, used only to normalize a
    // negative scalar. A `None` inserts an output axis and consumes none, so it
    // must not use the element's position in the tuple (`x[None, -1]` indexes
    // base axis 0). After a `...` the axis is known only when the base's rank
    // is; otherwise `None`, and a negative index there is refused.
    let mut base_axis: Option<usize> = Some(0);
    for item in &items {
        if item.is_none() {
            elems.push(IndexElem::NewAxis);
            all_scalar = false;
        } else if is_ellipsis(item) {
            // Kept symbolic: consumers resolve it against the base shape they
            // hold, which the modelling layer does not always know here (a
            // matmul's shape is untracked, and `h[..., 0]` squeezes one).
            elems.push(IndexElem::Ellipsis);
            base_axis = match (base_axis, base_shape) {
                (Some(ax), Some(s)) => {
                    let fill = s.len().checked_sub(n_base_addressing).ok_or_else(|| {
                        PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                            "too many indices for an expression of rank {}",
                            s.len()
                        ))
                    })?;
                    Some(ax + fill)
                }
                _ => None,
            };
            all_scalar = false;
        } else if item.is_instance_of::<PySlice>() {
            elems.push(slice_to_index_elem(item)?);
            base_axis = base_axis.map(|a| a + 1);
            all_scalar = false;
        } else {
            elems.push(IndexElem::Scalar(normalize_scalar_index(
                item,
                base_axis.and_then(axis_len),
            )?));
            base_axis = base_axis.map(|a| a + 1);
        }
    }

    if !all_scalar {
        return Ok(IndexSpec::Multi(elems));
    }
    // Pure integer index: keep the simple Scalar / Tuple forms.
    let ints: Vec<usize> = elems
        .into_iter()
        .map(|e| match e {
            IndexElem::Scalar(i) => i,
            _ => unreachable!("all_scalar"),
        })
        .collect();
    if is_tuple {
        Ok(IndexSpec::Tuple(ints))
    } else {
        Ok(IndexSpec::Scalar(ints[0]))
    }
}

/// Convert a Python slice to an IndexElem. Supports the full Python slice
/// protocol: `None`/missing fields become defaults, negative indices are
/// allowed, and `step` may be negative. A step of zero is rejected with the
/// same error Python raises (`ValueError`).
fn slice_to_index_elem(obj: &Bound<'_, PyAny>) -> PyResult<IndexElem> {
    let start = optional_isize(&obj.getattr("start")?)?;
    let stop = optional_isize(&obj.getattr("stop")?)?;
    let step = optional_isize(&obj.getattr("step")?)?;
    if step == Some(0) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "slice step cannot be zero",
        ));
    }
    Ok(IndexElem::Slice { start, stop, step })
}

fn optional_isize(obj: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    if obj.is_none() {
        Ok(None)
    } else {
        Ok(Some(obj.extract::<isize>()?))
    }
}

/// Format a slice as a compact `start:stop:step` string with `None` rendered
/// as the empty string (matching Python's repr of `slice(None, None, None)`
/// when stringified to `:`).
fn format_slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> String {
    let s = |v: Option<isize>| match v {
        Some(i) => i.to_string(),
        None => String::new(),
    };
    if step.is_none() {
        format!("{}:{}", s(start), s(stop))
    } else {
        format!("{}:{}:{}", s(start), s(stop), s(step))
    }
}

/// Stable integer code for a `MathFunc`, in declaration order.
fn math_func_code(f: MathFunc) -> i32 {
    match f {
        MathFunc::Exp => 0,
        MathFunc::Log => 1,
        MathFunc::Log2 => 2,
        MathFunc::Log10 => 3,
        MathFunc::Sqrt => 4,
        MathFunc::Sin => 5,
        MathFunc::Cos => 6,
        MathFunc::Tan => 7,
        MathFunc::Atan => 8,
        MathFunc::Sinh => 9,
        MathFunc::Cosh => 10,
        MathFunc::Asin => 11,
        // 12-17: everything `.nl` can express that is NOT a plain
        // opcode-per-call. `Acos`/`Tanh`/`Abs` have opcodes (53/37/15);
        // `Log1p`/`Sigmoid`/`Softplus` are rewritten from existing ones,
        // exactly as `export/nl.py::_function_call_sequence` does.
        MathFunc::Acos => 12,
        MathFunc::Tanh => 13,
        MathFunc::Abs => 14,
        MathFunc::Log1p => 15,
        MathFunc::Sigmoid => 16,
        MathFunc::Softplus => 17,
        // 18-22: `FuncSet::Fbbt`-only codes, never emitted here.
        MathFunc::Expm1 => 23,
        _ => 99,
    }
}

/// The subscripts of an all-integer index, or `None` if any part is a slice,
/// `np.newaxis` or `...`.
fn scalar_subscripts(index: &IndexSpec) -> Option<Vec<usize>> {
    Some(match index {
        IndexSpec::Scalar(i) => vec![*i],
        IndexSpec::Tuple(v) => v.clone(),
        IndexSpec::Multi(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                match e {
                    IndexElem::Scalar(i) => out.push(*i),
                    _ => return None,
                }
            }
            out
        }
        IndexSpec::Gather { .. } => return None,
    })
}

/// C-order flat slot for a pure-integer index into `shape`, else `None`.
///
/// Returns `None` for slices, ellipsis, negative or out-of-range indices and any
/// wrong-arity spec, so the caller emits `OP_UNSUPPORTED` rather than guessing a
/// slot -- a wrong slot silently aliases a different variable.
fn flat_slot(shape: &[usize], index: &IndexSpec) -> Option<usize> {
    let idxs = scalar_subscripts(index)?;
    if shape.is_empty() {
        return if idxs.is_empty() { Some(0) } else { None };
    }
    if idxs.len() != shape.len() {
        return None;
    }
    let mut flat = 0usize;
    for (i, d) in idxs.iter().zip(shape.iter()) {
        if *i >= *d {
            return None;
        }
        flat = flat * *d + *i;
    }
    Some(flat)
}

/// One root-presolve pass by its `PyModelRepr.presolve(passes=...)` name, or `None`
/// for a name no pass has.
fn build_presolve_pass(
    name: &str,
    fbbt_max_iter: usize,
    fbbt_tol: f64,
    rc_info: Option<discopt_core::presolve::ReducedCostInfo>,
) -> Option<Box<dyn discopt_core::presolve::PresolvePass>> {
    use discopt_core::presolve::{
        AggregatePass, CliquePass, CoefficientStrengtheningPass, EliminatePass, FactorableElimPass,
        FbbtFixedPointPass, FbbtPass, ImpliedBoundsPass, PolynomialReformPass, ProbingPass,
        ReducedCostFixingPass, ReductionConstraintsPass, RedundancyPass, ScalingPass, SimplifyPass,
    };
    Some(match name {
        "eliminate" => Box::new(EliminatePass::default()),
        "aggregate" => Box::new(AggregatePass),
        "redundancy" => Box::new(RedundancyPass),
        "implied_bounds" => Box::new(ImpliedBoundsPass),
        "polynomial_reform" => Box::new(PolynomialReformPass::default()),
        "simplify" => Box::new(SimplifyPass::default()),
        "fbbt" => Box::new(FbbtPass {
            max_iter: fbbt_max_iter,
            tol: fbbt_tol,
            incumbent_bound: None,
        }),
        "fbbt_fixed_point" => Box::new(FbbtFixedPointPass {
            tol: fbbt_tol,
            max_visits: 0,
        }),
        "scaling" => Box::new(ScalingPass),
        "cliques" => Box::new(CliquePass),
        "reduced_cost_fixing" => Box::new(ReducedCostFixingPass { info: rc_info }),
        "reduction_constraints" => Box::new(ReductionConstraintsPass),
        "coefficient_strengthening" => Box::new(CoefficientStrengtheningPass),
        "factorable_elim" => Box::new(FactorableElimPass),
        "probing" => Box::new(ProbingPass::default()),
        _ => return None,
    })
}
