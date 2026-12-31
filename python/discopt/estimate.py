"""discopt.estimate -- Model-based parameter estimation.

Estimate unknown parameters from experimental data using weighted
least-squares (or maximum likelihood) formulated as an NLP and solved
with discopt's NLP solvers.

Quick Start
-----------
>>> from discopt.estimate import Experiment, ExperimentModel, estimate_parameters
>>> exp = MyExperiment()
>>> result = estimate_parameters(exp, data, initial_guess={"k": 0.5})
>>> print(result.summary())

See Also
--------
discopt.doe : Optimal design of experiments using the same Experiment
    interface, provided by the standalone ``discopt-doe`` plugin
    (``pip install discopt-doe``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Union

import numpy as np

import discopt.modeling as dm
from discopt.modeling.core import Expression, Model, Variable, _known_shape

# ─────────────────────────────────────────────────────────────
# Experiment interface
# ─────────────────────────────────────────────────────────────


class ExperimentModel:
    """A discopt Model annotated with DoE / estimation metadata.

    Bundles a discopt Model with labels identifying which parts are
    unknown parameters, design inputs, measured responses, and
    measurement errors.

    Parameters
    ----------
    model : Model
        The underlying discopt optimization model.
    unknown_parameters : dict[str, Variable]
        Parameters to estimate, modeled as Variables with bounds.
    design_inputs : dict[str, Variable]
        Experimental conditions controlled by the experimenter.
    responses : dict[str, Expression]
        Model predictions corresponding to measured quantities.
        Each expression should be a scalar at a given solution point.
    measurement_error : dict[str, float]
        Standard deviation of measurement noise for each response.
        Keys must match ``responses``.

    Raises
    ------
    ValueError
        If response names and measurement_error names don't match.
    """

    def __init__(
        self,
        model: Model,
        unknown_parameters: dict[str, Variable],
        design_inputs: dict[str, Variable],
        responses: dict[str, Expression],
        measurement_error: dict[str, float],
    ):
        # Validate key consistency
        resp_keys = set(responses.keys())
        err_keys = set(measurement_error.keys())
        if resp_keys != err_keys:
            missing = resp_keys - err_keys
            extra = err_keys - resp_keys
            parts = []
            if missing:
                parts.append(f"responses missing error: {missing}")
            if extra:
                parts.append(f"error missing response: {extra}")
            raise ValueError(f"response and measurement_error keys must match. {'; '.join(parts)}")

        self.model = model
        self.unknown_parameters = unknown_parameters
        self.design_inputs = design_inputs
        self.responses = responses
        self.measurement_error = measurement_error

    @property
    def n_parameters(self) -> int:
        """Number of unknown parameters."""
        return len(self.unknown_parameters)

    @property
    def n_responses(self) -> int:
        """Number of measured responses."""
        return len(self.responses)

    @property
    def response_names(self) -> list[str]:
        """Ordered list of response names."""
        return list(self.responses.keys())

    @property
    def parameter_names(self) -> list[str]:
        """Ordered list of unknown parameter names."""
        return list(self.unknown_parameters.keys())


class Experiment:
    """Base class for model-based experiments.

    Subclass this and implement :meth:`create_model` to define your
    experiment. The returned :class:`ExperimentModel` bundles the discopt
    Model together with metadata labeling unknown parameters, design
    inputs, measured responses, and measurement errors.

    Examples
    --------
    >>> class MyExperiment(Experiment):
    ...     def create_model(self, **kwargs):
    ...         m = dm.Model("my_exp")
    ...         k = m.continuous("k", lb=0, ub=10)
    ...         # ... build model ...
    ...         return ExperimentModel(
    ...             model=m,
    ...             unknown_parameters={"k": k},
    ...             design_inputs={},
    ...             responses={"y": k * 2},
    ...             measurement_error={"y": 0.1},
    ...         )
    """

    def create_model(self, **kwargs) -> ExperimentModel:
        r"""Build the experiment model.

        Parameters
        ----------
        \*\*kwargs
            Keyword arguments, typically initial guesses for parameters
            or fixed design conditions.

        Returns
        -------
        ExperimentModel
            Annotated discopt model.
        """
        raise NotImplementedError("Subclass must implement create_model()")


# ─────────────────────────────────────────────────────────────
# Estimation result
# ─────────────────────────────────────────────────────────────


@dataclass
class EstimationResult:
    """Result of parameter estimation.

    Attributes
    ----------
    parameters : dict[str, float]
        Estimated parameter values.
    covariance : numpy.ndarray
        Parameter covariance matrix (inverse of FIM at the solution).
    fim : numpy.ndarray
        Fisher Information Matrix at the estimated parameters.
    objective : float
        Final objective value (weighted sum of squared residuals).
    solve_result : SolveResult
        The underlying discopt solve result.
    parameter_names : list[str]
        Ordered parameter names matching matrix rows/columns.
    n_observations : int
        Number of data points used in the estimation.
    active_bounds : dict[str, str]
        Parameters on a bound (``"lower"``, ``"upper"`` or ``"fixed"``). Their
        rows and columns of ``covariance`` are ``nan``: the covariance is the
        inverse of the FIM over the *free* parameters only.
    information : FisherInformation or None
        The full :func:`fisher` result (sensitivities, reduced gradient, ...).
        ``None`` for ``estimate_parameters(compute_covariance=False)``, where
        ``covariance`` and ``fim`` are all ``nan``.
    """

    parameters: dict[str, float]
    covariance: np.ndarray
    fim: np.ndarray
    objective: float
    solve_result: dm.SolveResult
    parameter_names: list[str]
    n_observations: int
    active_bounds: dict[str, str] = field(default_factory=dict)
    information: "FisherInformation | None" = None

    @property
    def standard_errors(self) -> dict[str, float]:
        """Standard errors for each parameter (sqrt of covariance diagonal)."""
        se = np.sqrt(np.diag(self.covariance))
        return dict(zip(self.parameter_names, se))

    @property
    def confidence_intervals(self) -> dict[str, tuple[float, float]]:
        """Approximate 95% confidence intervals for each parameter.

        Uses t-distribution with ``n_observations - n_parameters``
        degrees of freedom.
        """
        from scipy.stats import t as t_dist

        n_params = len(self.parameters)
        dof = max(1, self.n_observations - n_params)
        t_val = t_dist.ppf(0.975, df=dof)
        ci = {}
        for i, name in enumerate(self.parameter_names):
            se = np.sqrt(self.covariance[i, i])
            val = self.parameters[name]
            ci[name] = (val - t_val * se, val + t_val * se)
        return ci

    @property
    def correlation_matrix(self) -> np.ndarray:
        """Parameter correlation matrix."""
        d = np.sqrt(np.diag(self.covariance))
        # Avoid division by zero for perfectly determined parameters
        d = np.where(d > 0, d, 1.0)
        return np.asarray(self.covariance / np.outer(d, d))

    def summary(self) -> str:
        """Human-readable estimation summary."""
        lines = ["Parameter Estimation Results", "=" * 50]
        ci = self.confidence_intervals
        se = self.standard_errors
        for name in self.parameter_names:
            val = self.parameters[name]
            lo, hi = ci[name]
            lines.append(f"  {name:>12s} = {val:12.6g}  ± {se[name]:.4g}  [{lo:.4g}, {hi:.4g}]")
        lines.append(f"  {'Objective':>12s} = {self.objective:.6g}")
        lines.append(f"  {'N obs':>12s} = {self.n_observations}")
        if self.information is None and np.all(np.isnan(self.fim)):
            lines.append("  (covariance not computed: compute_covariance=False)")
            return "\n".join(lines)
        det = np.linalg.det(self.fim)
        lines.append(f"  {'FIM det':>12s} = {det:.4g}")
        cond = np.linalg.cond(self.fim)
        lines.append(f"  {'FIM cond':>12s} = {cond:.4g}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Main estimation function
# ─────────────────────────────────────────────────────────────


def _initial_solution_from_guess(em: ExperimentModel, guess: dict[str, Any]) -> dict:
    """Map ``{parameter name: value}`` to ``solve(initial_solution=...)`` form (#2601).

    Names that are not unknown parameters are ``create_model`` options and are
    skipped. A scalar value for an array parameter is broadcast to its shape.
    Values outside the parameter's bounds are not clamped here:
    :func:`~discopt.warm_start.validate_initial_solution` clamps them with a warning.
    """
    start: dict = {}
    for name, value in guess.items():
        var = em.unknown_parameters.get(name)
        if var is None:
            continue
        val = np.asarray(value, dtype=np.float64)
        if var.shape and val.ndim == 0:
            val = np.full(var.shape, float(val))
        start[var] = val
    return start


def estimate_parameters(
    experiment: Experiment,
    data: dict[str, Union[float, np.ndarray]],
    *,
    initial_guess: dict[str, float] | None = None,
    fixed_parameters: dict[str, float] | None = None,
    solver_options: dict[str, Any] | None = None,
    hessian: str = "gauss-newton",
    parameter_scale: dict[str, Any] | None = None,
    method: str = "nlp",
    compute_covariance: bool = True,
) -> EstimationResult:
    """Estimate unknown parameters from experimental data.

    Builds a weighted least-squares NLP and solves it:

    .. math::

        \\min_{\\theta} \\sum_i \\left(\\frac{y_i^{obs} - y_i^{model}(\\theta)}{\\sigma_i}\\right)^2

    The returned ``objective`` is this sum, which equals the *deviance*
    (2 x negative log-likelihood, up to a constant) under Gaussian noise.
    Profile likelihood and chi-square-based tests use this convention.

    Parameters
    ----------
    experiment : Experiment
        Experiment definition with :meth:`~Experiment.create_model`.
    data : dict[str, float or numpy.ndarray]
        Observed values for each response. Keys must match response names
        from the ExperimentModel. Scalar or 1-D array values.
    initial_guess : dict[str, float], optional
        Starting values for unknown parameters. Passed as kwargs to
        ``experiment.create_model()``, and, for names that are unknown
        parameters, as the solve's ``initial_solution`` (values outside a
        parameter's bounds are clamped with a warning). An
        ``initial_solution`` or ``warm_start`` in ``solver_options`` takes
        precedence.
    fixed_parameters : dict[str, float], optional
        Parameters to hold fixed during the estimation. After
        ``create_model``, the variable's lower and upper bounds are both
        set to the supplied value so the solver cannot move it. Used
        by ``discopt.doe.profile_likelihood`` (discopt-doe plugin) and useful
        standalone for sub-model fits and one-at-a-time sensitivity
        studies.
    solver_options : dict, optional
        Options passed to the solver. When omitted, estimation uses a local
        continuous NLP solve (``skip_convex_check=True``) rather than global
        spatial branch-and-bound, which is usually inappropriate for
        nonlinear least-squares fitting. The objective is always a weighted
        sum of squares, so ``gauss_newton`` defaults to ``"auto"``: the
        interior-point solve uses the Gauss-Newton Hessian ``2 JᵀJ`` (one
        residual Jacobian, no second derivatives) and the exact Hessian only
        where Gauss-Newton does not apply (#2603). It changes the iteration
        path, not the point converged to. Where Gauss-Newton stops short of
        convergence (a large-residual fit, #2663) the solve is repeated once
        with the exact Hessian. Pass ``{"gauss_newton": False}`` for the exact
        Hessian throughout.
    hessian : {"gauss-newton", "observed"}
        Information matrix passed to :func:`fisher`: the expected (Gauss-Newton)
        ``Jᵀ W J`` or the observed ``½ ∇²`` of the fitted objective.
    parameter_scale : dict[str, float or numpy.ndarray], optional
        Typical magnitude of named unknown parameters, as scipy's ``x_scale``:
        the interior-point method works in ``θ / scale``, so ``ln A ≈ 30``
        estimated next to ``Ea ≈ 1`` both become order one. Parameters not
        listed keep scale 1. Results come back in the model's own units. It is
        POUNCE's user scaling (``Model.solve(pounce_scaling=...)``), so it
        selects ``solver="pounce"`` unless ``solver_options`` names a solver,
        and raises ``ValueError`` with any other solver. With ``method="trf"``
        it is ``scipy.optimize.least_squares``'s ``x_scale``.
    method : {"nlp", "trf"}, default "nlp"
        ``"nlp"`` solves the weighted least-squares problem as an NLP through
        :meth:`Model.solve` (an interior-point method by default).

        ``"trf"`` solves it with the trust-region reflective least-squares
        method (``scipy.optimize.least_squares(method="trf")``, the method
        ``pounce.curve_fit(method="trf")`` calls) on the weighted residuals
        ``(y_obs - y(θ)) / σ`` and their Jacobian, with the parameter bounds as
        its box (#2618). It uses only residuals and the residual Jacobian (``JᵀJ``
        in place of second derivatives) and stops on the change in the step or
        in ``χ²`` (``xtol``/``ftol``) as well as on the projected gradient
        (``gtol``). That is the route for residuals from a black-box adaptive
        ODE solve (``dm.custom``), whose gradient carries solver noise that an
        interior-point KKT test cannot get below its tolerance. It needs a model
        whose only free variables are the unknown parameters, with no
        constraints and scalar responses, and raises ``ValueError`` otherwise.
        ``fixed_parameters`` are taken out of the vector before the solve.
        ``solver_options`` are then ``least_squares`` options, from ``ftol``,
        ``xtol``, ``gtol``, ``max_nfev``, ``tr_solver``, ``tr_options`` and
        ``verbose``; any other key raises ``ValueError``. The status is
        ``local_optimal`` when ``least_squares`` reports convergence, and
        ``local_limit`` (which raises here) when it stops on ``max_nfev``. The
        covariance and FIM come from :func:`fisher`, as on the ``"nlp"`` route.
    compute_covariance : bool, default True
        Compute the Fisher information and covariance at the solution. Pass
        ``False`` when only the optimum and the objective are needed (the refits
        of a profile likelihood, multistart, bootstrap): the post-fit
        :func:`fisher` step is skipped, which was most of a repeated call's cost
        on a small model (#2625). ``fim`` and ``covariance`` are then all
        ``nan``, ``information`` is ``None`` and ``standard_errors`` are ``nan``;
        ``parameters``, ``objective`` and ``active_bounds`` are unchanged, and
        the refusals :func:`fisher` raises (an active inequality, a non-square
        state system) are not checked.

    Returns
    -------
    EstimationResult
        Estimated parameters, covariance, FIM, and diagnostics.

    Raises
    ------
    ValueError
        If data keys don't match response names, or if the solve fails.
    KeyError
        If a name in ``fixed_parameters`` or ``parameter_scale`` is not an
        unknown parameter.
    """
    if method not in _ESTIMATION_METHODS:
        raise ValueError(f"method must be one of {_ESTIMATION_METHODS}; got {method!r}")
    kwargs = dict(initial_guess or {})
    if fixed_parameters:
        # Fixed values take precedence over initial guesses for the same
        # parameter, so create_model starts at the fixed value.
        kwargs.update({k: float(v) for k, v in fixed_parameters.items()})
    em = experiment.create_model(**kwargs)

    if fixed_parameters:
        for name, value in fixed_parameters.items():
            if name not in em.unknown_parameters:
                raise KeyError(
                    f"{name!r} is not an unknown parameter (known: {list(em.unknown_parameters)})"
                )
            var = em.unknown_parameters[name]
            val_arr = np.asarray(float(value), dtype=np.float64)
            if var.shape:
                val_arr = np.full(var.shape, val_arr)
            var.lb = val_arr
            var.ub = val_arr

    # Validate data keys match responses
    resp_keys = set(em.responses.keys())
    data_keys = set(data.keys())
    if not data_keys.issubset(resp_keys):
        raise ValueError(f"Data keys {data_keys - resp_keys} not in response names {resp_keys}")

    # Build weighted least-squares objective
    residual_terms = []
    # One entry per residual row, for ``method="trf"``: the response it
    # measures, the observed value, and its sigma.
    observations: list[tuple[str, float, float]] = []
    n_obs = 0
    for name in em.response_names:
        if name not in data:
            continue
        y_obs = np.asarray(data[name], dtype=np.float64)
        y_model = em.responses[name]
        sigma = em.measurement_error[name]
        shape = _known_shape(y_model)
        if shape is not None and int(np.prod(shape)) != 1:
            # Data entries are repeated observations of one scalar, so there is no
            # rule for pairing them with the entries of an array.
            raise ValueError(
                f"estimate_parameters needs scalar responses; {name!r} has shape {shape}. "
                "Give each element its own response name."
            )

        if y_obs.ndim == 0:
            # Scalar observation
            residual_terms.append(((y_obs.item() - y_model) / sigma) ** 2)
            observations.append((name, y_obs.item(), float(sigma)))
            n_obs += 1
        else:
            # Repeated observations of the same response (e.g. accumulated
            # by sequential_doe across rounds). Each element is an
            # independent measurement and contributes its own residual.
            for val in y_obs.flat:
                residual_terms.append(((float(val) - y_model) / sigma) ** 2)
                observations.append((name, float(val), float(sigma)))
                n_obs += 1

    if not residual_terms:
        raise ValueError("No data matched any response names")

    em.model.minimize(dm.sum(residual_terms))

    # One response evaluator serves the ``"trf"`` solve and the Fisher step. With
    # a response the POUNCE tape cannot represent (``dm.custom``) it is a JAX
    # trace and compile, which was paid once per use (#2625).
    responses_evaluator: tuple[Any, list[int]] | None = None
    if method == "trf":
        responses_evaluator = _experiment_response_evaluator(em)
        result = _solve_least_squares(
            em,
            observations,
            kwargs,
            dict(solver_options or {}),
            parameter_scale,
            responses_evaluator,
        )
    else:
        result = _solve_nlp(em, kwargs, solver_options, parameter_scale)

    # ``local_optimal`` is what a local solver (``solver="pounce"``/``"ipopt"``)
    # reports at a verified KKT point -- the same kind of answer as this function's
    # own default local solve, so refusing it made every local-solver call raise
    # (#1617). Any other status has no point to estimate from.
    if result.status not in ("optimal", "feasible", "local_optimal"):
        hint = ""
        if method != "trf" and (solver_options or {}).get("gauss_newton") is True:
            # #2663: the default ("auto") already retries with the exact Hessian;
            # an explicit True is honoured as asked, so say what to change.
            hint = (
                " (solver_options requested gauss_newton=True; the Gauss-Newton "
                "Hessian can stall on a large-residual fit, so try "
                "gauss_newton='auto' or False)"
            )
        raise ValueError(f"Estimation solve failed with status: {result.status}{hint}")

    return _estimation_result(
        em,
        data,
        result,
        n_obs,
        hessian,
        observations,
        responses_evaluator if compute_covariance else None,
        compute_covariance,
    )


def _experiment_response_evaluator(em: ExperimentModel) -> tuple[Any, list[int]]:
    """``(evaluate, sizes)`` over every response of ``em``, in ``em.response_names`` order."""
    _, lb, ub = _flat_layout(em.model)
    evaluate, sizes = _response_evaluator(
        em.model, [em.responses[nm] for nm in em.response_names], np.zeros(lb.size), lb, ub
    )
    return evaluate, list(sizes)


def _least_squares_gradient(
    em: ExperimentModel,
    observations: list[tuple[str, float, float]],
    sizes: list[int],
) -> Any:
    """``grad(x, y, J_y)`` of the objective :func:`estimate_parameters` sets, or ``None``.

    The objective is ``Σ ((y_obs - y)/σ)²`` over ``observations``, so its gradient
    is ``J_yᵀ c`` with ``c_j = -2 Σ (y_obs - y_j)/σ²`` over the observations of
    response ``j``: no evaluator of the objective is needed, only the responses
    and their Jacobian, which :func:`fisher` evaluates anyway. ``None`` (use the
    model's evaluator) when a response with data is array-valued, where the
    residual rows do not map one-to-one onto response rows.
    """
    position = {nm: i for i, nm in enumerate(em.response_names)}
    if any(sizes[position[nm]] != 1 for nm, _, _ in observations):
        return None
    if any(size != 1 for size in sizes):
        # Offsets of scalar responses past an array-valued one without data.
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    else:
        offsets = np.arange(len(sizes), dtype=np.int64)
    rows = np.asarray([offsets[position[nm]] for nm, _, _ in observations], dtype=np.int64)
    y_obs = np.asarray([val for _, val, _ in observations], dtype=np.float64)
    sigma = np.asarray([sd for _, _, sd in observations], dtype=np.float64)
    m = int(sum(sizes))

    def gradient(x: np.ndarray, y: np.ndarray, J_y: Any) -> np.ndarray:
        c = np.zeros(m, dtype=np.float64)
        np.add.at(c, rows, -2.0 * (y_obs - np.asarray(y, dtype=np.float64)[rows]) / sigma**2)
        return np.asarray(J_y.T @ c, dtype=np.float64).ravel()

    return gradient


def _solve_nlp(
    em: ExperimentModel,
    kwargs: dict[str, Any],
    solver_options: dict[str, Any] | None,
    parameter_scale: dict[str, Any] | None,
) -> dm.SolveResult:
    """The ``method="nlp"`` solve: the least-squares objective through ``Model.solve``."""
    # Solve. Parameter estimation is a local nonlinear least-squares workflow;
    # callers that need certified global optimization can override this.
    user_options = dict(solver_options or {})
    effective_solver_options: dict[str, Any] = {"gauss_newton": "auto"}
    if parameter_scale:
        effective_solver_options.update(
            _parameter_scaling_options(em.unknown_parameters, parameter_scale, user_options)
        )
    # ``solver="pounce"`` is already a single local solve and warns that it
    # ignores ``skip_convex_check``, so the flag is added only for other routes.
    if user_options.get("solver", effective_solver_options.get("solver")) != "pounce":
        effective_solver_options["skip_convex_check"] = True
    effective_solver_options.update(user_options)
    # Start the solve at the caller's guess (#2601). ``create_model`` receives the
    # guess as kwargs, but nothing there reaches the solver: ``Model.initial_point``
    # is not read on the solve path (#1225), and an experiment has no way to pass
    # ``initial_solution`` itself. A caller's own ``initial_solution`` or
    # ``warm_start`` wins (solve() refuses both at once).
    if not (
        "initial_solution" in effective_solver_options or "warm_start" in effective_solver_options
    ):
        start = _initial_solution_from_guess(em, kwargs)
        if start:
            effective_solver_options["initial_solution"] = start
    # solve() returns SolveResult (not streaming iterator) by default
    from discopt.solver import _options_of_ours

    with _options_of_ours(effective_solver_options.keys() - user_options.keys()):
        result: dm.SolveResult = em.model.solve(**effective_solver_options)  # type: ignore[assignment]
    return result


def _estimation_result(
    em: ExperimentModel,
    data: dict[str, Any],
    result: dm.SolveResult,
    n_obs: int,
    hessian: str,
    observations: list[tuple[str, float, float]],
    responses_evaluator: tuple[Any, list[int]] | None,
    compute_covariance: bool,
) -> EstimationResult:
    """Parameters, FIM and covariance at a successful estimation solve."""
    # Extract estimated parameters
    params = {}
    for name, var in em.unknown_parameters.items():
        raw = np.asarray(result.value(var))
        params[name] = float(raw.flat[0])

    if not compute_covariance:
        slices, lb, ub = _flat_layout(em.model)
        x = _point_vector(result, em.model)
        names, cols = _parameter_columns(list(em.unknown_parameters.values()), slices)
        active, _ = _bound_activity(names, x[cols], lb[cols], ub[cols], 1e-6)
        nan = np.full((len(names), len(names)), np.nan)
        return EstimationResult(
            parameters=params,
            covariance=nan,
            fim=nan.copy(),
            objective=result.objective or 0.0,
            solve_result=result,
            parameter_names=em.parameter_names,
            n_observations=n_obs,
            active_bounds=active,
            information=None,
        )

    if responses_evaluator is None:
        responses_evaluator = _experiment_response_evaluator(em)

    # Information at the solution. Per-response replication counts come from the
    # observed data so that repeated measurements (e.g. accumulated across
    # sequential_doe rounds) contribute proportionally; a response with no data
    # gets weight zero. One implementation with :func:`fisher` (#2367): sparse,
    # JAX-free, and bound-aware -- a parameter on its bound gets no Wald interval.
    n_reps = {
        name: (max(int(np.atleast_1d(np.asarray(data[name])).size), 1) if name in data else 0)
        for name in em.response_names
    }
    info = fisher(
        result,
        em.unknown_parameters,
        em.responses,
        sigma=em.measurement_error,
        model=em.model,
        hessian=hessian,
        n_reps=n_reps,
        _responses_evaluator=responses_evaluator,
        _objective_gradient=_least_squares_gradient(em, observations, responses_evaluator[1]),
    )
    fim = info.fim
    covariance = info.covariance

    return EstimationResult(
        parameters=params,
        covariance=covariance,
        fim=fim,
        objective=result.objective or 0.0,
        solve_result=result,
        parameter_names=em.parameter_names,
        n_observations=n_obs,
        active_bounds=dict(info.active_bounds),
        information=info,
    )


def _parameter_scaling_options(
    unknown_parameters: dict[str, Variable],
    parameter_scale: dict[str, Any],
    user_options: dict[str, Any],
) -> dict[str, Any]:
    """``estimate_parameters(parameter_scale=...)`` as ``Model.solve`` options (#2603).

    ``scale`` is a typical magnitude (scipy's ``x_scale``); POUNCE's user
    scaling solves in ``f * x``, so the factor is ``1 / scale``.
    """
    solver = user_options.get("solver", "pounce")
    if solver != "pounce":
        raise ValueError(
            f"parameter_scale is POUNCE's user scaling and needs solver='pounce'; "
            f"solver_options names solver={solver!r}"
        )
    if "pounce_scaling" in user_options:
        raise ValueError(
            "pass parameter scaling either as parameter_scale or as "
            "solver_options['pounce_scaling'], not both"
        )
    factors = {
        var: 1.0 / scale
        for var, scale in _parameter_scales(unknown_parameters, parameter_scale).items()
    }
    return {"solver": "pounce", "pounce_scaling": {"variables": factors}}


def _parameter_scales(
    unknown_parameters: dict[str, Variable], parameter_scale: dict[str, Any]
) -> dict[Variable, np.ndarray]:
    """``{Variable: typical magnitude}`` from ``parameter_scale``, validated."""
    scales: dict[Variable, np.ndarray] = {}
    for name, scale in parameter_scale.items():
        if name not in unknown_parameters:
            raise KeyError(
                f"parameter_scale names {name!r}, which is not an unknown parameter "
                f"(known: {list(unknown_parameters)})"
            )
        arr = np.asarray(scale, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
            raise ValueError(
                f"parameter_scale[{name!r}] must be finite and positive, got {scale!r}"
            )
        scales[unknown_parameters[name]] = arr
    return scales


# ─────────────────────────────────────────────────────────────
# Trust-region least-squares route (#2618)
# ─────────────────────────────────────────────────────────────

_ESTIMATION_METHODS = ("nlp", "trf")

# ``scipy.optimize.least_squares`` options ``method="trf"`` accepts through
# ``solver_options``. The rest are refused, not ignored: ``loss``/``f_scale``
# change the objective away from χ², ``jac``/``diff_step`` replace the exact
# Jacobian, ``bounds``/``x_scale``/``method`` are set from the experiment, and a
# ``Model.solve`` option (``solver``, ``time_limit``, ...) means nothing here.
_LEAST_SQUARES_OPTIONS = frozenset(
    {"ftol", "xtol", "gtol", "max_nfev", "tr_solver", "tr_options", "verbose"}
)


def _solve_least_squares(
    em: ExperimentModel,
    observations: list[tuple[str, float, float]],
    guess: dict[str, Any],
    options: dict[str, Any],
    parameter_scale: dict[str, Any] | None,
    responses_evaluator: tuple[Any, list[int]],
) -> dm.SolveResult:
    """The ``method="trf"`` solve: ``scipy.optimize.least_squares`` on the residuals.

    The residual vector is ``(y_obs - y(θ)) / σ`` over ``observations``, so
    ``Σ r²`` is the objective :func:`estimate_parameters` set on the model, and
    the Jacobian is the exact ``dy/dθ`` from ``responses_evaluator``, the
    :func:`_response_evaluator` over every response of ``em`` in
    ``em.response_names`` order.
    """
    import time

    from scipy.optimize import least_squares

    from discopt.modeling.core import VarType

    refused = sorted(set(options) - _LEAST_SQUARES_OPTIONS)
    if refused:
        raise ValueError(
            f"method='trf' takes scipy.optimize.least_squares options "
            f"{sorted(_LEAST_SQUARES_OPTIONS)} in solver_options; got {refused}"
        )
    model = em.model
    if model._constraints:
        raise ValueError(
            "method='trf' solves an unconstrained (box-bounded) least-squares problem, "
            f"but the model has {len(model._constraints)} constraint(s). Use "
            "method='nlp' for a model with constraints (a collocation or "
            "method-of-lines transcription, for instance)."
        )

    slices, lb, ub = _flat_layout(model)
    n = lb.size
    is_param = np.zeros(n, dtype=bool)
    for name, var in em.unknown_parameters.items():
        if var.var_type != VarType.CONTINUOUS:
            raise ValueError(
                f"method='trf' needs continuous parameters; {name!r} is {var.var_type.name.lower()}"
            )
        is_param[slices[id(var)]] = True
    pinned = lb == ub
    loose = [
        v.name
        for v in model._variables
        if np.any(~is_param[slices[id(v)]] & ~pinned[slices[id(v)]])
    ]
    if loose:
        raise ValueError(
            "method='trf' needs every free variable to be an unknown parameter; "
            f"{loose} are neither unknown parameters nor fixed (lb == ub). Fix them, "
            "declare them as unknown parameters, or use method='nlp'."
        )
    # Fixed parameters (``fixed_parameters``, or any lb == ub) leave the vector.
    F = np.flatnonzero(is_param & ~pinned)

    # Start: the guess, else the midpoint of the bounds clipped to [-100, 100] --
    # the start the default NLP route takes (``solvers/nlp_pounce.py``).
    x = np.where(pinned, lb, 0.5 * (np.clip(lb, -100.0, 100.0) + np.clip(ub, -100.0, 100.0)))
    for var, value in _initial_solution_from_guess(em, guess).items():
        x[slices[id(var)]] = np.broadcast_to(value, (int(var.size),)).ravel()
    x[pinned] = lb[pinned]
    outside = (x < lb) | (x > ub)
    if np.any(outside[F]):
        warnings.warn(
            "initial_guess puts some parameters outside their bounds; method='trf' "
            "starts them clipped to the bounds.",
            UserWarning,
            stacklevel=3,
        )
    x = np.clip(x, lb, ub)

    # Residual rows over the responses that have data.
    evaluate, sizes = responses_evaluator
    offset = dict(zip(em.response_names, np.concatenate([[0], np.cumsum(sizes)[:-1]]).tolist()))
    size_of = dict(zip(em.response_names, sizes))
    names = list(dict.fromkeys(name for name, _, _ in observations))
    nonscalar = [nm for nm in names if size_of[nm] != 1]
    if nonscalar:
        raise ValueError(
            f"method='trf' needs scalar responses; {nonscalar} are array-valued. "
            "Give each element its own response name."
        )
    rows = np.asarray([int(offset[nm]) for nm, _, _ in observations], dtype=np.int64)
    y_obs = np.asarray([val for _, val, _ in observations], dtype=np.float64)
    sigma = np.asarray([sd for _, _, sd in observations], dtype=np.float64)

    # ``least_squares`` asks for the residuals and then the Jacobian at the same
    # point; one evaluation serves both.
    cache: dict[str, Any] = {"theta": None}

    def at(theta: np.ndarray) -> tuple[np.ndarray, Any]:
        if cache["theta"] is None or not np.array_equal(cache["theta"], theta):
            xa = x.copy()
            xa[F] = theta
            cache["theta"] = np.array(theta, dtype=np.float64)
            cache["value"] = evaluate(xa)
        values, jac = cache["value"]
        return np.asarray(values, dtype=np.float64), jac

    def residuals(theta: np.ndarray) -> np.ndarray:
        values, _ = at(theta)
        return np.asarray((y_obs - values[rows]) / sigma, dtype=np.float64)

    def jacobian(theta: np.ndarray) -> np.ndarray:
        _, jac = at(theta)
        return -np.asarray(jac[rows][:, F].toarray(), dtype=np.float64) / sigma[:, None]

    x_scale = np.ones(F.size)
    if parameter_scale:
        column = np.full(n, 1.0)
        for var, scale in _parameter_scales(em.unknown_parameters, parameter_scale).items():
            column[slices[id(var)]] = np.broadcast_to(scale, (int(var.size),)).ravel()
        x_scale = column[F]

    t0 = time.perf_counter()
    if F.size:
        fit = least_squares(
            residuals,
            x[F],
            jac=jacobian,
            bounds=(lb[F], ub[F]),
            method="trf",
            x_scale=x_scale,
            **options,
        )
        x[F] = fit.x
        r = np.asarray(fit.fun, dtype=np.float64)
        # status > 0 is convergence on gtol (1), ftol (2), xtol (3) or both (4);
        # 0 is the max_nfev limit. -1 (bad input) raises inside least_squares.
        status = "local_optimal" if fit.status > 0 else "local_limit"
        termination = str(fit.message)
        stats = {
            "least_squares/status": int(fit.status),
            "least_squares/nfev": int(fit.nfev),
            "least_squares/njev": int(fit.njev or 0),
            "least_squares/optimality": float(fit.optimality),
        }
    else:
        # Every parameter is fixed: nothing to move, the point is the answer.
        r = residuals(np.zeros(0))
        status, termination, stats = "local_optimal", "no free parameters", {}
    wall = time.perf_counter() - t0
    values = {
        v.name: x[slices[id(v)]].reshape(v.shape) if v.shape else np.asarray(x[slices[id(v)]][0])
        for v in model._variables
    }
    return dm.SolveResult(
        status=status,
        objective=float(r @ r),
        x=values,
        wall_time=wall,
        gap_certified=False,
        solver_stats=stats,
        algorithm_route="least_squares_trf",
        termination=termination,
        _model=model,
    )


# ─────────────────────────────────────────────────────────────
# Fisher information and parameter sensitivities (#2367)
# ─────────────────────────────────────────────────────────────

# Tolerance for deciding that an inequality constraint is active at the
# solution. An active inequality binds the states, so the equality-only
# implicit-function argument in :func:`fisher` no longer characterizes
# dz/dθ and the sensitivity is refused rather than silently computed from the
# equalities alone.
#
# This is the house absolute constraint tolerance (1e-6), not something
# tighter: a local NLP solve routinely stops a few times 1e-6 *inside* a
# constraint it is genuinely pressed against. Measured on the regression
# model in ``TestConstrainedModelFIM``, a binding ``z[0] <= 2`` settles at a
# residual of -4.4e-06. Judging that slack would classify a bound state as
# free and hand back exactly the wrong Jacobian, so the test errs toward
# refusing.
_ACTIVE_INEQUALITY_TOL = 1e-6

# Above this condition number the state Jacobian ∂g/∂z is solved, but the
# resulting sensitivities carry few correct digits, so the caller is warned.
_ILL_CONDITIONED_STATE_JACOBIAN = 1e12

# Below this many states the condition number of ∂g/∂z is computed exactly
# (dense SVD); above it, it is the 1-norm estimate from the sparse LU.
_DENSE_CONDITION_MAX = 500

_HESSIAN_MODES = ("gauss-newton", "observed")

# Rank decision on the Jacobi-scaled free FIM (#2741): an eigenvalue of
# ``S = D⁻¹ F D⁻¹`` (unit diagonal) at or below this fraction of the largest is
# a null direction. ``S`` is unit-invariant, so the decision no longer depends
# on parameter units. Measured on ``y = (a + r·b)·x`` (exactly unidentifiable),
# the roundoff eigenvalue of ``S`` grows with the number of response rows:
# 2.8e-17..8.9e-16 relative for 3..1000 rows and r in 1e-8..1e8. The 1000-row
# figure already exceeds numpy's ``n·eps`` default (4.4e-16 at n = 2), hence
# the wider margin. A cond(S) of 1e12 means a correlation within 1e-12 of ±1.
_FIM_RANK_RTOL = 1e-12

# A parameter whose squared loading on the discarded eigenvectors of ``S``
# exceeds this is part of an unidentified combination; its covariance row and
# column are ``nan`` rather than a pseudo-inverse artifact. A decoupled
# parameter's loading is roundoff (~eps²..eps).
_UNIDENTIFIED_LOADING_TOL = 1e-8


def _free_fim_inverse(F_ff: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Unit-invariant inverse of the free FIM block (#2741).

    Returns ``(cov, rank, unidentified)``. The rank is decided and the inverse
    taken on the Jacobi-scaled ``S = D⁻¹ F D⁻¹`` with ``D = sqrt|diag F|``, so
    rescaling a parameter (a change of units) changes neither the rank nor the
    relative standard errors. An unscaled ``matrix_rank`` read a well-posed
    model with a 1e8 parameter spread as rank-deficient, and ``pinv`` then gave
    standard errors ~17 orders of magnitude too small.

    Full rank: ``cov`` equals ``inv(F)`` to round-off. Rank-deficient: every
    parameter that loads on a discarded direction is flagged in
    ``unidentified`` and its row and column of ``cov`` are ``nan``; the rest is
    the scaled pseudo-inverse, which for a decoupled block is its exact inverse.
    Eigenvalues are judged by magnitude, so an indefinite observed-Hessian FIM
    keeps its signed inverse, as ``inv`` would give.
    """
    n = F_ff.shape[0]
    d = np.sqrt(np.abs(np.diag(F_ff)))
    # A zero diagonal entry with a nonzero off-diagonal (an indefinite observed
    # Hessian away from a minimum, e.g. [[0, 1], [1, 0]]) is not an uninformed
    # parameter: scale that row by its largest entry instead. Only an all-zero
    # row keeps d = 0 and is reported unidentified.
    row_max = np.max(np.abs(F_ff), axis=1) if n else np.zeros(0)
    d = np.where((d == 0) & (row_max > 0), np.sqrt(row_max), d)
    Dinv = np.zeros(n, dtype=np.float64)
    np.divide(1.0, d, out=Dinv, where=d > 0)
    S = Dinv[:, None] * F_ff * Dinv[None, :]
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    scale = float(np.max(np.abs(w))) if n else 0.0
    keep = np.abs(w) > _FIM_RANK_RTOL * scale if scale > 0 else np.zeros(n, dtype=bool)
    rank = int(keep.sum())
    S_inv = (V[:, keep] / w[keep]) @ V[:, keep].T
    cov = Dinv[:, None] * S_inv * Dinv[None, :]
    loading = np.sum(V[:, ~keep] ** 2, axis=1)
    unidentified = (loading > _UNIDENTIFIED_LOADING_TOL) | (d == 0)
    cov[unidentified, :] = np.nan
    cov[:, unidentified] = np.nan
    return cov, rank, unidentified


@dataclass
class FisherInformation:
    """Fisher information, sensitivities and covariance at one point of a model.

    Returned by :func:`fisher`. Every matrix is ordered by
    :attr:`parameter_names` (one entry per scalar parameter, array parameters
    flattened C-order as ``name[i]``).

    Attributes
    ----------
    parameter_names : list[str]
        Scalar parameter labels.
    parameter_values : numpy.ndarray
        Parameter values at the point, shape ``(p,)``.
    jacobian : numpy.ndarray
        Total derivative ``dy/dθ`` of the (flattened) responses, shape
        ``(n_responses, p)``. It follows the states along the equality
        constraints (see :func:`fisher`).
    sensitivities : numpy.ndarray
        Total derivative ``dx/dθ`` of every model variable, shape ``(n_x, p)``,
        in the model's flat variable order. Parameter rows are the identity,
        pinned (``lb == ub``) rows are zero.
    fim : numpy.ndarray
        The information matrix, shape ``(p, p)``: ``Jᵀ W J`` for
        ``hessian="gauss-newton"``, ``objective_scale · ∇²φ(θ)`` (the reduced
        Hessian of the model's objective) for ``hessian="observed"``.
    covariance : numpy.ndarray
        ``inv(fim)`` on the *free* parameters. Rows and columns of parameters in
        :attr:`active_bounds` are ``nan``: a Wald interval from the full
        inverse is not valid for a parameter sitting on its bound. When the
        free block is singular, the rows and columns of the parameters in an
        unidentified combination are ``nan`` too.
    active_bounds : dict[str, str]
        ``{name: "lower" | "upper" | "fixed"}`` for every parameter on a bound.
    free : numpy.ndarray
        Boolean mask, shape ``(p,)``: the parameters the covariance covers.
    rank : int
        Numerical rank of the free block of the FIM, decided on its
        Jacobi-scaled (unit-diagonal) form so that it does not depend on
        parameter units. When it is below ``free.sum()`` the free block is
        singular, a warning naming the unidentified parameters was raised, and
        their covariance rows and columns are ``nan``; the rest is the scaled
        pseudo-inverse.
    hessian : str
        ``"gauss-newton"`` or ``"observed"``.
    reduced_gradient : numpy.ndarray or None
        ``dφ/dθ``, the gradient of the model's (minimized) objective along the
        constraints, shape ``(p,)``. At a local minimum this is the bound
        multiplier of each active parameter bound (positive at a lower bound,
        negative at an upper one) and zero for a free parameter, so it stands in
        for bound duals the NLP solver withheld. ``None`` when the model has no
        objective.
    response_values : numpy.ndarray
        The flattened responses at the point.
    state_jacobian_condition : float or None
        Condition number of ∂g/∂z (exact for small systems, the 1-norm estimate
        otherwise); ``None`` when there are no states.
    """

    parameter_names: list[str]
    parameter_values: np.ndarray
    jacobian: np.ndarray
    sensitivities: np.ndarray
    fim: np.ndarray
    covariance: np.ndarray
    active_bounds: dict[str, str]
    free: np.ndarray
    rank: int
    hessian: str
    reduced_gradient: np.ndarray | None
    response_values: np.ndarray
    state_jacobian_condition: float | None

    @property
    def standard_errors(self) -> dict[str, float]:
        """Standard error per parameter (``nan`` for a parameter on a bound)."""
        se = np.sqrt(np.diag(self.covariance))
        return dict(zip(self.parameter_names, (float(s) for s in se)))


def _parameter_columns(
    params: list[Variable], slices: dict[int, slice]
) -> tuple[list[str], np.ndarray]:
    """Scalar parameter labels and their columns of the flat variable vector."""
    param_cols: list[int] = []
    param_names: list[str] = []
    for var in params:
        sl = slices.get(id(var))
        if sl is None:
            raise ValueError(f"parameter {var.name!r} is not a variable of this model")
        param_cols.extend(range(sl.start, sl.stop))
        if var.shape == ():
            param_names.append(var.name)
        else:
            param_names.extend(f"{var.name}[{i}]" for i in range(int(var.size)))
    if len(set(param_cols)) != len(param_cols):
        raise ValueError("a parameter Variable was passed more than once")
    return param_names, np.asarray(param_cols, dtype=np.int64)


def _bound_activity(
    names: list[str], theta: np.ndarray, lo: np.ndarray, hi: np.ndarray, bound_tol: float
) -> tuple[dict[str, str], np.ndarray]:
    """``({name: "lower" | "upper" | "fixed"}, free mask)`` of parameters at ``theta``."""
    active_bounds: dict[str, str] = {}
    free = np.ones(len(names), dtype=bool)
    for i, name in enumerate(names):
        if lo[i] == hi[i]:
            active_bounds[name] = "fixed"
        elif np.isfinite(lo[i]) and theta[i] - lo[i] <= bound_tol * max(1.0, abs(lo[i])):
            active_bounds[name] = "lower"
        elif np.isfinite(hi[i]) and hi[i] - theta[i] <= bound_tol * max(1.0, abs(hi[i])):
            active_bounds[name] = "upper"
        else:
            continue
        free[i] = False
    return active_bounds, free


def _flat_layout(model: Model) -> tuple[dict[int, slice], np.ndarray, np.ndarray]:
    """``({id(var): slice}, lb, ub)`` over the model's flat variable vector."""
    slices: dict[int, slice] = {}
    lbs, ubs = [], []
    offset = 0
    for v in model._variables:
        size = int(v.size)
        slices[id(v)] = slice(offset, offset + size)
        lbs.append(np.broadcast_to(np.asarray(v.lb, dtype=np.float64).ravel(), (size,)))
        ubs.append(np.broadcast_to(np.asarray(v.ub, dtype=np.float64).ravel(), (size,)))
        offset += size
    if not lbs:
        return slices, np.zeros(0), np.zeros(0)
    return slices, np.concatenate(lbs), np.concatenate(ubs)


def _point_vector(point: Any, model: Model) -> np.ndarray:
    """The flat ``x`` of a SolveResult, a ``{name: value}`` dict, or a flat array."""
    if isinstance(point, dm.SolveResult):
        if point.x is None:
            raise ValueError("The SolveResult has no solution vector (result.x is None).")
        values = point.x
    elif isinstance(point, dict):
        values = point
    else:
        x = np.asarray(point, dtype=np.float64).ravel()
        n = sum(int(v.size) for v in model._variables)
        if x.size != n:
            raise ValueError(f"point has {x.size} entries; the model has {n} variable columns")
        return x
    parts = []
    for v in model._variables:
        if v.name not in values:
            raise ValueError(f"point has no value for variable {v.name!r}")
        parts.append(
            np.broadcast_to(np.asarray(values[v.name], dtype=np.float64).ravel(), (int(v.size),))
        )
    return np.concatenate(parts) if parts else np.zeros(0)


def _normalize_responses(responses: Any) -> tuple[list[str], list[Expression]]:
    if isinstance(responses, dict):
        return list(responses.keys()), list(responses.values())
    if isinstance(responses, Expression):
        return ["y"], [responses]
    items = list(responses)
    return [f"y{i}" for i in range(len(items))], items


def _normalize_parameters(parameters: Any) -> list[Variable]:
    if isinstance(parameters, Variable):
        params = [parameters]
    elif isinstance(parameters, dict):
        params = list(parameters.values())
    else:
        params = list(parameters)
    for p in params:
        if not isinstance(p, Variable):
            raise TypeError(
                f"parameters must be Variables of the model; got {type(p).__name__}. "
                "Pass the whole Variable (an array Variable contributes one parameter "
                "per element)."
            )
    return params


def _per_response(value: Any, names: list[str], sizes: list[int], what: str) -> np.ndarray:
    """Broadcast ``value`` (scalar, flat array, or per-response dict) to the flat responses."""
    total = sum(sizes)
    if isinstance(value, dict):
        missing = set(names) - set(value)
        if missing:
            raise ValueError(f"{what} has no entry for response(s) {sorted(missing)}")
        parts = [
            np.broadcast_to(np.asarray(value[n], dtype=np.float64).ravel(), (s,))
            for n, s in zip(names, sizes)
        ]
        return np.concatenate(parts) if parts else np.zeros(0)
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1:
        return np.full(total, float(arr[0]))
    if arr.size != total:
        raise ValueError(f"{what} has {arr.size} entries; the responses flatten to {total}")
    return arr


def _response_jacobian(model: Model, exprs: list[Expression], x: np.ndarray, lb, ub):
    """``(values, sparse dy/dx, sizes)`` of the responses at ``x``."""
    evaluate, sizes = _response_evaluator(model, exprs, x, lb, ub)
    values, jac = evaluate(x)
    return values, jac, sizes


def _response_evaluator(model: Model, exprs: list[Expression], x: np.ndarray, lb, ub):
    """``(evaluate, sizes)``: ``evaluate(x) -> (values, sparse dy/dx)`` of the responses.

    Built once and called many times (the ``method="trf"`` route of
    :func:`estimate_parameters` calls it once per iteration). The POUNCE tape
    when it represents every response (no JAX), otherwise the legacy JAX
    compiler — the same fallback the NLP evaluator takes. ``x`` is only a
    template for the shape.
    """
    import scipy.sparse as sp

    from discopt._nl_expr_compiler import UnsupportedForTape, compile_to_nl_array
    from discopt._tape_nlp_evaluator import pounce_usable

    n = x.size
    if pounce_usable():
        try:
            arrays = [compile_to_nl_array(e, model).reshape(-1) for e in exprs]
        except UnsupportedForTape:
            arrays = None
        if arrays is not None:
            import pounce

            sizes = [int(a.size) for a in arrays]
            rows = [node for a in arrays for node in a.tolist()]
            if not rows:
                return (lambda xa: (np.zeros(0), sp.csr_matrix((0, n)))), sizes
            prob = pounce.build_nl_problem(
                n,
                pounce.NlExpr.const_(0.0),
                constraints=rows,
                x_l=np.asarray(lb, dtype=np.float64),
                x_u=np.asarray(ub, dtype=np.float64),
            )
            from discopt._tape_nlp_evaluator import pounce_structure

            r, c = pounce_structure(prob, "jacobian")
            r_idx = np.asarray(r, dtype=np.int64)
            c_idx = np.asarray(c, dtype=np.int64)
            m = len(rows)

            def evaluate_tape(xa):
                xa = np.asarray(xa, dtype=np.float64)
                vals = np.asarray(prob.jacobian(xa), dtype=np.float64)
                jac = sp.coo_matrix((vals, (r_idx, c_idx)), shape=(m, n)).tocsr()
                values = np.asarray(prob.constraints(xa), dtype=np.float64)
                return values, jac

            return evaluate_tape, sizes

    from discopt._optional_jax import require_jax

    require_jax(
        "discopt.estimate.fisher for a response the POUNCE tape cannot represent "
        "(dm.custom, dm.external, ...)"
    )
    import jax

    # The compiler the JAX NLP evaluator itself uses, so every node the solve
    # could evaluate (a ``dm.custom`` CustomCall included, #2603) has a Jacobian
    # here too. ``discopt.parametric``'s compiler covers a smaller node set.
    #
    # All responses go on one tape under one ``jax.jit``: a node they share (one
    # ODE solve indexed by every response) is evaluated once, and the Jacobian is
    # one compiled call instead of one eager ``jax.jacobian`` per response. #2603
    # measured the per-response form at 180 s of a 195 s estimate (30 responses
    # indexing one RK4 solve, 1158 XLA compiles).
    from discopt._relax.dag_compiler import (
        _build_param_index,
        _snapshot_params,
        compile_expressions_params,
    )

    if not exprs:
        return (lambda xa: (np.zeros(0), sp.csr_matrix((0, n)))), []
    params = _snapshot_params(model)
    fn = compile_expressions_params(exprs, model, _build_param_index(model))

    def flat_fn(xa):
        return jax.numpy.concatenate([jax.numpy.ravel(v) for v in fn(xa, params)])

    sizes = [int(np.prod(v.shape)) for v in jax.eval_shape(lambda xa: fn(xa, params), x)]
    m = int(sum(sizes))
    value_fn = jax.jit(flat_fn)
    # Forward mode costs one pass per column, reverse one per row.
    jac_fn = jax.jit((jax.jacfwd if n <= m else jax.jacrev)(flat_fn))

    def evaluate_jax(xa):
        xa = np.asarray(xa, dtype=np.float64)
        values = np.asarray(value_fn(xa), dtype=np.float64).ravel()
        J = np.asarray(jac_fn(xa), dtype=np.float64).reshape(m, n)
        return values, sp.csr_matrix(J)

    return evaluate_jax, sizes


def _exact_hessian_evaluator(model: Model, ev: Any) -> Any:
    """``ev``, or a fresh evaluator with the exact objective Hessian if ``ev`` is Gauss-Newton.

    ``hessian="observed"`` is the *exact* curvature; a Gauss-Newton evaluator
    (``Model._gauss_newton_hessian``) would hand back ``2 JᵀJ`` for the
    objective and silently turn the observed information into the expected one.
    """
    attr = getattr(ev, "is_gauss_newton", False)
    is_gn = bool(attr() if callable(attr) else attr)
    if not is_gn:
        return ev
    # Through the one evaluator funnel (#1063), with the flag cleared for the
    # build: both backends read it at construction, and it is part of the
    # evaluator-cache fingerprint, so this returns the exact-Hessian evaluator
    # cached under the flag-off key, never the Gauss-Newton one.
    from discopt._tape_nlp_evaluator import make_evaluator

    saved = getattr(model, "_gauss_newton_hessian", False)
    model._gauss_newton_hessian = False
    try:
        exact = make_evaluator(model)
    finally:
        model._gauss_newton_hessian = saved
    attr = getattr(exact, "is_gauss_newton", False)
    if bool(attr() if callable(attr) else attr):
        raise AssertionError(
            "make_evaluator returned a Gauss-Newton evaluator with the flag cleared; "
            "the observed information would be the expected one"
        )
    return exact


def _sparse_lagrangian_hessian(ev: Any, x: np.ndarray, obj_factor: float, lam: np.ndarray):
    """The full symmetric Lagrangian Hessian as CSR, from the lower-triangle COO."""
    import scipy.sparse as sp

    n = x.size
    rows, cols = ev.hessian_structure()
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(ev.evaluate_hessian_values(x, obj_factor, lam), dtype=np.float64)
    lower = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    strict = sp.tril(lower, k=-1)
    return (lower + strict.T).tocsr()


def _condition(G_z, lu) -> float:
    """Condition number of the square sparse ``G_z`` (exact when small)."""
    from scipy.sparse.linalg import LinearOperator, onenormest

    n = G_z.shape[0]
    if n <= _DENSE_CONDITION_MAX:
        return float(np.linalg.cond(G_z.toarray()))
    inv_op = LinearOperator(
        (n, n),
        matvec=lambda b: lu.solve(np.asarray(b, dtype=np.float64).ravel()),
        rmatvec=lambda b: lu.solve(np.asarray(b, dtype=np.float64).ravel(), trans="T"),
        dtype=np.float64,
    )
    return float(onenormest(G_z) * onenormest(inv_op))


def fisher(
    point: Any,
    parameters: Any,
    responses: Any,
    sigma: Any = 1.0,
    *,
    model: Model | None = None,
    hessian: str = "gauss-newton",
    n_reps: Any = None,
    objective_scale: float = 0.5,
    bound_tol: float = 1e-6,
    _responses_evaluator: tuple[Any, list[int]] | None = None,
    _objective_gradient: Any = None,
) -> FisherInformation:
    r"""Fisher information, ``dy/dθ`` and a bound-aware covariance at a model point.

    Works on any discopt model -- a hand-built one, a :class:`~discopt.dae.DAEBuilder`
    or :class:`~discopt.dae.MOLBuilder` transcription, or an
    :class:`ExperimentModel` -- after ``model.solve()`` (or at any feasible point
    you supply). The unknown parameters are model ``Variable``\ s; every other
    column that is not pinned at ``lb == ub`` is a *state*, which the model's
    equality constraints ``g(θ, z) = 0`` must determine. The responses follow θ
    through those states, so the derivative is the total one,

    .. math::
        \frac{dy}{d\theta} = \frac{\partial y}{\partial x}\,Z, \qquad
        Z = \frac{dx}{d\theta} = \begin{bmatrix} I \\ -G_z^{-1} G_\theta \\ 0
        \end{bmatrix}

    (parameters, states, pinned columns). ``G = ∂g/∂x`` comes from the tape's
    sparse Jacobian and ``G_z`` is factored once with a sparse LU
    (``scipy.sparse.linalg.splu``); no dense ``(m, n)`` matrix is ever formed,
    so a collocation or method-of-lines fit with ~10⁵-10⁶ rows is fine. No JAX
    is needed unless a response contains an expression the tape cannot represent.

    Parameters
    ----------
    point : SolveResult, dict, or numpy.ndarray
        Where to evaluate: a solve result (its model is used unless ``model`` is
        given), a ``{variable_name: value}`` dict, or the flat variable vector.
    parameters : Variable, list of Variable, or dict of str to Variable
        The unknown parameters θ.
    responses : Expression, list of Expression, or dict of str to Expression
        The measured predictions. Array-valued expressions are flattened.
    sigma : float, array, or dict, default 1.0
        Measurement standard deviation, broadcast to the flattened responses
        (a dict is keyed like ``responses``). Used for ``"gauss-newton"``.
    model : Model, optional
        Required when ``point`` is not a SolveResult.
    hessian : {"gauss-newton", "observed"}
        ``"gauss-newton"`` (expected information) is ``Jᵀ W J`` with
        ``W = diag(n_reps / sigma²)``. ``"observed"`` is
        ``objective_scale · ∇²φ(θ)``: the exact Hessian of the model's minimized
        objective along the constraints, ``Zᵀ ∇²ₓₓL Z`` with
        ``L = f + λᵀg`` and the multipliers from stationarity in the states,
        ``G_zᵀ λ = -∇_z f`` (so solver duals are not needed). It is exact at
        any feasible point, not only at the optimum.
    n_reps : float, array, or dict, optional
        Per-response replication counts multiplying the weights.
    objective_scale : float, default 0.5
        Factor from the objective's Hessian to the information. The default
        matches the deviance ``Σ ((y_obs - y)/σ)²`` that
        :func:`estimate_parameters` minimizes (``-2 log L`` up to a constant);
        use ``1.0`` if the objective is the negative log-likelihood itself.
    bound_tol : float, default 1e-6
        A parameter within ``bound_tol · max(1, |bound|)`` of a bound is on it.

    Returns
    -------
    FisherInformation

    Notes
    -----
    ``_responses_evaluator`` and ``_objective_gradient`` are for
    :func:`estimate_parameters`, which has built the response evaluator already
    and knows its own objective's gradient in closed form (#2625): the
    :func:`_response_evaluator` over ``responses`` in order, and
    ``grad(x, y, J_y)`` of the model's objective. With the gradient given, a
    model without constraints needs no evaluator of its own for
    ``hessian="gauss-newton"``.

    Raises
    ------
    ValueError
        If an inequality constraint is active, if the equality system is not
        square in the free states, or if ``∂g/∂z`` is singular: in each case
        ``dz/dθ`` is not determined by the equalities, and a partial derivative
        would be a silently wrong covariance rather than an approximate one.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    if hessian not in _HESSIAN_MODES:
        raise ValueError(f"hessian must be one of {_HESSIAN_MODES}; got {hessian!r}")
    if model is None:
        model = getattr(point, "_model", None)
        if model is None:
            raise ValueError("model= is required when point is not a solved SolveResult")

    params = _normalize_parameters(parameters)
    resp_names, resp_exprs = _normalize_responses(responses)
    slices, lb, ub = _flat_layout(model)
    x = _point_vector(point, model)
    n_x = x.size

    # Parameter columns and names.
    param_names, P = _parameter_columns(params, slices)
    p = P.size

    # Every column of x is exactly one of three things, and conflating the last
    # two is a bug that refuses well-posed models:
    #
    #   1. an unknown parameter θ            -> the columns we differentiate for
    #   2. a *pinned* variable (lb == ub)    -> data, not a state
    #   3. everything else                   -> a state z, which the equalities
    #                                           must determine from θ
    #
    # Case 2 is the design-input case: a multi-experiment campaign pins each
    # block's conditions with ``Variable.fix``. d(pinned)/dθ = 0, but counting
    # them as states would make the squareness test refuse a model whose actual
    # state system is square. The classification is on the box, so any fixed
    # column is handled by the same rule.
    pinned = lb == ub
    is_param = np.zeros(n_x, dtype=bool)
    is_param[P] = True
    S = np.flatnonzero(~is_param & ~pinned)

    # Bound activity of the parameters.
    theta = x[P]
    active_bounds, free = _bound_activity(param_names, theta, lb[P], ub[P], bound_tol)

    # Constraint rows: classify equalities, refuse an active inequality.
    from discopt.solver import _make_evaluator

    has_objective = model._objective is not None
    need_evaluator = bool(
        model._constraints or hessian == "observed" or _objective_gradient is None
    )
    ev = _make_evaluator(model) if has_objective and need_evaluator else None
    if not has_objective and (hessian == "observed" or model._constraints):
        raise ValueError(
            "fisher needs the model's objective to build its evaluator (and, for "
            "hessian='observed', to differentiate); set one with model.minimize()."
        )

    eq_rows: list[int] = []
    if ev is not None and ev.n_constraints:
        g = np.asarray(ev.evaluate_constraints(x), dtype=np.float64)
        active: list[str] = []
        for start, stop, con in ev.constraint_row_map():
            if con.sense == "==":
                eq_rows.extend(range(start, stop))
                continue
            residual = g[start:stop] - float(con.rhs)
            if con.sense == "<=":
                is_active = residual >= -_ACTIVE_INEQUALITY_TOL
            elif con.sense == ">=":
                is_active = residual <= _ACTIVE_INEQUALITY_TOL
            else:
                raise ValueError(
                    f"Constraint {con.name!r} has unrecognized sense {con.sense!r}; "
                    "cannot classify it for the parameter sensitivities."
                )
            if bool(np.any(is_active)):
                active.append(str(con.name))
        if active:
            raise ValueError(
                "Cannot compute exact parameter sensitivities: the inequality "
                f"constraint(s) {sorted(active)} are active at this point. An active "
                "inequality binds the state variables, so dz/dθ is not determined "
                "by the equality constraints alone and the Fisher Information "
                "Matrix would be wrong. Reformulate the active inequality as an "
                "equality, or relax it so it is slack at the solution."
            )

    # Z = dx/dθ.
    Z = np.zeros((n_x, p), dtype=np.float64)
    Z[P, np.arange(p)] = 1.0
    lu = None
    condition: float | None = None
    G = None
    if eq_rows:
        assert ev is not None
        G_all = ev.evaluate_sparse_jacobian(x)
        G = sp.csr_matrix(G_all)[np.asarray(eq_rows, dtype=np.int64)]
        n_eq = G.shape[0]
        if n_eq != S.size:
            raise ValueError(
                "Cannot compute exact parameter sensitivities: the model has "
                f"{n_eq} equality constraint row(s) but {S.size} free state "
                "variable(s), so the states are not determined by the constraints "
                "given the parameters. The Fisher Information Matrix needs a "
                "square, solvable state system; add the missing equations, or pin "
                f"the variables no equation determines. ({int(pinned.sum())} "
                "column(s) are pinned at lb == ub and were counted as data rather "
                "than states.)"
            )
        Gc = G.tocsc()
        G_z = Gc[:, S]
        G_theta = Gc[:, P].toarray()
        try:
            lu = splu(G_z.tocsc())
        except RuntimeError as exc:
            raise ValueError(
                "Cannot compute exact parameter sensitivities: the state Jacobian "
                "dg/dz is singular at this point, so dz/dtheta is not defined. The "
                "model does not determine its states uniquely from the parameters "
                "here."
            ) from exc
        dz = lu.solve(-G_theta) if p else np.zeros((S.size, 0))
        if not np.all(np.isfinite(dz)):
            raise ValueError(
                "Cannot compute exact parameter sensitivities: solving dg/dz for "
                "dz/dtheta produced non-finite values, so dg/dz is numerically "
                "singular at this point."
            )
        Z[S] = dz
        condition = _condition(G_z, lu)
        if condition > _ILL_CONDITIONED_STATE_JACOBIAN:
            warnings.warn(
                "State Jacobian dg/dz is ill-conditioned at this point (condition "
                f"number {condition:.3e}). The parameter sensitivities, and the "
                "covariance and standard errors derived from them, may carry few "
                "correct digits.",
                RuntimeWarning,
                stacklevel=2,
            )
    # With no equality rows (no constraints, or only inactive inequalities)
    # nothing locally determines the states, so their rows of Z stay zero: the
    # partial derivative is the total one.

    # Responses and their total Jacobian.
    if _responses_evaluator is None:
        y, J_y, sizes = _response_jacobian(model, resp_exprs, x, lb, ub)
    else:
        evaluate, sizes = _responses_evaluator
        y, J_y = evaluate(x)
    J = np.asarray(J_y @ Z, dtype=np.float64)

    # Multipliers from stationarity in the states, and the reduced gradient.
    reduced_gradient: np.ndarray | None = None
    lam_full: np.ndarray | None = None
    if ev is not None:
        grad = np.asarray(ev.evaluate_gradient(x), dtype=np.float64)
        lam_full = np.zeros(int(ev.n_constraints), dtype=np.float64)
        if lu is not None:
            lam_eq = lu.solve(-grad[S], trans="T")
            lam_full[np.asarray(eq_rows, dtype=np.int64)] = lam_eq
        reduced_gradient = np.asarray(Z.T @ grad, dtype=np.float64)
    elif has_objective:
        # No constraints (else ``ev`` was built): no multipliers, and the gradient
        # comes from the responses.
        grad = np.asarray(_objective_gradient(x, y, J_y), dtype=np.float64)
        lam_full = np.zeros(0, dtype=np.float64)
        reduced_gradient = np.asarray(Z.T @ grad, dtype=np.float64)

    if hessian == "gauss-newton":
        weights = 1.0 / _per_response(sigma, resp_names, sizes, "sigma") ** 2
        if n_reps is not None:
            weights = weights * _per_response(n_reps, resp_names, sizes, "n_reps")
        fim = np.asarray(J.T @ (weights[:, None] * J), dtype=np.float64)
    else:
        assert ev is not None and lam_full is not None
        ev_exact = _exact_hessian_evaluator(model, ev)
        H = _sparse_lagrangian_hessian(ev_exact, x, 1.0, lam_full)
        fim = float(objective_scale) * np.asarray(Z.T @ (H @ Z), dtype=np.float64)
        fim = 0.5 * (fim + fim.T)

    covariance = np.full((p, p), np.nan, dtype=np.float64)
    idx = np.flatnonzero(free)
    rank = 0
    if idx.size:
        F_ff = fim[np.ix_(idx, idx)]
        cov_ff, rank, unidentified = _free_fim_inverse(F_ff)
        if rank < idx.size:
            names = [param_names[i] for i in idx[unidentified]]
            warnings.warn(
                f"The Fisher information of the {idx.size} free parameter(s) is "
                f"singular (numerical rank {rank}); some parameter combination is "
                f"not identifiable from these responses. Unidentified: {names}; "
                "their covariance rows and columns are nan.",
                RuntimeWarning,
                stacklevel=2,
            )
        covariance[np.ix_(idx, idx)] = cov_ff

    return FisherInformation(
        parameter_names=param_names,
        parameter_values=np.asarray(theta, dtype=np.float64).copy(),
        jacobian=J,
        sensitivities=Z,
        fim=fim,
        covariance=covariance,
        active_bounds=active_bounds,
        free=free,
        rank=rank,
        hessian=hessian,
        reduced_gradient=reduced_gradient,
        response_values=y,
        state_jacobian_condition=condition,
    )
