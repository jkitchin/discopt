"""
Unified differentiable optimization: dispatch to LP/QP/NLP/MILP/MIQP solvers.

Provides a single entry point that classifies the problem, solves it with the
appropriate specialized solver, and returns a result whose ``gradient(param)`` is
``d(obj*)/d(param)`` by the envelope theorem, for every problem class; integer
variables are held at their optimal values. To differentiate through a solve inside
a JAX computation (``jax.grad``), use ``differentiable_lp`` / ``differentiable_qp`` or
the layers in ``pounce_layer``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Union, cast

import numpy as np

from discopt._relax.problem_classifier import (
    ProblemClass,
    classify_problem,
    extract_lp_data,
    extract_qp_data,
)
from discopt._relax.problem_classifier import (
    dense_A as _dense_A,
)
from discopt._relax.problem_classifier import (
    dense_Q as _dense_Q,
)
from discopt.modeling.core import Model, Parameter, objective_sense_sign

logger = logging.getLogger(__name__)


@dataclass
class UnifiedDiffResult:
    """Result from a differentiable solve.

    Attributes:
        status: Termination status.
        objective: Optimal objective value, in the model's own sense.
        x: Solution as flat array.
        x_dict: Solution as {var_name: array} dict.
        problem_class: Detected problem class.
        relaxation_obj: Continuous-relaxation objective (MILP/MIQP only).
    """

    status: str
    objective: float
    x: Optional[np.ndarray] = None
    x_dict: Optional[dict[str, np.ndarray]] = None
    problem_class: Optional[ProblemClass] = None
    relaxation_obj: Optional[float] = None
    _model: Optional[Model] = None
    _sensitivity: Optional[np.ndarray] = None

    def gradient(self, param: Parameter) -> Union[float, np.ndarray]:
        """Sensitivity of the optimal objective w.r.t. a parameter.

        The envelope theorem at this result's solution, with integer variables held
        at their optimal values (exact wherever that integer assignment stays
        optimal), as :func:`discopt._relax.differentiable.differentiable_solve`
        computes it. Computed on the first call and cached.

        Args:
            param: A Parameter from the solved model.

        Returns:
            d(obj*)/d(param), a float for a scalar parameter.

        Raises:
            ValueError: If there is no optimal solution to differentiate at, or
                ``param`` is not one of the model's parameters.
        """
        from discopt._relax.differentiable import _fixed_integer_sensitivity, _get_param_slice

        if self._model is None:
            raise ValueError("Gradient not available: no model is attached to this result.")
        if self.status != "optimal" or self.x_dict is None:
            raise ValueError(
                "gradient() needs an optimal solution to differentiate at; this solve "
                f"returned status {self.status!r}."
            )
        start, end = _get_param_slice(param, self._model)
        if self._sensitivity is None:
            self._sensitivity = _fixed_integer_sensitivity(self._model, self.x_dict)
        grad = self._sensitivity[start:end]
        if param.shape == () or end - start == 1:
            return float(grad[0])
        return grad.reshape(param.shape)

    def relaxation_objective(self) -> Optional[float]:
        """For MIP problems, return the continuous relaxation objective."""
        return self.relaxation_obj


def _lp_forward(lp_data) -> tuple[float, np.ndarray]:
    """Forward LP solve for the differentiable path: POUNCE's interior-point KKT
    solve, returning ``(obj, x)`` in the raw (no ``obj_const``) convention.

    This is the same interior-point forward solver ``differentiable_lp`` uses for
    its ``custom_jvp`` sensitivity (POUNCE returns the analytic center, so the KKT
    system stays nonsingular). The pure-JAX ``lp_ipm_solve`` it replaced was
    retired in #370 — differentiability comes from the implicit-KKT gradient, not
    from the forward solver. Raises ``ImportError`` if POUNCE is unavailable (the
    callers already wrap this in ``try``).
    """
    from discopt.solvers.lp_pounce import solve_lp_kkt

    obj, x, *_ = solve_lp_kkt(
        lp_data.c, cast(Any, _dense_A(lp_data.A_eq)), lp_data.b_eq, lp_data.x_l, lp_data.x_u
    )
    return float(obj), np.asarray(x)


def _qp_forward(qp_data) -> tuple[float, np.ndarray]:
    """Forward QP solve for the differentiable path: POUNCE's interior-point KKT
    solve, returning ``(obj, x)`` in the raw (no ``obj_const``) convention.

    The QP counterpart of :func:`_lp_forward`, and the same argument applies: the
    forward solver only has to produce the KKT point, because differentiability
    comes from the implicit-KKT JVP in ``differentiable_qp.qp_solve_jvp``, not
    from differentiating the solver's iterations. ``differentiable_qp`` has fed on
    ``solve_qp_kkt`` all along; this module's QP arm was simply never migrated
    when #370 moved the LP arm off ``lp_ipm_solve``, and kept calling the pure-JAX
    ``qp_ipm_solve`` as a forward solver, reading only ``.x``/``.obj``.

    Measured equivalence over 12 random strictly-convex QPs (SPD ``Q``, ``n`` in
    2..8): worst relative disagreement with ``qp_ipm_solve`` 1.28e-11, and
    POUNCE's point independently verified -- primal feasibility <= 4.4e-16, KKT
    stationarity residual <= 4.0e-15. Raises ``ImportError`` if POUNCE is
    unavailable (the callers already wrap this in ``try``).
    """
    from discopt.solvers.qp_pounce import solve_qp_kkt

    obj, x, *_ = solve_qp_kkt(
        cast(Any, _dense_Q(qp_data.Q)),
        qp_data.c,
        cast(Any, _dense_A(qp_data.A_eq)),
        qp_data.b_eq,
        qp_data.x_l,
        qp_data.x_u,
    )
    return float(obj), np.asarray(x)


def _unpack_solution(model: Model, x_flat):
    """Convert flat solution to {var_name: array} dict."""
    result = {}
    offset = 0
    for v in model._variables:
        size = v.size
        val = np.asarray(x_flat[offset : offset + size])
        if v.shape == () or v.shape == (1,):
            result[v.name] = val.reshape(v.shape) if v.shape == () else val
        else:
            result[v.name] = val.reshape(v.shape)
        offset += size
    return result


def differentiable_solve(
    model: Model,
    method: str = "auto",
) -> UnifiedDiffResult:
    """Solve a model and return a differentiable result.

    Classifies the problem and dispatches to the appropriate solver:
      - LP: POUNCE ``solve_lp_kkt``
      - QP: POUNCE ``solve_qp_kkt``
      - MILP / MIQP: branch and bound, plus the continuous relaxation's objective
      - NLP / MINLP: the ordinary ``Model.solve`` route

    The derivative is a post-solve step in every case: see
    :meth:`UnifiedDiffResult.gradient`.

    Args:
        model: A discopt Model with objective and constraints.
        method: "auto" to detect, or force "lp", "qp", "nlp", etc.

    Returns:
        UnifiedDiffResult with solution and gradient capabilities.
    """
    if method == "auto":
        problem_class = classify_problem(model)
    else:
        problem_class = ProblemClass(method)

    n_orig = sum(v.size for v in model._variables)
    # The extracted LP/QP data is the minimization form (``-f`` for a maximize model).
    sign = objective_sense_sign(model)

    if problem_class == ProblemClass.LP:
        lp_data = extract_lp_data(model)
        obj, x = _lp_forward(lp_data)
        x_flat = np.asarray(x[:n_orig])
        return UnifiedDiffResult(
            status="optimal",
            objective=sign * (obj + lp_data.obj_const),
            x=x_flat,
            x_dict=_unpack_solution(model, x_flat),
            problem_class=problem_class,
            _model=model,
        )

    elif problem_class == ProblemClass.QP:
        qp_data = extract_qp_data(model)
        # ``status`` is unconditionally "optimal" here for the same reason the LP
        # arm above does it: ``_qp_forward`` raises ``PounceKKTError`` rather than
        # returning a non-converged point, so reaching this line means the KKT
        # point is stationary. The old ``qp_ipm_solve`` call mapped its own
        # convergence code to "iteration_limit" and returned the unconverged
        # iterate anyway -- which, for a result whose purpose is to carry a
        # gradient, is the silently-wrong-gradient case ``solve_qp_kkt`` refuses.
        obj, x = _qp_forward(qp_data)
        x_flat = np.asarray(x[:n_orig])
        return UnifiedDiffResult(
            status="optimal",
            objective=sign * (obj + qp_data.obj_const),
            x=x_flat,
            x_dict=_unpack_solution(model, x_flat),
            problem_class=problem_class,
            _model=model,
        )

    elif problem_class in (ProblemClass.MILP, ProblemClass.MIQP):
        # Use the existing B&B solver, then compute relaxation gradient
        from discopt.solver import solve_model

        result = solve_model(model)
        relaxation_obj = None

        from discopt.solvers.lp_pounce import PounceKKTError

        # Compute LP/QP relaxation for gradient
        try:
            if problem_class == ProblemClass.MILP:
                lp_data = extract_lp_data(model)
                relax, _ = _lp_forward(lp_data)
                relaxation_obj = sign * (relax + lp_data.obj_const)
            else:
                qp_data = extract_qp_data(model)
                relax, _ = _qp_forward(qp_data)
                relaxation_obj = sign * (relax + qp_data.obj_const)
        except (ImportError, PounceKKTError) as exc:
            # #1520: narrowed. The forward solvers' documented declines -- POUNCE not
            # installed, or a KKT solve that did not converge (e.g. an unbounded or
            # infeasible continuous relaxation). The result then honestly reports
            # ``relaxation_obj=None``; any other exception is a defect and propagates.
            logger.debug(
                "relaxation objective unavailable for %s: %s: %s",
                problem_class,
                type(exc).__name__,
                exc,
            )

        x_flat = None
        x_dict = None
        if result.x is not None:
            x_dict = result.x
            parts = []
            for v in model._variables:
                parts.append(result.x[v.name].flatten())
            x_flat = np.concatenate(parts) if parts else None

        return UnifiedDiffResult(
            status=result.status,
            objective=result.objective if result.objective is not None else sign * float("inf"),
            x=x_flat,
            x_dict=x_dict,
            problem_class=problem_class,
            relaxation_obj=relaxation_obj,
            _model=model,
        )

    else:
        # NLP / MINLP — use existing solver
        from discopt.solver import solve_model

        result = solve_model(model)
        x_flat = None
        x_dict = None
        if result.x is not None:
            x_dict = result.x
            parts = []
            for v in model._variables:
                parts.append(result.x[v.name].flatten())
            x_flat = np.concatenate(parts) if parts else None

        return UnifiedDiffResult(
            status=result.status,
            objective=result.objective if result.objective is not None else sign * float("inf"),
            x=x_flat,
            x_dict=x_dict,
            problem_class=problem_class,
            _model=model,
        )
