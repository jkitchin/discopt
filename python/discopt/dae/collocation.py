"""Orthogonal collocation on finite elements for ODE/DAE transcription.

This module provides :class:`DAEBuilder`, which transcribes ordinary
differential equations (ODEs), index-1 differential-algebraic equations
(DAEs), and second-order ODEs into algebraic constraints compatible with
the discopt modeling API.

The user defines state, algebraic, and control variables, supplies an ODE/DAE
right-hand side as a Python callable that builds discopt expressions, and
calls :meth:`DAEBuilder.discretize` to generate all collocation and continuity
constraints automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from discopt.dae.polynomials import collocation_matrix
from discopt.modeling.core import Constant, MatMulExpression


class _Times(np.ndarray):
    """The times that a right-hand side receives: an array of floats. ``value`` is the same
    as a plain array, as a ``Constant`` has it, which is what a right-hand side received
    before."""

    @classmethod
    def of(cls, times: np.ndarray) -> "_Times":
        return np.asarray(times, dtype=np.float64).view(cls)

    @property
    def value(self) -> np.ndarray:
        return np.asarray(self)


@dataclass
class ContinuousSet:
    """A discretized time (or spatial) domain for dynamic optimization.

    Parameters
    ----------
    name : str
        Name of the independent variable (e.g. ``"t"``).
    bounds : tuple of float
        ``(t0, tf)`` domain boundaries.
    nfe : int
        Number of finite elements.
    ncp : int
        Number of collocation points per element (1-5).
    scheme : str
        ``"radau"`` or ``"legendre"``.
    element_boundaries : np.ndarray, optional
        Explicit element boundary points. When provided, ``nfe`` is inferred
        as ``len(element_boundaries) - 1`` and ``bounds`` is inferred from
        the first and last values. Must be sorted and strictly increasing.
    """

    name: str
    bounds: tuple[float, float]
    nfe: int
    ncp: int = 3
    scheme: str = "radau"
    element_boundaries: np.ndarray | None = None

    def __post_init__(self):
        if self.element_boundaries is not None:
            eb = np.asarray(self.element_boundaries, dtype=np.float64)
            if eb.ndim != 1 or len(eb) < 2:
                raise ValueError("element_boundaries must be a 1-D array with at least 2 entries")
            if not np.all(np.diff(eb) > 0):
                raise ValueError("element_boundaries must be sorted and strictly increasing")
            self.element_boundaries = eb
            self.nfe = len(eb) - 1
            self.bounds = (float(eb[0]), float(eb[-1]))


@dataclass
class StateVar:
    """Descriptor for a differential state variable."""

    name: str
    n_components: int = 1
    bounds: tuple[float, float] = (-1e20, 1e20)
    initial: float | np.ndarray | None = None


@dataclass
class AlgebraicVar:
    """Descriptor for an algebraic variable (no time derivative)."""

    name: str
    n_components: int = 1
    bounds: tuple[float, float] = (-1e20, 1e20)


@dataclass
class ControlVar:
    """Descriptor for a piecewise-constant control variable."""

    name: str
    n_components: int = 1
    bounds: tuple[float, float] = (-1e20, 1e20)


@dataclass
class _SecondOrderInfo:
    """Internal bookkeeping for a second-order state."""

    position_name: str
    velocity_name: str
    initial_velocity: float | np.ndarray | None = None


def validate_ode_rhs_keys(deriv_keys, states, *, builder: str) -> None:
    """Require the ODE RHS to supply a derivative for *exactly* the states.

    Shared by the collocation and finite-difference transcribers (C3). A missing
    key silently drops a differential state's dynamics, leaving it unconstrained
    (an under-determined transcription the solver will happily "optimize"); an
    unknown key is a user typo the caller expects to have taken effect. Both are
    refused loudly rather than approximated silently — per the development
    philosophy, a wrong certificate is worse than a loud error.

    Parameters
    ----------
    deriv_keys : iterable of str
        Keys of the dict returned by the user's RHS callable.
    states : iterable
        The declared differential states (each with a ``.name``).
    builder : str
        Human-readable transcriber name, for the error message.
    """
    expected = {sv.name for sv in states}
    got = set(deriv_keys)
    missing = expected - got
    unknown = got - expected
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"no derivative supplied for state(s) {sorted(missing)}")
        if unknown:
            parts.append(f"unknown key(s) {sorted(unknown)} match no declared state")
        raise ValueError(
            f"{builder} RHS keys do not match the declared states "
            f"(expected exactly {sorted(expected)}): " + "; ".join(parts) + "."
        )


class DAEBuilder:
    """Transcribe an ODE/DAE system into algebraic constraints via collocation.

    Parameters
    ----------
    model : discopt.Model
        The optimization model to add variables and constraints to.
    continuous_set : ContinuousSet
        The time domain and discretization parameters.
    """

    def __init__(self, model, continuous_set: ContinuousSet):
        self._model = model
        self._cs = continuous_set
        self._states: list[StateVar] = []
        self._algebraics: list[AlgebraicVar] = []
        self._controls: list[ControlVar] = []
        self._ode_rhs: Callable | None = None
        self._alg_rhs: Callable | None = None
        self._second_order_rhs: Callable | None = None
        self._second_order_info: list[_SecondOrderInfo] = []
        self._vars: dict[str, Any] = {}  # name -> Variable
        self._discretized = False

        # Precompute collocation data
        cs = self._cs
        self._A, self._w = collocation_matrix(cs.ncp, cs.scheme)
        if cs.element_boundaries is not None:
            self._h_vec = np.diff(cs.element_boundaries)
        else:
            h_uniform = (cs.bounds[1] - cs.bounds[0]) / cs.nfe
            self._h_vec = np.full(cs.nfe, h_uniform)

    def add_state(
        self,
        name: str,
        n_components: int = 1,
        bounds: tuple[float, float] = (-1e20, 1e20),
        initial: float | np.ndarray | None = None,
    ) -> StateVar:
        """Declare a first-order differential state variable.

        Parameters
        ----------
        name : str
            Variable name.
        n_components : int
            Number of components (for vector-valued states, e.g. spatial grid).
        bounds : tuple of float
            ``(lb, ub)`` bounds on the state. A bound that the dynamics hold the
            state *exactly* on (a coverage declared ``lb=0`` that starts at 0 and
            stays 0 until an input switches on) leaves an interior-point solver
            no strictly feasible region there, and the fit can stall at
            ``local_limit`` (#2366). Declare such a bound slightly outside the
            reachable values instead, e.g. ``lb=-1e-8`` on the state's scale; a
            mesh whose stage values undershoot it needs refining where the input
            switches on. When ``solver="pounce"`` stalls on such a bound it
            re-solves once with the bound moved outward by ``1e-8*max(1,|b|)``,
            projects the point back inside, and reports it only if it converged
            and passes discopt's 1e-6 feasibility check; either way it warns
            and sets ``result.pinned_bounds``. The re-solve may take as long
            as the stalled first solve, so the call can take up to twice its
            wall time; declaring ``lb=-1e-8`` saves the stalled solve.
        initial : float or np.ndarray, optional
            Initial condition at ``t0``. If given, the state is fixed at this
            value at the first time point.

        Returns
        -------
        StateVar
        """
        sv = StateVar(name, n_components, bounds, initial)
        self._states.append(sv)
        return sv

    def add_second_order_state(
        self,
        name: str,
        velocity_name: str | None = None,
        n_components: int = 1,
        bounds: tuple[float, float] = (-1e20, 1e20),
        initial: float | np.ndarray | None = None,
        initial_velocity: float | np.ndarray | None = None,
        velocity_bounds: tuple[float, float] = (-1e20, 1e20),
    ) -> StateVar:
        """Declare a second-order state (position + velocity).

        Internally creates two first-order states: the position ``name`` and
        velocity ``velocity_name`` (default ``"d{name}_dt"``). The coupling
        ``d(position)/dt = velocity`` is added automatically during
        discretization.

        Parameters
        ----------
        name : str
            Position variable name.
        velocity_name : str, optional
            Velocity variable name. Defaults to ``"d{name}_dt"``.
        n_components : int
            Number of components.
        bounds : tuple of float
            Bounds on the position variable.
        initial : float or np.ndarray, optional
            Initial position.
        initial_velocity : float or np.ndarray, optional
            Initial velocity.

        Returns
        -------
        StateVar
            The position state variable descriptor.
        """
        if velocity_name is None:
            velocity_name = f"d{name}_dt"

        pos_sv = self.add_state(name, n_components, bounds, initial)
        self.add_state(velocity_name, n_components, velocity_bounds, initial_velocity)

        self._second_order_info.append(_SecondOrderInfo(name, velocity_name, initial_velocity))
        return pos_sv

    def add_algebraic(
        self,
        name: str,
        n_components: int = 1,
        bounds: tuple[float, float] = (-1e20, 1e20),
    ) -> AlgebraicVar:
        """Declare an algebraic variable (no time derivative).

        Algebraic variables exist only at collocation points, not at element
        boundaries.

        Parameters
        ----------
        name : str
            Variable name.
        n_components : int
            Number of components.
        bounds : tuple of float
            ``(lb, ub)`` bounds.

        Returns
        -------
        AlgebraicVar
        """
        av = AlgebraicVar(name, n_components, bounds)
        self._algebraics.append(av)
        return av

    def add_control(
        self,
        name: str,
        n_components: int = 1,
        bounds: tuple[float, float] = (-1e20, 1e20),
    ) -> ControlVar:
        """Declare a piecewise-constant control variable.

        Controls are constant within each finite element, shape ``(nfe,)`` or
        ``(nfe, n_components)``.

        Parameters
        ----------
        name : str
            Variable name.
        n_components : int
            Number of components.
        bounds : tuple of float
            ``(lb, ub)`` bounds.

        Returns
        -------
        ControlVar
        """
        cv = ControlVar(name, n_components, bounds)
        self._controls.append(cv)
        return cv

    def set_ode(self, rhs: Callable) -> None:
        """Set the first-order ODE right-hand side.

        Parameters
        ----------
        rhs : callable
            ``rhs(t, states, algebraics, controls) -> dict[str, Expression]``
            where each key is a state name and the value is its time derivative
            expression. ``states``, ``algebraics``, and ``controls`` are dicts
            mapping variable names to discopt expressions at the
            collocation points. ``rhs`` is called once for all of them: ``t`` is the
            array of their times, shape ``(nfe, ncp)``, so ``np.sin(t)``,
            ``np.interp(t, ...)`` and ``np.where(t < 1, ...)`` give time-dependent
            coefficients.
        """
        self._ode_rhs = rhs

    def set_algebraic(self, rhs: Callable) -> None:
        """Set the algebraic equations (for index-1 DAEs).

        Parameters
        ----------
        rhs : callable
            ``rhs(t, states, algebraics, controls) -> dict[str, Expression]``
            where each value is constrained ``== 0`` at every collocation point.
        """
        self._alg_rhs = rhs

    def set_second_order_ode(self, rhs: Callable) -> None:
        """Set the second-order ODE right-hand side (acceleration).

        Parameters
        ----------
        rhs : callable
            ``rhs(t, positions, velocities, algebraics, controls) -> dict``
            where keys are position state names and values are acceleration
            expressions. The velocity coupling ``dx/dt = v`` is automatic.
            ``positions`` also holds the first-order states of a mixed system
            (:meth:`add_state`), and ``velocities`` is keyed by velocity name.
        """
        self._second_order_rhs = rhs

    def discretize(self) -> dict[str, object]:
        """Generate all variables and constraints.

        Creates discopt variables for all states, algebraics, and controls,
        then adds collocation and continuity constraints to the model.

        Returns
        -------
        dict[str, Variable]
            All created discopt variables, keyed by name.
        """
        if self._discretized:
            raise RuntimeError("DAEBuilder.discretize() has already been called")
        self._discretized = True

        m = self._model
        cs = self._cs

        # Create state variables: shape (nfe, ncp+1) or (nfe, ncp+1, n_comp)
        for sv in self._states:
            shape: tuple[int, ...] = (cs.nfe, cs.ncp + 1)
            if sv.n_components > 1:
                shape = (cs.nfe, cs.ncp + 1, sv.n_components)

            lb = np.full(shape, sv.bounds[0], dtype=np.float64)
            ub = np.full(shape, sv.bounds[1], dtype=np.float64)
            if sv.initial is not None:
                if sv.n_components == 1:
                    lb[0, 0] = sv.initial
                    ub[0, 0] = sv.initial
                else:
                    lb[0, 0, ...] = sv.initial
                    ub[0, 0, ...] = sv.initial

            self._vars[sv.name] = m.continuous(f"{cs.name}_{sv.name}", shape=shape, lb=lb, ub=ub)

        # Create algebraic variables: shape (nfe, ncp) or (nfe, ncp, n_comp)
        for av in self._algebraics:
            ashape: tuple[int, ...] = (cs.nfe, cs.ncp)
            if av.n_components > 1:
                ashape = (cs.nfe, cs.ncp, av.n_components)

            self._vars[av.name] = m.continuous(
                f"{cs.name}_{av.name}",
                shape=ashape,
                lb=av.bounds[0],
                ub=av.bounds[1],
            )

        # Create control variables: shape (nfe,) or (nfe, n_comp)
        for cv in self._controls:
            cshape: tuple[int, ...] = (cs.nfe,)
            if cv.n_components > 1:
                cshape = (cs.nfe, cv.n_components)

            self._vars[cv.name] = m.continuous(
                f"{cs.name}_{cv.name}",
                shape=cshape,
                lb=cv.bounds[0],
                ub=cv.bounds[1],
            )

        # Build second-order ODE wrapper if needed
        if self._second_order_rhs is not None:
            self._build_second_order_wrapper()

        # Generate collocation constraints
        self._add_collocation_constraints()

        # Generate algebraic constraints
        if self._alg_rhs is not None:
            self._add_algebraic_constraints()

        # Generate continuity constraints (for Legendre scheme)
        if cs.scheme == "legendre":
            self._add_continuity_constraints_legendre()
        else:
            # Radau: continuity via last collocation point = next element start
            self._add_continuity_constraints_radau()

        return dict(self._vars)

    def _build_second_order_wrapper(self):
        """Wrap the second-order ODE RHS into a first-order ODE RHS."""
        accel_rhs = self._second_order_rhs
        so_info = {info.position_name: info for info in self._second_order_info}
        existing_ode = self._ode_rhs

        def combined_rhs(t, states, algebraics, controls):
            derivs = {}

            # Velocity coupling: d(position)/dt = velocity
            for info in self._second_order_info:
                derivs[info.position_name] = states[info.velocity_name]

            # Acceleration from user-supplied RHS
            # The first-order states of a mixed system go with the positions: the
            # acceleration may depend on them.
            rates = {info.velocity_name for info in self._second_order_info}
            positions = {name: x for name, x in states.items() if name not in rates}
            velocities = {
                info.velocity_name: states[info.velocity_name] for info in self._second_order_info
            }
            accels = accel_rhs(t, positions, velocities, algebraics, controls)
            for pos_name, accel_expr in accels.items():
                vel_name = so_info[pos_name].velocity_name
                derivs[vel_name] = accel_expr

            # Include any existing first-order ODE terms
            if existing_ode is not None:
                first_order = existing_ode(t, states, algebraics, controls)
                derivs.update(first_order)

            return derivs

        self._ode_rhs = combined_rhs

    def _build_vec_dicts(self):
        """Construct state/algebraic/control dicts with vector-shaped entries.

        Scalar states (``n_components == 1``) become shape ``(nfe, ncp)``
        IndexExpressions covering all finite elements and collocation points
        at once. Scalar controls are reshaped to ``(nfe, 1)`` so element-wise
        multiplication with ``(nfe, ncp)`` state/algebraic expressions
        broadcasts correctly. Multi-component variables are represented as
        Python lists of vector-shaped IndexExpressions, preserving the
        per-component access pattern the scalar path used.
        """
        states_vec: dict[str, Any] = {}
        for sv in self._states:
            var = self._vars[sv.name]
            if sv.n_components == 1:
                states_vec[sv.name] = var[:, 1:]  # (nfe, ncp)
            else:
                states_vec[sv.name] = [var[:, 1:, c] for c in range(sv.n_components)]

        alg_vec: dict[str, Any] = {}
        for av in self._algebraics:
            var = self._vars[av.name]
            if av.n_components == 1:
                alg_vec[av.name] = var[:, :]  # (nfe, ncp)
            else:
                alg_vec[av.name] = [var[:, :, c] for c in range(av.n_components)]

        ctrl_vec: dict[str, Any] = {}
        for cv in self._controls:
            var = self._vars[cv.name]
            if cv.n_components == 1:
                ctrl_vec[cv.name] = var[:, None]  # (nfe, 1) broadcasts over ncp
            else:
                ctrl_vec[cv.name] = [var[:, c, None] for c in range(cv.n_components)]

        return states_vec, alg_vec, ctrl_vec

    def _add_collocation_constraints(self):
        """Add collocation equations for all finite elements and states.

        Emits one vector-valued constraint per (state, component) of shape
        ``(nfe, ncp)``. The left-hand side ``sum_k A[j, k] * x[i, k]`` is
        built as a single ``MatMulExpression`` (``x @ A.T``), and the RHS
        ``h_i * f(...)`` is built by broadcasting ``Constant(h_vec)`` against
        the vectorized derivative expression returned from ``rhs_fn``. The
        ``rhs_fn`` callable is invoked exactly once with vector-shaped
        state/algebraic/control dicts rather than per ``(i, j)``.
        """
        m = self._model
        cs = self._cs
        A = self._A
        rhs_fn = self._ode_rhs

        # C3(a): second-order state(s) declared but no acceleration RHS set. The
        # wrapper that would populate `_ode_rhs` was never built, so dynamics
        # would be silently skipped. Refuse loudly.
        if self._second_order_info and self._second_order_rhs is None:
            raise RuntimeError(
                "Second-order state(s) "
                f"{[i.position_name for i in self._second_order_info]} were declared with "
                "add_second_order_state() but no second-order ODE was set. "
                "Call set_second_order_ode()."
            )

        if rhs_fn is None:
            raise RuntimeError("No ODE RHS set. Call set_ode() or set_second_order_ode().")

        tp = self._element_points()  # (nfe, ncp+1)
        t_arg = _Times.of(tp[:, 1:])  # (nfe, ncp)
        h_col = Constant(np.asarray(self._h_vec, dtype=np.float64).reshape(-1, 1))  # (nfe, 1)
        A_T = Constant(np.asarray(A, dtype=np.float64).T)  # (ncp+1, ncp)

        states_vec, alg_vec, ctrl_vec = self._build_vec_dicts()
        derivs = rhs_fn(t_arg, states_vec, alg_vec, ctrl_vec)
        # C3(b): every differential state must get a derivative, and no stray keys.
        validate_ode_rhs_keys(derivs.keys(), self._states, builder="collocation ODE")

        constraints = []
        for sv in self._states:
            var = self._vars[sv.name]
            if sv.n_components == 1:
                # LHS shape (nfe, ncp) = var @ A.T
                lhs = MatMulExpression(var, A_T)
                rhs_expr = h_col * derivs[sv.name]  # (nfe, 1) * (nfe, ncp) → (nfe, ncp)
                constraints.append(lhs == rhs_expr)
            else:
                for c in range(sv.n_components):
                    lhs = MatMulExpression(var[:, :, c], A_T)
                    rhs_expr = h_col * derivs[sv.name][c]
                    constraints.append(lhs == rhs_expr)

        if constraints:
            m.subject_to(constraints, name=f"{cs.name}_collocation")

    def _add_algebraic_constraints(self):
        """Add algebraic equations at all collocation points.

        Emits one vector-valued constraint of shape ``(nfe, ncp)`` per
        algebraic residual returned by the user-supplied callable.
        """
        m = self._model
        cs = self._cs
        tp = self._element_points()
        t_arg = _Times.of(tp[:, 1:])

        states_vec, alg_vec, ctrl_vec = self._build_vec_dicts()
        residuals = self._alg_rhs(t_arg, states_vec, alg_vec, ctrl_vec)

        constraints = [expr == 0 for expr in residuals.values()]
        if constraints:
            m.subject_to(constraints, name=f"{cs.name}_algebraic")

    def _add_continuity_constraints_radau(self):
        """Add inter-element continuity for Radau scheme.

        For Radau, the last collocation point is at tau=1, so
        ``x[i+1, 0] = x[i, ncp]``. Emitted as one vector constraint per
        state (or per state-component for vector-valued states).
        """
        m = self._model
        cs = self._cs
        if cs.nfe <= 1:
            return
        constraints = []

        for sv in self._states:
            var = self._vars[sv.name]
            if sv.n_components == 1:
                constraints.append(var[1:, 0] == var[:-1, cs.ncp])
            else:
                for c in range(sv.n_components):
                    constraints.append(var[1:, 0, c] == var[:-1, cs.ncp, c])

        if constraints:
            m.subject_to(constraints, name=f"{cs.name}_continuity")

    def _add_continuity_constraints_legendre(self):
        """Add inter-element continuity for Legendre scheme.

        Legendre points don't include tau=1, so we interpolate
        ``x[i+1, 0] = sum_k w[k] * x[i, k]``. Built as a single
        ``MatMulExpression`` per (state, component) using ``var @ w``.
        """
        m = self._model
        cs = self._cs
        if cs.nfe <= 1:
            return
        w = np.asarray(self._w, dtype=np.float64).reshape(-1, 1)  # (ncp+1, 1)
        w_const = Constant(w)
        constraints = []

        for sv in self._states:
            var = self._vars[sv.name]
            if sv.n_components == 1:
                # var[:-1, :] has shape (nfe-1, ncp+1); @ w → (nfe-1, 1)
                interp = MatMulExpression(var[:-1, :], w_const)
                # var[1:, 0:1] has shape (nfe-1, 1) to match
                constraints.append(var[1:, 0:1] == interp)
            else:
                for c in range(sv.n_components):
                    interp = MatMulExpression(var[:-1, :, c], w_const)
                    constraints.append(var[1:, 0:1, c] == interp)

        if constraints:
            m.subject_to(constraints, name=f"{cs.name}_continuity")

    def get_state(self, name: str):
        """Get the discopt Variable for a state by name.

        Parameters
        ----------
        name : str
            State variable name as passed to :meth:`add_state`.

        Returns
        -------
        Variable
        """
        if name not in self._vars:
            raise KeyError(f"Unknown variable {name!r}")
        return self._vars[name]

    def time_points(self) -> np.ndarray:
        """Return all time points as a flat array.

        Returns
        -------
        np.ndarray
            Unique, sorted time points across all elements.
        """
        tp = self._element_points()  # (nfe, ncp+1)
        flat = tp.ravel()
        return np.unique(flat)

    def integral(self, integrand: Callable) -> object:
        """Build a quadrature expression for an integral objective.

        Uses the collocation quadrature weights to approximate:
            integral_{t0}^{tf} f(t, x, z, u) dt

        Parameters
        ----------
        integrand : callable
            ``integrand(t, states, algebraics, controls) -> Expression``
            evaluated at each collocation point.

        Returns
        -------
        Expression
            A single expression suitable for use in ``m.minimize()``.

        Raises
        ------
        RuntimeError
            If called before :meth:`discretize` -- the quadrature is built over
            the discretized state variables, which do not exist yet (#1620;
            this used to surface as a bare ``KeyError`` on the state name).
        """
        if not self._discretized:
            raise RuntimeError("Call discretize() before integral()")
        cs = self._cs
        tp = self._element_points()

        # Quadrature weights from the collocation scheme
        qw = self._quadrature_weights()

        terms = []
        for i in range(cs.nfe):
            h_i = float(self._h_vec[i])
            for j in range(cs.ncp):
                t_val = tp[i, j + 1]
                states_ij = self._state_dict_at(i, j + 1)
                alg_ij = self._algebraic_dict_at(i, j)
                ctrl_ij = self._control_dict_at(i)
                f_val = integrand(t_val, states_ij, alg_ij, ctrl_ij)
                terms.append(h_i * float(qw[j]) * f_val)

        result = terms[0]
        for t in terms[1:]:
            result = result + t
        return result

    def _node_times(self, name: str) -> np.ndarray:
        """The times at which variable ``name`` has a value, one row per element.

        A state has one at the start of the element and at each collocation point, an
        algebraic variable at the collocation points only. A control has one value per
        element, given here at its start.
        """
        tp = self._element_points()
        if any(av.name == name for av in self._algebraics):
            return tp[:, 1:]
        return tp[:, :1] if self._is_control(name) else tp

    def _is_control(self, name: str) -> bool:
        return any(cv.name == name for cv in self._controls)

    def _node_value(self, name: str, elem: int, k: int, component: int | None) -> Any:
        """Variable ``name`` at the ``k``-th of its times (:meth:`_node_times`) in ``elem``."""
        at = (elem,) if self._is_control(name) else (elem, k)
        return self._vars[name][at if component is None else (*at, component)]

    def extract_solution(self, result, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Extract time series from a solve result.

        Parameters
        ----------
        result : SolveResult
            Result from ``model.solve()``.
        name : str
            Name of a state, an algebraic variable or a control.

        Returns
        -------
        t : np.ndarray
            Time points: of an algebraic variable the collocation points, and of a control,
            which is constant within an element, the start of each element.
        x : np.ndarray
            Values at these points.
        """
        times = self._node_times(name)
        val = np.asarray(result.value(self._vars[name]))
        if self._is_control(name):
            val = val[:, None]
        # The start of an element is the end of the one before it.
        first = 1 if times.shape[1] == self._cs.ncp + 1 else 0
        t = [times[0], *(row[first:] for row in times[1:])]
        x = [val[0], *(row[first:] for row in val[1:])]
        return np.concatenate(t), np.concatenate(x)

    def state_at(
        self,
        state_name: str,
        t: float,
        component: int | None = None,
    ) -> Any:
        """Return an expression for a state evaluated at an arbitrary time ``t``.

        The state is reconstructed by evaluating the collocation polynomial of
        the finite element that contains ``t``:

            ``x(t) = sum_k  L_k(t) * var[elem, k]``

        where ``L_k`` are the Lagrange basis polynomials through the element's
        node times. This is exact to the collocation order (no node-spacing
        error), making it the right primitive for observation operators, event
        constraints, path outputs, and time-accurate measurement fitting.

        Must be called after :meth:`discretize`.

        Parameters
        ----------
        state_name : str
            Name of the state variable. For an algebraic variable the polynomial goes
            through its values at the collocation points; a control has the value of the
            element.
        t : float
            Time at which to evaluate the state. Values outside the domain are
            clamped to the nearest element (the polynomial then extrapolates).
        component : int, optional
            For vector-valued states, which component to evaluate.

        Returns
        -------
        Expression
            A discopt expression for the interpolated state value.
        """
        if not self._discretized:
            raise RuntimeError("Call discretize() before state_at()")
        if state_name not in self._vars:
            raise KeyError(f"Unknown state {state_name!r}")

        from discopt.dae.polynomials import lagrange_basis

        t = float(t)
        elem = self._locate_element(t)
        nodes = self._node_times(state_name)[elem]  # node times of the containing element

        expr = None
        for k in range(nodes.size):
            coeff = float(lagrange_basis(nodes, t, k))
            term = coeff * self._node_value(state_name, elem, k, component)
            expr = term if expr is None else expr + term
        return expr

    def least_squares(
        self,
        state_name: str,
        t_data: np.ndarray,
        y_data: np.ndarray,
        component: int | None = None,
        interpolate: bool = True,
    ) -> object:
        """Build a sum-of-squared-residuals expression for parameter estimation.

        Returns ``sum((x(t_data[i]) - y_data[i])^2)`` as a discopt expression
        suitable for ``m.minimize()``.

        Must be called after :meth:`discretize`.

        Parameters
        ----------
        state_name : str
            Name of the state variable, algebraic variable or control to fit.
        t_data : np.ndarray
            Measurement times, shape ``(n_obs,)``.
        y_data : np.ndarray
            Observed values, shape ``(n_obs,)``.
        component : int, optional
            For vector-valued states, which component to fit.
        interpolate : bool, default True
            If ``True`` (default), evaluate the model at the exact measurement
            time by interpolating the element's collocation polynomial (see
            :meth:`state_at`). This is exact to the collocation order and
            removes the time-misalignment bias that arises when measurements do
            not coincide with collocation nodes. If ``False``, fall back to the
            legacy behavior of snapping each measurement to the nearest
            collocation node (kept for backwards compatibility).

        Returns
        -------
        Expression
        """
        if not self._discretized:
            raise RuntimeError("Call discretize() before least_squares()")
        if state_name not in self._vars:
            raise KeyError(f"Unknown state {state_name!r}")

        t_data = np.asarray(t_data, dtype=np.float64)
        y_data = np.asarray(y_data, dtype=np.float64)

        terms = []
        if interpolate:
            for i in range(len(t_data)):
                x_expr = self.state_at(state_name, float(t_data[i]), component)
                terms.append((x_expr - float(y_data[i])) ** 2)
        else:
            tp = self._node_times(state_name)
            for i in range(len(t_data)):
                if self._is_control(state_name):
                    elem, node = self._locate_element(float(t_data[i])), 0
                else:
                    elem, node = divmod(int(np.argmin(np.abs(tp - t_data[i]))), tp.shape[1])
                x_expr = self._node_value(state_name, elem, node, component)
                terms.append((x_expr - float(y_data[i])) ** 2)

        result = terms[0]
        for t in terms[1:]:
            result = result + t
        return result

    # ── Post-solve mesh diagnostics (#2365) ──

    def _node_taus(self) -> tuple[np.ndarray, np.ndarray]:
        """``(nodes, cp)``: the element's node set ``[0, cp...]`` and its collocation points."""
        from discopt.dae.polynomials import legendre_roots, radau_roots

        cs = self._cs
        cp = radau_roots(cs.ncp) if cs.scheme == "radau" else legendre_roots(cs.ncp)
        return np.concatenate([[0.0], cp]), cp

    def error_estimate(
        self,
        result,
        *,
        atol: float = 1e-6,
        rtol: float = 1e-3,
        check_per_interval: int = 2,
        bound_tol: float = 1e-9,
        warn: bool = True,
    ):
        """Estimate the discretization error of a solve, per element and state (#2365).

        The collocation equations hold only at the collocation points. This
        evaluates the *defect* of each state's collocation polynomial,
        ``r(t) = x_p'(t) - f(t, x_p(t), z_p(t), u)``, at ``check_per_interval``
        points inside every gap between the element's nodes, using the solved
        values of every variable the right-hand side refers to (parameters being
        estimated included). The per-element estimate is ``h_i * max |r|``: to
        first order (Gronwall on ``x_p - x``), a bound on the state error element
        ``i`` adds. Residual control of this kind is the mesh-assessment basis in
        :cite:t:`Biegler2010`, ch. 10; it is conservative on stiff, damped states.

        It also records every check point at which the polynomial leaves the
        state's declared bounds (by more than ``bound_tol * (1 + |bound|)``)
        while the nodes stay inside, which is how undershoot through a fast
        transient shows up.

        Parameters
        ----------
        result : SolveResult
            Result of solving the model this builder discretized.
        atol, rtol : float
            An element is out of tolerance for a state component when
            ``h_i * max |r| > atol + rtol * max_t |x(t)|``.
        check_per_interval : int
            Check points per gap between consecutive nodes.
        bound_tol : float
            Relative slack before a polynomial value counts as outside a bound.
        warn : bool
            Emit a :class:`~discopt.dae.mesh.MeshAdequacyWarning` when any
            element is flagged.

        Returns
        -------
        MeshErrorEstimate
        """
        from discopt.dae.mesh import (
            BoundExcursion,
            MeshErrorEstimate,
            _evaluate,
            _flat_solution,
            check_points,
            lagrange_matrices,
            warn_if_inadequate,
        )
        from discopt.dae.polynomials import lagrange_basis

        if not self._discretized:
            raise RuntimeError("Call discretize() before error_estimate()")
        if self._ode_rhs is None:
            raise RuntimeError("No ODE RHS set; there is nothing to estimate.")

        cs = self._cs
        nfe, ncp = cs.nfe, cs.ncp
        x_flat = _flat_solution(self._model, result)
        nodes, cp = self._node_taus()
        pts = check_points(nodes, check_per_interval)  # (P,) on [0, 1]
        P = pts.size
        L, dL = lagrange_matrices(nodes, pts)  # (P, ncp+1)
        h = np.asarray(self._h_vec, dtype=np.float64)
        eb = self._element_boundaries()
        t_chk = eb[:-1, None] + h[:, None] * pts[None, :]  # (nfe, P)

        def node_vals(name):
            return np.asarray(result.value(self._vars[name]), dtype=np.float64)

        # Interpolated states (values and time derivatives) at the check points.
        x_chk: dict[str, np.ndarray] = {}
        dx_chk: dict[str, np.ndarray] = {}
        state_vals: dict[str, np.ndarray] = {}
        for sv in self._states:
            v = node_vals(sv.name)  # (nfe, ncp+1[, nc])
            state_vals[sv.name] = v
            x_chk[sv.name] = np.einsum("pk,ik...->ip...", L, v)
            dx_chk[sv.name] = np.einsum("pk,ik...->ip...", dL, v) / h.reshape(
                (nfe, 1) + (1,) * (v.ndim - 2)
            )

        # Algebraics live on the collocation points only: interpolate through them.
        La = (
            np.ones((P, 1))
            if ncp == 1
            else np.array([[lagrange_basis(cp, float(t), k) for k in range(ncp)] for t in pts])
        )
        z_chk = {
            av.name: np.einsum("pk,ik...->ip...", La, node_vals(av.name)) for av in self._algebraics
        }

        def as_dict(arrs: dict[str, np.ndarray], specs):
            out: dict[str, Any] = {}
            for spec in specs:
                a = arrs[spec.name]
                out[spec.name] = (
                    Constant(a)
                    if spec.n_components == 1
                    else [
                        Constant(np.ascontiguousarray(a[..., c])) for c in range(spec.n_components)
                    ]
                )
            return out

        ctrl: dict[str, Any] = {}
        for cvar in self._controls:
            u = node_vals(cvar.name)  # (nfe[, nc])
            ctrl[cvar.name] = (
                Constant(u.reshape(nfe, 1))
                if cvar.n_components == 1
                else [Constant(u[:, c].reshape(nfe, 1)) for c in range(cvar.n_components)]
            )

        derivs = self._ode_rhs(
            _Times.of(t_chk), as_dict(x_chk, self._states), as_dict(z_chk, self._algebraics), ctrl
        )
        validate_ode_rhs_keys(derivs.keys(), self._states, builder="collocation ODE")

        error: dict[str, np.ndarray] = {}
        scaled: dict[str, np.ndarray] = {}
        excursions: list[BoundExcursion] = []
        element_error = np.zeros(nfe)
        for sv in self._states:
            nc = sv.n_components
            if nc == 1:
                f = _evaluate(derivs[sv.name], self._model, x_flat, (nfe, P))[..., None]
            else:
                f = np.stack(
                    [
                        _evaluate(derivs[sv.name][c], self._model, x_flat, (nfe, P))
                        for c in range(nc)
                    ],
                    axis=-1,
                )
            dx = dx_chk[sv.name].reshape(nfe, P, nc)
            xc = x_chk[sv.name].reshape(nfe, P, nc)
            err = h[:, None] * np.max(np.abs(dx - f), axis=1)  # (nfe, nc)
            scale = np.max(np.abs(state_vals[sv.name].reshape(nfe, ncp + 1, nc)), axis=(0, 1))
            sc = err / (atol + rtol * scale[None, :])
            element_error = np.maximum(element_error, np.max(sc, axis=1))
            error[sv.name] = err[:, 0] if nc == 1 else err
            scaled[sv.name] = sc[:, 0] if nc == 1 else sc

            lb, ub = sv.bounds
            for bound, side in ((lb, -1.0), (ub, 1.0)):
                if not np.isfinite(bound) or abs(bound) >= 1e19:
                    continue
                slack = bound_tol * (1.0 + abs(bound))
                out = (xc - bound) * side > slack  # (nfe, P, nc)
                for i, p, c in zip(*np.nonzero(out)):
                    excursions.append(
                        BoundExcursion(
                            state=sv.name,
                            component=None if nc == 1 else int(c),
                            element=int(i),
                            t=float(t_chk[i, p]),
                            value=float(xc[i, p, c]),
                            bound=float(bound),
                        )
                    )

        est = MeshErrorEstimate(
            element_boundaries=eb.copy(),
            ncp=ncp,
            error=error,
            scaled=scaled,
            element_error=element_error,
            bound_excursions=excursions,
            atol=atol,
            rtol=rtol,
            n_check=P,
        )
        if warn:
            warn_if_inadequate(est, stacklevel=3)
        return est

    def evaluate_state(self, result, name: str, t) -> np.ndarray:
        """Numeric value of state ``name``'s collocation polynomial at times ``t``.

        Parameters
        ----------
        result : SolveResult
            Result of solving the model this builder discretized.
        name : str
            State name, or that of an algebraic variable or a control (:meth:`state_at`).
        t : float or array_like
            Times; each is evaluated in the element that contains it (times
            outside the horizon extrapolate the first/last element).

        Returns
        -------
        np.ndarray
            Shape ``t.shape`` for a scalar state, ``t.shape + (n_components,)``
            for a vector state.
        """
        from discopt.dae.polynomials import lagrange_basis

        if not self._discretized:
            raise RuntimeError("Call discretize() before evaluate_state()")
        if name not in self._vars:
            raise KeyError(f"Unknown state {name!r}")
        tt = np.asarray(t, dtype=np.float64)
        v = np.asarray(result.value(self._vars[name]), dtype=np.float64)
        if self._is_control(name):
            v = v[:, None]
        tp = self._node_times(name)
        out = []
        for tv in tt.reshape(-1):
            e = self._locate_element(float(tv))
            w = np.array([lagrange_basis(tp[e], float(tv), k) for k in range(tp.shape[1])])
            out.append(np.tensordot(w, v[e], axes=(0, 0)))
        arr = np.array(out)
        return arr.reshape(tt.shape + v.shape[2:])

    def warm_start_from(self, other: DAEBuilder, result) -> dict:
        """An ``initial_solution`` for this builder's variables from another mesh's solve.

        ``other`` is a discretized builder with the same states, algebraics and
        controls (typically the same problem on a coarser mesh, see
        :func:`~discopt.dae.refine_mesh`), and ``result`` its solve. States are
        the old collocation polynomials evaluated at this builder's node times;
        algebraics the old polynomials through the collocation points; controls
        the old value of the element that contains this element's midpoint.

        Returns
        -------
        dict
            ``{Variable: np.ndarray}``, suitable for ``model.solve(initial_solution=...)``.
        """
        from discopt.dae.polynomials import lagrange_basis

        if not (self._discretized and other._discretized):
            raise RuntimeError("Both builders must be discretized before warm_start_from()")
        mine = {s.name for s in self._states}, {a.name for a in self._algebraics}
        theirs = {s.name for s in other._states}, {a.name for a in other._algebraics}
        ctrl_mine = {c.name for c in self._controls}
        ctrl_theirs = {c.name for c in other._controls}
        if mine != theirs or ctrl_mine != ctrl_theirs:
            raise ValueError(
                "warm_start_from: the builders declare different states, algebraics or "
                f"controls ({mine}, {ctrl_mine} vs {theirs}, {ctrl_theirs})."
            )

        guess: dict = {}
        tp = self._element_points()  # (nfe, ncp+1)
        for sv in self._states:
            val = other.evaluate_state(result, sv.name, tp)
            guess[self._vars[sv.name]] = val.reshape(self._vars[sv.name].shape)

        o_tp = other._element_points()
        for av in self._algebraics:
            ov = np.asarray(result.value(other._vars[av.name]), dtype=np.float64)
            new = np.zeros(self._vars[av.name].shape)
            for i in range(self._cs.nfe):
                for j in range(self._cs.ncp):
                    t = float(tp[i, j + 1])
                    e = other._locate_element(t)
                    cpt = o_tp[e, 1:]
                    w = np.array(
                        [
                            1.0 if other._cs.ncp == 1 else lagrange_basis(cpt, t, k)
                            for k in range(other._cs.ncp)
                        ]
                    )
                    new[i, j, ...] = np.tensordot(w, ov[e], axes=(0, 0))
            guess[self._vars[av.name]] = new

        eb = self._element_boundaries()
        mid = 0.5 * (eb[:-1] + eb[1:])
        for cvar in self._controls:
            ov = np.asarray(result.value(other._vars[cvar.name]), dtype=np.float64)
            idx = [other._locate_element(float(t)) for t in mid]
            guess[self._vars[cvar.name]] = ov[idx].copy()
        return guess

    # ── Internal helpers ──

    def _element_boundaries(self) -> np.ndarray:
        """Return element boundary times, shape (nfe + 1,)."""
        cs = self._cs
        if cs.element_boundaries is not None:
            return np.asarray(cs.element_boundaries, dtype=np.float64)
        return np.linspace(cs.bounds[0], cs.bounds[1], cs.nfe + 1)

    def _locate_element(self, t: float) -> int:
        """Return the index of the finite element that contains time ``t``.

        Times outside the domain clamp to the first/last element. Times on an
        interior boundary resolve to the element to their right.
        """
        eb = self._element_boundaries()
        idx = int(np.searchsorted(eb, float(t), side="right") - 1)
        return max(0, min(idx, self._cs.nfe - 1))

    def _element_points(self) -> np.ndarray:
        """Return time values at all nodes, shape (nfe, ncp+1)."""
        cs = self._cs
        if cs.scheme == "radau":
            from discopt.dae.polynomials import radau_roots

            cp = radau_roots(cs.ncp)
        else:
            from discopt.dae.polynomials import legendre_roots

            cp = legendre_roots(cs.ncp)

        eb = self._element_boundaries()

        tp = np.zeros((cs.nfe, cs.ncp + 1))
        for i in range(cs.nfe):
            t_start = eb[i]
            h_i = self._h_vec[i]
            tp[i, 0] = t_start
            tp[i, 1:] = t_start + h_i * cp
        return tp

    def _state_dict_at(self, i: int, k: int) -> dict:
        """Build states dict at element i, node k."""
        d = {}
        for sv in self._states:
            var = self._vars[sv.name]
            if sv.n_components == 1:
                d[sv.name] = var[i, k]
            else:
                d[sv.name] = [var[i, k, c] for c in range(sv.n_components)]
        return d

    def _algebraic_dict_at(self, i: int, j: int) -> dict:
        """Build algebraics dict at element i, collocation point j."""
        d = {}
        for av in self._algebraics:
            var = self._vars[av.name]
            if av.n_components == 1:
                d[av.name] = var[i, j]
            else:
                d[av.name] = [var[i, j, c] for c in range(av.n_components)]
        return d

    def _control_dict_at(self, i: int) -> dict:
        """Build controls dict at element i."""
        d = {}
        for cv in self._controls:
            var = self._vars[cv.name]
            if cv.n_components == 1:
                d[cv.name] = var[i]
            else:
                d[cv.name] = [var[i, c] for c in range(cv.n_components)]
        return d

    def _quadrature_weights(self) -> np.ndarray:
        """Quadrature weights for the collocation scheme.

        For Radau IIA, uses the implicit Radau quadrature weights.
        For Gauss-Legendre, uses the Gauss-Legendre quadrature weights.
        Both are on [0, 1].
        """
        cs = self._cs
        if cs.scheme == "radau":
            from discopt.dae.polynomials import radau_roots

            # Interpolatory (Radau IIA) quadrature weights on the collocation
            # points ONLY: solve the Vandermonde moment system
            #   sum_j w_j * cp_j^k = ∫_0^1 t^k dt = 1/(k+1),  k = 0..ncp-1
            # This is exact for all ncp (including ncp=1) and, because the points
            # are Gauss-Radau, is exact to degree 2*ncp-2. The previous
            # implementation integrated the Lagrange basis over the *full* node
            # set [0, cp...] and dropped node 0's weight — only valid when that
            # weight is 0 (ncp >= 2); at ncp=1 it under-integrated by 2x. (C2)
            cp = radau_roots(cs.ncp)
            k = np.arange(cs.ncp)
            vander = cp[np.newaxis, :] ** k[:, np.newaxis]  # (ncp, ncp), rows=powers
            moments = 1.0 / (k + 1.0)
            return np.linalg.solve(vander, moments)
        else:
            _, w_gl = np.polynomial.legendre.leggauss(cs.ncp)
            return w_gl / 2.0  # transform from [-1,1] to [0,1]


def align_time_grid(
    t_span: tuple[float, float],
    nfe: int,
    measurement_times: np.ndarray,
) -> np.ndarray:
    """Adjust element boundaries so measurement times coincide with boundaries.

    Starts with a uniform grid of ``nfe + 1`` boundary points, then snaps
    each boundary to the nearest measurement time (if it is closer than half
    the original element width). This ensures that measurement times fall
    exactly on element boundaries where collocation nodes exist.

    Parameters
    ----------
    t_span : tuple of float
        ``(t0, tf)`` domain boundaries.
    nfe : int
        Number of finite elements for the initial uniform grid.
    measurement_times : np.ndarray
        Times at which measurements are available.

    Returns
    -------
    np.ndarray
        Adjusted element boundaries, sorted and strictly increasing.
        The first and last entries are always ``t_span[0]`` and ``t_span[1]``.
    """
    t0, tf = t_span
    boundaries = np.linspace(t0, tf, nfe + 1)
    meas = np.sort(np.asarray(measurement_times, dtype=np.float64))
    h = (tf - t0) / nfe

    # Snap interior boundaries to nearby measurement times
    for m_t in meas:
        if m_t <= t0 or m_t >= tf:
            continue
        # Find the nearest interior boundary
        dists = np.abs(boundaries[1:-1] - m_t)
        idx = int(np.argmin(dists))
        if dists[idx] < 0.5 * h:
            boundaries[idx + 1] = m_t

    # Ensure sorted, unique, and strictly increasing
    boundaries = np.unique(boundaries)

    # Re-fix endpoints in case of floating-point drift
    boundaries[0] = t0
    boundaries[-1] = tf
    return boundaries
