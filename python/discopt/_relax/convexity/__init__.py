"""Convexity detection for expression DAGs.

Classifies each (sub)expression by its curvature (CONVEX / CONCAVE /
AFFINE / UNKNOWN) using sound composition rules from disciplined convex
programming. Soundness invariant: a CONVEX or CONCAVE verdict is a
mathematical proof — heuristic / sampling-based methods that could
produce false positives are not used here.

Public API is intentionally small:
    classify_expr(expr, model=None) -> Curvature
    classify_constraint(constraint, model=None) -> bool
    classify_model(model) -> (is_convex, per_constraint_mask)
    Curvature  (enum)

References
----------
Grant, Boyd, Ye (2006), "Disciplined Convex Programming," in
  Global Optimization: From Theory to Implementation.
Ceccon, Siirola, Misener (2020), "SUSPECT: MINLP special structure
  detector for Pyomo," TOP.

Importing this package imports none of its submodules (#2757). Each public name
is loaded from its submodule on first access (PEP 562 ``__getattr__``), and so is
a submodule accessed as an attribute.

Why not eager: ``import pkg.sub`` holds ``sub``'s import lock while it imports
``pkg``, and an ``__init__`` that imports its submodules holds ``pkg``'s lock while
it waits for them. Two threads doing a first import here (the solve and the
concurrent LP dive, #2491) could take the two locks in opposite orders, and
``Model.solve`` raised ``_DeadlockError``, or ``ImportError`` from a partially
initialized module. ``test_2757_convexity_import_race.py`` pins it: keep this
``__init__`` free of submodule imports.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .certificate import (
        certify_convex,
        certify_quadratic_objective_convex,
        refresh_convex_mask,
    )
    from .g_convex_cut import (
        GConvexCut,
        g_concave_overestimator_cut,
        g_convex_supporting_cut,
    )
    from .g_convexity import (
        GConvexCertificate,
        certify_g_convex,
        is_g_convex_pointwise,
        least_convexifying_rho,
    )
    from .g_products_ratios import (
        ProductRatioGClass,
        classify_product_ratio,
        is_product_or_ratio,
    )
    from .g_prop9 import transformation_adds_value
    from .g_transform import (
        AffineOverestimator,
        ExpTransform,
        GTransform,
        least_convexifying_transform,
    )
    from .lattice import Curvature
    from .log_lattice import (
        LogCurvature,
        classify_log_curvature,
        log_combine_product,
        log_combine_sum,
        log_negate,
        log_scale_pow,
    )
    from .rules import (
        OACutConvexity,
        classify_constraint,
        classify_expr,
        classify_model,
        classify_oa_cut_convexity,
    )

#: Public name -> the submodule that defines it.
_EXPORTS: dict[str, str] = {
    "AffineOverestimator": "g_transform",
    "Curvature": "lattice",
    "ExpTransform": "g_transform",
    "GConvexCertificate": "g_convexity",
    "GConvexCut": "g_convex_cut",
    "GTransform": "g_transform",
    "LogCurvature": "log_lattice",
    "OACutConvexity": "rules",
    "ProductRatioGClass": "g_products_ratios",
    "certify_convex": "certificate",
    "certify_g_convex": "g_convexity",
    "certify_quadratic_objective_convex": "certificate",
    "classify_constraint": "rules",
    "classify_expr": "rules",
    "classify_log_curvature": "log_lattice",
    "classify_model": "rules",
    "classify_oa_cut_convexity": "rules",
    "classify_product_ratio": "g_products_ratios",
    "g_concave_overestimator_cut": "g_convex_cut",
    "g_convex_supporting_cut": "g_convex_cut",
    "is_g_convex_pointwise": "g_convexity",
    "is_product_or_ratio": "g_products_ratios",
    "least_convexifying_rho": "g_convexity",
    "least_convexifying_transform": "g_transform",
    "log_combine_product": "log_lattice",
    "log_combine_sum": "log_lattice",
    "log_negate": "log_lattice",
    "log_scale_pow": "log_lattice",
    "refresh_convex_mask": "certificate",
    "transformation_adds_value": "g_prop9",
}


def __getattr__(name: str) -> Any:
    """Load a public name, or a submodule, on access (#2757).

    A name is not cached here: it is read from its submodule on each access, so a
    test that patches ``rules.classify_model`` cannot leave the patch pinned in
    this package after it is undone."""
    sub = _EXPORTS.get(name)
    if sub is not None:
        return getattr(importlib.import_module(f".{sub}", __name__), name)
    if not name.startswith("__"):
        try:
            return importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":
                raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = [
    "AffineOverestimator",
    "Curvature",
    "ExpTransform",
    "GConvexCertificate",
    "GConvexCut",
    "GTransform",
    "LogCurvature",
    "OACutConvexity",
    "ProductRatioGClass",
    "certify_convex",
    "certify_g_convex",
    "certify_quadratic_objective_convex",
    "classify_constraint",
    "classify_expr",
    "classify_log_curvature",
    "classify_model",
    "classify_oa_cut_convexity",
    "classify_product_ratio",
    "g_concave_overestimator_cut",
    "g_convex_supporting_cut",
    "is_g_convex_pointwise",
    "is_product_or_ratio",
    "least_convexifying_rho",
    "least_convexifying_transform",
    "log_combine_product",
    "log_combine_sum",
    "log_negate",
    "log_scale_pow",
    "refresh_convex_mask",
    "transformation_adds_value",
]
