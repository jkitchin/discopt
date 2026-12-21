"""#2757: first imports of ``discopt._relax.convexity`` from two threads must not deadlock.

``Model.solve`` starts the concurrent LP dive thread (#2491) and then keeps working
on the calling thread, and both did the first import of this package. ``import
pkg.sub`` holds ``sub``'s import lock while it imports ``pkg``; the package's
``__init__`` used to import its submodules, so it held ``pkg``'s lock while it
waited for them. Opposite lock orders: ``_DeadlockError``, or ``ImportError: cannot
import name ... from partially initialized module``, out of ``Model.solve``.

The fix is structural: the ``__init__`` imports no submodule (PEP 562 lazy names),
and the submodules' module-level imports among themselves form no cycle. With both,
no lock order between two first imports of this package can be circular. The three
tests pin the two properties and the observable behaviour:

* ``test_init_imports_no_submodule``: a fresh ``import discopt._relax.convexity``
  loads no submodule;
* ``test_submodule_import_graph_is_acyclic``: module-level intra-package imports
  (function bodies and ``if TYPE_CHECKING`` excluded) form a DAG;
* ``test_concurrent_first_imports``: threads race first imports of submodule pairs,
  re-importing the package fresh each round. Measured before the fix: 16 to 29 of
  30 fresh processes crashed per pair with one round each; this test runs 60 rounds.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PKG = "discopt._relax.convexity"


def _pkg_dir() -> Path:
    import discopt

    return Path(discopt.__file__).parent / "_relax" / "convexity"


def _run(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_init_imports_no_submodule():
    out = _run(
        f"""
        import sys
        import discopt._relax.convexity as c
        print(sorted(k for k in sys.modules if k.startswith("{PKG}.")))
        """
    )
    assert out.strip() == "[]", out


def test_public_names_resolve_to_their_submodule():
    import importlib

    import discopt._relax.convexity as c

    checked = 0
    for name in c.__all__:
        sub = importlib.import_module(f"{PKG}.{c._EXPORTS[name]}")
        assert getattr(c, name) is getattr(sub, name), name
        checked += 1
    assert set(c._EXPORTS) == set(c.__all__)
    # A submodule the old __init__ never loaded is still reachable as an attribute.
    assert c.patterns.__name__ == f"{PKG}.patterns"
    with pytest.raises(AttributeError):
        c.no_such_name  # noqa: B018
    assert checked == len(c.__all__) > 0


def _module_level_imports(path: Path, modname: str, submodules: set[str]) -> set[str]:
    """Convexity submodules ``path`` imports when it is executed (not in functions,
    not under ``if TYPE_CHECKING``)."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()

    def visit(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Class bodies run at import time; function bodies do not.
                if isinstance(node, ast.ClassDef):
                    visit(node.body)
                continue
            if isinstance(node, ast.If):
                test = ast.unparse(node.test)
                if "TYPE_CHECKING" not in test:
                    visit(node.body)
                visit(node.orelse)
                continue
            if isinstance(node, (ast.Try,)):
                visit(node.body)
                for h in node.handlers:
                    visit(h.body)
                visit(node.orelse)
                visit(node.finalbody)
                continue
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(PKG + "."):
                        found.add(a.name.split(".")[3])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    base = node.module
                elif node.level == 0 and node.module and node.module.startswith(PKG):
                    base = node.module[len(PKG) + 1 :] or None
                else:
                    continue
                if base:
                    found.add(base.split(".")[0])
                else:  # ``from . import x`` / ``from discopt._relax.convexity import x``
                    found.update(a.name for a in node.names if a.name in submodules)

    visit(tree.body)
    found.discard(modname)
    return found & submodules


def test_submodule_import_graph_is_acyclic():
    d = _pkg_dir()
    submodules = {p.stem for p in d.glob("*.py") if p.stem != "__init__"}
    graph = {m: _module_level_imports(d / f"{m}.py", m, submodules) for m in submodules}
    # The graph is not trivially empty: the walker sees the real imports.
    assert "lattice" in graph["rules"] and "interval" in graph["eigenvalue"]
    n_edges = sum(len(v) for v in graph.values())
    assert n_edges > 10, graph

    state: dict[str, int] = {}

    def dfs(m: str, stack: list[str]) -> None:
        state[m] = 1
        for n in sorted(graph[m]):
            if state.get(n) == 1:
                cycle = stack[stack.index(n) :] + [n] if n in stack else [m, n]
                pytest.fail(f"module-level import cycle in {PKG}: {' -> '.join(cycle)}")
            if n not in state:
                dfs(n, stack + [n])
        state[m] = 2

    for m in sorted(graph):
        if m not in state:
            dfs(m, [m])
    assert len(state) == len(submodules)


def test_concurrent_first_imports():
    out = _run(
        f"""
        import importlib, sys, threading
        import discopt.modeling  # noqa: F401
        P = "{PKG}"
        pairs = [
            (P + ".interval", P + ".rules"),
            (P + ".interval", P),
            (P + ".eigenvalue", P + ".rules"),
            (P + ".rules", P + ".g_products_ratios"),
            (P + ".interval_eval", P + ".certificate", P + ".g_convex_cut", P + ".rules"),
        ]
        rounds = errors = 0
        for k in range(60):
            for name in [n for n in sys.modules if n == P or n.startswith(P + ".")]:
                del sys.modules[name]
            targets = pairs[k % len(pairs)]
            bar = threading.Barrier(len(targets))
            errs = []

            def go(name):
                bar.wait()
                try:
                    importlib.import_module(name)
                except BaseException as e:
                    errs.append(f"{{name}}: {{type(e).__name__}}: {{e}}")

            ts = [threading.Thread(target=go, args=(t,)) for t in targets]
            for t in ts:
                t.start()
            for t in ts:
                t.join(60)
            assert not any(t.is_alive() for t in ts), "import hung"
            for e in errs:
                print("ERR", e)
            errors += len(errs)
            rounds += 1
        print("ROUNDS", rounds, "ERRORS", errors)
        """
    )
    assert "ROUNDS 60 ERRORS 0" in out, out
