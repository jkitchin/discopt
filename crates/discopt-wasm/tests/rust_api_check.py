"""Is the compiled ``discopt._rust`` older than the Python that calls it? (#2889)

The overlay check runs a PR's Python against the extension compiled at the last
release. When a PR (or anything merged since) changed the Rust bindings, a call
can fail for that reason alone, which is not a browser bug and has a different
remedy: restage the wheel. Two independent looks at it:

* :func:`mismatches` reads every module's source and compares its uses of
  ``discopt._rust`` with what the extension exports: names, and the arguments of
  direct calls against the exported signature.
* :func:`stale_reason` reads one raised exception. It also covers methods of
  ``_rust`` objects, whose call sites the source does not identify.

Loaded into Pyodide by ``examples_in_pyodide.mjs``; also run on the desktop by
``python/tests/test_wasm_overlay.py``, where extension and Python are the same
tree and nothing may be reported.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import ModuleType

EXTENSION = "discopt._rust"


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _call_problem(call: ast.Call, target: object) -> str | None:
    """Why ``call`` cannot bind to ``target``'s signature, or ``None``."""
    try:
        sig = inspect.signature(target)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None  # the binding publishes no signature
    # `*args` / `**kwargs` hide how much is passed: check only what is spelled out.
    partial = any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    )
    args = [None for a in call.args if not isinstance(a, ast.Starred)]
    kwargs = {k.arg: None for k in call.keywords if k.arg is not None}
    try:
        (sig.bind_partial if partial else sig.bind)(*args, **kwargs)
    except TypeError as exc:
        return str(exc)
    return None


def mismatches(package: Path, rust: ModuleType) -> tuple[int, list[str]]:
    """``(uses checked, problems)`` for every ``.py`` file under ``package``."""
    checked = 0
    problems = []
    for path in sorted(package.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "_rust" not in source:
            continue
        tree = ast.parse(source, str(path))
        where = path.relative_to(package.parent).as_posix()
        modules = {EXTENSION}  # spellings of the extension module in this file
        names: dict[str, str] = {}  # local name -> exported name

        def use(name: str, line: int) -> None:
            nonlocal checked
            checked += 1
            if not hasattr(rust, name):
                problems.append(f"{where}:{line}: {EXTENSION} has no {name!r}")

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                for a in node.names:
                    if node.module == EXTENSION:
                        use(a.name, node.lineno)
                        names[a.asname or a.name] = a.name
                    elif node.module == "discopt" and a.name == "_rust":
                        modules.add(a.asname or a.name)
            elif isinstance(node, ast.Import):
                modules.update(a.asname for a in node.names if a.name == EXTENSION and a.asname)

        def exported(node: ast.AST) -> str | None:
            dotted = _dotted(node)
            if dotted is None:
                return None
            if dotted in names:
                return names[dotted]
            head, _, last = dotted.rpartition(".")
            return last if head in modules else None

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                name = exported(node)
                if name is not None:
                    use(name, node.lineno)
            elif isinstance(node, ast.Call):
                name = exported(node.func)
                if name is not None and hasattr(rust, name):
                    checked += 1
                    problem = _call_problem(node, getattr(rust, name))
                    if problem:
                        problems.append(f"{where}:{node.lineno}: {name}(): {problem}")
    return checked, problems


# How PyO3 words a call that does not fit the binding's signature.
_BAD_CALL = re.compile(
    r"^(?P<callee>[\w.]+)\(\) (got an unexpected keyword argument|got multiple values|"
    r"got some positional-only|missing \d+ required|takes )"
)


def stale_reason(exc: BaseException | None, rust: ModuleType) -> str | None:
    """Why ``exc``, or what it was raised from, means a stale extension."""
    exported = {n: getattr(rust, n) for n in dir(rust)}
    classes = tuple(v for v in exported.values() if isinstance(v, type))
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ImportError) and exc.name == EXTENSION:
            return text
        if isinstance(exc, AttributeError) and (exc.obj is rust or isinstance(exc.obj, classes)):
            return text
        if isinstance(exc, TypeError):
            m = _BAD_CALL.match(str(exc))
            # `f()` or `Class.method()` / `Class.__new__()`, of a compiled object.
            if m and m["callee"].split(".")[0] in exported:
                return text
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return None
