"""Looks at a solve that is over, from the trace that it wrote (#2933).

A trace is a file with one JSON object per line: what the solve was given, its searches, their
nodes, better points and the end. ``discopt-solver MODEL --trace FILE`` and
``m.solve(debug=debug.record(FILE))`` write one. :class:`Trace` runs the commands of the
debugger on it, so its answers are those of a pause at the end of the solve, and nothing is
solved again.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
from typing import Any, Optional

from .engine import CommandResult


class Trace:
    """A trace, to be asked with the commands of the debugger.

    In a notebook it shows itself as the page of ``discopt-solver --view``::

        trace = debug.Trace("run.jsonl")
        trace                                  # the page
        trace.diagnose()                       # what held the solve back
        trace.show("progress")                 # one picture of the page
        trace.viz("progress")                  # the numbers behind it
        print(trace.run("print node 7"))       # any other command
    """

    def __init__(self, path: Any) -> None:
        self.path = os.fspath(path)
        self.summary: dict[str, Any] = self._ask([])[0]

    def _ask(self, commands: list[str]) -> list[dict[str, Any]]:
        """The event of the end of the solve, and the answers to ``commands``."""
        from ._crate import replay
        from .jsonproto import JsonFrontend
        from .session import DebugSession

        lines = iter([json.dumps(c) for c in commands])
        heard: list[dict[str, Any]] = []
        frontend = JsonFrontend(read_fn=lambda: next(lines, None), write_fn=heard.append)
        session = DebugSession(frontend, allow_steer=False)
        session.inline = True
        replay(self.path, session)
        pause = [e for e in heard if e["event"] in ("pause", "terminated")]
        answers = [e for e in heard if e["event"] == "result"]
        if len(pause) != 1 or len(answers) != len(commands):
            raise RuntimeError(f"{self.path}: the debugger did not answer every command")
        return pause + answers

    def run(self, command: str) -> CommandResult:
        """The answer to ``command``: its lines and its data."""
        answer = self._ask([command])[1]
        return CommandResult(answer["output"], data=answer["data"], ok=answer["ok"])

    def _data(self, command: str) -> Any:
        found = self.run(command)
        if not found.ok:
            raise ValueError(" ".join(found.output))
        return found.data

    def diagnose(self) -> list[dict[str, Any]]:
        """The findings on what held the solve back, the most severe first."""
        findings: list[dict[str, Any]] = self._data("diagnose")["findings"]
        return findings

    def viz(self, view: str = "progress", name: Optional[str] = None) -> dict[str, Any]:
        """The data of a picture: ``tree``, ``progress``, ``terms``, ``term``, ``box``,
        ``branching``, ``open`` or ``lp``. ``name`` is that of a term for ``term``."""
        data: dict[str, Any] = self._data(f"viz {view} {name or ''}".strip())
        return data

    def page(self, path: Any) -> str:
        """Write the page of ``discopt-solver --view`` to ``path``, which has to end in
        ``.html``, and give the path back."""
        to = str(os.fspath(path))
        if not to.endswith(".html"):
            raise ValueError(f"page: {to!r} does not end in .html")
        found = self.run(f"save {to}")
        if not found.ok:
            raise OSError(" ".join(found.output))
        return to

    def _source(self) -> str:
        with tempfile.TemporaryDirectory() as folder:
            with open(self.page(os.path.join(folder, "page.html")), encoding="utf-8") as file:
                return file.read()

    def show(self, view: str = "progress", height: Optional[int] = None) -> "Figure":
        """One picture for a notebook: ``findings``, ``progress``, ``tree``, ``branching``,
        ``terms``, ``lp``, ``open``, ``box`` or ``time``. ``height`` is in pixels."""
        if view not in FIGURES:
            raise ValueError(f"no picture {view!r}; it is one of {', '.join(FIGURES)}")
        page = self._source()
        head = '<html lang="en">'
        if page.count(head) != 1:
            raise RuntimeError("the page of the debugger has another form than this one knows")
        page = page.replace(head, f'<html lang="en" data-only="{view}">')
        return Figure(page, f"{view} of the solve in {self.path}", height or FIGURES[view])

    def _repr_html_(self) -> str:
        return Figure(self._source(), f"the solve in {self.path}", 720)._repr_html_()

    def __repr__(self) -> str:
        end = self.summary
        return (
            f"Trace({self.path!r}: {end.get('status') or 'the solve did not end'}, "
            f"nodes={end['nodes']}, objective={end['incumbent']}, bound={end['bound']})"
        )


#: What :meth:`Trace.show` draws, and how high.
FIGURES = {
    "findings": 480,
    "progress": 560,
    "tree": 560,
    "branching": 340,
    "terms": 380,
    "lp": 220,
    "open": 340,
    "box": 340,
    "time": 280,
}


class Figure:
    """A page that shows itself in a notebook."""

    def __init__(self, page: str, title: str, height: int) -> None:
        self.page = page
        self.title = title
        self.height = int(height)

    def _repr_html_(self) -> str:
        # In a frame of its own, so that neither changes the look of the other.
        return (
            f'<iframe style="width: 100%; height: {self.height}px; border: 0" '
            f'title="{html.escape(self.title)}" srcdoc="{html.escape(self.page)}"></iframe>'
        )
