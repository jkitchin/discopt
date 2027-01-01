"""The commands ``discopt review`` and ``discopt report``.

They are what a person or an agent needs around a hard model: what it is made of, and what came
of a solve. :mod:`discopt.cli` adds them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load(path: str) -> Any:
    from discopt.mcp_server import _load_model

    try:
        return _load_model({"path": path})
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")


def _plain(value: Any) -> Any:
    """``value`` without the numbers that JSON has no words for."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and value - value != 0:
        return None
    return value


def _dump(doc: Any) -> str:
    return json.dumps(_plain(doc), indent=2, allow_nan=False)


def _cmd_review(args: argparse.Namespace) -> None:
    from discopt.structure_review import review_structure

    review = review_structure(_load(args.file), time_limit=args.time_limit)
    print(_dump(review.to_dict()) if args.json else review.summary())


def _option(text: str) -> tuple[str, Any]:
    name, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, {"True": True, "False": False, "None": None}.get(value, value)


def _cmd_report(args: argparse.Namespace) -> None:
    from discopt.solve_report import PointError, report_on, report_on_trace

    point = None
    if args.point:
        try:
            point = json.loads(Path(args.point).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            sys.exit(f"Error: {args.point}: {exc}")
        point = point.get("x", point) if isinstance(point, dict) else point
        if not isinstance(point, dict):
            sys.exit(f"Error: {args.point} is not a JSON object of values by variable name")
        point = {
            k: v["data"] if isinstance(v, dict) and "data" in v else v for k, v in point.items()
        }
    if args.file.endswith(".jsonl"):
        if point is not None or args.option or args.trace or args.page:
            sys.exit("Error: the solve of a trace is over: no option, point, trace or page for it")
        try:
            report = report_on_trace(args.file)
        except (OSError, ValueError, RuntimeError) as exc:
            sys.exit(f"Error: {exc}")
    else:
        try:
            report = report_on(
                _load(args.file),
                time_limit=args.time_limit,
                options=dict(args.option),
                point=point,
                trace=args.trace,
                page=args.page,
                structure=not args.no_structure,
                source=args.file,
            )
        except PointError as exc:
            sys.exit(f"Error: {args.point}: {exc}")
    if args.save_point and report.point is not None:
        Path(args.save_point).write_text(_dump(report.point), encoding="utf-8")
    text = _dump(report.to_dict()) if args.json else report.markdown(args.explain)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"{report.verdict}: {report.headline}\n-> wrote {args.out}")
    else:
        print(text)


def add_parsers(subparsers: Any) -> None:
    """Add the two commands to the parser of ``discopt``."""
    model = "model file: .nl, .gms, .dopt, .json, or a .py file that builds a Model"

    p = subparsers.add_parser("review", help="Say what a model is made of")
    p.add_argument("file", help=model)
    p.add_argument("--time-limit", type=float, default=10.0, help="Seconds for each look.")
    p.add_argument("--json", action="store_true", help="Print JSON.")
    p.set_defaults(func=_cmd_review)

    p = subparsers.add_parser(
        "report",
        help="Solve a model and report the solution, where it is stuck, or why it has none",
    )
    p.add_argument("file", help=model + "; or a .jsonl trace of a solve that is over")
    p.add_argument("--time-limit", type=float, default=60.0, help="Seconds for the solve.")
    p.add_argument(
        "--option",
        action="append",
        type=_option,
        default=[],
        metavar="NAME=VALUE",
        help="One more argument of Model.solve; can be given again.",
    )
    p.add_argument(
        "--point", help="JSON file with a point by variable name, to check and to start from."
    )
    p.add_argument("--save-point", help="Write the best point here, as --point reads it.")
    p.add_argument(
        "--explain",
        action="store_true",
        help="Say what the words mean and why the solver did what it did.",
    )
    p.add_argument("--out", help="Write the report here, in place of the screen.")
    p.add_argument("--trace", help="Keep the trace of the debugger here.")
    p.add_argument("--page", help="Write the page of the debugger here (.html).")
    p.add_argument("--no-structure", action="store_true", help="Leave out the structure.")
    p.add_argument("--json", action="store_true", help="JSON in place of Markdown.")
    p.set_defaults(func=_cmd_report)
