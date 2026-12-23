"""
GAMS (.gms) parser for MINLP models.

Hand-written recursive-descent parser that reads GAMS source and builds
a discopt Model.  Targets the subset of GAMS needed for MINLP:

  Sets, Scalars, Parameters, Tables, Variables (positive/binary/integer/free),
  Equations with =e=/=l=/=g=, bounds (.lo/.up/.fx), sum/prod over indexed
  domains, nonlinear functions (exp, log, sin, cos, sqrt, power, sqr, ...),
  Model, Solve ... using MINLP minimizing/maximizing.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from discopt.modeling.core import Model

import numpy as np


def _gams_round(x: float, ndigits: int = 0) -> float:
    """GAMS ``round(x, n)``: half away from zero (#1288).

    Python's :func:`round` rounds half to even, so ``round(2.5)`` is 2 where GAMS
    gives 3 — a folded bound that differs from the model that was written.

    Non-finite input passes through, as :func:`round` did: a GAMS source may hold
    ``INF``/``NA``, and :func:`math.floor` raises on both (``OverflowError`` for
    an infinity, ``ValueError`` for a NaN) rather than returning them. Folding
    ``round(INF)`` must not be how ``from_gams`` reports a crash.
    """
    if not math.isfinite(x):
        return x
    scale = 10.0**ndigits
    scaled = abs(x) * scale
    if not math.isfinite(scaled):
        # ``ndigits`` large enough to overflow the scaling: ``x`` already carries
        # no fractional part that many digits in, so it is its own rounding.
        # Reached through the scaling, never through ``x`` itself, which is finite
        # by the guard above.
        return x
    return float(math.copysign(math.floor(scaled + 0.5), x) / scale)


def _gams_errorf(x: float) -> float:
    """GAMS ``errorf(x)``: the standard normal CDF, ``(1 + erf(x/√2))/2`` (#1288)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _fold_constant(expr) -> float | None:
    """Value of a scalar expression built only from constants and arithmetic.

    ``None`` whenever anything else appears (a variable, a function call, an array
    constant), so a caller folds only what is certainly a number: ``floor(-2.5)``
    reaches :meth:`GamsParser._map_func` as ``neg(2.5)``, not as a ``Constant``.
    """
    from discopt.modeling import core as dm

    if isinstance(expr, dm.Constant):
        value = np.asarray(expr.value)
        return float(value) if value.shape == () else None
    if isinstance(expr, dm.UnaryOp) and expr.op == "neg":
        v = _fold_constant(expr.operand)
        return None if v is None else -v
    if isinstance(expr, dm.BinaryOp) and expr.op in ("+", "-", "*", "/", "**"):
        lv = _fold_constant(expr.left)
        rv = _fold_constant(expr.right)
        if lv is None or rv is None:
            return None
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "/":
            return lv / rv if rv != 0.0 else None
        try:
            result = lv**rv
        except (OverflowError, ZeroDivisionError):
            return None
        return float(result) if isinstance(result, float) else None
    return None


# ── Token types ────────────────────────────────────────────────
class _Tok:
    IDENT = "IDENT"
    NUMBER = "NUMBER"
    STRING = "STRING"
    SYMBOL = "SYMBOL"
    EOF = "EOF"


@dataclass
class Token:
    kind: str
    value: str
    line: int = 0
    col: int = 0


# ── Lexer ──────────────────────────────────────────────────────
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING_RE = re.compile(r'"[^"]*"|\'[^\']*\'')


_SET_DIRECTIVE_RE = re.compile(
    r"^\$(?:set|setglobal|setlocal)\s+(?P<name>\w+)\s*(?P<value>.*?)\s*$",
    re.I,
)
#: ``$if [not] set NAME action`` and ``$if [not] 'text' == 'text' action``.
_IF_DIRECTIVE_RE = re.compile(
    r"^\$ifi?\s+(?P<not>not\s+)?(?:set\s+(?P<name>\w+)|"
    r"(?P<a>'[^']*'|\"[^\"]*\"|\S+)\s*==\s*(?P<b>'[^']*'|\"[^\"]*\"|\S+))\s+(?P<action>.*)$",
    re.I,
)
#: Control lines that bring in, or choose between, pieces of the model's text.
_MODEL_TEXT_DIRECTIVES = frozenset(
    "include batinclude sysinclude libinclude load loaddc loadm loadr ifthen iftheni ifthene "
    "elseif elseifi elseife else goto onembeddedcode".split()
)
_COMPILE_VAR_RE = re.compile(r"%([A-Za-z_][\w.]*)%")


def _conditional_action(line: str, lineno: int, defined: dict[str, str]) -> str:
    """The control line a ``$if`` line leaves to run, or ``""`` when it leaves none.

    A ``$if`` that would put text in the model, or whose condition this reader
    cannot decide, is refused. ``%gams.u1%`` and the like are empty here: there is
    no GAMS command line.
    """
    m = _IF_DIRECTIVE_RE.match(line)
    action = m.group("action") if m else line[1:].partition("$")[1] + line[1:].partition("$")[2]
    if m:
        if m.group("name"):
            holds = m.group("name").lower() in defined
        else:

            def text(side: str) -> str:
                sub = _COMPILE_VAR_RE.sub(lambda v: _compile_var(v, lineno, defined), side)
                return sub[1:-1] if sub[:1] in ("'", '"') else sub

            a, b = text(m.group("a")), text(m.group("b"))
            holds = a.lower() == b.lower() if line[3:4] in ("i", "I") else a == b
        if holds == bool(m.group("not")):
            return ""
    word = re.match(r"\$\s*([A-Za-z]+)", action)
    known = word.group(1).lower() if word else ""
    if m and _SET_DIRECTIVE_RE.match(action):
        return action
    if known not in ("abort", "error", "exit", "stop", "terminate", "log", "title", "show"):
        raise GamsParseError(f"The $if at line {lineno} is not supported by the GAMS reader")
    return ""


def _compile_var(m: re.Match, lineno: int, defined: dict[str, str]) -> str:
    name = m.group(1).lower()
    if name in defined:
        return defined[name]
    if name.startswith("gams."):
        return ""
    if name.startswith(("modelstat.", "solvestat.", "solprint.")):
        return str(m.group(1))  # a status or listing code; refused if a model reads it
    raise GamsParseError(f"Undefined compile-time variable %{m.group(1)}% at line {lineno}")


def _cut_line_comment(line: str, mark: str) -> str:
    """*line* without the end-of-line comment that starts at an unquoted *mark*."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            quote = "" if ch == quote else quote
        elif line.startswith(mark, i):
            return line[:i]
        elif ch in "'\"":
            quote = ch
    return line


def _substitute_compile_vars(src: str) -> str:
    """Apply ``$set`` compile-time variables to ``%name%`` references.

    MINLPLib writes ``$if not set NLP $set NLP NLP`` and then ``Solve m using
    %NLP% ...``. The tokenizer used to drop every ``%`` it met, which read that
    as ``NLP`` only by accident; it now refuses unknown characters (#1666), so
    the substitution GAMS performs is done here, as are ``$if`` conditions and
    ``$eolcom`` comments. Control lines are left for the
    tokenizer to skip, and so is a ``$ontext`` block. A reference to a variable
    no ``$set`` defined is refused.
    """
    defined: dict[str, str] = {}
    out: list[str] = []
    in_text = False
    eol_mark = "!!"
    eol_on = False
    for line in src.split("\n"):
        head = line.lstrip().lower()
        if line.startswith("$"):
            if head.startswith("$ontext"):
                in_text = True
            elif head.startswith("$offtext"):
                in_text = False
            elif not in_text and head.startswith("$eolcom"):
                eol_mark, eol_on = head[len("$eolcom") :].strip() or eol_mark, True
            elif not in_text and head.startswith(("$oneolcom", "$offeolcom")):
                eol_on = head.startswith("$on")
            elif not in_text and head.startswith(("$inlinecom", "$oninline")):
                raise GamsParseError(
                    f"Inline comments ({line.split()[0]}) at line {len(out) + 1} are not "
                    "supported by the GAMS reader"
                )
            control = line
            if not in_text and re.match(r"\$if[ie]?\s", head):
                control = _conditional_action(line, len(out) + 1, defined)
            m = _SET_DIRECTIVE_RE.match(control)
            if m and not in_text:
                value = m.group("value")
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                defined[m.group("name").lower()] = value
            out.append(line)
            continue
        if eol_on and not in_text and not line.startswith("*"):
            line = _cut_line_comment(line, eol_mark)
        if in_text or "%" not in line:
            out.append(line)
            continue

        def sub(m: re.Match, lineno: int = len(out) + 1) -> str:
            return _compile_var(m, lineno, defined)

        out.append(_COMPILE_VAR_RE.sub(sub, line))
    return "\n".join(out)


def _tokenize(src: str) -> list[Token]:
    src = _substitute_compile_vars(src)
    tokens: list[Token] = []
    i = 0
    line = 1
    col = 1
    n = len(src)
    while i < n:
        ch = src[i]
        # newline
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        # whitespace. A tab advances to the next 8-column stop, so a table laid
        # out with tabs keeps its values under their column headers (#1666).
        if ch == "\t":
            i += 1
            col += 8 - (col - 1) % 8
            continue
        if ch in " \r":
            i += 1
            col += 1
            continue
        # line comment  * at start-ish or $
        if ch == "*" and (col == 1 or (i > 0 and src[i - 1] == "\n")):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "$":
            # dollar control line — skip unless it's a dollar condition
            # inside an expression (handled by parser).  At line start it's
            # a control directive we skip.
            if col == 1:
                directive = _IDENT_RE.match(src, i + 1)
                if directive and directive.group().lower() == "ontext":
                    # A $ontext ... $offtext block is a comment: skip to the
                    # line after $offtext rather than reading it as statements.
                    end = re.compile(r"^\$offtext\b.*$", re.I | re.M).search(src, i)
                    if end is None:
                        raise GamsParseError(f"$ontext at line {line} has no matching $offtext")
                    line += src.count("\n", i, end.end())
                    i = end.end()
                    continue
                if directive and directive.group().lower() in _MODEL_TEXT_DIRECTIVES:
                    # Skipping one of these changes the model text itself: data is
                    # missing, or both arms of a conditional are read.
                    raise GamsParseError(
                        f"${directive.group()} at line {line} is not supported by the GAMS reader"
                    )
                while i < n and src[i] != "\n":
                    i += 1
                continue
            # otherwise treat $ as a symbol for dollar conditions
            tokens.append(Token(_Tok.SYMBOL, "$", line, col))
            i += 1
            col += 1
            continue
        # string literal
        m = _STRING_RE.match(src, i)
        if m and ch in ('"', "'"):
            tokens.append(Token(_Tok.STRING, m.group()[1:-1], line, col))
            col += m.end() - m.start()
            i = m.end()
            continue
        # two-char symbols  =e= =l= =g= .. **
        if i + 2 < n and src[i : i + 3] in ("=e=", "=l=", "=g=", "=E=", "=L=", "=G="):
            tokens.append(Token(_Tok.SYMBOL, src[i : i + 3].lower(), line, col))
            i += 3
            col += 3
            continue
        # Relations, and the circular lag/lead ``++`` / ``--`` (index positions only).
        if src[i : i + 2] in ("<=", ">=", "<>", "++", "--"):
            tokens.append(Token(_Tok.SYMBOL, src[i : i + 2], line, col))
            i += 2
            col += 2
            continue
        if i + 1 < n and src[i : i + 2] == "**":
            tokens.append(Token(_Tok.SYMBOL, "**", line, col))
            i += 2
            col += 2
            continue
        if i + 1 < n and src[i : i + 2] == "..":
            tokens.append(Token(_Tok.SYMBOL, "..", line, col))
            i += 2
            col += 2
            continue
        # number (but not if preceded by ident char — that's part of ident)
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            m = _NUM_RE.match(src, i)
            if m:
                tokens.append(Token(_Tok.NUMBER, m.group(), line, col))
                col += m.end() - m.start()
                i = m.end()
                continue
        # identifier
        if ch.isalpha() or ch == "_":
            m = _IDENT_RE.match(src, i)
            if m:
                tokens.append(Token(_Tok.IDENT, m.group(), line, col))
                col += m.end() - m.start()
                i = m.end()
                continue
        # single char symbols
        if ch in "[]{}":  # GAMS's other spellings of parentheses
            ch = "(" if ch in "[{" else ")"
        if ch in "(),.;:+-*/=<>":
            tokens.append(Token(_Tok.SYMBOL, ch, line, col))
            i += 1
            col += 1
            continue
        # slash
        if ch == "/":
            tokens.append(Token(_Tok.SYMBOL, "/", line, col))
            i += 1
            col += 1
            continue
        # A character no rule reads is refused: skipping it silently changed
        # what the model meant (#1666).
        raise GamsParseError(f"Unexpected character {ch!r} at line {line}, column {col}")
    tokens.append(Token(_Tok.EOF, "", line, col))
    return tokens


# ── AST node types ─────────────────────────────────────────────
@dataclass
class GamsSet:
    name: str
    elements: list[str]
    description: str = ""
    domain: list[str] = field(default_factory=list)
    tuples: list[tuple[str, ...]] = field(default_factory=list)  # of a multi-dimensional set


@dataclass
class GamsScalar:
    name: str
    value: float = 0.0
    description: str = ""


@dataclass
class GamsParameter:
    name: str
    domain: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)  # tuple-key -> float
    description: str = ""


@dataclass
class GamsTable:
    name: str
    domain: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    description: str = ""


@dataclass
class GamsVariable:
    name: str
    var_type: str = "free"  # free, positive, negative, binary, integer
    domain: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class GamsEquation:
    name: str
    domain: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class GamsEquationDef:
    name: str
    domain: list[str] = field(default_factory=list)
    dollar_cond: object = None  # optional filter expression
    lhs: object = None  # expression AST
    sense: str = "=e="  # =e=, =l=, =g=
    rhs: object = None  # expression AST


@dataclass
class GamsBound:
    var_name: str
    suffix: str  # lo, up, fx, l
    domain: list[str] = field(default_factory=list)
    dollar_cond: object = None
    expr: object = None


@dataclass
class GamsModel:
    name: str
    equations: list[str] = field(default_factory=list)  # or ["all"]
    #: For ``/all/``: the equations declared before the Model statement.
    declared: list[str] = field(default_factory=list)


@dataclass
class GamsSolve:
    model_name: str
    model_type: str = "minlp"
    sense: str = "minimizing"
    objective_var: str = ""


# Expression AST nodes
@dataclass
class ExprNum:
    value: float


@dataclass
class ExprRef:
    name: str


@dataclass
class ExprIndex:
    name: str
    indices: list  # list of expression ASTs


@dataclass
class ExprAttr:
    """A ``<name>.<attr>`` reference, ``m.modelstat`` or ``x.l(i)`` (#2002).

    GAMS lets an expression read an attribute of a model (``modelstat``,
    ``objval``, ...) or of a variable (``l``, ``lo``, ``up``, ...). Parsing it
    as a bare ``ExprRef(name)`` left ``.attr`` in the token stream and
    desynchronized the parser. The reader does not evaluate attributes: a
    post-solve reporting assignment that reads one is skipped (it cannot
    affect the generated model), and anywhere else it is refused by name.
    """

    name: str
    attr: str
    indices: list = field(default_factory=list)


@dataclass
class ExprLabel:
    """A quoted set-element label, ``'1'`` in ``x('1')`` (#1503).

    Only meaningful as an index of an indexed reference; anywhere else in an
    expression it is refused, since a label is not a number.
    """

    value: str


class _Label(str):
    """A quoted element label in a domain list, never the name of a set."""


class _SetIndex(str):
    """An index inside ``s(i)`` of a domain: it may already be under control."""


@dataclass
class ExprLag:
    """``i-1``, ``i+2`` or the circular ``i++1`` / ``i--1`` in an index position."""

    name: str
    sign: int
    offset: object
    circular: bool


@dataclass
class ExprDollar:
    """``value$cond``: the value where the condition holds, 0 elsewhere."""

    value: object
    cond: object


@dataclass
class ExprNot:
    operand: object


@dataclass
class ExprBinOp:
    op: str
    left: object
    right: object


@dataclass
class ExprUnaryMinus:
    operand: object


@dataclass
class ExprFunc:
    func: str
    args: list


@dataclass
class ExprSum:
    index_names: list[str]
    dollar_cond: object  # optional
    body: object


@dataclass
class ExprProd:
    index_names: list[str]
    dollar_cond: object
    body: object


@dataclass
class ExprSMinMax:
    """``smin(i, expr)`` / ``smax(i, expr)`` -- a min/max over set elements.

    #1333: this used to parse into ``ExprFunc(op, [body])``, which DISCARDED
    the index names and the ``$`` condition. With them gone the constant
    evaluator could not fold it, returned None, and the ``$``-condition sites
    read None as "include the row" -- so ``c1$(smin(i, d(i)) > 10)..`` with
    ``smin = 1`` generated a row GAMS does not, and the solve returned 3.0 for
    a model whose optimum is -5. Keeping the index set makes it foldable over
    constant data; over an ENDOGENOUS body it is still refused by name in the
    equation-body builder (#1325), which is a different, sound refusal.
    """

    op: str  # "smin" | "smax"
    index_names: list[str]
    dollar_cond: object  # optional
    body: object


@dataclass
class ExprCard:
    set_name: str


@dataclass
class ExprOrd:
    set_name: str


# Executable statements, in source order. ``GamsBound`` and ``GamsSolve`` are the
# other two kinds a program holds.
@dataclass
class StmtAssign:
    name: str
    domain: list
    dollar_cond: object
    expr: object
    is_set: bool = False


@dataclass
class StmtLoop:
    index_names: list
    dollar_cond: object
    body: list


@dataclass
class StmtIf:
    branches: list[tuple]  # (condition or None for ``else``, body)


@dataclass
class StmtWhile:
    cond: object
    body: list
    until: bool  # ``repeat(body until cond)``


@dataclass
class StmtFor:
    name: str
    start: object
    stop: object
    step: object
    down: bool
    body: list


#: Statements a ``while``/``for``/``repeat`` may run before it is refused.
_MAX_LOOP_PASSES = 100_000


class _SolveReached(Exception):
    """Control flow: the program ran into its first ``Solve``."""

    def __init__(self, solve: GamsSolve):
        self.solve = solve


# ── Recursive-descent parser ──────────────────────────────────
class GamsParseError(Exception):
    pass


def _iter_ast(node):
    """Yield every AST node reachable from *node* (dataclass fields and lists)."""
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list | tuple):
            stack.extend(cur)
            continue
        if not hasattr(cur, "__dataclass_fields__"):
            continue
        yield cur
        for f in cur.__dataclass_fields__:
            stack.append(getattr(cur, f))


def _contains_attr(node) -> bool:
    return any(isinstance(n, ExprAttr) for n in _iter_ast(node))


def _references_name(node, name: str) -> bool:
    """Does the expression AST *node* reference symbol *name* (case-insensitive)?"""
    key = name.lower()
    return any(
        isinstance(n, ExprRef | ExprIndex | ExprAttr) and n.name.lower() == key
        for n in _iter_ast(node)
    )


def _conjunction(a, b):
    """The condition ``a and b``, where ``None`` means no condition."""
    if a is None or b is None:
        return b if a is None else a
    return ExprBinOp("and", a, b)


def _attr_error(node: "ExprAttr") -> "GamsParseError":
    return GamsParseError(
        f"Attribute reference '{node.name}.{node.attr}' is not supported by the GAMS "
        "reader here; it only skips post-solve reporting assignments that read one."
    )


def _check_min_max_arity(fn: str, nargs: int) -> None:
    """Refuse a GAMS ``min``/``max`` call with fewer than two arguments.

    #1325: both evaluation arms reach this, so the one-argument form can no
    longer mean one thing when its argument folds to a constant and crash with a
    numpy ``TypeError`` when it does not.
    """
    if nargs < 2:
        raise GamsParseError(
            f"GAMS {fn}() takes two or more arguments, got {nargs}. "
            f"The {fn} of a single value is that value; write it directly."
        )


class _Parser:
    """Recursive-descent parser for GAMS .gms files."""

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0
        # Collected declarations
        self.sets: dict[str, GamsSet] = {}
        self.aliases: dict[str, str] = {}  # alias -> original set
        self.scalars: dict[str, GamsScalar] = {}
        self.parameters: dict[str, GamsParameter] = {}
        self.tables: dict[str, GamsTable] = {}
        self.variables: dict[str, GamsVariable] = {}
        self.equations: dict[str, GamsEquation] = {}
        self.equation_defs: list[GamsEquationDef] = []
        self.models: dict[str, GamsModel] = {}
        self.solves: list[GamsSolve] = []
        self.post_solve_reports: list = []
        self.options: dict[str, str] = {}
        #: Executable statements in source order. GAMS runs them one after
        #: another, so a bound or parameter read before a later assignment keeps
        #: the earlier value, and nothing after a ``Solve`` can change its model.
        self.program: list = []
        self._depth = 0  # nesting of loop/if bodies
        self._symbols: dict[str, str] = {}  # lower-case name -> declared spelling
        self._kinds: dict[str, str] = {}  # lower-case name -> kind of symbol

    # ── Helpers ──

    def _cur(self) -> Token:
        return self.tokens[self.pos]

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def _advance(self) -> Token:
        t = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return t

    def _expect(self, kind: str, value: str | None = None) -> Token:
        t = self._cur()
        if t.kind != kind:
            raise GamsParseError(
                f"Expected {kind}({value!r}) at line {t.line}, got {t.kind}({t.value!r})"
            )
        if value is not None and t.value.lower() != value.lower():
            raise GamsParseError(f"Expected {value!r} at line {t.line}, got {t.value!r}")
        return self._advance()

    def _match_ident(self, value: str) -> bool:
        t = self._cur()
        return t.kind == _Tok.IDENT and t.value.lower() == value.lower()

    def _match_sym(self, value: str) -> bool:
        t = self._cur()
        return t.kind == _Tok.SYMBOL and t.value == value

    def _at_end(self) -> bool:
        return self._cur().kind == _Tok.EOF

    def _skip_semi(self):
        if self._match_sym(";"):
            self._advance()

    def _end_statement(self):
        """Require the statement to end here.

        Leftover text used to be skipped token by token, which read
        ``a = 1 + 9$(0);`` as ``a = 10``.
        """
        t = self._cur()
        if self._match_sym(";"):
            self._advance()
        elif self._at_end() or (self._depth and self._match_sym(")")):
            pass
        elif t.line > self.tokens[self.pos - 1].line and self._cur_kw() in self._STATEMENT_KW:
            pass  # GAMS lets a keyword on a new line end the statement before it
        else:
            raise GamsParseError(
                f"Unexpected {t.value!r} at line {t.line}, column {t.col}: "
                "expected ';' at the end of the statement"
            )

    def _declare(self, name: str, kind: str, *, again: bool = False) -> str:
        """Record a declared name and return its first spelling (GAMS ignores case).

        One name is one symbol, so a second declaration is refused unless *again*
        allows it for the same *kind*.
        """
        known = self._kinds.setdefault(name.lower(), kind)
        spelled = self._symbols.get(name.lower())
        if spelled is not None and (known != kind or not again):
            raise GamsParseError(f"{name!r} is declared again, as a {kind}; it is a {known}")
        return self._symbols.setdefault(name.lower(), name)

    def _symbol(self, name: str) -> str:
        return self._symbols.get(name.lower(), name)

    # ── Labels and explanatory text (#1666) ──

    @staticmethod
    def _touches(a: Token, b: Token) -> bool:
        """Does ``b`` start where ``a`` ends, with no whitespace between?"""
        return a.kind != _Tok.STRING and a.line == b.line and b.col == a.col + len(a.value)

    def _read_label_parts(self) -> list[str]:
        """Read one data label and return its per-dimension parts.

        A GAMS label is a quoted string or an unbroken run of letters, digits,
        ``_``, ``-`` and ``+``; ``.`` joins the parts of a multi-dimensional key.
        The tokenizer splits ``san-diego`` into three tokens and reads ``1.2`` as
        one NUMBER, so the label is rebuilt from tokens that touch and then split
        at its dots. Reading ``san-diego`` as two labels built a different model
        with no diagnostic (#1666).
        """
        parts: list[str] = []
        while True:
            t = self._cur()
            if t.kind == _Tok.STRING:
                parts.append(self._advance().value)
            elif t.kind in (_Tok.IDENT, _Tok.NUMBER):
                run = [self._advance()]
                while True:
                    nxt = self._cur()
                    if not self._touches(run[-1], nxt):
                        break
                    if nxt.kind in (_Tok.IDENT, _Tok.NUMBER):
                        run.append(self._advance())
                    elif (
                        nxt.kind == _Tok.SYMBOL
                        and nxt.value in ("-", "+", ".")
                        and self._peek(1).kind in (_Tok.IDENT, _Tok.NUMBER, _Tok.STRING)
                        and self._touches(nxt, self._peek(1))
                    ):
                        run.append(self._advance())
                    else:
                        break
                raw = "".join(tok.value for tok in run)
                pieces = raw.split(".")
                if any(not piece for piece in pieces):
                    raise GamsParseError(f"Malformed label {raw!r} at line {t.line}")
                parts.extend(pieces)
            else:
                raise GamsParseError(
                    f"Expected a label at line {t.line}, column {t.col}, got {t.value!r}"
                )
            if self._match_sym(".") and self._peek(1).value != "(":
                self._advance()
                continue
            return parts

    def _parse_decl_text(self, *, whole_line: bool = False) -> str:
        """Explanatory text after a declared name (and domain), quoted or not.

        GAMS lets the text go unquoted: it runs to the end of the line, or to the
        ``/`` that opens the data, or to the ``,`` that starts the next item.
        Reading the words as more declared names misassigned every declaration
        after them (#1666). ``whole_line`` is a Table's text, which ends only at
        the end of the line.
        """
        line = self.tokens[self.pos - 1].line
        if self._cur().kind == _Tok.STRING and self._cur().line == line:
            return self._advance().value
        words: list[str] = []
        while True:
            t = self._cur()
            if t.kind == _Tok.EOF or t.line != line:
                break
            if t.kind == _Tok.SYMBOL and (
                t.value in ("/", ";") or (t.value == "," and not whole_line)
            ):
                break
            words.append(self._advance().value)
        return " ".join(words)

    # ── Keywords ──

    _SET_KW = {"set", "sets"}
    _SCALAR_KW = {"scalar", "scalars"}
    _PARAM_KW = {"parameter", "parameters"}
    _TABLE_KW = {"table", "tables"}
    _VAR_KW = {"variable", "variables"}
    _EQ_KW = {"equation", "equations"}
    _MODEL_KW = {"model"}
    _SOLVE_KW = {"solve"}
    _OPTION_KW = {"option", "options"}
    _DISPLAY_KW = {"display"}
    _ABORT_KW = {"abort"}
    _ALIAS_KW = {"alias"}
    _VARTYPE_KW = {
        "positive",
        "nonnegative",
        "negative",
        "free",
        "binary",
        "integer",
        "semicont",
        "semiint",
        "sos1",
        "sos2",
    }
    _UNSUPPORTED_KW = {
        "put",
        "file",
        "execute",
        "system",
        "acronym",
        "acronyms",
        "putclose",
        "execute_unload",
    }

    _STATEMENT_KW = (
        _SET_KW
        | _SCALAR_KW
        | _PARAM_KW
        | _TABLE_KW
        | _VAR_KW
        | _EQ_KW
        | _MODEL_KW
        | _SOLVE_KW
        | _OPTION_KW
        | _DISPLAY_KW
        | _ABORT_KW
        | _ALIAS_KW
        | _VARTYPE_KW
        | {"loop", "if", "for", "while", "repeat"}
    )

    def _cur_kw(self) -> str | None:
        t = self._cur()
        if t.kind != _Tok.IDENT:
            return None
        return t.value.lower()

    # ── Top-level parse ──

    def parse(self):
        # Has a top-level Solve been read? The top-level program only grows here
        # (`_parse_body` swaps in an inner list and restores this one), so each
        # statement is inspected once. Rescanning the whole program before every
        # statement made a 10,000-row file take 20 s to read.
        solved, scanned = False, 0
        while not self._at_end():
            if not solved:
                program = self.program
                solved = any(
                    isinstance(program[i], GamsSolve) for i in range(scanned, len(program))
                )
                scanned = len(program)
            if not solved:
                self._parse_statement()
                continue
            # The model is fixed at the first Solve. What follows is reporting or
            # another solve; text this reader does not know there cannot change it.
            start = self.pos
            try:
                self._parse_statement()
            except GamsParseError:
                self._depth = 0
                self.pos = max(self.pos, start + 1)
                self._skip_to_semi()

    def _parse_statement(self):
        kw = self._cur_kw()
        t = self._cur()
        if self._match_sym(";"):
            self._advance()
        elif self._is_equation_def():
            self._parse_equation_def()
        elif self._is_bound_assign():
            self._parse_bound_assign()
        elif self._is_assign():
            self._parse_assign_stmt()
        elif kw in self._SET_KW:
            self._parse_set_decl()
        elif kw in self._ALIAS_KW:
            self._parse_alias()
        elif kw in self._SCALAR_KW:
            self._parse_scalar_decl()
        elif kw in self._PARAM_KW:
            self._parse_param_decl()
        elif kw in self._TABLE_KW:
            self._parse_table_decl()
        elif kw in self._VARTYPE_KW or kw in self._VAR_KW:
            self._parse_variable_decl()
        elif kw in self._EQ_KW:
            self._parse_equation_decl()
        elif kw in self._MODEL_KW:
            self._parse_model_decl()
        elif kw in self._SOLVE_KW:
            self._parse_solve_stmt()
        elif kw in self._OPTION_KW:
            self._parse_option_stmt()
        elif kw in self._DISPLAY_KW or kw in self._ABORT_KW:
            self._skip_to_semi()
        elif kw == "loop":
            self._parse_loop_stmt()
        elif kw == "for":
            self._parse_for_stmt()
        elif kw == "while":
            self._parse_while_stmt()
        elif kw == "repeat":
            self._parse_repeat_stmt()
        elif kw == "if":
            self._parse_if_stmt()
        elif kw in self._UNSUPPORTED_KW:
            warnings.warn(
                f"GAMS '{t.value}' statement at line {t.line} is not supported "
                f"and was skipped. The resulting model may be incomplete.",
                stacklevel=2,
            )
            self._skip_to_semi()
        elif self._is_option_attribute():
            self._skip_to_semi()
        else:
            # Skipping it would build a different model with no more than a warning.
            raise GamsParseError(f"Unrecognized GAMS statement {t.value!r} at line {t.line}")

    def _is_option_attribute(self) -> bool:
        """``m.limrow = 0;`` or ``e.scale(i) = 2;``: does not change the model."""
        owned = {k.lower() for k in (*self.models, *self.equations)}
        return self._cur_kw() in owned and self._peek(1).value == "."

    def _skip_to_semi(self):
        depth = 0
        while not self._at_end() and not self._match_sym(";"):
            if self._match_sym("("):
                depth += 1
            elif self._match_sym(")"):
                if depth == 0 and self._depth:
                    return  # the end of the enclosing loop/if body
                depth -= 1
            self._advance()
        self._skip_semi()

    # ── Flow control (loop, if, for, while, repeat) ──

    def _parse_body(self, *stops: str) -> list:
        """Statements up to the closing ``)`` (or a keyword in *stops*)."""
        outer, self.program = self.program, []
        self._depth += 1
        try:
            while not self._match_sym(")") and self._cur_kw() not in stops:
                if self._at_end():
                    raise GamsParseError("Unclosed '(' of a loop or if statement")
                self._parse_statement()
            return self.program
        finally:
            self.program = outer
            self._depth -= 1

    def _close_block(self, stmt) -> None:
        self._expect(_Tok.SYMBOL, ")")
        self.program.append(stmt)
        self._end_statement()

    def _parse_loop_stmt(self):
        """``loop(i$cond, statements);``"""
        self._advance()
        self._expect(_Tok.SYMBOL, "(")
        names, cond = self._parse_index_list()
        self._expect(_Tok.SYMBOL, ",")
        self._close_block(StmtLoop(names, cond, self._parse_body()))

    def _parse_if_stmt(self):
        """``if(cond, statements elseif cond, statements else statements);``"""
        self._advance()
        self._expect(_Tok.SYMBOL, "(")
        branches: list[tuple] = []
        while True:
            cond = self._parse_expr()
            self._expect(_Tok.SYMBOL, ",")
            branches.append((cond, self._parse_body("elseif", "else")))
            if self._match_ident("elseif"):
                self._advance()
                continue
            if self._match_ident("else"):
                self._advance()
                branches.append((None, self._parse_body()))
            break
        self._close_block(StmtIf(branches))

    def _parse_while_stmt(self):
        """``while(cond, statements);``"""
        self._advance()
        self._expect(_Tok.SYMBOL, "(")
        cond = self._parse_expr()
        self._expect(_Tok.SYMBOL, ",")
        self._close_block(StmtWhile(cond, self._parse_body(), until=False))

    def _parse_repeat_stmt(self):
        """``repeat(statements until cond);``"""
        self._advance()
        self._expect(_Tok.SYMBOL, "(")
        body = self._parse_body("until")
        self._expect(_Tok.IDENT, "until")
        self._close_block(StmtWhile(self._parse_expr(), body, until=True))

    def _parse_for_stmt(self):
        """``for(k = a to|downto b by c, statements);``"""
        self._advance()
        self._expect(_Tok.SYMBOL, "(")
        name = self._symbol(self._expect(_Tok.IDENT).value)
        self._expect(_Tok.SYMBOL, "=")
        start = self._parse_expr()
        down = self._match_ident("downto")
        self._expect(_Tok.IDENT, "downto" if down else "to")
        stop = self._parse_expr()
        step: object = ExprNum(1.0)
        if self._match_ident("by"):
            self._advance()
            step = self._parse_expr()
        self._expect(_Tok.SYMBOL, ",")
        self._close_block(StmtFor(name, start, stop, step, down, self._parse_body()))

    # ── Lookahead helpers ──

    def _is_equation_def(self) -> bool:
        """name(..) .. expr =e= expr ;"""
        if self._cur().kind != _Tok.IDENT:
            return False
        # scan ahead for ".."
        j = self.pos + 1
        while j < len(self.tokens):
            t = self.tokens[j]
            if t.kind == _Tok.SYMBOL and t.value == "..":
                return True
            if t.kind == _Tok.SYMBOL and t.value == ";":
                return False
            j += 1
        return False

    def _is_bound_assign(self) -> bool:
        """name.lo/up/fx(...) = expr ;"""
        if self._cur().kind != _Tok.IDENT:
            return False
        j = self.pos + 1
        if j < len(self.tokens) and self.tokens[j].value == ".":
            j2 = j + 1
            if j2 < len(self.tokens) and self.tokens[j2].value.lower() in (
                "lo",
                "up",
                "fx",
                "l",
                "m",
                "prior",
                "scale",
            ):
                return True
        return False

    def _is_assign(self) -> bool:
        """``name(...) = expr ;`` where name is a declared set, parameter or scalar."""
        name = self._cur_kw()
        owners = (*self.scalars, *self.parameters, *self.tables, *self.sets)
        return name is not None and name in {k.lower() for k in owners}

    # ── Set declarations ──

    def _parse_set_decl(self):
        self._advance()  # skip 'set'/'sets'
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "set", again=True)
            # optional domain
            domain: list[str] = []
            if self._match_sym("("):
                domain = self._parse_domain()
            old = self.sets.get(name)
            domain = self._merge_domain(name, domain, old, old and (old.elements or old.tuples))
            desc = self._parse_decl_text()
            # data in /.../
            elements: list[tuple[str, ...]] = []
            if self._match_sym("/"):
                self._advance()  # skip /
                elements = self._parse_set_elements()
                self._expect(_Tok.SYMBOL, "/")
            if len(domain) > 1 or any(len(e) > 1 for e in elements):
                self.sets[name] = GamsSet(name, [], desc, domain, elements)
            else:
                self.sets[name] = GamsSet(name, [e[0] for e in elements], desc, domain)
            # optional comma between items
            if self._match_sym(","):
                self._advance()

        self._skip_semi()

    @staticmethod
    def _merge_domain(name: str, domain: list[str], old, has_data) -> list[str]:
        """The domain of a set or parameter that may have been declared before.

        ``Set i 'resources'; ... Set i / r1*r5 /;`` declares once and fills in the
        data later. A second set of data, or another domain, is refused.
        """
        if old is None:
            return domain
        if has_data or (domain and old.domain and domain != old.domain):
            raise GamsParseError(f"{name!r} is declared again with other data or another domain")
        return domain or old.domain

    def _parse_set_elements(self) -> list[tuple[str, ...]]:
        elements: list[tuple[str, ...]] = []
        while not self._at_end() and not self._match_sym("/"):
            elements.extend(self._read_label_keys())
            # The rest of the line up to ',' or '/' is the element's text.
            self._parse_decl_text()
            if self._match_sym(","):
                self._advance()
        return list(dict.fromkeys(elements))

    def _read_label_keys(self) -> list[tuple[str, ...]]:
        """The keys one data label stands for.

        ``a``, ``a.b``, ``i1*i3``, ``(a,b).c`` and ``a.(b,c)``, with or without
        blanks around the dots.
        """
        keys: list[tuple[str, ...]] = [()]
        while True:
            if self._match_sym("("):
                self._advance()
                choices: list[tuple[str, ...]] = []
                while not self._match_sym(")"):
                    choices.extend(self._read_label_keys())
                    if self._match_sym(","):
                        self._advance()
                self._advance()
            else:
                parts = self._read_label_parts()
                choices = [tuple(parts)]
                if self._match_sym("*"):  # range  a1*a5
                    line = self._advance().line
                    end = self._read_label_parts()
                    if len(end) != 1:
                        raise GamsParseError(f"Malformed set range at line {line}")
                    last = self._expand_range(parts[-1], end[0])
                    choices = [(*parts[:-1], label) for label in last]
            keys = [key + choice for key in keys for choice in choices]
            if not self._match_sym("."):
                return keys
            self._advance()

    def _expand_range(self, start: str, end: str) -> list[str]:
        """Expand ``1*5``, ``i01*i12``, ``type-1*type-3`` or ``a*e``."""
        m1 = re.fullmatch(r"(.*?)(\d+)", start)
        m2 = re.fullmatch(r"(.*?)(\d+)", end)
        if m1 and m2 and m1.group(1).lower() == m2.group(1).lower():
            (prefix, first), last = m1.groups(), m2.group(2)
            # Leading zeros are part of the label.
            width = len(first) if first[0] == "0" else 0
            labels = [f"{prefix}{k:0{width}d}" for k in range(int(first), int(last) + 1)]
            if labels and labels[-1].lower() == end.lower():
                return labels
        elif len(start) == len(end) == 1 and start.isalpha() and end.isalpha():
            if start <= end and start.isupper() == end.isupper():
                return [chr(k) for k in range(ord(start), ord(end) + 1)]
        raise GamsParseError(f"Cannot expand set range {start}*{end}")

    # ── Alias ──

    def _parse_alias(self):
        """``Alias (i,j,k), (a,b);`` -- the declared set may stand anywhere in its list."""
        self._advance()  # skip 'alias'
        while True:
            names = self._parse_domain()
            known = [n for n in names if n in self.sets or n in self.aliases]
            if len(known) != 1:
                raise GamsParseError(f"Alias ({', '.join(names)}) must name exactly one known set")
            original = self.aliases.get(known[0], known[0])
            for name in names:
                if name != known[0]:
                    self.aliases[self._declare(name, "set")] = original
            if not self._match_sym(","):
                break
            self._advance()
        self._end_statement()

    # ── Scalars ──

    def _parse_scalar_decl(self):
        self._advance()  # skip 'scalar'/'scalars'
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "parameter")
            desc = self._parse_decl_text()
            val = 0.0
            if self._match_sym("/"):
                self._advance()
                val = 0.0 if self._match_sym("/") else self._read_signed_value()
                self._expect(_Tok.SYMBOL, "/")
            self.scalars[name] = GamsScalar(name, val, desc)
            if self._match_sym(","):
                self._advance()
        self._skip_semi()

    # ── Domain parsing ──

    def _parse_domain(self) -> list[str]:
        """The plain ``(i, j, *)`` domain of a declaration."""
        self._expect(_Tok.SYMBOL, "(")
        names: list[str] = []
        while True:
            if self._match_sym("*"):
                names.append(self._advance().value)
            else:
                names.append(self._symbol(self._expect(_Tok.IDENT).value))
            if not self._match_sym(","):
                break
            self._advance()
        self._expect(_Tok.SYMBOL, ")")
        return names

    # ── Controlling indices ──

    _LAG_OPS = {"+": (1, False), "-": (-1, False), "++": (1, True), "--": (-1, True)}

    def _parse_controlled(self) -> tuple[list, object]:
        """``( item, item, ... )`` as ``(entries, condition or None)``.

        An item is a set or alias, a quoted label (kept as :class:`_Label`, so a
        label spelled like a set is not mistaken for it), a lag ``i+1``, or a
        set-conditioned index ``s(i)``, which ranges over ``i`` where ``s`` holds.
        """
        self._expect(_Tok.SYMBOL, "(")
        entries: list = []
        cond: object = None
        while True:
            t = self._cur()
            if t.kind in (_Tok.STRING, _Tok.NUMBER):
                entries.append(_Label(self._advance().value))
            else:
                name = self._symbol(self._expect(_Tok.IDENT).value)
                nxt = self._cur()
                if self._match_sym("("):
                    inner, more = self._parse_controlled()
                    refs = [self._as_index(e) for e in inner]
                    entries.extend(self._set_index(e) for e in inner)
                    cond = _conjunction(cond, _conjunction(ExprIndex(name, refs), more))
                elif nxt.kind == _Tok.SYMBOL and nxt.value in self._LAG_OPS:
                    entries.append(self._parse_lag(name))
                else:
                    entries.append(name)
            if not self._match_sym(","):
                break
            self._advance()
        self._expect(_Tok.SYMBOL, ")")
        return entries, cond

    @staticmethod
    def _set_index(entry):
        plain = isinstance(entry, str) and not isinstance(entry, _Label)
        return _SetIndex(entry) if plain else entry

    @staticmethod
    def _as_index(entry):
        if isinstance(entry, _Label):
            return ExprLabel(str(entry))
        return ExprRef(entry) if isinstance(entry, str) else entry

    def _parse_lag(self, name: str) -> ExprLag:
        op = self._advance()
        sign, circular = self._LAG_OPS[op.value]
        offset = self._parse_atom()
        if not (self._match_sym(",") or self._match_sym(")")):
            raise GamsParseError(
                f"The lag or lead of {name!r} at line {op.line} needs parentheses around its offset"
            )
        return ExprLag(name, sign, offset, circular)

    def _parse_statement_target(self) -> tuple[list, object]:
        """The ``(domain)$cond`` after the name an equation or assignment writes."""
        entries: list = []
        cond: object = None
        if self._match_sym("("):
            entries, cond = self._parse_controlled()
        while self._match_sym("$"):
            cond = _conjunction(cond, self._parse_dollar_cond())
        return entries, cond

    # ── Parameters ──

    def _parse_param_decl(self):
        self._advance()  # skip 'parameter'/'parameters'
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "parameter", again=True)
            if name in self.scalars or name in self.tables:
                raise GamsParseError(f"{name!r} is declared again, as a parameter")
            domain: list[str] = []
            if self._match_sym("("):
                domain = self._parse_domain()
            old = self.parameters.get(name)
            domain = self._merge_domain(name, domain, old, old and old.data)
            desc = self._parse_decl_text()
            data: dict = {}
            if self._match_sym("/"):
                self._advance()
                data = self._parse_param_data(indexed=bool(domain))
                self._expect(_Tok.SYMBOL, "/")
            self.parameters[name] = GamsParameter(name, domain, data, desc)
            if self._match_sym(","):
                self._advance()
        self._skip_semi()

    def _parse_param_data(self, *, indexed: bool = False) -> dict:
        """``label[.label] value`` records between the slashes of a Parameter.

        #1333: the label/value split used to be a one-token lookahead --
        "this NUMBER is a label if an IDENT or NUMBER follows it". A SIGNED
        value breaks that, because the tokenizer emits ``-`` as its own SYMBOL:
        in ``/1 2, 2 -1, 3 4/`` the record ``2 -1`` failed the test, so ``2``
        was read as a VALUE under the empty key and ``-1`` overwrote it. The
        model silently lost ``a('2') = -1`` (and kept a phantom empty-key entry)
        -- ``sum(a)`` came back 6 where GAMS gives 5. Alphabetic labels were
        unaffected, which is why it went unseen. Five of the issue's six data
        forms were wrong, including the newline-separated one.

        A record is one label (dotted for a multi-dimensional key) followed by
        its value, so that is what this reads. The one ambiguity a label chain
        cannot settle by itself is a bare number with nothing after it --
        ``Parameter p /3.5/`` -- which is a VALUE with no label; it is decided
        by looking for the value that a label must be followed by.
        """
        data: dict = {}
        while not self._at_end() and not self._match_sym("/"):
            start = self.pos
            keys: list[tuple[str, ...]] = []
            if (
                self._cur().kind in (_Tok.IDENT, _Tok.NUMBER, _Tok.STRING) or self._match_sym("(")
            ) and not (
                # ``inf`` is a value, unless a value follows it: then it is a label.
                self._cur_is_inf() and not (indexed and self._peek(1).kind == _Tok.NUMBER)
            ):
                keys = self._read_label_keys()
                if keys and self._match_sym("="):
                    # GAMS allows ``label = value`` as well as ``label value``.
                    self._advance()
                    if not self._value_follows():
                        t = self._cur()
                        raise GamsParseError(
                            f"Expected a value after '=' at line {t.line}, got {t.value!r}"
                        )
            if keys and not self._value_follows():
                # No value after the label. An IDENT label keeps GAMS's
                # value-less form (``/a, b, c/`` -> 0.0); a lone NUMBER was the
                # value itself, under the empty key.
                if self.pos == start + 1 and self.tokens[start].kind == _Tok.NUMBER:
                    self.pos = start
                    keys = []
            val_line = self._cur().line
            val = self._read_signed_value() if self._value_follows() else 0.0
            for label in keys or [("",)]:
                key = label if len(label) > 1 or not keys else label[0]
                if key in data:
                    raise GamsParseError(f"The data key {key!r} at line {val_line} is given twice")
                data[key] = val
            if self._match_sym(","):
                self._advance()
            elif not self._match_sym("/") and self._cur().line == val_line:
                t = self._cur()
                raise GamsParseError(
                    f"Unexpected {t.value!r} after a data record at line {t.line}, column {t.col}"
                )
        return data

    def _cur_is_inf(self) -> bool:
        t = self._cur()
        return t.kind == _Tok.IDENT and t.value.lower() == "inf"

    def _read_signed_value(self) -> float:
        """A data value: an optionally signed number or ``inf``."""
        neg = False
        if self._match_sym("-"):
            self._advance()
            neg = True
        elif self._match_sym("+"):
            self._advance()
        if self._cur_is_inf():
            self._advance()
            val = float("inf")
        else:
            val = float(self._expect(_Tok.NUMBER).value)
        return -val if neg else val

    def _value_follows(self) -> bool:
        """Is the parser sitting on a numeric value (with an optional sign)?"""
        if self._match_sym("-") or self._match_sym("+"):
            nxt = self._peek(1)
            return nxt.kind == _Tok.NUMBER or (
                nxt.kind == _Tok.IDENT and nxt.value.lower() == "inf"
            )
        return self._cur().kind == _Tok.NUMBER or self._cur_is_inf()

    # ── Tables ──

    def _parse_table_decl(self):
        """``Table name(domain) text`` followed by a header line and data rows.

        GAMS places a table by layout, so this reads it by line: the first body
        line (and each line starting ``+``) holds column labels, every other line
        is a row label followed by values, and a value belongs to the column
        whose label it sits under. Collecting only IDENT headers lost numeric
        labels entirely, and assigning values left to right moved a value past a
        blank cell into the wrong column (#1666). A value under no column label
        is refused.
        """
        self._advance()  # skip 'table'
        name = self._declare(self._expect(_Tok.IDENT).value, "parameter", again=True)
        if name in self.scalars or name in self.tables:
            raise GamsParseError(f"{name!r} is declared again, as a table")
        domain: list[str] = []
        if self._match_sym("("):
            domain = self._parse_domain()
        old = self.parameters.get(name)
        domain = self._merge_domain(name, domain, old, old and old.data)
        self.parameters.pop(name, None)
        desc = self._parse_decl_text(whole_line=True)
        lines: list[list[Token]] = []
        while not self._at_end() and not self._match_sym(";"):
            t = self._advance()
            if lines and lines[-1][0].line == t.line:
                lines[-1].append(t)
            else:
                lines.append([t])
        self._expect(_Tok.SYMBOL, ";")

        data: dict = {}
        headers: list[tuple[list[str], int, int]] | None = None
        rows_seen: set[tuple[str, ...]] = set()  # per header block
        for toks in lines:
            if toks[0].kind == _Tok.SYMBOL and toks[0].value == "+":
                headers = self._table_header(toks[1:])
                rows_seen = set()
                continue
            if headers is None:
                headers = self._table_header(toks)
                continue
            row = self._table_row(name, domain, toks, headers, data)
            key = tuple(part.lower() for part in row)
            if row and key in rows_seen:
                raise GamsParseError(
                    f"Table '{name}': row {'.'.join(row)!r} at line {toks[0].line} "
                    f"repeats a row of the same block"
                )
            rows_seen.add(key)
        self.tables[name] = GamsTable(name, domain, data, desc)

    def _table_labels(self, toks: list[Token]) -> list[tuple[list[str], int, int]]:
        """Split one table line into labels with their column spans."""
        sub = _Parser([*toks, Token(_Tok.EOF, "", -1, 0)])
        out = []
        while not sub._at_end():
            first = sub._cur()
            parts = sub._read_label_parts()
            last = sub.tokens[sub.pos - 1]
            width = len(last.value) + (2 if last.kind == _Tok.STRING else 0)
            out.append((parts, first.col, last.col + width))
        return out

    def _table_header(self, toks: list[Token]) -> list[tuple[list[str], int, int]]:
        if not toks:
            raise GamsParseError("Table continuation '+' has no column labels")
        return self._table_labels(toks)

    def _table_row(self, name, domain, toks, headers, data):
        line = toks[0].line
        n_col = len(headers[0][0])
        has_label = not domain or len(domain) > n_col
        row: list[str] = []
        k = 0
        if has_label:
            sub = _Parser([*toks, Token(_Tok.EOF, "", -1, 0)])
            row = sub._read_label_parts()
            k = sub.pos
        values: list[tuple[float, int, int]] = []
        while k < len(toks):
            start = toks[k]
            sign = 1.0
            if start.kind == _Tok.SYMBOL and start.value in ("-", "+") and k + 1 < len(toks):
                sign = -1.0 if start.value == "-" else 1.0
                k += 1
            t = toks[k]
            if t.kind == _Tok.NUMBER:
                val = float(t.value)
            elif t.kind == _Tok.IDENT and t.value.lower() == "inf":
                val = float("inf")
            else:
                raise GamsParseError(
                    f"Table '{name}': expected a number at line {line}, column {t.col}, "
                    f"got {t.value!r}"
                )
            values.append((sign * val, start.col, t.col + len(t.value)))
            k += 1
        for val, v0, v1 in values:
            under = [parts for parts, h0, h1 in headers if v0 < h1 and h0 < v1]
            if len(under) != 1:
                raise GamsParseError(
                    f"Table '{name}': the value {val:g} at line {line}, column {v0} "
                    f"does not sit under exactly one column label"
                )
            key = [*row, *under[0]]
            if domain and len(key) != len(domain):
                raise GamsParseError(
                    f"Table '{name}' has {len(domain)} dimensions but line {line} "
                    f"gives the key {'.'.join(key)!r}"
                )
            data[tuple(key) if len(key) > 1 else key[0]] = val
        return row

    # ── Variables ──

    def _parse_variable_decl(self):
        var_type = "free"
        explicit_type = False
        kw = self._cur_kw()
        if kw in self._VARTYPE_KW:
            var_type = "positive" if kw == "nonnegative" else kw
            explicit_type = True
            self._advance()
        # optional 'variable'/'variables' keyword
        if self._cur_kw() in self._VAR_KW:
            self._advance()
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "variable", again=True)
            domain: list[str] = []
            if self._match_sym("("):
                domain = self._parse_domain()
            desc = self._parse_decl_text()
            existing = self.variables.get(name)
            if existing is None:
                self.variables[name] = GamsVariable(name, var_type, domain, desc)
            else:
                self._redeclare_variable(existing, var_type, explicit_type, domain, desc)
            if self._match_sym(","):
                self._advance()
        self._skip_semi()

    def _redeclare_variable(
        self,
        gv: GamsVariable,
        var_type: str,
        explicit_type: bool,
        domain: list[str],
        desc: str,
    ) -> None:
        """Apply a repeated declaration of ``gv`` (#1986).

        GAMS lets a type statement repeat only a variable's name
        (``Variables x(i,j); Positive Variable x;`` -- GAMS's own
        ``trnsport.gms``). That sets the type and keeps the domain. Replacing
        the symbol dropped ``(i,j)`` and read the model as a scalar ``x``,
        which solved ``infeasible``. A repeated declaration whose domain or
        type conflicts with the first is refused rather than guessed at.
        """
        if domain and domain != gv.domain:
            raise GamsParseError(
                f"variable {gv.name!r} is redeclared with domain ({', '.join(domain)}) "
                f"but was declared with domain ({', '.join(gv.domain)}); GAMS rejects "
                "a domain change on redeclaration"
            )
        if explicit_type and var_type != gv.var_type:
            if gv.var_type != "free":
                raise GamsParseError(
                    f"variable {gv.name!r} is redeclared as {var_type} but was "
                    f"declared {gv.var_type}; a conflicting type redeclaration is "
                    "not supported"
                )
            gv.var_type = var_type
        if desc and not gv.description:
            gv.description = desc

    # ── Equations declaration ──

    def _parse_equation_decl(self):
        self._advance()  # skip 'equation'/'equations'
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "equation", again=True)
            domain: list[str] = []
            if self._match_sym("("):
                domain = self._parse_domain()
            desc = self._parse_decl_text()
            self.equations[name] = GamsEquation(name, domain, desc)
            if self._match_sym(","):
                self._advance()
        self._skip_semi()

    # ── Equation definitions ──

    def _parse_equation_def(self):
        name = self._symbol(self._expect(_Tok.IDENT).value)
        domain, dollar_cond = self._parse_statement_target()
        self._expect(_Tok.SYMBOL, "..")
        lhs = self._parse_expr()
        sense_tok = self._advance()
        sense = sense_tok.value.lower()
        if sense not in ("=e=", "=l=", "=g="):
            raise GamsParseError(
                f"Expected =e=, =l= or =g= in equation {name!r} at line {sense_tok.line}, "
                f"got {sense_tok.value!r}"
            )
        rhs = self._parse_expr()
        self._end_statement()
        self.equation_defs.append(GamsEquationDef(name, domain, dollar_cond, lhs, sense, rhs))

    # ── Bound assignments ──

    def _parse_bound_assign(self):
        var_name = self._symbol(self._expect(_Tok.IDENT).value)
        self._expect(_Tok.SYMBOL, ".")
        suffix = self._expect(_Tok.IDENT).value.lower()
        domain, dollar_cond = self._parse_statement_target()
        self._expect(_Tok.SYMBOL, "=")
        expr = self._parse_expr()
        self._end_statement()
        self.program.append(GamsBound(var_name, suffix, domain, dollar_cond, expr))

    # ── Set, parameter and scalar assignment ──

    def _parse_assign_stmt(self):
        name = self._symbol(self._expect(_Tok.IDENT).value)
        domain, dollar_cond = self._parse_statement_target()
        self._expect(_Tok.SYMBOL, "=")
        expr = self._parse_expr()
        self._end_statement()
        if self.solves and (_contains_attr(expr) or _contains_attr(dollar_cond)):
            # Post-solve reporting (``MODELSTAT = m.modelstat;``, #2002): it
            # reads the solve's results, and GAMS executes it after the model
            # is generated, so it cannot change the model this reader builds.
            self.post_solve_reports.append((name, domain, dollar_cond, expr))
        self.program.append(StmtAssign(name, domain, dollar_cond, expr, is_set=name in self.sets))

    # ── Model / Solve / Option ──

    def _parse_model_decl(self):
        """``Model m "text" / e1, e2 /, n / all - e3 /, k / m + e4 /;``"""
        self._advance()  # skip 'model'
        while not self._at_end() and not self._match_sym(";"):
            name = self._declare(self._expect(_Tok.IDENT).value, "model")
            self._parse_decl_text()  # explanatory text
            self._expect(_Tok.SYMBOL, "/")
            self.models[name] = self._parse_model_equations()
            self.models[name].name = name
            self._expect(_Tok.SYMBOL, "/")
            if self._match_sym(","):
                self._advance()
        self._skip_semi()

    def _parse_model_equations(self) -> GamsModel:
        declared = list(self.equations)
        eqs: list[str] = []
        only_all = False
        remove = False
        while not self._match_sym("/"):
            if self._match_sym(",") or self._match_sym("+") or self._match_sym("-"):
                remove = self._advance().value == "-"
                continue
            item = self._symbol(self._expect(_Tok.IDENT).value)
            if item.lower() == "all":
                names = declared
            elif item in self.models:
                other = self.models[item]
                names = other.declared if other.equations == ["all"] else other.equations
            elif item in self.equations:
                names = [item]
            else:
                raise GamsParseError(f"Model statement names the unknown equation {item!r}")
            if self._match_sym("."):  # MCP pair ``equation.variable``
                self._advance()
                self._expect(_Tok.IDENT)
            only_all = item.lower() == "all" and not eqs and not remove
            if remove:
                eqs = [e for e in eqs if e not in names]
            else:
                eqs += [e for e in names if e not in eqs]
            remove = False
        return GamsModel("", ["all"] if only_all else eqs, declared)

    def _parse_solve_stmt(self):
        """``Solve m using lp minimizing z;`` with the two clauses in either order.

        Objectiveless model types (CNS, MCP) have no sense keyword and no
        objective variable; they are feasibility / square-system solves.
        """
        self._advance()  # skip 'solve'
        solve = GamsSolve(self._symbol(self._expect(_Tok.IDENT).value))
        while self._cur().kind == _Tok.IDENT:
            clause = self._cur_kw() or ""
            if clause == "using":
                self._advance()
                solve.model_type = self._expect(_Tok.IDENT).value.lower()
            elif clause in self._SENSES:
                self._advance()
                solve.sense = self._SENSES[clause]
                solve.objective_var = self._symbol(self._expect(_Tok.IDENT).value)
            else:
                break
        self._end_statement()
        self.solves.append(solve)
        self.program.append(solve)

    _SENSES = {
        **dict.fromkeys(("minimizing", "minimising", "min"), "minimizing"),
        **dict.fromkeys(("maximizing", "maximising", "max"), "maximizing"),
    }

    def _parse_option_stmt(self):
        """``option optcr = 0, limrow = 0;`` -- solver and listing options only."""
        self._advance()  # skip 'option'
        while not self._at_end() and not self._match_sym(";"):
            t = self._advance()
            if t.kind == _Tok.IDENT and self._match_sym("="):
                self._advance()
                self.options[t.value] = self._cur().value
        self._skip_semi()

    # ── Dollar condition ──

    def _parse_dollar_cond(self):
        self._advance()  # skip $
        if self._match_sym("("):
            self._advance()
            expr = self._parse_expr()
            self._expect(_Tok.SYMBOL, ")")
            return expr
        return self._parse_atom()

    # ── Expression parser (operator precedence, explicit stack) ──
    #
    # Grammar:
    #
    #     expr  := conj (('or'|'xor') conj)*
    #     conj  := neg ('and' neg)*
    #     neg   := 'not' neg | rel
    #     rel   := add [cmp add]           cmp: < > <= >= = <> (or lt gt le ge eq ne)
    #     add   := mul (('+'|'-') mul)*
    #     mul   := unary (('*'|'/') unary)*
    #     unary := ('-'|'+') power | power
    #     power := cond ['**' unary]
    #     cond  := atom ('$' condition)*
    #     atom  := number | '(' expr ')' | name | name(...) | func(...) | sum(...)
    #
    # It was written as one Python function per level, so every parenthesis
    # cost ~6 frames and nesting ~170 deep raised RecursionError. ``to_gams``
    # writes exactly that: ``dm.sum`` over n terms scalarizes to a left-deep
    # fold that prints as n opening parentheses, so the reader could not read
    # the writer's output back for n in the low hundreds (#1739). Here
    # parentheses, operators and signs live on explicit stacks; only function
    # arguments, index lists and ``sum``-style bodies still recurse, and their
    # depth is the nesting of calls in the source, not the number of terms.

    _CMP_OPS = frozenset(("<", ">", "<=", ">=", "=", "<>"))
    # Binary precedence; ``**`` is right-associative. A prefix sign binds
    # tighter than ``*`` and looser than ``**`` (``-a**b`` is ``-(a**b)``,
    # ``-a*b`` is ``(-a)*b``).
    _BIN_PREC = {"+": 2, "-": 2, "*": 3, "/": 3, "**": 5, **{op: 1 for op in _CMP_OPS}}
    _BIN_PREC.update({"and": -1, "or": -2, "xor": -2})
    _NEG_PREC = 4
    _NOT_PREC = 0
    _WORD_OPS = {
        **{w: w for w in ("and", "or", "xor")},
        **{"lt": "<", "gt": ">", "le": "<=", "ge": ">=", "eq": "=", "ne": "<>"},
    }

    def _parse_expr(self):
        vals: list = []
        # ("(", "") | ("neg", "") | ("not", "") | ("bin", op)
        ops: list[tuple[str, str]] = []
        cmp_seen = [False]  # one entry per open parenthesis, plus the outer level

        def prec(entry) -> int:
            kind, op = entry
            if kind == "bin":
                return self._BIN_PREC[op]
            return self._NEG_PREC if kind == "neg" else self._NOT_PREC

        def reduce_top() -> None:
            kind, op = ops.pop()
            if kind == "neg":
                vals.append(ExprUnaryMinus(vals.pop()))
            elif kind == "not":
                vals.append(ExprNot(vals.pop()))
            else:
                right = vals.pop()
                vals.append(ExprBinOp(op, vals.pop(), right))

        def push_binary(op: str) -> None:
            p = self._BIN_PREC[op]
            right_assoc = op == "**"
            while ops and ops[-1][0] != "(":
                q = prec(ops[-1])
                if q > p or (q == p and not right_assoc):
                    reduce_top()
                else:
                    break
            ops.append(("bin", op))

        while True:
            # Operand position: optional sign (not two in a row), then '(' or an atom.
            sign_ok = True
            while True:
                t = self._cur()
                if t.kind == _Tok.SYMBOL and t.value in ("-", "+") and sign_ok:
                    self._advance()
                    if t.value == "-":
                        ops.append(("neg", ""))
                    sign_ok = False
                elif t.kind == _Tok.IDENT and t.value.lower() == "not":
                    self._advance()
                    ops.append(("not", ""))
                    cmp_seen[-1] = False
                    sign_ok = True
                elif t.kind == _Tok.SYMBOL and t.value == "(":
                    self._advance()
                    ops.append(("(", ""))
                    cmp_seen.append(False)
                    sign_ok = True
                else:
                    vals.append(self._parse_atom())
                    break

            # Operator position: close parentheses, then a binary operator or stop.
            while True:
                t = self._cur()
                v = t.value if t.kind == _Tok.SYMBOL else None
                if t.kind == _Tok.IDENT:
                    v = self._WORD_OPS.get(t.value.lower())
                if v == "$":
                    # Binds tighter than any other operator. With an adjacent
                    # ``**`` the two readings differ, so parentheses are required.
                    cond = self._parse_dollar_cond()
                    if (ops and ops[-1] == ("bin", "**")) or self._match_sym("**"):
                        raise GamsParseError(
                            f"'$' next to '**' at line {t.line} is ambiguous; add parentheses"
                        )
                    vals[-1] = ExprDollar(vals[-1], cond)
                    continue
                if v == ")" and len(cmp_seen) > 1:
                    self._advance()
                    while ops[-1][0] != "(":
                        reduce_top()
                    ops.pop()
                    cmp_seen.pop()
                    continue
                if v == "**":
                    push_binary("**")
                elif v in ("*", "/") and not (v == "*" and self._peek(1).value == "*"):
                    push_binary(v)
                elif v in ("+", "-"):
                    push_binary(v)
                elif v in ("and", "or", "xor"):
                    cmp_seen[-1] = False
                    push_binary(v)
                elif v in self._CMP_OPS and not cmp_seen[-1]:
                    cmp_seen[-1] = True
                    push_binary(v)
                else:
                    if len(cmp_seen) > 1:
                        self._expect(_Tok.SYMBOL, ")")  # raises: unclosed '('
                    while ops:
                        reduce_top()
                    return vals[0]
                self._advance()
                break

    # GAMS built-in functions
    _GAMS_FUNCS = {
        "exp",
        "log",
        "log2",
        "log10",
        "sqrt",
        "sqr",
        "abs",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "power",
        "rpower",
        "sign",
        "signpower",
        "min",
        "max",
        "ceil",
        "floor",
        "round",
        "mod",
        "uniform",
        "normal",
        "errorf",
        "sigmoid",
    }

    _INDEXED_OPS = {"sum", "prod", "smin", "smax"}

    def _parse_atom(self):
        t = self._cur()

        # number literal
        if t.kind == _Tok.NUMBER:
            self._advance()
            return ExprNum(float(t.value))

        # parenthesized expression
        if t.kind == _Tok.SYMBOL and t.value == "(":
            self._advance()
            expr = self._parse_expr()
            self._expect(_Tok.SYMBOL, ")")
            return expr

        # identifier: could be func, indexed op, indexed ref, or simple ref
        if t.kind == _Tok.IDENT:
            name_lower = t.value.lower()

            # indexed operations: sum, prod, smin, smax
            if name_lower in self._INDEXED_OPS:
                return self._parse_indexed_op(name_lower)

            # card(set), ord(set)
            if name_lower == "card":
                self._advance()
                self._expect(_Tok.SYMBOL, "(")
                sname = self._symbol(self._expect(_Tok.IDENT).value)
                self._expect(_Tok.SYMBOL, ")")
                return ExprCard(sname)
            if name_lower == "ord":
                self._advance()
                self._expect(_Tok.SYMBOL, "(")
                sname = self._symbol(self._expect(_Tok.IDENT).value)
                self._expect(_Tok.SYMBOL, ")")
                return ExprOrd(sname)

            # built-in functions
            if name_lower in self._GAMS_FUNCS and self._peek(1).value == "(":
                return self._parse_func_call()

            # attribute reference: name.attr or name.attr(i,j) (#2002)
            if (
                self._peek(1).kind == _Tok.SYMBOL
                and self._peek(1).value == "."
                and self._peek(2).kind == _Tok.IDENT
            ):
                self._advance()  # name
                self._advance()  # '.'
                attr = self._advance().value.lower()
                indices: list = []
                if self._match_sym("("):
                    indices = self._parse_indexed_ref_indices()
                return ExprAttr(self._symbol(t.value), attr, indices)

            # indexed reference: name(i,j)
            if self._peek(1).value == "(":
                # check if this is a function call on expressions
                # vs an indexed variable/param reference
                # heuristic: if name is a known variable/param/set, it's indexing
                return self._parse_indexed_ref()

            # simple name reference
            self._advance()
            return ExprRef(self._symbol(t.value))

        raise GamsParseError(f"Unexpected token {t.kind}({t.value!r}) at line {t.line}")

    def _parse_indexed_op(self, op_name: str):
        self._advance()  # skip sum/prod/smin/smax
        self._expect(_Tok.SYMBOL, "(")
        # parse index list
        index_names, dollar_cond = self._parse_index_list()
        self._expect(_Tok.SYMBOL, ",")
        body = self._parse_expr()
        self._expect(_Tok.SYMBOL, ")")
        if op_name == "sum":
            return ExprSum(index_names, dollar_cond, body)
        elif op_name == "prod":
            return ExprProd(index_names, dollar_cond, body)
        else:
            # #1333: keep the index names and the condition. They used to be
            # dropped here (``ExprFunc(op_name, [body])``), which is what made
            # the construct unfoldable and let it fail open in a condition.
            return ExprSMinMax(op_name, index_names, dollar_cond, body)

    def _parse_index_list(self) -> tuple[list, object]:
        """The controlling indices of ``sum``/``loop``: ``i``, ``s(i)`` or ``(i,j)``, then ``$``."""
        if self._match_sym("(") or self._peek(1).value == "(":
            wrapped = self._match_sym("(")
            name = "" if wrapped else self._symbol(self._expect(_Tok.IDENT).value)
            entries, cond = self._parse_controlled()
            if not wrapped:
                refs = [self._as_index(e) for e in entries]
                cond = _conjunction(ExprIndex(name, refs), cond)
                entries = [self._set_index(e) for e in entries]
        else:
            entries, cond = [self._symbol(self._expect(_Tok.IDENT).value)], None
        if any(isinstance(e, ExprLag) for e in entries):
            raise GamsParseError("A lag or lead cannot control a sum or a loop")
        while self._match_sym("$"):
            cond = _conjunction(cond, self._parse_dollar_cond())
        return entries, cond

    def _parse_func_call(self):
        func_name = self._advance().value.lower()
        self._expect(_Tok.SYMBOL, "(")
        args: list = []
        while not self._match_sym(")"):
            args.append(self._parse_expr())
            if self._match_sym(","):
                self._advance()
        self._expect(_Tok.SYMBOL, ")")
        return ExprFunc(func_name, args)

    def _parse_indexed_ref(self):
        name = self._symbol(self._advance().value)
        return ExprIndex(name, self._parse_indexed_ref_indices())

    def _parse_indexed_ref_indices(self) -> list:
        self._expect(_Tok.SYMBOL, "(")
        indices: list = []
        while not self._match_sym(")"):
            # A quoted element label, ``x('1')`` -- the form ``to_gams`` itself
            # writes for every element of an array variable (#1503). It is an
            # index position only; a label is never an arithmetic operand.
            if self._cur().kind == _Tok.STRING and self._peek(1).value in (",", ")"):
                indices.append(ExprLabel(self._advance().value))
            elif self._cur().kind == _Tok.NUMBER and self._peek(1).value in (",", ")"):
                # ``y(1)``: an unquoted numeric label
                indices.append(ExprLabel(self._advance().value))
            elif self._cur().kind == _Tok.IDENT and self._peek(1).value in self._LAG_OPS:
                indices.append(self._parse_lag(self._symbol(self._advance().value)))
            else:
                indices.append(self._parse_expr())
            if self._match_sym(","):
                self._advance()
        self._expect(_Tok.SYMBOL, ")")
        return indices


_DEFAULT_LOWER = {"free": -math.inf, "negative": -math.inf, "semicont": 1.0, "semiint": 1.0}
_DEFAULT_UPPER = {"negative": 0.0, "binary": 1.0}
#: discopt's own "no bound" value for a variable side.
_GAMS_INF = 9.999e19
_GAMS_CONSTANTS = {"yes": 1.0, "no": 0.0, "inf": math.inf, "eps": 0.0}
_LOGICAL_OPS = _Parser._CMP_OPS | {"and", "or", "xor"}


# ── Model builder: parsed GAMS AST → discopt Model ────────────
class _ModelBuilder:
    """Convert parsed GAMS declarations into a discopt Model."""

    def __init__(self, parser: _Parser):
        self.p = parser
        # resolved set elements as ordered lists
        self.set_elements: dict[str, list[str]] = {}  # one-dimensional sets
        self.set_tuples: dict[str, set[tuple[str, ...]]] = {}  # multi-dimensional sets
        self._spelling: dict[str, str] = {}  # lower-case label -> spelling
        #: Values assigned so far to ``(variable, lo|up|l, element key or None)``.
        self._attributes: dict[tuple, float | None] = {}
        # resolved parameter values: name -> {tuple_key: float}
        self.param_values: dict[str, dict] = {}
        # scalar values: name -> float
        self.scalar_values: dict[str, float] = {}
        # discopt variable references: (var_name, *indices) -> Expression
        from discopt.modeling.core import Variable

        self.dvar_map: dict[str, Variable] = {}
        self.model: Model | None = None
        self._initial_values: dict = {}  # var_name -> {flat_idx: float} or float
        #: ``(variable, suffix, element key or None, value)`` in execution order.
        self._bound_values: list[tuple] = []
        self._label_cache: dict[tuple, dict[str, tuple[str, int]]] = {}

    def build(self) -> Model:
        from discopt.modeling.core import Model

        # 1. Resolve sets (including aliases)
        self._resolve_sets()
        # 1b. Every data label must lie in its declared domain (#1666)
        self._check_data_domains()
        # 2. Declared scalar and parameter data
        self._resolve_scalars()
        self._resolve_parameters()
        # 3. Run the statements, in order, up to the first Solve
        solve = self._execute_program()
        self._equation_defs = self._model_equations(solve)
        # 4. Create discopt model
        model_name = solve.model_name if solve else "gams_model"
        m = Model(model_name)
        self.model = m
        # 5. Create variables (a substitutable objective variable is not one, #2002)
        self._subst_obj_var = self._substitutable_objective_var(solve)
        self._create_variables(m)
        # 6. Build equations (constraints + objective)
        self._build_equations(m, solve)
        # 7. Apply bounds (lo, up, fx) and initial values (l)
        self._apply_bounds(m)
        # 7b. Semicontinuous / semi-integer: needs the final bounds.
        self._lower_semi_variables(m)
        # 8. Store initial values on the model
        if self._initial_values:
            m._gams_initial_values = self._initial_values  # type: ignore[attr-defined]
        return m

    def _resolve_sets(self):
        for name, gs in self.p.sets.items():
            if gs.tuples or len(gs.domain) > 1:
                self.set_tuples[name] = set()
            else:
                self.set_elements[name] = gs.elements
            for label in (*gs.elements, *(part for key in gs.tuples for part in key)):
                self._universal(label)
        # aliases point to the same elements
        for alias, original in self.p.aliases.items():
            if original in self.set_elements:
                self.set_elements[alias] = self.set_elements[original]

    def _universal(self, label: str) -> str:
        """One spelling per label for a position without a declared set."""
        return self._spelling.setdefault(label.lower(), label)

    def _check_data_domains(self):
        """Refuse data whose labels are not members of the declared domain.

        GAMS rejects such data at compile time ($170 domain violation). Accepting
        it is how a misread label used to vanish: a mangled ``san`` or a
        description word read as a label became an entry no equation ever looked
        up, and the model solved with that data missing (#1666). Labels are
        case-insensitive in GAMS, so each one is rewritten to the spelling its
        set declared -- otherwise ``Seattle`` data never reached the ``seattle``
        rows. A ``*`` (universe) domain position is not checked.
        """

        def canon(owner: str, domain: list[str], key) -> tuple[str, ...]:
            parts = key if isinstance(key, tuple) else (key,)
            if not domain:
                return tuple(self._universal(part) if part else part for part in parts)
            if parts == ("",) or len(parts) != len(domain):
                raise GamsParseError(
                    f"'{owner}' is declared over ({', '.join(domain)}) but has the data "
                    f"key {'.'.join(parts) or '(none)'!r}"
                )
            out = []
            for part, dom in zip(parts, domain):
                if dom == "*":
                    out.append(self._universal(part))
                    continue
                elems = self._lookup_set_elements(dom)
                if elems is None:
                    raise GamsParseError(f"'{owner}' is declared over the unknown set '{dom}'")
                spelled = {e.lower(): e for e in elems}.get(part.lower())
                if spelled is None:
                    raise GamsParseError(
                        f"'{owner}': the label {part!r} is not an element of the set '{dom}'"
                    )
                out.append(spelled)
            return tuple(out)

        def fix(owner: str, domain: list[str], data: dict) -> dict:
            fixed = {}
            for key, val in data.items():
                parts = canon(owner, domain, key)
                new_key = parts if len(parts) > 1 else parts[0]
                if new_key in fixed:
                    raise GamsParseError(f"'{owner}': the key {new_key!r} is given twice")
                fixed[new_key] = val
            return fixed

        for gs in self.p.sets.values():
            if gs.domain:
                elems = [canon(gs.name, gs.domain, e)[0] for e in gs.elements]
                gs.elements[:] = elems
            if gs.name in self.set_tuples:
                self.set_tuples[gs.name] = {canon(gs.name, gs.domain, t) for t in gs.tuples}
        for gp in self.p.parameters.values():
            gp.data = fix(gp.name, gp.domain, gp.data)
        for gt in self.p.tables.values():
            gt.data = fix(gt.name, gt.domain, gt.data)

    def _resolve_scalars(self):
        for name, gs in self.p.scalars.items():
            self.scalar_values[name] = gs.value

    def _resolve_parameters(self):
        for name, gp in self.p.parameters.items():
            self.param_values[name] = dict(gp.data)
        for name, gt in self.p.tables.items():
            self.param_values[name] = dict(gt.data)

    def _lookup_set_elements(self, name: str) -> list[str] | None:
        """Resolve a set/alias name to its element list, or None if unknown."""
        resolved = self.p.aliases.get(name, name)
        if resolved in self.set_elements:
            return self.set_elements[resolved]
        for k, v in self.set_elements.items():
            if k.lower() == resolved.lower():
                return v
        return None

    # ── Indices ──

    def _index_envs(self, entries: list, cond, env: dict, *, control: bool = False):
        """Yield *env* extended by each element tuple the entries range over.

        A name already in *env* stays fixed, and a name used twice (``x(i,i)``)
        takes one value. *control* is for ``sum``/``prod``/``loop``, which may not
        reuse a controlled index. A condition that cannot be evaluated is refused:
        reading it as true summed over the elements ``s(i)`` was meant to exclude.
        """
        import itertools

        names: list[str] = []
        for entry in entries:
            name = entry.name if isinstance(entry, ExprLag) else entry
            if isinstance(name, _Label) or name in names:
                continue
            if name in env:
                if control and not isinstance(name, _SetIndex):
                    raise GamsParseError(f"The index {name!r} is already under control")
                continue
            if self._lookup_set_elements(name) is not None:
                names.append(name)
            elif control or isinstance(entry, ExprLag):
                raise GamsParseError(f"Unknown set '{name}'")
        index_sets = [list(self._lookup_set_elements(name) or []) for name in names]
        for combo in itertools.product(*index_sets):
            local = {**env, **dict(zip(names, combo))}
            if cond is None or self._truth(cond, local):
                yield local

    def _truth(self, cond, env: dict) -> bool:
        val = self._eval_const_expr_with_env(cond, env)
        if val is None:
            raise GamsParseError("a $-condition or index condition could not be evaluated")
        return val != 0.0

    def _owner_domain(self, owner: str) -> list[str]:
        for table in (
            self.p.variables,
            self.p.parameters,
            self.p.tables,
            self.p.sets,
            self.p.equations,
        ):
            if owner in table:
                return list(table[owner].domain)  # type: ignore[attr-defined]
        return []

    def _domain_labels(self, owner: str, dim: int) -> dict[str, tuple[str, int]] | None:
        """``{lower-case label: (spelling, position)}`` of one dimension of *owner*.

        ``None`` for a universe (``*``) or undeclared domain.
        """
        key = (owner, dim)
        if key not in self._label_cache:
            domain = self._owner_domain(owner)
            elems = self._lookup_set_elements(domain[dim]) if dim < len(domain) else None
            if elems is None:
                return None
            self._label_cache[key] = {e.lower(): (e, k) for k, e in enumerate(elems)}
        return self._label_cache[key]

    def _element(self, entry, env: dict, owner: str, dim: int) -> str | None:
        """The element an index entry names, or ``None`` for a lag past the end."""
        if isinstance(entry, ExprLag):
            found = self._lagged(entry, env, owner, dim)
            if found is None:
                return None
            label = found
        elif isinstance(entry, ExprLabel):
            label = entry.value
        else:
            name = entry.name if isinstance(entry, ExprRef) else entry
            if not isinstance(name, str):
                raise GamsParseError(f"Unsupported index expression in a reference to {owner!r}")
            if isinstance(name, _Label) or name not in env:
                if isinstance(entry, ExprRef):
                    raise GamsParseError(
                        f"The index {name!r} of {owner!r} is not under the control of a set"
                    )
                label = str(name)
            else:
                label = env[name]
        labels = self._domain_labels(owner, dim)
        if labels is None:
            return self._universal(label)
        if label.lower() not in labels:
            raise GamsParseError(
                f"The label {label!r} is not an element of dimension {dim + 1} of {owner!r}"
            )
        return labels[label.lower()][0]

    def _lagged(self, lag: ExprLag, env: dict, owner: str, dim: int) -> str | None:
        if lag.name not in env:
            raise GamsParseError(
                f"The index {lag.name!r} of {owner!r} is not under the control of a set"
            )
        offset = self._eval_const_expr_with_env(lag.offset, env)
        if offset is None or offset != int(offset):
            raise GamsParseError(f"The lag or lead of {lag.name!r} is not a constant integer")
        step = lag.sign * int(offset)

        def move(labels: list[str]) -> str | None:
            pos = labels.index(env[lag.name].lower()) + step
            if lag.circular:
                pos %= len(labels)
            return labels[pos] if 0 <= pos < len(labels) else None

        own = [e.lower() for e in self._lookup_set_elements(lag.name) or []]
        target = move(own)
        labels = self._domain_labels(owner, dim)
        if labels is not None and list(labels) != own and env[lag.name].lower() in labels:
            # Over a subset, a step in the subset and one in the declared domain
            # can land on different elements.
            if move(list(labels)) != target:
                raise GamsParseError(
                    f"A lag or lead of {lag.name!r}, a subset of the domain of {owner!r}, "
                    "is not supported"
                )
        return target

    def _element_key(self, entries: list, env: dict, owner: str) -> tuple[str, ...] | None:
        """The element tuple of a reference; ``None`` when a lag runs off the set."""
        domain = self._owner_domain(owner)
        undeclared = not domain and (
            owner in self.p.parameters
            or owner in self.p.tables
            or owner in self.set_tuples
            or owner in self.p.equations
        )
        if undeclared:  # ``Parameter load / t1 5 /``: the data or first use decides
            known = {*self.param_values.get(owner, ()), *self.set_tuples.get(owner, ())}
            sizes = {len(k) if isinstance(k, tuple) else 1 for k in known if k and k != ("",)}
            bad = known & {"", ("",)} or sizes - {len(entries)} or owner in self.scalar_values
        else:
            bad = len(domain) != len(entries)
        if bad:
            raise GamsParseError(
                f"{owner!r} is declared with {len(domain)} dimension(s) "
                f"but is used with {len(entries)}"
            )
        key = [self._element(e, env, owner, k) for k, e in enumerate(entries)]
        if any(e is None for e in key):
            return None
        return tuple(e for e in key if e is not None)

    # ── Statement execution ──

    def _execute_program(self) -> "GamsSolve | None":
        """Run the program up to its first Solve, which fixes the model."""
        try:
            self._run(self.p.program, {})
        except _SolveReached as reached:
            if len(self.p.solves) > 1:
                warnings.warn(
                    f"The GAMS file has {len(self.p.solves)} Solve statements; the model "
                    "read is the one the first of them solves.",
                    stacklevel=2,
                )
            return reached.solve
        if self.p.solves:
            raise GamsParseError("No Solve statement of the file is ever executed")
        return None

    def _run(self, statements: list, env: dict) -> None:
        for stmt in statements:
            if isinstance(stmt, GamsSolve):
                raise _SolveReached(stmt)
            if isinstance(stmt, GamsBound):
                self._run_bound(stmt, env)
            elif isinstance(stmt, StmtAssign):
                self._run_assign(stmt, env)
            elif isinstance(stmt, StmtLoop):
                # The elements are fixed on entry: the body may change the set.
                envs = list(self._index_envs(stmt.index_names, stmt.dollar_cond, env, control=True))
                for local in envs:
                    self._run(stmt.body, local)
            elif isinstance(stmt, StmtIf):
                for cond, body in stmt.branches:
                    if cond is None or self._truth(cond, env):
                        self._run(body, env)
                        break
            elif isinstance(stmt, StmtWhile):
                for _ in range(_MAX_LOOP_PASSES):
                    if not stmt.until and not self._truth(stmt.cond, env):
                        break
                    self._run(stmt.body, env)
                    if stmt.until and self._truth(stmt.cond, env):
                        break
                else:
                    raise GamsParseError(f"A loop did not end after {_MAX_LOOP_PASSES} passes")
            elif isinstance(stmt, StmtFor):
                self._run_for(stmt, env)

    def _run_for(self, stmt: StmtFor, env: dict) -> None:
        ends = [self._eval_const_expr_with_env(e, env) for e in (stmt.start, stmt.stop, stmt.step)]
        if stmt.name not in self.scalar_values or None in ends:
            raise GamsParseError(f"Cannot evaluate the range of the for loop over {stmt.name!r}")
        value, stop, step = (float(e) for e in ends if e is not None)
        if step <= 0:
            raise GamsParseError(f"The step of the for loop over {stmt.name!r} must be positive")
        sign = -1.0 if stmt.down else 1.0
        self.scalar_values[stmt.name] = value
        for _ in range(_MAX_LOOP_PASSES):
            if sign * (stop - self.scalar_values[stmt.name]) < -1e-9 * step:
                return
            self._run(stmt.body, env)
            self.scalar_values[stmt.name] += sign * step
        raise GamsParseError(f"A loop did not end after {_MAX_LOOP_PASSES} passes")

    def _run_bound(self, b: GamsBound, env: dict) -> None:
        """Evaluate a ``.lo``/``.up``/``.fx``/``.l`` assignment with the values of now."""
        # .m (marginal), .prior and .scale, and attributes of an equation, do not
        # change the model.
        if b.suffix in ("m", "prior", "scale") or b.var_name in self.p.equations:
            return
        if b.var_name not in self.p.variables:
            raise GamsParseError(f"Attribute assignment to the unknown symbol {b.var_name!r}")
        for local in self._index_envs(b.domain, b.dollar_cond, env):
            key = self._element_key(b.domain, local, b.var_name) if b.domain else None
            if b.domain and key is None:
                continue  # a lag past the end assigns nothing
            val = self._eval_const_expr_with_env(b.expr, local)
            if val is None:
                if b.suffix == "l":  # a starting value only
                    self._attributes[b.var_name, "l", key] = None
                    continue
                where = f"({', '.join(key)})" if key else ""
                raise GamsParseError(
                    f"Cannot evaluate bound {b.var_name}.{b.suffix}{where} to a constant; "
                    "refusing to drop it silently."
                )
            self._bound_values.append((b.var_name, b.suffix, key, val))
            for suffix in ("lo", "up", "l") if b.suffix == "fx" else (b.suffix,):
                self._attributes[b.var_name, suffix, key] = val

    def _run_assign(self, stmt: StmtAssign, env: dict) -> None:
        """Execute one set, parameter or scalar assignment.

        An assignment whose $-condition or right-hand side cannot be evaluated is
        refused: dropping it would build a wrong model with no diagnostic (#745).
        """
        name = stmt.name
        if stmt.is_set:
            self._run_set_assign(stmt, env)
            return
        if not stmt.domain and self._owner_domain(name):
            raise GamsParseError(f"Assignment to indexed parameter '{name}' without a domain")
        self_reference = bool(stmt.domain) and _references_name(stmt.expr, name)
        data = self.param_values.setdefault(name, {}) if stmt.domain else {}
        before = dict(data)

        def values():
            for local in self._assign_envs(stmt, env):
                key = self._element_key(stmt.domain, local, name) if stmt.domain else ()
                if key is None:
                    continue
                val = self._eval_const_expr_with_env(stmt.expr, local)
                if val is None:
                    target = f"{name}({', '.join(key)})" if key else name
                    raise GamsParseError(
                        f"Cannot evaluate right-hand side of assignment to '{target}'; "
                        f"refusing to silently drop the assignment"
                    )
                yield (key if len(key) > 1 else key[0]) if key else "", val

        if not stmt.domain:
            for _key, val in values():
                self.scalar_values[name] = val
                if name in self.param_values:
                    self.param_values[name] = {"": val}
            return
        new = dict(values())
        if self_reference:
            # ``p(i) = p(i-1) + 1``: the result depends on whether the elements
            # are assigned together or one after another.
            for key, val in values():
                data[key] = val
            if data != {**before, **new}:
                raise GamsParseError(
                    f"The assignment to '{name}' reads elements it also assigns, so its "
                    "result depends on their order; write it as a loop"
                )
        data.update(new)

    def _assign_envs(self, stmt: StmtAssign, env: dict):
        try:
            yield from self._index_envs(stmt.domain, stmt.dollar_cond, env)
        except GamsParseError as exc:
            if "could not be evaluated" in str(exc):
                raise GamsParseError(
                    f"Cannot evaluate $-condition on assignment to '{stmt.name}'"
                ) from None
            raise

    def _run_set_assign(self, stmt: StmtAssign, env: dict) -> None:
        """``s(i) = yes$cond;`` -- membership of a subset, kept in its domain's order."""
        name = stmt.name
        labels = self._domain_labels(name, 0) if name in self.set_elements else {}
        if labels is None or not self._owner_domain(name):
            raise GamsParseError(
                f"Assignment to the set '{name}' needs a set declared over other sets"
            )
        tuples = self.set_tuples.get(name)
        chosen: set = set(self.set_elements[name] if tuples is None else tuples)
        for local in self._assign_envs(stmt, env):
            key = self._element_key(stmt.domain, local, name)
            if key is None:
                continue
            val = self._eval_const_expr_with_env(stmt.expr, local)
            if val is None:
                raise GamsParseError(
                    f"Cannot evaluate right-hand side of assignment to '{name}({key[0]})'; "
                    f"refusing to silently drop the assignment"
                )
            (chosen.add if val != 0.0 else chosen.discard)(key[0] if tuples is None else key)
        if tuples is not None:
            self.set_tuples[name] = chosen
            return
        # In place: an alias of the set shares the list.
        self.set_elements[name][:] = [
            spelling for spelling, _pos in labels.values() if spelling in chosen
        ]
        self._label_cache.clear()

    def _model_equations(self, solve: "GamsSolve | None") -> list[GamsEquationDef]:
        """The equation definitions the solved model holds."""
        defs = self.p.equation_defs
        models = self.p.models
        if solve is not None and models and solve.model_name not in models:
            raise GamsParseError(f"Solve names the unknown model {solve.model_name!r}")
        if solve is not None:
            model = models.get(solve.model_name)
        else:
            model = next(iter(models.values())) if len(models) == 1 else None
        if model is None:
            return list(defs)
        if model.equations == ["all"]:
            return [d for d in defs if d.name in model.declared or d.name not in self.p.equations]
        missing = set(model.equations) - {d.name for d in defs}
        if missing:
            raise GamsParseError(f"Equation(s) without a definition: {', '.join(sorted(missing))}")
        return [d for d in defs if d.name in model.equations]

    def _eval_const_expr_with_env(self, expr, env: dict) -> float | None:
        """Evaluate a constant expression with loop-index substitution.

        Returns None when the expression is not a compile-time constant
        (e.g. it references a variable). Callers decide whether None is a
        signal ("this is not constant", used when probing) or an error
        (assignment statements refuse loudly rather than dropping, #745).
        The ``env`` maps loop/domain index names to concrete set elements;
        it is threaded through every recursion so compound expressions like
        ``ord(i) * 10`` fold correctly inside loops and indexed assignments.
        """

        if isinstance(expr, ExprNum):
            return expr.value
        if isinstance(expr, ExprAttr):
            if expr.attr == "val" and expr.name in env:
                try:
                    return float(env[expr.name])
                except ValueError:
                    return None
            return self._eval_attribute(expr, env)
        if isinstance(expr, ExprRef):
            if expr.name in env:
                return None  # a set element is not a number
            if expr.name in self.scalar_values:
                return self.scalar_values[expr.name]
            pdata = self.param_values.get(expr.name)
            if pdata is not None and not self._owner_domain(expr.name) and len(pdata) == 1:
                return float(next(iter(pdata.values())))
            return _GAMS_CONSTANTS.get(expr.name.lower())
        if isinstance(expr, ExprIndex):
            return self._eval_indexed(expr, env)
        if isinstance(expr, ExprDollar):
            cond = self._eval_const_expr_with_env(expr.cond, env)
            if cond is None or cond == 0.0:
                return cond
            return self._eval_const_expr_with_env(expr.value, env)
        if isinstance(expr, ExprNot):
            v = self._eval_const_expr_with_env(expr.operand, env)
            return None if v is None else float(v == 0.0)
        if isinstance(expr, ExprUnaryMinus):
            v = self._eval_const_expr_with_env(expr.operand, env)
            return -v if v is not None else None
        if isinstance(expr, ExprBinOp):
            lv = self._eval_const_expr_with_env(expr.left, env)
            rv = self._eval_const_expr_with_env(expr.right, env)
            if lv is None or rv is None:
                return None
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return float(lv * rv)
            if expr.op == "/":
                return float(lv / rv) if rv != 0 else None
            if expr.op == "**":
                try:
                    power = lv**rv
                except (OverflowError, ZeroDivisionError):
                    return None
                return float(power) if isinstance(power, float) else None
            if expr.op == "and":
                return float(lv != 0.0 and rv != 0.0)
            if expr.op == "or":
                return float(lv != 0.0 or rv != 0.0)
            if expr.op == "xor":
                return float((lv != 0.0) != (rv != 0.0))
            # Comparison operators return 1.0 (true) or 0.0 (false)
            if expr.op == "<":
                return 1.0 if lv < rv else 0.0
            if expr.op == ">":
                return 1.0 if lv > rv else 0.0
            if expr.op == "<=":
                return 1.0 if lv <= rv else 0.0
            if expr.op == ">=":
                return 1.0 if lv >= rv else 0.0
            if expr.op == "=" or expr.op == "==":
                return 1.0 if lv == rv else 0.0
            if expr.op == "<>":
                return 1.0 if lv != rv else 0.0
        if isinstance(expr, ExprFunc):
            raw_args = [self._eval_const_expr_with_env(a, env) for a in expr.args]
            if any(a is None for a in raw_args):
                return None
            fargs: list[float] = [a for a in raw_args if a is not None]
            fn = expr.func.lower()
            if fn == "exp":
                return math.exp(fargs[0])
            if fn == "log":
                return math.log(fargs[0])
            if fn == "log2":
                return math.log2(fargs[0])
            if fn == "log10":
                return math.log10(fargs[0])
            if fn == "sqrt":
                return math.sqrt(fargs[0])
            if fn == "sqr":
                return float(fargs[0] ** 2)
            if fn == "abs":
                return float(abs(fargs[0]))
            if fn == "power":
                return float(fargs[0] ** fargs[1])
            if fn == "rpower":
                # GAMS rPower(x, y) = x**y, defined for x >= 0 only (a negative
                # base is a GAMS execution error); leave that unevaluable rather
                # than let Python return a complex number.
                if fargs[0] < 0:
                    return None
                return float(fargs[0] ** fargs[1])
            if fn == "sin":
                return math.sin(fargs[0])
            if fn == "cos":
                return math.cos(fargs[0])
            if fn == "tan":
                return math.tan(fargs[0])
            if fn == "arcsin":
                return math.asin(fargs[0])
            if fn == "arccos":
                return math.acos(fargs[0])
            if fn == "arctan":
                return math.atan(fargs[0])
            if fn == "sinh":
                return math.sinh(fargs[0])
            if fn == "cosh":
                return math.cosh(fargs[0])
            if fn == "tanh":
                return math.tanh(fargs[0])
            # GAMS min/max take two or more arguments. Checked in BOTH arms
            # (#1325): this one used to accept ``min(4)`` and return 4 while the
            # endogenous arm crashed on the same text with a bare numpy
            # ``TypeError`` about ``np.minimum``, so one spelling of one
            # construct gave two unrelated answers depending on whether its
            # argument happened to be constant.
            if fn in ("min", "max"):
                _check_min_max_arity(fn, len(fargs))
                return float(min(fargs)) if fn == "min" else float(max(fargs))
            if fn == "ceil":
                return float(math.ceil(fargs[0]))
            if fn == "floor":
                return float(math.floor(fargs[0]))
            if fn == "round":
                ndigits = int(fargs[1]) if len(fargs) > 1 else 0
                return _gams_round(fargs[0], ndigits)
            if fn == "errorf":
                return _gams_errorf(fargs[0])
            if fn == "mod":
                # GAMS mod(a, b) = a - b*trunc(a/b), which is fmod semantics
                return float(math.fmod(fargs[0], fargs[1])) if fargs[1] != 0 else None
            if fn == "sign":
                return float((fargs[0] > 0) - (fargs[0] < 0))
            if fn == "signpower":
                a, p = fargs[0], fargs[1]
                return float(math.copysign(abs(a) ** p, a)) if a != 0 else 0.0
            if fn == "sigmoid":
                return float(1.0 / (1.0 + math.exp(-fargs[0])))
            # uniform/normal are nondeterministic — leave them unevaluable
            # (None) so assignment sites refuse loudly instead of folding silently.
            return None
        if isinstance(expr, (ExprSum, ExprProd)):
            is_sum = isinstance(expr, ExprSum)
            acc = 0.0 if is_sum else 1.0
            for local in self._index_envs(expr.index_names, expr.dollar_cond, env, control=True):
                v = self._eval_const_expr_with_env(expr.body, local)
                if v is None:
                    return None
                acc = acc + v if is_sum else acc * v
            return acc
        if isinstance(expr, ExprSMinMax):
            values: list[float] = []
            for local in self._index_envs(expr.index_names, expr.dollar_cond, env, control=True):
                v = self._eval_const_expr_with_env(expr.body, local)
                if v is None:
                    return None
                values.append(v)
            if not values:
                # GAMS gives +INF for an empty smin and -INF for an empty smax.
                # Reporting that as a foldable number would let it flow into
                # arithmetic; leave it unevaluable so the caller refuses.
                return None
            return float(min(values)) if expr.op == "smin" else float(max(values))

        if isinstance(expr, ExprOrd):
            # The position in the index's own set. Another set may hold the same
            # label at another position.
            elems = self._lookup_set_elements(expr.set_name)
            if elems is None or expr.set_name not in env:
                return None
            return float(elems.index(env[expr.set_name]) + 1)
        if isinstance(expr, ExprCard):
            if expr.set_name in self.set_tuples:
                return float(len(self.set_tuples[expr.set_name]))
            elems = self._lookup_set_elements(expr.set_name)
            return None if elems is None else float(len(elems))
        return None

    def _eval_attribute(self, expr: ExprAttr, env: dict) -> float | None:
        """``x.lo``, ``x.up`` or ``x.l`` of a variable, as assigned up to here."""
        gv = self.p.variables.get(expr.name)
        attr = expr.attr.lower()
        if gv is None or attr not in ("lo", "up", "l"):
            raise _attr_error(expr)
        key = None
        if gv.domain or expr.indices:
            key = self._element_key(expr.indices, env, expr.name)
            if key is None:
                return 0.0
        default = {
            "lo": _DEFAULT_LOWER.get(gv.var_type.lower(), 0.0),
            "up": _DEFAULT_UPPER.get(gv.var_type.lower(), math.inf),
            "l": 0.0,
        }
        return self._attributes.get((expr.name, attr, key), default[attr])

    def _eval_indexed(self, expr: ExprIndex, env: dict) -> float | None:
        """A parameter element, a set membership, or ``sameas``/``diag``."""
        name = expr.name
        if name in self.param_values:
            key = self._element_key(expr.indices, env, name)
            if key is None:
                return 0.0  # a lag past the end of the set
            data = self.param_values[name]
            # GAMS semantics: unset parameter entries read as 0
            return float(data.get(key if len(key) > 1 else key[0], 0.0))
        if name in self.set_tuples:
            return float(self._element_key(expr.indices, env, name) in self.set_tuples[name])
        if name in self.set_elements:
            if len(expr.indices) != 1:
                return None
            labels = self._domain_labels(name, 0)
            member = expr.indices[0]
            if labels is None and isinstance(member, ExprLag):
                return None
            elem = self._element(member, env, name, 0)
            return float(elem is not None and elem in self.set_elements[name])
        if name.lower() in ("sameas", "diag") and len(expr.indices) == 2:
            a, b = (self._element(e, env, name, k) for k, e in enumerate(expr.indices))
            return float(a is not None and b is not None and a.lower() == b.lower())
        return None

    def _eval_const_expr(self, expr) -> float | None:
        """Evaluate a constant expression (no variables, no loop indices)."""
        return self._eval_const_expr_with_env(expr, {})

    def _row_is_excluded(self, cond, env: dict, eq_name: str | None) -> bool:
        """Does *cond* switch this equation row OFF? Refuses when it cannot tell.

        #1333: this was ``cond_val is not None and cond_val == 0.0``, so an
        UNEVALUABLE condition fell through to "generate the row". That fails
        open, in the direction that adds constraints GAMS does not generate:
        ``c1$(smin(i, d(i)) > 10).. x1 =g= 3`` with ``smin = 1`` produced a row
        GAMS omits, and the solve returned 3.0 for a model whose optimum is -5
        -- a wrong answer, reported as ``optimal``, from a valid GAMS file.

        A condition decides whether a constraint EXISTS, so "I could not tell"
        has no safe default: including the row cuts off feasible points and
        omitting it drops a restriction. Refuse (CLAUDE.md §3).
        """
        cond_val = self._eval_const_expr_with_env(cond, env)
        if cond_val is None:
            where = f"equation {eq_name!r}" if eq_name else "an equation"
            raise GamsParseError(
                f"the $-condition on {where} could not be evaluated, so whether "
                "the row exists is undetermined. Generating it anyway would add a "
                "constraint GAMS may not generate (and omitting it would drop one "
                "GAMS does), so neither default is sound. Rewrite the condition "
                "over constant data, or state the restriction directly."
            )
        return cond_val == 0.0

    def _substitutable_objective_var(self, solve) -> str | None:
        """The objective variable, when substituting its definition out is exact.

        ``Solve m minimizing z`` with ``obj.. z =e= expr`` means: minimize
        ``z`` subject to every equation. Minimizing ``expr`` directly and
        dropping both ``z`` and ``obj`` is the same problem only when ``obj``
        is ``z``'s sole appearance and ``z`` is a free scalar with no declared
        bound -- the ``gmoObjType_Fun`` reduction ``model_from_gmo`` makes. Any
        bound (``z.lo = 2``), a second appearance, or a defining equation that
        also mentions ``z`` on its expression side, and the substitution would
        silently drop a restriction (#2002: a 2.0 optimum reported as 0.0);
        the builder then keeps ``z`` and every equation and minimizes ``z``.
        """
        if solve is None or not solve.objective_var:
            return None
        key = solve.objective_var.lower()
        name = next((n for n in self.p.variables if n.lower() == key), None)
        if name is None:
            return None
        gv = self.p.variables[name]
        if gv.domain or gv.var_type.lower() != "free":
            return None
        if any(
            var_name == name and suffix != "l"
            for var_name, suffix, _key, _val in self._bound_values
        ):
            return None
        defining = []
        for eqdef in self._equation_defs:
            if self._is_obj_equation(eqdef, name):
                if eqdef.domain or eqdef.dollar_cond is not None:
                    return None
                if _references_name(self._objective_side(eqdef, name), name):
                    return None
                defining.append(eqdef)
            elif _references_name([eqdef.lhs, eqdef.rhs, eqdef.dollar_cond], name):
                return None
        return name if len(defining) == 1 else None

    def _create_variables(self, m):
        self._semi_vars: list = []
        for name, gv in self.p.variables.items():
            if name == getattr(self, "_subst_obj_var", None):
                continue
            shape = self._domain_shape(gv.domain)
            vtype = gv.var_type.lower()
            if vtype == "binary":
                var = m.binary(name, shape=shape)
            elif vtype == "integer":
                # GAMS's default integer box is [0, +INF] (measured on GAMS 53.2:
                # `n.up` = +INF). An invented ub=1e6 certified 1e6 as the optimum
                # of `max n s.t. n <= 2e6`.
                var = m.integer(name, shape=shape, lb=0, ub=1e20)
            elif vtype == "positive":
                var = m.continuous(name, shape=shape, lb=0.0)
            elif vtype == "negative":
                var = m.continuous(name, shape=shape, ub=0.0)
            elif vtype == "semicont":
                # `x = 0 or lo <= x <= up` (#1613 C-03c). Created with GAMS's
                # default box; `_lower_semi_variables` imposes the disjunction
                # once the `.lo`/`.up` assignments are known. Reading it as a
                # plain `continuous(lb=0)` silently changed the feasible set.
                # GAMS's default box for semicont/semiint is [1, +inf]
                # (measured on GAMS 53.2: `x.lo` = 1, `x.up` = +INF).
                var = m.continuous(name, shape=shape, lb=1.0)
                self._semi_vars.append((name, var))
            elif vtype == "semiint":
                # No invented ub=1e6: an unset `.up` is +inf in GAMS, and
                # `_lower_semi_variables` refuses it rather than big-M it.
                var = m.integer(name, shape=shape, lb=1, ub=9.999e19)
                self._semi_vars.append((name, var))
            elif vtype in ("sos1", "sos2"):
                # Read as `free` this silently dropped the SOS restriction --
                # the same widened-model class as semicont (#1613). GAMS
                # derives the set membership from the variable's index
                # structure; that is not implemented, so refuse loudly.
                raise GamsParseError(
                    f"{vtype.upper()} variable '{name}' is not supported by the GAMS "
                    "reader; reading it as a free variable would drop the SOS "
                    "restriction. Model it with Model.sos1/sos2 instead."
                )
            else:  # free
                var = m.continuous(name, shape=shape)
            self.dvar_map[name] = var

    def _lower_semi_variables(self, m):
        """Impose GAMS ``semicont``/``semiint`` semantics exactly (#1613 C-03c).

        A semicontinuous ``x`` with bounds ``[lo, up]`` means ``x = 0`` **or**
        ``lo <= x <= up``. Where ``0`` already lies in ``[lo, up]`` that union is
        just the box, so the element needs nothing. Otherwise it is lowered with
        an on/off binary ``z``: ``lo*z <= x <= up*z`` on the hull box
        ``[min(0, lo), max(0, up)]`` -- ``z = 0`` pins ``x = 0`` and ``z = 1``
        restores ``[lo, up]``, which is the set exactly (integrality, for
        ``semiint``, stays on ``x``). That needs both bounds finite; an element
        whose disjunction would need an invented big-M is refused, not
        approximated.
        """
        for name, var in self._semi_vars:
            lb = np.array(var.lb, dtype=np.float64).reshape(-1)
            ub = np.array(var.ub, dtype=np.float64).reshape(-1)
            need = [k for k in range(lb.size) if not (lb[k] <= 0.0 <= ub[k])]
            if not need:
                continue
            # discopt's "infinite" bound is the 1e20-scale sentinel, not inf.
            bad = [k for k in need if not (abs(lb[k]) < 1e19 and abs(ub[k]) < 1e19)]
            if bad:
                raise GamsParseError(
                    f"Semicontinuous/semi-integer variable '{name}' has an element "
                    f"(flat index {bad[0]}) with bounds [{lb[bad[0]]}, {ub[bad[0]]}] "
                    "excluding 0 and an infinite bound; `x = 0 or lo <= x <= up` has no "
                    "exact bounded lowering then. Give it a finite .lo and .up."
                )
            if lb.size == 1 and var.shape in ((), (1,)):
                z = m.binary(f"{name}__semi_on")
                m.subject_to(var >= float(lb[0]) * z, name=f"{name}__semi_lo")
                m.subject_to(var <= float(ub[0]) * z, name=f"{name}__semi_up")
            else:
                z = m.binary(f"{name}__semi_on", shape=var.shape)
                # Elements whose box already contains 0 need no switch; pin
                # theirs to 0 so no unconstrained binary is left to branch on.
                z_ub = np.zeros(var.shape)
                z_ub.reshape(-1)[need] = 1.0
                z.ub = z_ub
                for k in need:
                    idx = np.unravel_index(k, var.shape)
                    m.subject_to(var[idx] >= float(lb[k]) * z[idx], name=f"{name}__semi_lo_{k}")
                    m.subject_to(var[idx] <= float(ub[k]) * z[idx], name=f"{name}__semi_up_{k}")
            new_lb = lb.copy()
            new_ub = ub.copy()
            for k in need:
                new_lb[k] = min(0.0, lb[k])
                new_ub[k] = max(0.0, ub[k])
            shape = var.shape
            var.lb = new_lb.reshape(shape) if shape else np.asarray(new_lb[0])
            var.ub = new_ub.reshape(shape) if shape else np.asarray(new_ub[0])

    def _domain_shape(self, domain: list[str]) -> tuple:
        if not domain:
            return ()
        dims = []
        for d in domain:
            # resolve to set elements
            resolved = d
            if d in self.p.aliases:
                resolved = self.p.aliases[d]
            if resolved in self.set_elements:
                dims.append(len(self.set_elements[resolved]))
            elif d in self.set_elements:
                dims.append(len(self.set_elements[d]))
            else:
                # unknown set dimension — try equation/variable domain
                # fallback: check if any set has this name (case insensitive)
                found = False
                for sn, se in self.set_elements.items():
                    if sn.lower() == d.lower():
                        dims.append(len(se))
                        found = True
                        break
                if not found:
                    raise GamsParseError(f"Unknown set '{d}' in domain")
        return tuple(dims)

    def _build_equations(self, m, solve):
        """Build constraints and objective from equation definitions."""
        obj_var_name = solve.objective_var if solve else None
        obj_sense = solve.sense if solve else "minimizing"
        obj_set = False

        for eqdef in self._equation_defs:
            # Build the constraint for each index combination
            domain = eqdef.domain
            if domain:
                for env in self._index_envs(domain, None, {}):
                    # ``stock(t+1)..`` has no row where ``t+1`` runs off the set.
                    row_key = self._element_key(domain, env, eqdef.name)
                    if row_key is None:
                        continue
                    if eqdef.dollar_cond is not None and self._row_is_excluded(
                        eqdef.dollar_cond, env, eqdef.name
                    ):
                        continue
                    lhs_expr = self._build_expr(eqdef.lhs, env)
                    rhs_expr = self._build_expr(eqdef.rhs, env)
                    # A GAMS indexed equation ``eq(i)`` expands to one *distinct*
                    # constraint row per index tuple, each with its own dual — so
                    # name each row by its index key (``supply[p1]``, ``supply[p2]``)
                    # rather than reusing the bare equation name for every row.
                    # Distinct names keep ``result.constraint_duals`` (name-keyed)
                    # sound and avoid a spurious duplicate-name collision; this
                    # matches ``Model.constraint``'s own ``name[key]`` convention.
                    key_label = ".".join(row_key)
                    row_name = f"{eqdef.name}[{key_label}]" if eqdef.name else None
                    self._add_constraint(m, lhs_expr, eqdef.sense, rhs_expr, row_name)
            else:
                # Scalar equation — dollar condition on scalar is unusual but handle it
                if eqdef.dollar_cond is not None and self._row_is_excluded(
                    eqdef.dollar_cond, {}, eqdef.name
                ):
                    continue
                # The objective's defining equation, when substituting it out
                # is exact (#2002); otherwise it stays a constraint and the
                # fallback below minimizes the objective variable itself.
                subst = getattr(self, "_subst_obj_var", None)
                if subst is not None and self._is_obj_equation(eqdef, subst):
                    obj_expr = self._build_expr(self._objective_side(eqdef, subst), {})
                    if obj_sense.startswith("min"):
                        m.minimize(obj_expr)
                    else:
                        m.maximize(obj_expr)
                    obj_set = True
                else:
                    lhs_expr = self._build_expr(eqdef.lhs, {})
                    rhs_expr = self._build_expr(eqdef.rhs, {})
                    self._add_constraint(m, lhs_expr, eqdef.sense, rhs_expr, eqdef.name)

        # Fallback for the MINLPLib standard form: ``Solve m ... minimizing
        # objvar`` where ``objvar`` is a free variable that does NOT appear as a
        # bare ``objvar =e= expr`` definition but is instead embedded in a
        # defining equation (e.g. ``defobj.. expr + objvar =E= 0``). No equation
        # was recognized as the objective above, so minimize/maximize the
        # objective variable directly and leave every equation (including the
        # defining one, already added as a constraint) in place. This is the
        # exact GAMS semantics — GAMS minimizes the scalar variable ``objvar``
        # subject to all equations — so it is sound and value-preserving.
        if obj_var_name and not obj_set:
            obj_var = self.dvar_map.get(obj_var_name)
            if obj_var is not None and getattr(obj_var, "shape", None) in ((), (1,)):
                if obj_sense.startswith("min"):
                    m.minimize(obj_var)
                else:
                    m.maximize(obj_var)

        # Objectiveless solves (CNS — Constrained Nonlinear System, MCP — Mixed
        # Complementarity) and any solve whose objective variable could not be
        # resolved leave no objective set. GAMS treats CNS/MCP as pure
        # feasibility / square-system solves ("find x satisfying all equations").
        # Model that exactly as "minimize 0 subject to the constraints": a
        # constant objective makes every feasible point optimal, which is the
        # CNS semantics, and lets the model validate + solve instead of raising
        # "No objective set". Gated on an EMPTY objective variable so a genuine
        # optimization solve whose objective var failed to resolve still raises
        # loudly rather than being silently downgraded to a feasibility solve.
        if m._objective is None and not obj_var_name:
            m.minimize(0.0)

    def _is_obj_equation(self, eqdef, obj_var_name: str | None) -> bool:
        """Is *eqdef* ``z =e= expr`` or ``expr =e= z`` for objective variable ``z``?"""
        if not obj_var_name or eqdef.sense != "=e=":
            return False
        key = obj_var_name.lower()
        return any(
            isinstance(side, ExprRef) and side.name.lower() == key
            for side in (eqdef.lhs, eqdef.rhs)
        )

    @staticmethod
    def _objective_side(eqdef, obj_var_name: str):
        """The expression side (AST) of the defining equation ``z =e= expr``."""
        lhs = eqdef.lhs
        if isinstance(lhs, ExprRef) and lhs.name.lower() == obj_var_name.lower():
            return eqdef.rhs
        return lhs

    def _add_constraint(self, m, lhs, sense, rhs, name):
        if sense == "=e=":
            m.subject_to(lhs == rhs, name=name)
        elif sense == "=l=":
            m.subject_to(lhs <= rhs, name=name)
        elif sense == "=g=":
            m.subject_to(lhs >= rhs, name=name)

    def _build_expr(self, ast_node, env: dict):
        """Convert a GAMS expression AST node to a discopt Expression."""
        from discopt.modeling import core as dm

        if isinstance(ast_node, ExprNum):
            return dm.Constant(ast_node.value)

        if isinstance(ast_node, ExprAttr):  # its value at the Solve: a constant
            val = self._eval_attribute(ast_node, env)
            if val is None or not math.isfinite(val):
                raise _attr_error(ast_node)
            return dm.Constant(val)

        if isinstance(ast_node, ExprRef):
            name = ast_node.name
            # check if it's a loop index variable
            if name in env:
                raise GamsParseError(f"The set index {name!r} is used as a number")
            if name in self.dvar_map:
                if self._owner_domain(name):
                    raise GamsParseError(f"Variable {name!r} is used without its indices")
                return self.dvar_map[name]
            val = self._eval_const_expr_with_env(ast_node, env)
            if val is None:
                raise GamsParseError(f"Unresolved reference: '{name}'")
            return dm.Constant(val)

        if isinstance(ast_node, ExprIndex):
            name = ast_node.name
            if name in self.dvar_map:
                key = self._element_key(ast_node.indices, env, name)
                if key is None:
                    return dm.Constant(0.0)  # a lag past the end: the term vanishes
                return self.dvar_map[name][self._position(name, key)]
            val = self._eval_const_expr_with_env(ast_node, env)
            if val is None:
                raise GamsParseError(f"Cannot resolve indexed ref: {name}")
            return dm.Constant(val)

        if isinstance(ast_node, ExprDollar):
            if self._truth(ast_node.cond, env):
                return self._ensure_expr(self._build_expr(ast_node.value, env))
            return dm.Constant(0.0)

        if isinstance(ast_node, ExprNot | ExprOrd | ExprCard) or (
            isinstance(ast_node, ExprBinOp) and ast_node.op in _LOGICAL_OPS
        ):
            val = self._eval_const_expr_with_env(ast_node, env)
            if val is None:
                raise GamsParseError(
                    "A condition, ord() or card() in an equation could not be evaluated"
                )
            return dm.Constant(val)

        if isinstance(ast_node, ExprBinOp):
            # Iteratively unwind the LEFT-associative operator spine instead of
            # recursing into ``ast_node.left``. The precedence-climbing parser
            # builds long flat chains (e.g. a 1000-term autocorrelation sum) as a
            # left-deep tree ``(((a+b)+c)+d)``; a naive recursion descends once
            # per term and overflows the (C) stack on large models — manifesting
            # as a RecursionError at the default limit or a hard hang/segfault
            # once the recursion limit is raised. Walking the left spine in a
            # loop makes this O(N) iterative while preserving exact left-to-right
            # evaluation order (so ``-``/``/`` and float rounding are unchanged).
            chain = []  # (op, right_ast), collected top-down
            node: object = ast_node
            while isinstance(node, ExprBinOp) and node.op not in _LOGICAL_OPS:
                chain.append((node.op, node.right))
                node = node.left
            acc = self._ensure_expr(self._build_expr(node, env))
            for op, right_ast in reversed(chain):
                right = self._ensure_expr(self._build_expr(right_ast, env))
                acc = self._apply_binop(op, acc, right)
            return acc

        if isinstance(ast_node, ExprUnaryMinus):
            operand = self._build_expr(ast_node.operand, env)
            operand = self._ensure_expr(operand)
            return -operand

        if isinstance(ast_node, ExprSMinMax):
            # #1325: ``smin(i, expr)`` / ``smax(i, expr)`` over an index set has
            # no sound algebraic form in the solver's expression IR, and the
            # body still references the index ``i`` -- the failure surfaced as
            # "Unresolved reference: 'i'", naming the index rather than the
            # unsupported construct. Refused here, BEFORE the body is built, so
            # the message says what is actually wrong. Equation bodies only: a
            # CONSTANT one folds through ``_eval_const_expr_with_env`` and is
            # a perfectly good number (#1333).
            _fn = ast_node.op.lower()
            _folded = self._eval_const_expr_with_env(ast_node, env)
            if _folded is not None:
                return _folded
            raise GamsParseError(
                f"{_fn}(...) over an index set is not supported in an equation "
                "body: it is a minimum/maximum over set elements, which has no "
                "sound algebraic form in the solver's expression IR. Model it "
                "explicitly -- introduce a variable z with one inequality per "
                f"element ({'z =L= x(i)' if _fn == 'smin' else 'z =G= x(i)'} "
                "for all i) -- or use the n-ary min/max over a fixed argument "
                "list."
            )

        if isinstance(ast_node, ExprFunc):
            args = [self._build_expr(a, env) for a in ast_node.args]
            args = [self._ensure_expr(a) for a in args]
            return self._map_func(ast_node.func, args)

        if isinstance(ast_node, ExprSum):
            return self._build_sum(ast_node, env)

        if isinstance(ast_node, ExprProd):
            return self._build_prod(ast_node, env)

        raise GamsParseError(f"Unknown AST node: {type(ast_node)}")

    @staticmethod
    def _apply_binop(op, left, right):
        """Apply a binary operator to two already-built Expression operands."""
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right
        if op == "**":
            return left**right
        raise GamsParseError(f"Unknown operator: {op}")

    def _ensure_expr(self, val):
        """Convert non-Expression values (strings, ints, floats) to Constant."""
        from discopt.modeling.core import Constant, Expression

        if isinstance(val, Expression):
            return val
        if isinstance(val, (int, float)):
            return Constant(float(val))
        return Constant(float(val))

    def _position(self, name: str, key: tuple[str, ...]):
        """The array index of element *key* of the variable *name*."""
        at = []
        for dim, elem in enumerate(key):
            labels = self._domain_labels(name, dim)
            assert labels is not None  # a variable's shape came from these sets
            at.append(labels[elem.lower()][1])
        return tuple(at) if len(at) > 1 else at[0]

    def _build_sum(self, node: ExprSum, env: dict):
        """Build a sum over indexed set elements."""
        from discopt.modeling.core import Constant

        result = None
        for local in self._index_envs(node.index_names, node.dollar_cond, env, control=True):
            term = self._ensure_expr(self._build_expr(node.body, local))
            result = term if result is None else result + term
        return Constant(0.0) if result is None else result

    def _build_prod(self, node: ExprProd, env: dict):
        """Build a product over indexed set elements."""
        from discopt.modeling.core import Constant

        result = None
        for local in self._index_envs(node.index_names, node.dollar_cond, env, control=True):
            term = self._ensure_expr(self._build_expr(node.body, local))
            result = term if result is None else result * term
        return Constant(1.0) if result is None else result

    def _map_func(self, func_name: str, args: list):
        """Map a GAMS function name to a discopt expression."""
        from discopt.modeling import core as dm

        fn = func_name.lower()
        if fn == "exp":
            return dm.exp(args[0])
        if fn == "log":
            return dm.log(args[0])
        if fn == "log2":
            return dm.log2(args[0])
        if fn == "log10":
            return dm.log10(args[0])
        if fn == "sqrt":
            return dm.sqrt(args[0])
        if fn == "sqr":
            return args[0] ** 2
        if fn == "abs":
            return dm.abs_(args[0])
        if fn == "sin":
            return dm.sin(args[0])
        if fn == "cos":
            return dm.cos(args[0])
        if fn == "tan":
            return dm.tan(args[0])
        if fn == "arcsin":
            return dm.FunctionCall("asin", args[0])
        if fn == "arccos":
            return dm.FunctionCall("acos", args[0])
        if fn == "arctan":
            return dm.FunctionCall("atan", args[0])
        if fn == "sinh":
            return dm.FunctionCall("sinh", args[0])
        if fn == "cosh":
            return dm.FunctionCall("cosh", args[0])
        if fn == "tanh":
            return dm.tanh(args[0])
        if fn == "sigmoid":
            return dm.sigmoid(args[0])
        if fn == "power":
            return args[0] ** args[1]
        if fn == "rpower":
            # GAMS rPower(x, y) = x**y for x >= 0 -- the spelling ``to_gams``
            # writes for a fractional or symbolic exponent (#1503).
            return args[0] ** args[1]
        if fn == "sign":
            return dm.sign(args[0])
        if fn == "signpower":
            # GAMS signpower(x, p) = sign(x) * |x|^p, exactly equal to the
            # smooth form x * |x|^(p-1) for all p >= 0 (both are 0 at x=0).
            # Using x*|x|^(p-1) avoids a spurious sign() discontinuity that
            # would otherwise wreck the relaxation.  Fold a constant exponent
            # so the relaxation/FBBT see a clean form (for p=2 this is x*|x|).
            base = args[0]
            pexp = args[1]
            pval: float | None = None
            if isinstance(pexp, dm.Constant):
                pval = float(pexp.value)
            elif isinstance(pexp, (int, float)):
                pval = float(pexp)
            if pval is not None:
                if pval == 2.0:
                    return base * dm.abs_(base)
                if pval == 1.0:
                    return base
                return base * dm.abs_(base) ** (pval - 1.0)
            return base * dm.abs_(base) ** (pexp - 1)
        if fn in ("min", "max"):
            _check_min_max_arity(fn, len(args))
        if fn == "min":
            # GAMS min/max take two or more arguments (#1312: this hard-coded
            # 2-arg form silently dropped args[2:], producing a WRONG certified
            # optimum -- not a loose bound -- for any 3+-ary call in an
            # equation body. dm.minimum/dm.maximum have been n-ary since #1250;
            # the constant-folding arm of this same module already used
            # min(fargs)/max(fargs) correctly, so this made the two arms
            # silently disagree on the endogenous case).
            return dm.minimum(*args)
        if fn == "max":
            return dm.maximum(*args)
        if fn == "errorf":
            # GAMS errorf is the standard normal CDF, not erf (#1288).
            return 0.5 * (1.0 + dm.erf(args[0] / math.sqrt(2.0)))
        # Every remaining name in `_GAMS_FUNCS` -- ceil, floor, round, mod,
        # uniform, normal -- has NO sound mapping into the IR. Building
        # `FunctionCall(fn, *args)` for them used to let `from_gams` return a
        # model carrying a node nothing downstream understands: the import
        # succeeded, and the failure surfaced much later as an opaque
        # "Unknown function: 'ceil'" from the DAG compiler -- after the
        # incumbent-verification snapshot had already failed and *disabled the
        # false-primal guard for that solve*. Refuse at the boundary instead, the
        # same policy the `.nl` parser applies to the matching opcodes (C-5) and
        # `serialize.loads` applies to an unknown function name on read.
        #
        # Only an ENDOGENOUS use is refused. `ceil(2.3)` inside an equation body
        # is a number, not a step function of a variable, and GAMS itself allows
        # it, so fold it first -- `_eval_const_expr_with_env` handles the
        # data/assignment sites but does not run on equation bodies, which reach
        # `_map_func` with their literal arguments already wrapped as Constants.
        # (Measured: without this fold, `c1.. x + ceil(2.3) =L= 2;` refused.)
        folded = [_fold_constant(a) for a in args]
        if args and all(v is not None for v in folded):
            cargs: list[float] = [float(v) for v in folded if v is not None]
            if fn == "ceil":
                return dm.Constant(float(math.ceil(cargs[0])))
            if fn == "floor":
                return dm.Constant(float(math.floor(cargs[0])))
            if fn == "round":
                nd = int(cargs[1]) if len(cargs) > 1 else 0
                return dm.Constant(_gams_round(cargs[0], nd))
            # GAMS mod(a, b) = a - b*trunc(a/b), i.e. fmod semantics. A zero
            # divisor is a GAMS execution error, so refuse rather than fold.
            if fn == "mod" and len(cargs) > 1 and cargs[1] != 0.0:
                return dm.Constant(float(math.fmod(cargs[0], cargs[1])))

        # ceil/floor/round carry the shared discontinuous-intrinsic message
        # (which explains the integer reformulation); mod/uniform/normal are
        # refused with their own reasons. uniform/normal are NOT folded even for
        # literal arguments: they are nondeterministic, and the data-statement
        # path deliberately leaves them unevaluable for the same reason.
        if fn in dm._UNREPRESENTABLE_INTRINSICS:
            raise GamsParseError(
                dm._unrepresentable_intrinsic_message(
                    fn, where=f"GAMS function {fn}(...) over a variable"
                )
            )
        if fn == "mod":
            raise GamsParseError(
                "GAMS mod(a, b) could not be reduced to a constant here (a "
                "non-literal argument, or a zero divisor): mod is discontinuous in "
                "its arguments and discopt's expression IR has no node for it. "
                "Refusing rather than building a node that fails later during the "
                "solve. Reformulate with an explicit integer quotient "
                "(a = q*b + r, q integer, 0 <= r < b) and use r."
            )
        if fn in ("uniform", "normal"):
            raise GamsParseError(
                f"GAMS function {fn}(...) over a variable is not supported: it draws "
                "a random number, so it does not denote a deterministic function of "
                "the model's variables and has no meaning in an expression discopt "
                "must optimise over. Refusing rather than building a node that fails "
                "later during the solve. (A literal-argument call in a data "
                "statement is a separate path and is already refused there.)"
            )
        raise GamsParseError(
            f"GAMS function {fn!r} has no mapping into discopt's expression IR. "
            "Refusing rather than building a node that fails later during the "
            "solve."
        )

    def _apply_bounds(self, m):
        """Apply the evaluated .lo, .up, .fx bounds and .l initial values, in order."""
        for name, suffix, key, val in self._bound_values:
            if name not in self.dvar_map:
                continue
            var = self.dvar_map[name]
            at = None if key is None else self._position(name, key)
            if suffix == "l":
                if at is None:
                    self._initial_values[name] = val
                elif isinstance(self._initial_values.setdefault(name, {}), dict):
                    # Read back as an offset into the flattened variable.
                    flat = np.ravel_multi_index(np.atleast_1d(at), var.shape)
                    self._initial_values[name][int(flat)] = val
                continue
            val = min(max(val, -_GAMS_INF), _GAMS_INF)
            # Edit a private writable copy and rebind, never `var.lb[i] = ...`: an
            # installed box is read-only, since `saved_bounds(copy=False)` aliases
            # it (#1321).
            for side in ("lb", "ub"):
                if suffix in ("fx", "lo" if side == "lb" else "up"):
                    box = np.array(getattr(var, side), dtype=np.float64)
                    box[... if at is None else at] = val
                    setattr(var, side, box)


# ── Public API ─────────────────────────────────────────────────
def parse_gams(source: str) -> "Model":
    """Parse GAMS source text and return a discopt Model.

    Parameters
    ----------
    source : str
        GAMS (.gms) source code as a string.

    Returns
    -------
    discopt.modeling.core.Model
        A discopt Model ready to solve.

    Raises
    ------
    GamsParseError
        If the GAMS source cannot be parsed.
    """
    tokens = _tokenize(source)
    parser = _Parser(tokens)
    parser.parse()
    builder = _ModelBuilder(parser)
    return builder.build()


def parse_gams_file(path: str) -> "Model":
    """Parse a GAMS .gms file and return a discopt Model.

    Parameters
    ----------
    path : str
        Path to the .gms file.

    Returns
    -------
    discopt.modeling.core.Model

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    GamsParseError
        If the GAMS source cannot be parsed.
    """
    import os

    if not os.path.isfile(path):
        raise FileNotFoundError(f"GAMS file not found: {path}")
    with open(path) as f:
        source = f.read()
    return parse_gams(source)
