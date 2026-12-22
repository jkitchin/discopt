"""``from_gams`` reads GAMS statements the way GAMS executes them, or refuses the file.

Every expected objective is worked out by hand from the GAMS language definition. Before
this file most of these models were read as a different model and certified ``optimal`` at
its (wrong) optimum.
"""

import numpy as np
import pytest
from discopt.modeling.gams_parser import GamsParseError, parse_gams

SET3 = "Set i /1*3/; Parameter p(i) /1 1, 2 2, 3 3/; Positive Variable x(i); "
ABC = "Set i /a,b,c/; Set s(i) /b,c/; Parameter p(i) /a 5, b 2, c 3/; Positive Variable x(i); "
#: ``i`` and ``j`` hold the same labels in opposite orders.
ORDERS = "Set j /3,2,1/; Set i /1,2,3/; Parameter p(i) /1 1, 2 2, 3 3/; Positive Variable x(i); "
TOTAL = "sum(i, x(i))"


def _source(decl, objective, statements="", *, model="/all/", sense="minimizing", after=""):
    return (
        f"{decl}\nVariable z; Equation obj; obj.. z =e= {objective};\n{statements}\n"
        f"Model m {model};\nSolve m using mip {sense} z;\n{after}\n"
    )


def _scalar(decl):
    """Minimum of ``y >= a``: the value *decl* gives the scalar ``a``."""
    return _source(f"{decl} Variable y;", "y", "y.lo = a;")


CASES = {
    # ``$`` on the right: the value where the condition holds, else 0
    "dollar_right_false": (_scalar("Scalar a; a = 1 + 9$(0);"), 1),
    "dollar_right_true": (_scalar("Scalar a; a = 1 + 9$(1);"), 10),
    "dollar_binds_to_factor": (_scalar("Scalar c /0/, a; a = 12 + 2*3$c;"), 12),
    "dollar_right_indexed": (
        _source(SET3 + "Equation e(i); e(i).. x(i) =g= p(i)$(ord(i)>1);", TOTAL),
        5,
    ),
    "dollar_left_skips": (_scalar("Scalar a /5/; a$(0) = 9;"), 5),
    "dollar_on_equation_term": (_source(SET3 + "Equation e; e.. x('1')$(1) =g= 4;", TOTAL), 4),
    # conditions
    "sum_over_subset_condition": (
        _source(ABC + "Equation e; e.. x('a') =g= sum(i$s(i), p(i));", TOTAL),
        5,
    ),
    "prod_over_subset_condition": (
        _source(ABC + "Equation e; e.. x('a') =g= prod(i$s(i), p(i));", TOTAL),
        6,
    ),
    "sum_over_set_function": (
        _source(ABC + "Equation e; e.. x('a') =g= sum(s(i), p(i));", TOTAL),
        5,
    ),
    "sum_with_false_scalar": (
        _source(SET3 + "Scalar c /0/; Equation e; e.. x('1') =g= sum(i$c, p(i));", TOTAL),
        0,
    ),
    "equation_over_subset": (_source(ABC + "Equation e(i); e(i)$s(i).. x(i) =g= p(i);", TOTAL), 5),
    "bound_over_subset": (_source(ABC, TOTAL, "x.lo(i)$s(i) = p(i);"), 5),
    "ord_in_own_set": (
        _source(ORDERS + "Equation e(i); e(i)$(ord(i)>1).. x(i) =g= p(i);", TOTAL),
        5,
    ),
    "ord_of_alias": (
        _source(ORDERS + "Alias (i,k); Equation e; e.. x('1') =g= sum(k$(ord(k)>1), p(k));", TOTAL),
        5,
    ),
    "logical_words": (
        _source(SET3 + "Equation e(i); e(i)$(ord(i) ge 2 and not ord(i) = 3).. x(i) =g= 2;", TOTAL),
        2,
    ),
    "relational_symbols": (
        _source(SET3 + "Equation e(i); e(i)$(ord(i) >= 2 or ord(i) <> 2).. x(i) =g= 2;", TOTAL),
        6,
    ),
    "sameas": (
        _source(ABC + "Equation e(i); e(i)$(not sameas(i,'b')).. x(i) =g= p(i);", TOTAL),
        8,
    ),
    # the model solved
    "model_equation_list": (
        _source(
            "Positive Variable x; Equations e1, e2; e1.. x =g= 1; e2.. x =g= 5;",
            "x",
            model="/obj, e1/",
        ),
        1,
    ),
    "model_all_but": (
        _source(
            "Positive Variable x; Equations e1, e2; e1.. x =g= 1; e2.. x =g= 5;",
            "x",
            model="/all - e2/",
        ),
        1,
    ),
    # statements run in order, and only up to the first Solve
    "bound_keeps_earlier_value": (
        _source("Scalar a /3/; Positive Variable x;", "x", "x.lo = a; a = 9;"),
        3,
    ),
    "equation_uses_value_at_solve": (
        _source("Scalar a /3/; Positive Variable x; Equation e; e.. x =g= a;", "x", "a = 7;"),
        7,
    ),
    "assignment_after_solve": (
        _source("Scalar a /3/; Positive Variable x; Equation e; e.. x =g= a;", "x", after="a = 9;"),
        3,
    ),
    "bound_after_solve": (_source("Positive Variable x;", "x", after="x.lo = 9;"), 0),
    "attribute_read_back": (
        _source("Positive Variable x, y;", "x + y", "x.lo = 3; y.lo = 2*x.lo;"),
        9,
    ),
    # flow control
    "if_false": (_scalar("Scalar a /1/; if (1 > 2, a = 7;);"), 1),
    "if_else": (_scalar("Scalar a; if (1 > 2, a = 7; elseif 0, a = 8; else a = 2;);"), 2),
    "while": (_scalar("Scalar a /1/; while (a < 4, a = a + 1;);"), 4),
    "repeat": (_scalar("Scalar a /1/; repeat (a = 2*a; until a > 5);"), 8),
    "for": (_scalar("Scalar a /1/, k; for (k = 1 to 3, a = a + k;);"), 7),
    "for_downto": (_scalar("Scalar a /0/, k; for (k = 5 downto 1 by 2, a = 10*a + k;);"), 531),
    "loop_bound_per_element": (_source(SET3, TOTAL, "loop(i, x.lo(i) = ord(i););"), 6),
    "loop_with_condition": (_source(SET3, TOTAL, "loop(i$(ord(i)>1), x.lo(i) = ord(i););"), 5),
    # lags: circular ones wrap round, linear ones vanish
    "circular_lead": (
        _source(SET3 + "Equation e(i); e(i)$(ord(i)=3).. x(i) =g= p(i++1);", TOTAL),
        1,
    ),
    "circular_lag": (
        _source(SET3 + "Equation e(i); e(i)$(ord(i)=1).. x(i) =g= p(i--1);", TOTAL),
        3,
    ),
    "linear_lead_vanishes": (_source(SET3 + "Equation e(i); e(i).. x(i) =g= p(i+1);", TOTAL), 5),
    "lead_in_equation_domain": (
        _source(SET3 + "Equation e(i); e(i+1).. x(i+1) =g= p(i);", TOTAL),
        3,
    ),
    # names and data
    "names_ignore_case": (
        _source(
            "SET I /A,B/; Parameter P(i) /a 1, B 3/; Positive Variable X(I);"
            " Equation E(i); e(i).. x(I) =G= p(i);",
            "SUM(i, X(i))",
        ),
        4,
    ),
    "range_in_parameter_data": (
        _scalar(
            "Set i /i1*i3/; Parameter p(i) /i1*i2 5, i3 2/; Scalar a; a = sum(i, p(i));",
        ),
        12,
    ),
    "leading_zeros_in_range": (
        _scalar("Set i /i08*i10/; Parameter p(i) /i09 4/; Scalar a; a = p('i09') + card(i);"),
        7,
    ),
    "tuple_set": (
        _scalar(
            "Set i /a,b/, j /u,v/; Set t(i,j) /a.(u,v), b.v/; Parameter d(i,j)"
            " /a.u 1, a.v 2, b.u 40, b.v 3/; Scalar a; a = sum(t(i,j), d(i,j)) + 100*card(t);"
        ),
        306,
    ),
    "assigned_tuple_set": (
        _scalar(
            "Set i /1*3/; Alias (i,j); Set t(i,j); t(i,j) = yes$(ord(j) > ord(i));"
            " Scalar a; a = sum((i,j)$t(i,j), 1);"
        ),
        3,
    ),
    "declared_then_filled": (
        _scalar(
            "Set i; Parameter p(i); Set i /1*2/; Parameter p /1 4, 2 5/;"
            " Scalar a; a = sum(i, p(i));"
        ),
        9,
    ),
    "end_of_line_comment": (_scalar("$eolCom //\nScalar a /3/; // a = 7;\n"), 3),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_reads_what_gams_solves(name):
    source, want = CASES[name]
    result = parse_gams(source).solve()
    assert result.status == "optimal"
    assert result.objective == pytest.approx(want, abs=1e-6)


REFUSED = {
    "text_after_expression": ("Scalar a; a = 1 + 2 3; Variable y;", "Unexpected '3'"),
    "relation_is_missing": ("Variable y; Equation e; e.. y =n= 2;", "Expected =e="),
    "unknown_statement": ("Variable y; frobnicate y;", "Unrecognized GAMS statement"),
    "endless_loop": ("Scalar a /1/; while (1, a = 2); Variable y;", "did not end"),
    "undecidable_condition": (
        "Scalar a; a = 1$(uniform(0,1) > 0.5); Variable y;",
        "Cannot evaluate",
    ),
    "order_dependent_assignment": (
        "Set i /1*3/; Parameter p(i); p('1') = 1; p(i) = p(i) + p(i-1); Variable y;",
        "depends on their order",
    ),
    "uncontrolled_index": (
        "Set i /1*3/; Variable y(i); Equation e; e.. y(i) =g= 1;",
        "not under the control",
    ),
    "index_controlled_twice": (
        "Set i /1*3/; Variable y(i); Equation e(i); e(i).. sum(i, y(i)) =g= 1;",
        "already under control",
    ),
    "one_name_for_two_symbols": ("Variable y; Parameter Y /3/;", "declared again"),
    "conditional_text": (
        "$ifThen set big\nScalar a /1/;\n$else\nScalar a /2/;\n$endIf\nVariable y;",
        "not supported",
    ),
    "include": ("$include data.inc\nVariable y;", "not supported"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refuses_what_it_cannot_read(name):
    decl, message = REFUSED[name]
    with pytest.raises(GamsParseError, match=message):
        parse_gams(_source(decl, "0"))


def test_second_solve_is_reported_and_not_mixed_in():
    source = _source("Positive Variable x;", "x", after="x.lo = 9; Solve m using mip min z;")
    with pytest.warns(UserWarning, match="2 Solve statements"):
        m = parse_gams(source)
    assert m.solve().objective == pytest.approx(0.0, abs=1e-6)


def test_starting_values_of_a_matrix_variable():
    """They were stored under index pairs, and the solve raised ``TypeError``."""
    m = parse_gams(
        "Set i /1*2/, j /1*3/; Positive Variable x(i,j); Variable z; Equation o;"
        " o.. z =e= sum((i,j), sqr(x(i,j) - 1)); x.l(i,j) = ord(i)*10 + ord(j);"
        " x.up(i,j) = 50; Model m /all/; Solve m using nlp min z;"
    )
    levels = m._gams_initial_values["x"]
    assert levels == {k: v for k, v in enumerate([11, 12, 13, 21, 22, 23])}
    assert m.solve().objective == pytest.approx(0.0, abs=1e-6)


def test_export_gives_every_symbol_its_own_gams_name():
    """GAMS ignores case and has one namespace, so ``x`` and ``X`` were one symbol."""
    import discopt.modeling as dm

    m = dm.Model("x")
    low = m.continuous("x", lb=1, ub=5)
    high = m.continuous("X", shape=(2,), lb=2, ub=5)
    odd = m.continuous("obj_var", lb=3, ub=5)
    s1 = m.continuous("s1", lb=4, ub=5)
    m.minimize(low + dm.sum(high) + odd + s1)
    m.subject_to(low + s1 >= 6, name="S1")
    source = m.to_gams()
    declared = [v.name.lower() for v in parse_gams(source)._variables]
    assert len(declared) == len(set(declared)) == 4
    assert "* X_2 is the model's variable 'X'" in source
    assert parse_gams(source).solve().objective == pytest.approx(13.0, abs=1e-6)
    assert np.isclose(m.solve().objective, 13.0)


@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 2), (4,), ()])
def test_prod_of_any_shape_exports(shape, tmp_path):
    """``prod`` of a matrix is the product of its entries; it was refused as a matrix norm."""
    import discopt.modeling as dm

    m = dm.Model("p")
    x = m.continuous("x", shape=shape, lb=1.0, ub=3.0)
    m.minimize(dm.prod(x) + 1.0)
    path = tmp_path / "p.nl"
    m.to_nl(path)
    point = np.full(max(1, int(np.prod(shape))), 2.0)
    want = 2.0 ** len(point) + 1.0
    from discopt._relax.nlp_evaluator import NLPEvaluator

    assert NLPEvaluator(dm.from_nl(str(path))).evaluate_objective(point) == pytest.approx(want)
    again = NLPEvaluator(parse_gams(m.to_gams()))
    assert again.evaluate_objective(point) == pytest.approx(want)
