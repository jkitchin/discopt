"""#2469: the relaxation build's native row buffer is bit-identical to the Python rows.

``uniform_relax._Builder`` keeps its rows in ``discopt._rust.PyRowBuffer`` and builds a
product's 4 McCormick rows natively. Both must reproduce the old Python code exactly,
float for float: the reference implementations below are the pre-#2469
``_Builder.add_row`` and ``_emit_mccormick`` loop, copied verbatim. A wrong ulp here
would move ``relaxation_fingerprint`` and, worse, could turn an outward-rounded rhs
inward.
"""

from __future__ import annotations

import math
import random
import struct

import pytest
from discopt._relax.outward_rounding import envelope_product_slack, relaxed_rhs
from discopt._rust import PyRowBuffer

_BIG = 1e19


def _finite(*vals: float) -> bool:
    return all(math.isfinite(v) and abs(v) < _BIG for v in vals)


def _ref_add_row(rows: list, coeffs: dict, rhs: float) -> None:
    """Pre-#2469 ``_Builder.add_row`` (``skip_row`` with ``keep_row_shape`` on)."""
    if not math.isfinite(rhs) or abs(rhs) >= _BIG:
        rows.append(({}, 0.0))
        return
    if any(not (math.isfinite(c) and abs(c) < _BIG) for c in coeffs.values()):
        rows.append(({}, 0.0))
        return
    rows.append(({j: float(c) for j, c in coeffs.items() if c != 0.0}, float(rhs)))


def _ref_mccormick(rows: list, w, la, la_const, lb, lb_const, ba, bb, guard: bool) -> None:
    """Pre-#2469 ``_emit_mccormick`` row loop, every skip held as an empty row."""
    aL, aH = ba
    bL, bH = bb
    for coef_a, coef_b, cc, sign in (
        (bL, aL, -aL * bL, +1.0),
        (bH, aH, -aH * bH, +1.0),
        (bL, aH, -aH * bL, -1.0),
        (bH, aL, -aL * bH, -1.0),
    ):
        if not _finite(coef_a, coef_b, cc):
            rows.append(({}, 0.0))
            continue
        coeffs = {w: -sign}
        for j, c in {j: c * (sign * coef_a) for j, c in la.items()}.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        for j, c in {j: c * (sign * coef_b) for j, c in lb.items()}.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        rhs = -sign * (cc + coef_a * la_const + coef_b * lb_const)
        slack = (
            envelope_product_slack(coef_a, coef_b, aL, aH, bL, bH, la_const, lb_const, rhs)
            if guard
            else 0.0
        )
        _ref_add_row(rows, coeffs, relaxed_rhs(rhs, slack))


def _buf_mccormick(buf, w, la, la_const, lb, lb_const, ba, bb, guard: bool) -> None:
    """The new ``_emit_mccormick`` path, every skip held as an empty row."""
    codes = buf.mccormick(w, la, la_const, lb, lb_const, ba[0], ba[1], bb[0], bb[1], guard)
    if codes is None:
        return
    for k, code in enumerate(codes):
        if code == 0:
            buf.push_pending(k)
        else:
            buf.push_empty()


def _bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _assert_same(buf, ref: list) -> int:
    assert len(buf) == len(ref)
    n = 0
    for (got_c, got_r), (exp_c, exp_r) in zip(buf, ref):
        assert list(got_c) == list(exp_c)  # same columns, same order
        for j in exp_c:
            assert _bits(got_c[j]) == _bits(exp_c[j]), (j, got_c[j], exp_c[j])
            n += 1
        assert _bits(got_r) == _bits(exp_r), (got_r, exp_r)
        n += 1
    return n


_SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.1,
    -3.7e-300,
    5e-324,
    1e18,
    -9.99e18,
    1e19,
    -1e19,
    3.2e9,
    1e20,
    -1e20,
    math.inf,
    -math.inf,
    7.123456789e5,
]


def _rand_val(rng: random.Random) -> float:
    if rng.random() < 0.3:
        return rng.choice(_SPECIAL)
    return rng.uniform(-1, 1) * 10.0 ** rng.randint(-8, 12)


def _rand_form(rng: random.Random) -> dict:
    cols = rng.sample(range(8), rng.randint(0, 4))
    return {j: _rand_val(rng) for j in cols}


@pytest.mark.parametrize("guard", [True, False])
def test_mccormick_rows_bit_identical(guard):
    rng = random.Random(2469 + guard)
    buf, ref = PyRowBuffer(), []
    native_skips = 0
    for _ in range(4000):
        w = rng.randint(0, 9)  # may coincide with a form column
        la, lb = _rand_form(rng), _rand_form(rng)
        la_c, lb_c = _rand_val(rng), _rand_val(rng)
        a = sorted((_rand_val(rng), _rand_val(rng)))
        b = sorted((_rand_val(rng), _rand_val(rng)))
        before = len(buf)
        _buf_mccormick(buf, w, la, la_c, lb, lb_c, tuple(a), tuple(b), guard)
        native_skips += sum(1 for k in range(before, len(buf)) if buf[k] == ({}, 0.0))
        _ref_mccormick(ref, w, la, la_c, lb, lb_c, tuple(a), tuple(b), guard)
    checked = _assert_same(buf, ref)
    assert checked > 20000
    assert native_skips > 100  # the skip/drop paths were exercised too


def test_shared_columns_merge_in_python_order():
    # A = x0 + x1, B = x1 - x0, w = 2: x0 and x1 appear in both forms.
    buf, ref = PyRowBuffer(), []
    args = (2, {0: 1.0, 1: 1.0}, 0.5, {1: 1.0, 0: -1.0}, -0.25, (-1.5, 2.5), (-3.0, 1.0))
    _buf_mccormick(buf, *args, True)
    _ref_mccormick(ref, *args, True)
    assert len(buf) == 4
    assert _assert_same(buf, ref) == 4 * 4


def test_push_dict_matches_add_row():
    rng = random.Random(7)
    buf, ref = PyRowBuffer(), []
    for _ in range(3000):
        coeffs = {j: _rand_val(rng) for j in rng.sample(range(12), rng.randint(0, 5))}
        rhs = _rand_val(rng)
        if not buf.push_dict(coeffs, rhs):
            buf.push_empty()
        _ref_add_row(ref, coeffs, rhs)
    assert _assert_same(buf, ref) > 3000


def test_triplets_and_indexing():
    buf = PyRowBuffer()
    assert not buf and len(buf) == 0
    assert buf.push_dict({3: 2.0, 1: 0.0, 0: -1.0}, 4.0)
    buf.push_empty()
    assert not buf.push_dict({0: math.inf}, 1.0)
    assert buf.push_dict({5: 1.0}, -0.0)
    assert buf and len(buf) == 3
    rows, cols, data, rhs = buf.triplets()
    assert rows.tolist() == [0, 0, 2]
    assert cols.tolist() == [3, 0, 5]
    assert data.tolist() == [2.0, -1.0, 1.0]
    assert rhs.tolist() == [4.0, 0.0, -0.0]
    assert math.copysign(1.0, rhs[2]) == -1.0  # a -0.0 rhs keeps its sign
    assert buf[-1] == ({5: 1.0}, -0.0)
    with pytest.raises(IndexError):
        buf[3]
    with pytest.raises(IndexError):
        buf.push_pending(0)
