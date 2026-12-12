"""``undercover._value_choices`` on an integer cover column with an open side.

It applied ``math.ceil``/``math.floor`` to the bounds, which raises
``OverflowError`` on an infinite one; the open-factor kernel route reached it on
MINLPLib ``wager`` and the solve crashed.
"""

from __future__ import annotations

import math

from discopt._relax.undercover import _value_choices


def test_open_sides_stay_open():
    assert _value_choices(2.4, -math.inf, math.inf, True) == [2.0, 3.0]
    assert _value_choices(2.4, 3.0, math.inf, True) == [3.0]
    assert _value_choices(2.6, -math.inf, 1.5, True) == [1.0]


def test_non_finite_reference_keeps_the_finite_bound():
    assert _value_choices(math.inf, 0.0, math.inf, True) == [0.0]


def test_finite_box_unchanged():
    assert _value_choices(2.4, 0.0, 5.0, True) == [2.0, 3.0, 0.0, 5.0]
    assert _value_choices(2.4, 0.0, 5.0, False) == [2.4, 0.0, 5.0]
