"""Writes ``membrane.nl``, the contact problem of ``tests/complementarity.rs``.

A membrane on an ``n`` by ``n`` mesh is pressed onto a flat obstacle ``GAP`` below it. At each
place the gap ``w`` or the contact force ``s`` is 0, the middle has to touch, and the mean
thickness is to be least. ``python membrane.py > membrane.nl`` gives the file back.
"""

import sys

import discopt.modeling as dm
from discopt.export import nl

GAP = 0.03


def membrane(n: int = 6) -> dm.Model:
    m, h = dm.Model("membrane"), 1 / (n + 1)
    mesh = [(i, j) for i in range(n) for j in range(n)]
    w = {(i, j): m.continuous(f"w{i}_{j}", lb=0, ub=1e20) for i, j in mesh}
    s = {(i, j): m.continuous(f"s{i}_{j}", lb=0, ub=1e20) for i, j in mesh}
    t = {(i, j): m.continuous(f"t{i}_{j}", lb=0.5, ub=2.0) for i, j in mesh}

    def height(p):
        return GAP - w[p] if p in w else 0.0  # held at 0 around the mesh

    for i, j in mesh:
        pull = 0
        for p in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            pull = pull + 0.5 * (t[i, j] + t.get(p, t[i, j])) * (height((i, j)) - height(p))
        m.subject_to(pull + h * h * s[i, j] == h * h * 1.0)
        m.subject_to(dm.minimum(w[i, j], s[i, j]) == 0)
    middle = range(n // 4, n - n // 4)
    for i in middle:
        for j in middle:
            m.subject_to(w[i, j] <= 0)
    m.minimize(sum(t.values()) * (1 / n**2))
    return m


def with_min(cls):
    """``to_nl`` writes no ``min``: ``o11`` with its two operands."""
    plain = cls._function_call_sequence

    def sequence(self, expr):
        if expr.func_name.lower() == "min":
            return ["o11\n", "2\n", *expr.args]
        return plain(self, expr)

    cls._function_call_sequence = sequence


if __name__ == "__main__":
    with_min(
        next(
            c for c in vars(nl).values() if "_function_call_sequence" in getattr(c, "__dict__", ())
        )
    )
    sys.stdout.write(membrane().to_nl(initial_point={}))
