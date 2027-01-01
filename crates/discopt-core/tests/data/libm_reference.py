"""Exact function values, rounded down, for `../libm_ulps.rs`. Needs mpmath.

    python libm_reference.py 40 > libm_reference.txt

One line per value: function, argument, exponent (`powf` only), value; doubles as hex.
"""

import math
import random
import struct
import sys

import mpmath as mp

mp.mp.prec = 1400
N = int(sys.argv[1])
rng = random.Random(2610)


def log_uniform(a, b, signed=False):
    v = math.exp(rng.uniform(math.log(a), math.log(b)))
    return -v if signed and rng.random() < 0.5 else v


def mixed(*samplers):
    """One of the samplers at random, for each value."""
    return lambda: rng.choice(samplers)()


def signed(a, b):
    return lambda: log_uniform(a, b, True)


def uniform(a, b):
    return lambda: rng.uniform(a, b)


def near_one():
    return 1 + log_uniform(1e-15, 0.5, True)


positive = mixed(lambda: log_uniform(1e-300, 1e300), near_one, uniform(0.1, 10))

FUNCTIONS = {
    "exp": (mp.exp, mixed(signed(1e-9, 700), uniform(-2, 2))),
    "exp2": (lambda x: mp.power(2, x), signed(1e-9, 1000)),
    "exp_m1": (mp.expm1, mixed(signed(1e-12, 700), uniform(-2, 2))),
    "ln": (mp.log, positive),
    "ln_1p": (mp.log1p, mixed(lambda: log_uniform(1e-12, 1e9), lambda: -log_uniform(1e-12, 0.99))),
    "log2": (lambda x: mp.log(x) / mp.log(2), positive),
    "log10": (lambda x: mp.log(x) / mp.log(10), positive),
    # The third sampler is next to a zero, where the relative error is hardest.
    "sin": (
        mp.sin,
        mixed(signed(1e-9, 1e6), uniform(-7, 7), lambda: rng.randint(1, 300) * math.pi),
    ),
    "cos": (
        mp.cos,
        mixed(signed(1e-9, 1e6), uniform(-7, 7), lambda: (rng.randint(1, 300) + 0.5) * math.pi),
    ),
    "tan": (mp.tan, mixed(signed(1e-9, 1e4), uniform(-7, 7))),
    "asin": (mp.asin, uniform(-1, 1)),
    "acos": (mp.acos, uniform(-1, 1)),
    "atan": (mp.atan, signed(1e-9, 1e9)),
    "sinh": (mp.sinh, signed(1e-9, 700)),
    "cosh": (mp.cosh, signed(1e-9, 700)),
    "tanh": (mp.tanh, signed(1e-9, 30)),
    "asinh": (mp.asinh, signed(1e-9, 1e9)),
    "acosh": (mp.acosh, lambda: 1 + log_uniform(1e-9, 1e9)),
    "atanh": (mp.atanh, mixed(uniform(-1, 1), signed(1e-9, 0.5))),
    "erf": (mp.erf, signed(1e-9, 6)),
}


def write(name, args, value):
    r = float(value)
    if mp.mpf(r) > value:
        r = math.nextafter(r, -math.inf)
    if math.isfinite(r) and abs(r) > 1e-300:
        print(name, *(struct.pack(">d", v).hex() for v in (*args, r)))


for name, (exact, sample) in FUNCTIONS.items():
    for _ in range(N):
        x = sample()
        write(name, [x], exact(mp.mpf(x)))

power_base = mixed(lambda: log_uniform(1e-50, 1e50), near_one, uniform(0.1, 10))
for _ in range(2 * N):
    x = power_base()
    largest = min(690 / (abs(math.log(x)) or 1), 1e6)
    p = rng.choice(
        [0.5, -0.5, 1 / 3, 1.5, 2.5, 0.6, rng.uniform(-8, 8), largest * rng.uniform(-1, 1)]
    )
    write("powf", [x, p], mp.power(mp.mpf(x), mp.mpf(p)))

# The functions of `discopt_core::normal`. The second sampler is where a number is too small.
normal = mixed(signed(1e-3, 37), uniform(-8, 8))
logarithm = mixed(normal, lambda: -log_uniform(25, 1e5))


def density(t):
    return mp.exp(-t * t / 2) / mp.sqrt(2 * mp.pi)


def share(t):
    return mp.erfc(-t / mp.sqrt(2)) / 2


# So far down the share is smaller than any double, so the precision is that of its digits.
for name, exact, sample in [
    ("norm_cdf", share, normal),
    ("norm_density", density, normal),
    ("log_norm_cdf", lambda t: mp.log(share(t)), logarithm),
    ("log_norm_cdf_slope", lambda t: density(t) / share(t), logarithm),
]:
    for _ in range(N):
        x = sample()
        write(name, [x], exact(mp.mpf(x)))
