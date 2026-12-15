"""Unit tests of the fixed-point primitives against hand-computed cases and exact rationals."""
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from fxtd.fixedpoint import (MODE_CODE, MODES, NEAREST, NEAREST_EVEN, STOCHASTIC, TOWARD_ZERO, TRUNCATE, QFormat,
                             check_int64_headroom, coefficient, quantize_real, round_shift, round_shift_array,
                             saturate, td_increment, uniform_to_int, uniform_to_int_array)

# p / 4 for a handful of p, worked out by hand:   truncate, nearest, nearest_even, toward_zero
HAND_SHIFT2 = {
    0: (0, 0, 0, 0),
    5: (1, 1, 1, 1),         # 1.25
    6: (1, 2, 2, 1),         # 1.5  (tie)
    7: (1, 2, 2, 1),         # 1.75
    8: (2, 2, 2, 2),         # 2.0
    10: (2, 3, 2, 2),        # 2.5  (tie)
    -1: (-1, 0, 0, 0),       # -0.25
    -2: (-1, 0, 0, 0),       # -0.5 (tie)
    -3: (-1, -1, -1, 0),     # -0.75
    -5: (-2, -1, -1, -1),    # -1.25
    -6: (-2, -1, -2, -1),    # -1.5 (tie)
    -7: (-2, -2, -2, -1),    # -1.75
    -8: (-2, -2, -2, -2),    # -2.0
    -10: (-3, -2, -2, -2),   # -2.5 (tie)
}


@pytest.mark.parametrize("p,expected", HAND_SHIFT2.items())
def test_round_shift_hand_cases(p, expected):
    got = tuple(round_shift(p, 2, m) for m in (TRUNCATE, NEAREST, NEAREST_EVEN, TOWARD_ZERO))
    assert got == expected


def test_stochastic_hand_cases():
    # 5/4 = 1.25: dropped bits = 1, so only u = 0 rounds up
    assert [round_shift(5, 2, STOCHASTIC, u) for u in range(4)] == [2, 1, 1, 1]
    # -5/4 = -1.25 = -2 + 3/4: u = 0, 1, 2 round up to -1
    assert [round_shift(-5, 2, STOCHASTIC, u) for u in range(4)] == [-1, -1, -1, -2]
    # exact multiples are never changed
    assert [round_shift(8, 2, STOCHASTIC, u) for u in range(4)] == [2, 2, 2, 2]
    with pytest.raises(ValueError):
        round_shift(5, 2, STOCHASTIC, 4)


def test_shift_zero_and_bad_arguments():
    for m in MODES:
        assert round_shift(-7, 0, m) == -7
    with pytest.raises(ValueError):
        round_shift(1, -1, TRUNCATE)
    with pytest.raises(ValueError):
        round_shift(1, 2, "bankers")


def test_round_shift_matches_exact_rationals():
    rng = random.Random(6885)
    for _ in range(20000):
        shift = rng.randint(1, 40)
        p = rng.randint(-(1 << 60), 1 << 60)
        x = Fraction(p, 1 << shift)
        assert round_shift(p, shift, TRUNCATE) == math.floor(x)
        assert round_shift(p, shift, NEAREST) == math.floor(x + Fraction(1, 2))
        assert round_shift(p, shift, NEAREST_EVEN) == round(x)          # Python rounds Fractions half to even
        assert round_shift(p, shift, TOWARD_ZERO) == math.trunc(x)
        u = rng.randrange(1 << shift)
        assert round_shift(p, shift, STOCHASTIC, u) in (math.floor(x), math.floor(x) + 1)


def test_rounding_error_ranges():
    """e = x - round(x) in LSBs: truncate [0,1), nearest [-1/2,1/2), even [-1/2,1/2], stochastic (-1,1)."""
    rng = random.Random(1)
    for _ in range(5000):
        shift = rng.randint(1, 20)
        p = rng.randint(-(1 << 30), 1 << 30)
        x = Fraction(p, 1 << shift)
        assert 0 <= x - round_shift(p, shift, TRUNCATE) < 1
        assert Fraction(-1, 2) <= x - round_shift(p, shift, NEAREST) < Fraction(1, 2)
        assert abs(x - round_shift(p, shift, NEAREST_EVEN)) <= Fraction(1, 2)
        assert -1 < x - round_shift(p, shift, STOCHASTIC, rng.randrange(1 << shift)) < 1
        e = x - round_shift(p, shift, TOWARD_ZERO)
        assert (0 <= e < 1) if p >= 0 else (-1 < e <= 0)


def test_stochastic_rounding_is_exactly_unbiased():
    """Averaged over every possible u, stochastic rounding returns p / 2**shift exactly."""
    for shift in (1, 3, 6):
        for p in range(-200, 201):
            total = sum(round_shift(p, shift, STOCHASTIC, u) for u in range(1 << shift))
            assert Fraction(total, 1 << shift) == Fraction(p, 1 << shift)


def test_array_version_matches_scalar():
    rng = np.random.default_rng(3)
    for shift in (1, 2, 7, 16, 32):
        p = rng.integers(-(1 << 61), 1 << 61, size=4000, dtype=np.int64)
        u = rng.integers(0, 1 << shift, size=4000, dtype=np.int64)
        for m in MODES:
            got = round_shift_array(p, shift, MODE_CODE[m], u)
            want = [round_shift(int(pi), shift, m, int(ui)) for pi, ui in zip(p, u)]
            assert got.tolist() == want
    # per-element mode codes
    p = rng.integers(-10**6, 10**6, size=5000, dtype=np.int64)
    u = rng.integers(0, 1 << 8, size=5000, dtype=np.int64)
    codes = rng.integers(0, len(MODES), size=5000)
    got = round_shift_array(p, 8, codes, u)
    want = [round_shift(int(pi), 8, MODES[c], int(ui)) for pi, c, ui in zip(p, codes, u)]
    assert got.tolist() == want
    assert round_shift_array(p, 0, 0).tolist() == p.tolist()


def test_saturate_and_format():
    assert saturate(200, 8) == 127 and saturate(-200, 8) == -128 and saturate(5, 8) == 5
    fmt = QFormat(wl=16, fl=8)
    assert (fmt.min_int, fmt.max_int, fmt.int_bits) == (-32768, 32767, 7)
    assert fmt.lsb == 1 / 256 and fmt.min_real == -128.0 and fmt.max_real == 127.99609375
    assert fmt.from_real(0.5) == 128 and fmt.to_real(128) == 0.5
    assert fmt.from_real(1000.0) == 32767 and fmt.from_real(-1000.0) == -32768
    assert str(fmt) == "s16.8"
    with pytest.raises(ValueError):
        QFormat(wl=8, fl=8)


def test_quantize_and_coefficients():
    assert quantize_real(0.1, 16) == 6554                       # 0.1 * 65536 = 6553.6
    assert quantize_real(0.95, 16) == 62259                     # 62259.2
    assert quantize_real(0.1, 16, TRUNCATE) == 6553
    assert quantize_real(-0.3, 4) == -5                         # -4.8 -> -5
    assert quantize_real(0.5, 0) == 1 and quantize_real(-0.5, 0) == 0   # ties go up
    assert coefficient(1.0) == 65536 and coefficient(0.125) == 8192 and coefficient(0.01) == 655
    with pytest.raises(ValueError):
        coefficient(1.5)


def test_uniform_to_int():
    assert uniform_to_int(0.0, 32) == 0
    assert uniform_to_int(np.nextafter(1.0, 0.0), 32) == (1 << 32) - 1
    assert uniform_to_int(0.75, 2) == 3
    u = np.random.default_rng(0).random(1000)
    assert uniform_to_int_array(u, 32).tolist() == [uniform_to_int(float(x), 32) for x in u]


def test_td_increment_hand_cases():
    cb = 16
    one, half, quarter = 1 << cb, 1 << (cb - 1), 1 << (cb - 2)
    # alpha = 1/2, gamma = 1, v = 8, r = 0, v' = 0: delta = -8, alpha * delta = -4 exactly
    for m in MODES:
        assert td_increment(8, 0, 0, half, one, cb, m) == -4
    # alpha = 1/4, delta = 16 + 3 - 8 = 11, alpha * delta = 2.75
    got = [td_increment(8, 16, 3, quarter, one, cb, m) for m in (TRUNCATE, NEAREST, NEAREST_EVEN, TOWARD_ZERO)]
    assert got == [2, 3, 3, 2]
    # delta = 0 + 8 - 19 = -11, alpha * delta = -2.75
    got = [td_increment(19, 0, 8, quarter, one, cb, m) for m in (TRUNCATE, NEAREST, NEAREST_EVEN, TOWARD_ZERO)]
    assert got == [-3, -3, -3, -2]
    # ties: delta = 10 -> 2.5 and delta = -10 -> -2.5
    got = [td_increment(0, 10, 0, quarter, one, cb, m) for m in (TRUNCATE, NEAREST, NEAREST_EVEN, TOWARD_ZERO)]
    assert got == [2, 3, 2, 2]
    got = [td_increment(10, 0, 0, quarter, one, cb, m) for m in (TRUNCATE, NEAREST, NEAREST_EVEN, TOWARD_ZERO)]
    assert got == [-3, -2, -2, -2]
    # stochastic: 2.75 rounds up exactly when u < 0.75 * 2**32
    edge = 3 << 30
    assert td_increment(8, 16, 3, quarter, one, cb, STOCHASTIC, edge - 1) == 3
    assert td_increment(8, 16, 3, quarter, one, cb, STOCHASTIC, edge) == 2


def test_td_increment_lecture_example():
    """Random walk, V = 0.5, alpha = 0.1, episode ends on the left: float TD(0) gives V(A) = 0.45.

    With 8 fractional bits V = 128 and alpha_q = 6554 / 65536:
    alpha * delta = -128 * 6554 / 65536 = -12.80078125 LSBs.
    """
    a = coefficient(0.1)
    one = 1 << 16
    assert td_increment(128, 0, 0, a, one, 16, TRUNCATE) == -13          # 115 / 256 = 0.4492
    assert td_increment(128, 0, 0, a, one, 16, NEAREST) == -13
    assert td_increment(128, 0, 0, a, one, 16, TOWARD_ZERO) == -12       # 116 / 256 = 0.4531
    # discounting: gamma = 0.95 -> 62259 / 65536; delta = 0 + 0.95 * 200 - 100 (in LSBs)
    g = coefficient(0.95)
    exact = Fraction(a, one) * (Fraction(g, one) * 200 - 100)
    assert td_increment(100, 0, 200, a, g, 16, TRUNCATE) == math.floor(exact) == 9
    assert td_increment(100, 0, 200, a, g, 16, NEAREST) == math.floor(exact + Fraction(1, 2)) == 9


def test_rounding_increment_equals_rounding_new_value():
    """v is on the grid, so v + round(alpha * delta) = round(v + alpha * delta)."""
    rng = random.Random(7)
    cb = 16
    for _ in range(5000):
        v, r, v2 = (rng.randint(-5000, 5000) for _ in range(3))
        a, g = rng.randint(1, 1 << cb), rng.randint(0, 1 << cb)
        x = Fraction(a, 1 << cb) * (r + Fraction(g, 1 << cb) * v2 - v)
        assert v + td_increment(v, r, v2, a, g, cb, TRUNCATE) == math.floor(v + x)
        assert v + td_increment(v, r, v2, a, g, cb, NEAREST) == math.floor(v + x + Fraction(1, 2))


def test_int64_headroom_guard():
    check_int64_headroom(24, 16)
    with pytest.raises(ValueError):
        check_int64_headroom(40, 16)
