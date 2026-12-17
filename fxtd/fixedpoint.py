from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

TRUNCATE = "truncate"
NEAREST = "nearest"
NEAREST_EVEN = "nearest_even"
TOWARD_ZERO = "toward_zero"
STOCHASTIC = "stochastic"

MODES = (TRUNCATE, NEAREST, STOCHASTIC, NEAREST_EVEN, TOWARD_ZERO)
MODE_CODE = {m: i for i, m in enumerate(MODES)}

DEFAULT_COEF_BITS = 16

def round_shift(p, shift, mode, u=0):
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if shift == 0:
        return p
    base_value = p >> shift  # floor for negative p as well
    remainder = p & ((1 << shift) - 1)  # dropped bits
    half_step = 1 << (shift - 1)
    if mode == TRUNCATE:
        return base_value
    if mode == NEAREST:
        return base_value + (remainder >= half_step)
    if mode == STOCHASTIC:
        if not 0 <= u < (1 << shift):
            raise ValueError("u must lie in [0, 2**shift)")
        return base_value + (u < remainder)
    if mode == NEAREST_EVEN:
        return base_value + (
            remainder > half_step or (remainder == half_step and (base_value & 1) == 1)
        )
    if mode == TOWARD_ZERO:
        return base_value + (p < 0 and remainder != 0)
    raise ValueError(f"unknown rounding mode {mode!r}")


def saturate(n, wl):
    min_value = -(1 << (wl - 1))
    max_value = (1 << (wl - 1)) - 1
    if n < min_value:
        return min_value
    if n > max_value:
        return max_value
    return n


def uniform_to_int(u01, shift):
    return int(u01 * float(1 << shift))


def quantize_real(x, fl, mode=NEAREST):
    scaled_value = Fraction(x) * (1 << fl)
    if mode == NEAREST:
        return math.floor(scaled_value + Fraction(1, 2))
    if mode == TRUNCATE:
        return math.floor(scaled_value)
    raise ValueError("quantize_real supports 'nearest' and 'truncate'")


def to_real(n, fl):
    return (
        np.asarray(n, dtype=np.float64) / float(1 << fl)
        if isinstance(n, np.ndarray)
        else n / float(1 << fl)
    )


def coefficient(x, cb=DEFAULT_COEF_BITS):
    if not 0.0 <= x <= 1.0:
        raise ValueError("coefficients must lie in [0, 1]")
    return quantize_real(x, cb)


def td_product(v, r, v_next, alpha_q, gamma_q, cb):
    return alpha_q * ((r << cb) + gamma_q * v_next - (v << cb))


def td_increment(v, r, v_next, alpha_q, gamma_q, cb, mode, u=0):
    return round_shift(td_product(v, r, v_next, alpha_q, gamma_q, cb), 2 * cb, mode, u)


def round_shift_array(p, shift, mode_code, u=None):
    p = np.asarray(p, dtype=np.int64)
    if shift == 0:
        return p.copy()
    base_value = p >> shift
    remainder = p & np.int64((1 << shift) - 1)
    half_step = np.int64(1 << (shift - 1))
    mode_codes = np.asarray(mode_code)
    round_up = np.zeros(p.shape, dtype=bool)
    if np.any(mode_codes == MODE_CODE[NEAREST]):
        round_up = np.where(mode_codes == MODE_CODE[NEAREST], remainder >= half_step, round_up)
    if np.any(mode_codes == MODE_CODE[STOCHASTIC]):
        if u is None:
            raise ValueError("stochastic rounding needs u")
        round_up = np.where(
            mode_codes == MODE_CODE[STOCHASTIC], np.asarray(u, dtype=np.int64) < remainder, round_up
        )
    if np.any(mode_codes == MODE_CODE[NEAREST_EVEN]):
        round_up = np.where(
            mode_codes == MODE_CODE[NEAREST_EVEN],
            (remainder > half_step) | ((remainder == half_step) & ((base_value & 1) == 1)),
            round_up,
        )
    if np.any(mode_codes == MODE_CODE[TOWARD_ZERO]):
        round_up = np.where(
            mode_codes == MODE_CODE[TOWARD_ZERO], (p < 0) & (remainder != 0), round_up
        )
    return base_value + round_up


def uniform_to_int_array(u01, shift):
    return (np.asarray(u01, dtype=np.float64) * float(1 << shift)).astype(np.int64)


def check_int64_headroom(wl, cb):
    if wl + 2 * cb + 2 > 63:
        raise ValueError(
            f"word length {wl} with {cb} coefficient bits overflows int64 in the array engine; "
            "use fewer coefficient bits or the scalar engine"
        )

@dataclass(frozen=True)
class QFormat:
    wl: int
    fl: int

    def __init__(self, wl, fl):
        object.__setattr__(self, "wl", wl)
        object.__setattr__(self, "fl", fl)
        self.__post_init__()

    def __post_init__(self):
        if self.wl < 2 or self.fl < 0 or self.fl > self.wl - 1:
            raise ValueError("need wl >= 2 and 0 <= fl <= wl - 1")

    @property
    def lsb(self):
        return 2.0**-self.fl

    @property
    def int_bits(self):
        """Integer bits, not counting the sign bit."""
        return self.wl - 1 - self.fl

    @property
    def min_int(self):
        return -(1 << (self.wl - 1))

    @property
    def max_int(self):
        return (1 << (self.wl - 1)) - 1

    @property
    def min_real(self):
        return self.min_int * self.lsb

    @property
    def max_real(self):
        return self.max_int * self.lsb

    def from_real(self, x, mode=NEAREST):
        return saturate(quantize_real(x, self.fl, mode), self.wl)

    def to_real(self, n):
        return to_real(n, self.fl)

    def __str__(self):
        return f"s{self.wl}.{self.fl}"
