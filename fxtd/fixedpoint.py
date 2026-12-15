"""Bit-exact fixed-point primitives for the finite-wordlength TD study.

Conventions
-----------
* A value word is a signed two's-complement integer ``n`` with ``wl`` bits in total, of which
  ``fl`` are fractional.  It represents the real number ``n * 2**-fl``; one LSB is ``2**-fl``.
  The representable integers are ``-2**(wl-1) .. 2**(wl-1) - 1``.
* A coefficient (step size alpha, discount gamma) is an unsigned integer with ``cb`` fractional
  bits: ``alpha_q = round(alpha * 2**cb)``.
* "Rounding" always means: divide an integer ``p`` by ``2**shift`` and return an integer.
  Every function exists twice, once for Python integers (exact, any width) and once for NumPy
  ``int64`` arrays (fast).  The tests check that the two agree bit for bit.

Rounding modes
--------------
``truncate``      floor(p / 2**shift): drop the low bits of a two's-complement word.
``nearest``       round half up: add half an LSB, then truncate (the cheapest "nearest").
``nearest_even``  round half to even (convergent rounding).
``toward_zero``   drop the low bits of the magnitude (sign-magnitude truncation).
``stochastic``    floor, plus one with probability (dropped bits) / 2**shift.  The caller
                  supplies the random integer ``u`` in ``[0, 2**shift)``; the result is rounded
                  up when ``u`` is smaller than the dropped bits.

The TD update data path
-----------------------
All values share one grid, so the TD error is exact.  The products with gamma and alpha are
kept at full precision and the increment is rounded once, when it is written back::

    d   = (r << cb) + gamma_q * v_next - (v << cb)     # delta, fl + cb fractional bits, exact
    p   = alpha_q * d                                   # alpha * delta, fl + 2 cb bits, exact
    inc = round_shift(p, 2 * cb, mode)                  # the only rounding
    v   = saturate(v + inc)

Because ``v`` is on the grid, rounding the increment is the same as rounding the new value.
"""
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


# --------------------------------------------------------------------------------------
# Scalar (Python int) versions: exact for any width
# --------------------------------------------------------------------------------------
def round_shift(p: int, shift: int, mode: str, u: int = 0) -> int:
    """Return ``p / 2**shift`` rounded to an integer with the given mode.

    ``u`` is used only by ``stochastic`` and must satisfy ``0 <= u < 2**shift``.
    """
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if shift == 0:
        return p
    base = p >> shift                      # floor for negative p as well
    rem = p & ((1 << shift) - 1)           # dropped bits, 0 <= rem < 2**shift
    half = 1 << (shift - 1)
    if mode == TRUNCATE:
        return base
    if mode == NEAREST:
        return base + (rem >= half)
    if mode == STOCHASTIC:
        if not 0 <= u < (1 << shift):
            raise ValueError("u must lie in [0, 2**shift)")
        return base + (u < rem)
    if mode == NEAREST_EVEN:
        return base + (rem > half or (rem == half and (base & 1) == 1))
    if mode == TOWARD_ZERO:
        return base + (p < 0 and rem != 0)
    raise ValueError(f"unknown rounding mode {mode!r}")


def saturate(n: int, wl: int) -> int:
    """Clip ``n`` to the range of a signed ``wl``-bit word."""
    lo, hi = -(1 << (wl - 1)), (1 << (wl - 1)) - 1
    return lo if n < lo else hi if n > hi else n


def uniform_to_int(u01: float, shift: int) -> int:
    """Map a uniform number in [0, 1) to an integer in [0, 2**shift) (exact for shift <= 52)."""
    return int(u01 * float(1 << shift))


def quantize_real(x, fl: int, mode: str = NEAREST) -> int:
    """Convert a real number to an integer with ``fl`` fractional bits (exact rational arithmetic)."""
    y = Fraction(x) * (1 << fl)
    if mode == NEAREST:
        return math.floor(y + Fraction(1, 2))
    if mode == TRUNCATE:
        return math.floor(y)
    raise ValueError("quantize_real supports 'nearest' and 'truncate'")


def to_real(n, fl: int):
    """Real value of the integer (or integer array) ``n`` with ``fl`` fractional bits."""
    return np.asarray(n, dtype=np.float64) / float(1 << fl) if isinstance(n, np.ndarray) else n / float(1 << fl)


def coefficient(x: float, cb: int = DEFAULT_COEF_BITS) -> int:
    """Quantize a coefficient in [0, 1] to ``cb`` fractional bits (round to nearest)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError("coefficients must lie in [0, 1]")
    return quantize_real(x, cb)


def td_product(v: int, r: int, v_next: int, alpha_q: int, gamma_q: int, cb: int) -> int:
    """Exact ``alpha * (r + gamma * v_next - v)`` as an integer with ``2 * cb`` extra fractional bits."""
    return alpha_q * ((r << cb) + gamma_q * v_next - (v << cb))


def td_increment(v: int, r: int, v_next: int, alpha_q: int, gamma_q: int, cb: int, mode: str, u: int = 0) -> int:
    """Rounded TD increment ``round(alpha * (r + gamma * v_next - v))`` in LSBs of the value grid.

    ``v``, ``r`` and ``v_next`` are integers on the same grid; ``alpha_q`` and ``gamma_q`` carry
    ``cb`` fractional bits; ``u`` (stochastic rounding only) lies in ``[0, 2**(2 cb))``.
    """
    return round_shift(td_product(v, r, v_next, alpha_q, gamma_q, cb), 2 * cb, mode, u)


# --------------------------------------------------------------------------------------
# Array (NumPy int64) versions
# --------------------------------------------------------------------------------------
def round_shift_array(p: np.ndarray, shift: int, mode_code, u: np.ndarray | None = None) -> np.ndarray:
    """Vectorised :func:`round_shift`.  ``mode_code`` is an int or an int array broadcastable to ``p``."""
    p = np.asarray(p, dtype=np.int64)
    if shift == 0:
        return p.copy()
    base = p >> shift
    rem = p & np.int64((1 << shift) - 1)
    half = np.int64(1 << (shift - 1))
    code = np.asarray(mode_code)
    bump = np.zeros(p.shape, dtype=bool)
    if np.any(code == MODE_CODE[NEAREST]):
        bump = np.where(code == MODE_CODE[NEAREST], rem >= half, bump)
    if np.any(code == MODE_CODE[STOCHASTIC]):
        if u is None:
            raise ValueError("stochastic rounding needs u")
        bump = np.where(code == MODE_CODE[STOCHASTIC], np.asarray(u, dtype=np.int64) < rem, bump)
    if np.any(code == MODE_CODE[NEAREST_EVEN]):
        bump = np.where(code == MODE_CODE[NEAREST_EVEN], (rem > half) | ((rem == half) & ((base & 1) == 1)), bump)
    if np.any(code == MODE_CODE[TOWARD_ZERO]):
        bump = np.where(code == MODE_CODE[TOWARD_ZERO], (p < 0) & (rem != 0), bump)
    return base + bump


def uniform_to_int_array(u01: np.ndarray, shift: int) -> np.ndarray:
    """Vectorised :func:`uniform_to_int`."""
    return (np.asarray(u01, dtype=np.float64) * float(1 << shift)).astype(np.int64)


def check_int64_headroom(wl: int, cb: int) -> None:
    """The array data path needs ``alpha_q * delta`` to fit in a signed 64-bit integer."""
    if wl + 2 * cb + 2 > 63:
        raise ValueError(
            f"word length {wl} with {cb} coefficient bits overflows int64 in the array engine; "
            "use fewer coefficient bits or the scalar engine"
        )


# --------------------------------------------------------------------------------------
# Format description
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QFormat:
    """Signed fixed-point format: ``wl`` bits in total, ``fl`` fractional bits."""

    wl: int
    fl: int

    def __post_init__(self):
        if self.wl < 2 or self.fl < 0 or self.fl > self.wl - 1:
            raise ValueError("need wl >= 2 and 0 <= fl <= wl - 1")

    @property
    def lsb(self) -> float:
        return 2.0 ** -self.fl

    @property
    def int_bits(self) -> int:
        """Integer bits, not counting the sign bit."""
        return self.wl - 1 - self.fl

    @property
    def min_int(self) -> int:
        return -(1 << (self.wl - 1))

    @property
    def max_int(self) -> int:
        return (1 << (self.wl - 1)) - 1

    @property
    def min_real(self) -> float:
        return self.min_int * self.lsb

    @property
    def max_real(self) -> float:
        return self.max_int * self.lsb

    def from_real(self, x, mode: str = NEAREST) -> int:
        return saturate(quantize_real(x, self.fl, mode), self.wl)

    def to_real(self, n):
        return to_real(n, self.fl)

    def __str__(self) -> str:
        return f"s{self.wl}.{self.fl}"
