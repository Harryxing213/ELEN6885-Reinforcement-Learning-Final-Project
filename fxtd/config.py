"""Experiment cell: one arithmetic configuration of a TD learner."""

from __future__ import annotations

from dataclasses import dataclass

from .fixedpoint import DEFAULT_COEF_BITS, MODES, NEAREST, QFormat, coefficient


@dataclass(frozen=True)
class Cell:
    """One configuration.

    ``fl=None`` means floating point (float64).  Otherwise the value table is a signed
    fixed-point word with ``fl`` fractional bits, ``int_bits`` integer bits and a sign bit
    (``wl`` overrides the total word length), rounded with ``mode``.

    The step size and the discount are quantized to ``cb`` fractional bits in every cell,
    floating-point cells included, so that a float cell and a fixed cell differ only in the
    value word.
    """

    alpha: float
    gamma: float
    fl: int | None = None
    mode: str = NEAREST
    int_bits: int = 3
    wl: int | None = None
    eps: float = 0.1  # control only: exploration rate
    tie: str = "first"  # control only: 'first' or 'random' tie-breaking of the greedy action
    reward: str = "env"  # prediction only: 'env', or 'ones' for the step-count process M_t
    label: str = ""

    def __init__(self, alpha, gamma, fl=None, mode=NEAREST, int_bits=3,
                 wl=None, eps=0.1, tie="first", reward="env", label=""):
        # These settings are frozen after construction, as in the original class.
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "fl", fl)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "int_bits", int_bits)
        object.__setattr__(self, "wl", wl)
        object.__setattr__(self, "eps", eps)
        object.__setattr__(self, "tie", tie)
        object.__setattr__(self, "reward", reward)
        object.__setattr__(self, "label", label)
        self.__post_init__()

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown rounding mode {self.mode!r}")
        if self.tie not in ("first", "random"):
            raise ValueError("tie must be 'first' or 'random'")
        if self.reward not in ("env", "ones"):
            raise ValueError("reward must be 'env' or 'ones'")

    @property
    def is_fixed(self):
        return self.fl is not None

    @property
    def fmt(self):
        if self.fl is None:
            raise ValueError("a floating-point cell has no fixed-point format")
        wl = self.wl if self.wl is not None else self.fl + self.int_bits + 1
        return QFormat(wl, self.fl)

    def alpha_q(self, cb=DEFAULT_COEF_BITS):
        return coefficient(self.alpha, cb)

    def gamma_q(self, cb=DEFAULT_COEF_BITS):
        return coefficient(self.gamma, cb)

    @property
    def name(self):
        if self.label:
            return self.label
        return "float64" if self.fl is None else f"{self.fl} frac bits, {self.mode}"
