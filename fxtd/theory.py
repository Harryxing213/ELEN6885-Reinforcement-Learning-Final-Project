"""Predictions of the finite-wordlength theory (see docs/theory_notes.pdf).

Notation: ``lsb = 2**-fl`` is the grid step, ``e = x - round(x)`` the rounding error of an
increment ``x = alpha * delta``.  Fixed-point TD(0) is exactly floating-point TD(0) with the
reward ``r - e / alpha`` (Lemma 1), so everything below follows from the range and the mean
of ``e``.
"""
from __future__ import annotations

import math

import numpy as np

from .config import Cell
from .fixedpoint import (DEFAULT_COEF_BITS, NEAREST, NEAREST_EVEN, STOCHASTIC, TOWARD_ZERO, TRUNCATE, td_increment)
from .mdp import (TabularMDP, evaluate_policy, expected_steps, greedy_policy, q_from_v, success_probability,
                  value_iteration)

# Range of the rounding error e = x - round(x), in LSBs (closed or open ends are ignored).
ERROR_RANGE = {
    TRUNCATE: (0.0, 1.0),
    NEAREST: (-0.5, 0.5),
    NEAREST_EVEN: (-0.5, 0.5),
    STOCHASTIC: (-1.0, 1.0),
    TOWARD_ZERO: (-1.0, 1.0),
}
# Mean of e in LSBs when the dropped bits are uniformly distributed (None: depends on the sign of x).
MEAN_ERROR = {TRUNCATE: 0.5, NEAREST: 0.0, NEAREST_EVEN: 0.0, STOCHASTIC: 0.0, TOWARD_ZERO: None}


def reward_shift(mode: str, lsb: float, alpha: float, mean_error: float | None = None) -> float:
    """Equivalent constant reward shift ``-E[e] / alpha`` of a rounding mode (Proposition 3)."""
    m = MEAN_ERROR[mode] if mean_error is None else mean_error
    if m is None:
        raise ValueError(f"the mean rounding error of {mode!r} depends on the sign of the increment")
    return -m * lsb / alpha


def mean_error_grid(alpha_q: int, cb: int = DEFAULT_COEF_BITS) -> float:
    """Mean truncation error in LSBs when delta is a uniformly spread multiple of the LSB.

    With gamma = 1 the TD error lies on the value grid, ``delta = j * lsb``, and the dropped
    part of ``alpha * delta`` is the fractional part of ``j * alpha_q / 2**cb``.  If ``j`` is
    spread uniformly over the residues, that fraction is uniform on multiples of ``1 / b``
    where ``alpha = a / b`` in lowest terms, so its mean is ``(1 - 1/b) / 2``.
    For ``alpha = 2**-k`` this gives ``(1 - alpha) / 2``.
    """
    b = (1 << cb) // math.gcd(alpha_q, 1 << cb)
    return 0.5 * (1.0 - 1.0 / b)


def sandwich(v_float: np.ndarray, m: np.ndarray, mode: str, lsb: float, alpha: float):
    """Theorem 1: bounds on the fixed-point table given the float table and the step-count table."""
    lo, hi = ERROR_RANGE[mode]
    return v_float - hi * lsb / alpha * m, v_float - lo * lsb / alpha * m


def predicted_bias(mdp: TabularMDP, policy: np.ndarray, gamma: float, mode: str, lsb: float, alpha: float,
                   mean_error: float | None = None) -> np.ndarray:
    """Mean bias of the fixed-point table relative to the float table: shift times N_gamma(s)."""
    return reward_shift(mode, lsb, alpha, mean_error) * expected_steps(mdp, policy, gamma)


# --------------------------------------------------------------------------------------
# Dead zone
# --------------------------------------------------------------------------------------
def is_frozen(mdp: TabularMDP, policy: np.ndarray, v_int, cell: Cell, cb: int = DEFAULT_COEF_BITS) -> bool:
    """True if no transition that the policy can generate changes the table (deterministic modes)."""
    if cell.mode == STOCHASTIC:
        raise ValueError("a stochastically rounded table is frozen only if every TD error is zero")
    fmt = cell.fmt
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    for s, a, s2, r in mdp.support():
        if policy[s, a] <= 0:
            continue
        r_int = int(round(r * (1 << fmt.fl)))
        v2 = 0 if mdp.terminal[s2] else int(v_int[s2])
        if td_increment(int(v_int[s]), r_int, v2, alpha_q, gamma_q, cb, cell.mode) != 0:
            return False
    return True


def stall_threshold(mdp: TabularMDP, policy: np.ndarray, gamma: float, mode: str = NEAREST) -> float:
    """Smallest dead-zone width for which a frozen table exists (real-valued tables).

    ``nearest``:  delta* = min_V max |r + gamma V(s') - V(s)| over the transitions the policy can
    generate.  A frozen table exists iff ``lsb / (2 alpha) > delta*``.
    ``truncate``: delta+ = min_V max (r + gamma V(s') - V(s)) subject to every TD error >= 0.
    A frozen table exists iff ``lsb / alpha > delta+``.
    Solved as a linear program (needs SciPy).
    """
    from scipy.optimize import linprog

    live = list(mdp.nonterminal_states)
    col = {s: i for i, s in enumerate(live)}
    n = len(live)
    A, b = [], []
    for s, a, s2, r in mdp.support():
        if policy[s, a] <= 0:
            continue
        row = np.zeros(n + 1)                      # delta = r + gamma V(s2) - V(s) = r + row[:n] @ V
        row[col[s]] -= 1.0
        if not mdp.terminal[s2]:
            row[col[s2]] += gamma
        up = row.copy(); up[n] = -1.0              # delta - t <= 0
        A.append(up); b.append(-r)
        dn = -row
        if mode in (NEAREST, NEAREST_EVEN):
            dn[n] = -1.0                           # -delta - t <= 0
        elif mode != TRUNCATE:
            raise ValueError("stall_threshold supports 'nearest' and 'truncate'")
        A.append(dn); b.append(r)                  # truncate: -delta <= 0
    c = np.zeros(n + 1); c[n] = 1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(None, None)] * n + [(0, None)], method="highs")
    return float(res.fun) if res.status == 0 else math.inf


def max_stalling_fl(threshold: float, alpha: float, mode: str = NEAREST) -> int | None:
    """Largest number of fractional bits at which a frozen table can exist (None: every fl).

    ``nearest``: lsb > 2 alpha delta*;  ``truncate``: lsb > alpha delta+.  Real-valued tables;
    the grid can only make freezing harder.
    """
    x = (2.0 if mode in (NEAREST, NEAREST_EVEN) else 1.0) * alpha * threshold
    if x <= 0:
        return None
    fl = math.floor(-math.log2(x))
    if 2.0 ** -fl <= x:                            # strict inequality lsb > x
        fl -= 1
    return fl


# --------------------------------------------------------------------------------------
# Control: truncation as a per-step penalty
# --------------------------------------------------------------------------------------
def shifted_optimum(mdp: TabularMDP, gamma: float, shift: float):
    """Optimal action values of the MDP whose rewards are all shifted by ``shift``."""
    q, v, _ = value_iteration(mdp.with_reward_shift(shift), gamma)
    return q, v


def shifted_success(mdp: TabularMDP, gamma: float, shift: float, start: int = 0, horizon: int | None = 100,
                    tie: str = "random", decimals: int = 9) -> float:
    """Success probability, in the original task, of the policy that is optimal under the shift."""
    q, _ = shifted_optimum(mdp, gamma, shift)
    pol = greedy_policy(np.round(q, decimals), tie)
    return float(success_probability(mdp, pol, start, horizon))


def critical_shift(mdp: TabularMDP, gamma: float, c_max: float = 10.0, tol: float = 1e-9) -> float:
    """Largest per-step penalty c for which an optimal policy of the original MDP stays optimal.

    The set of penalties under which a fixed policy is optimal is an interval that contains 0,
    because each v_pi(s) is linear in c, so bisection applies.
    """
    q0, _, _ = value_iteration(mdp, gamma)
    pol = greedy_policy(np.round(q0, 9), "first")

    def still_optimal(c: float) -> bool:
        shifted = mdp.with_reward_shift(-c)
        v = evaluate_policy(shifted, pol, gamma)
        q = q_from_v(shifted, v, gamma)
        return bool(np.all(q[~mdp.terminal].max(-1) - v[~mdp.terminal] <= 1e-10))

    if still_optimal(c_max):
        return c_max
    lo, hi = 0.0, c_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if still_optimal(mid) else (lo, mid)
    return lo


def worst_case_fl(mdp: TabularMDP, gamma: float, alpha: float) -> dict:
    """Sufficient word length from the worst-case band (Proposition 4).

    Every rounding mode keeps Q within a band of width ``(lsb / alpha) * N_max`` around the
    exact fixed point, so the greedy action is preserved wherever the action gap exceeds that
    width.  Returns the smallest positive action gap, N_max = 1 / (1 - gamma) and the implied
    number of fractional bits.
    """
    q, _, _ = value_iteration(mdp, gamma)
    live = ~mdp.terminal
    top2 = np.sort(q[live], axis=-1)[:, -2:]
    gaps = top2[:, 1] - top2[:, 0]
    gap = float(gaps[gaps > 1e-12].min())
    n_max = 1.0 / (1.0 - gamma) if gamma < 1 else math.inf
    fl = math.inf if math.isinf(n_max) else math.floor(math.log2(n_max / (alpha * gap))) + 1
    return {"min_gap": gap, "n_max": n_max, "fl": fl}
