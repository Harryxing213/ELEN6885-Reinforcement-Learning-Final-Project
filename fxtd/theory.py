from __future__ import annotations

import math

import numpy as np

from .config import Cell
from .fixedpoint import (
    DEFAULT_COEF_BITS,
    NEAREST,
    NEAREST_EVEN,
    STOCHASTIC,
    TOWARD_ZERO,
    TRUNCATE,
    td_increment,
)
from .mdp import (
    TabularMDP,
    evaluate_policy,
    expected_steps,
    greedy_policy,
    q_from_v,
    success_probability,
    value_iteration,
)

# Range of the rounding error e = x - round(x), in LSBs.
ERROR_RANGE = {
    TRUNCATE: (0.0, 1.0),
    NEAREST: (-0.5, 0.5),
    NEAREST_EVEN: (-0.5, 0.5),
    STOCHASTIC: (-1.0, 1.0),
    TOWARD_ZERO: (-1.0, 1.0),
}
# Mean of e in LSBs when the dropped bits are uniformly distributed (None: depends on the sign of x).
MEAN_ERROR = {TRUNCATE: 0.5, NEAREST: 0.0, NEAREST_EVEN: 0.0, STOCHASTIC: 0.0, TOWARD_ZERO: None}


def reward_shift(mode, lsb, alpha, mean_error=None):
    mean_rounding_error = MEAN_ERROR[mode] if mean_error is None else mean_error
    if mean_rounding_error is None:
        raise ValueError(
            f"the mean rounding error of {mode!r} depends on the sign of the increment"
        )
    return -mean_rounding_error * lsb / alpha


def mean_error_grid(alpha_q, cb=DEFAULT_COEF_BITS):
    denominator = (1 << cb) // math.gcd(alpha_q, 1 << cb)
    return 0.5 * (1.0 - 1.0 / denominator)


def sandwich(v_float, m, mode, lsb, alpha):
    lower_error, upper_error = ERROR_RANGE[mode]
    return v_float - upper_error * lsb / alpha * m, v_float - lower_error * lsb / alpha * m


def predicted_bias(mdp,policy,gamma,mode,lsb,alpha,mean_error=None,):
    return reward_shift(mode, lsb, alpha, mean_error) * expected_steps(mdp, policy, gamma)


def is_frozen(mdp, policy, v_int, cell, cb=DEFAULT_COEF_BITS):
    if cell.mode == STOCHASTIC:
        raise ValueError("a stochastically rounded table is frozen only if every TD error is zero")
    value_format = cell.fmt
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    for state, action, next_state, reward in mdp.support():
        if policy[state, action] <= 0:
            continue
        reward_int = int(round(reward * (1 << value_format.fl)))
        next_value = 0 if mdp.terminal[next_state] else int(v_int[next_state])
        if (
            td_increment(int(v_int[state]), reward_int, next_value, alpha_q, gamma_q, cb, cell.mode)
            != 0
        ):
            return False
    return True


def stall_threshold(mdp, policy, gamma, mode=NEAREST):
    from scipy.optimize import linprog

    nonterminal_states = list(mdp.nonterminal_states)
    state_columns = {state: index for index, state in enumerate(nonterminal_states)}
    num_states = len(nonterminal_states)
    constraint_rows = []
    constraint_limits = []
    for state, action, next_state, reward in mdp.support():
        if policy[state, action] <= 0:
            continue
        row = np.zeros(num_states + 1)  # delta = r + gamma V(s2) - V(s) = r + row[:n] @ V
        row[state_columns[state]] -= 1.0
        if not mdp.terminal[next_state]:
            row[state_columns[next_state]] += gamma
        upper_bound = row.copy()
        upper_bound[num_states] = -1.0  # delta - t <= 0
        constraint_rows.append(upper_bound)
        constraint_limits.append(-reward)
        lower_bound = -row
        if mode in (NEAREST, NEAREST_EVEN):
            lower_bound[num_states] = -1.0  # -delta - t <= 0
        elif mode != TRUNCATE:
            raise ValueError("stall_threshold supports 'nearest' and 'truncate'")
        constraint_rows.append(lower_bound)
        constraint_limits.append(reward)  # truncate: -delta <= 0
    objective = np.zeros(num_states + 1)
    objective[num_states] = 1.0
    result = linprog(
        objective,
        A_ub=np.array(constraint_rows),
        b_ub=np.array(constraint_limits),
        bounds=[(None, None)] * num_states + [(0, None)],
        method="highs",
    )
    return float(result.fun) if result.status == 0 else math.inf


def max_stalling_fl(threshold, alpha, mode=NEAREST):
    threshold_scale = (2.0 if mode in (NEAREST, NEAREST_EVEN) else 1.0) * alpha * threshold
    if threshold_scale <= 0:
        return None
    frac_bits = math.floor(-math.log2(threshold_scale))
    if 2.0**-frac_bits <= threshold_scale:  # strict inequality lsb > x
        frac_bits -= 1
    return frac_bits

def shifted_optimum(mdp, gamma, shift):
    action_values, state_values, _ = value_iteration(mdp.with_reward_shift(shift), gamma)
    return action_values, state_values


def shifted_success(
    mdp,
    gamma,
    shift,
    start=0,
    horizon=100,
    tie="random",
    decimals=9,
):
    action_values, _ = shifted_optimum(mdp, gamma, shift)
    policy = greedy_policy(np.round(action_values, decimals), tie)
    return float(success_probability(mdp, policy, start, horizon))


def critical_shift(mdp, gamma, c_max=10.0, tol=1e-9):
    q0, _, _ = value_iteration(mdp, gamma)
    pol = greedy_policy(np.round(q0, 9), "first")

    def still_optimal(c):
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


def worst_case_fl(mdp, gamma, alpha):
    q, _, _ = value_iteration(mdp, gamma)
    live = ~mdp.terminal
    top2 = np.sort(q[live], axis=-1)[:, -2:]
    gaps = top2[:, 1] - top2[:, 0]
    gap = float(gaps[gaps > 1e-12].min())
    n_max = 1.0 / (1.0 - gamma) if gamma < 1 else math.inf
    fl = math.inf if math.isinf(n_max) else math.floor(math.log2(n_max / (alpha * gap))) + 1
    return {"min_gap": gap, "n_max": n_max, "fl": fl}
