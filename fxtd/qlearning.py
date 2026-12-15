"""Tabular Q-learning in floating point and in bit-exact fixed point.

Same structure as :mod:`fxtd.td0`: a scalar reference (:func:`qlearning_scalar`) and a batch
engine (:func:`qlearning_batch`) that read the same random-number rows and therefore produce
identical tables.

Protocol (the one used in the Nov 13 quick check, which follows the HW3 rule): every training
episode starts in a state drawn uniformly from ``start_states``; behaviour is epsilon-greedy,
the exploration mass being spread over all actions (Lecture 2, slide 7); an episode ends at a
terminal state or after ``max_steps`` steps; the target is ``r`` on a terminal transition and
``r + gamma * max_a Q(s', a)`` otherwise.

Ties of the greedy action are broken at the first index (``tie='first'``, NumPy argmax) or
uniformly at random (``tie='random'``).

Random-number columns of a step: 0 start state, 1 exploration coin, 2 exploratory action,
3 tie-break, 4 outcome, 5 stochastic rounding.
"""
from __future__ import annotations

import numpy as np

from .config import Cell
from .fixedpoint import (DEFAULT_COEF_BITS, MODE_CODE, check_int64_headroom, round_shift, round_shift_array,
                         saturate, td_product, uniform_to_int, uniform_to_int_array)
from .mdp import TabularMDP, greedy_policy, success_probability, tied_states
from .streams import StreamBank, UniformStream
from .td0 import _reward_int

WIDTH = 6
U_START, U_EPS, U_ACTION, U_TIE, U_OUTCOME, U_ROUND = range(WIDTH)


# --------------------------------------------------------------------------------------
# Scalar reference
# --------------------------------------------------------------------------------------
def _greedy_scalar(q_row, tie: str, u_tie: float) -> int:
    best = max(q_row)
    idx = [i for i, q in enumerate(q_row) if q == best]
    if tie == "first" or len(idx) == 1:
        return idx[0]
    return idx[int(u_tie * len(idx))]


def qlearning_scalar(mdp: TabularMDP, cell: Cell, seed: int, n_episodes: int, *, start_states=None,
                     max_steps: int = 100, cb: int = DEFAULT_COEF_BITS, hook=None) -> dict:
    """One run of Q-learning.  ``hook(t, s, a, r, s2, terminal, Q)`` is called after every update."""
    starts = mdp.start_states if start_states is None else np.asarray(start_states)
    stream = UniformStream(seed, WIDTH)
    nS, nA = mdp.n_states, mdp.n_actions
    fixed = cell.is_fixed
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    if fixed:
        fmt = cell.fmt
        rew = _reward_int(mdp, fmt.fl)
        Q = [[0] * nA for _ in range(nS)]
        scale = float(1 << fmt.fl)
    else:
        alpha, gamma = alpha_q / float(1 << cb), gamma_q / float(1 << cb)
        Q = [[0.0] * nA for _ in range(nS)]
        scale = 1.0
    saturations = 0
    err_sum = 0                                       # rounding errors, in units of 2**-(2 cb) LSB
    t = 0
    for _ in range(n_episodes):
        s = None
        for _step in range(max_steps):
            u = stream.row(t)
            if s is None:
                s = int(starts[int(u[U_START] * len(starts))])
            if u[U_EPS] < cell.eps:
                a = int(u[U_ACTION] * nA)
            else:
                a = _greedy_scalar(Q[s], cell.tie, u[U_TIE])
            k = mdp.sample_outcome(s, a, u[U_OUTCOME])
            s2 = int(mdp.next_state[s, a, k])
            term = bool(mdp.terminal[s2])
            if fixed:
                r = int(rew[s, a, k])
                best_next = 0 if term else max(Q[s2])
                p = td_product(Q[s][a], r, best_next, alpha_q, gamma_q, cb)
                inc = round_shift(p, 2 * cb, cell.mode, uniform_to_int(u[U_ROUND], 2 * cb))
                err_sum += p - (inc << (2 * cb))
                new = saturate(Q[s][a] + inc, fmt.wl)
                saturations += new != Q[s][a] + inc
            else:
                r = float(mdp.reward[s, a, k])
                best_next = 0.0 if term else max(Q[s2])
                new = Q[s][a] + alpha * (r + gamma * best_next - Q[s][a])
            Q[s][a] = new
            if hook is not None:
                hook(t, s, a, r, s2, term, Q)
            t += 1
            s = s2
            if term:
                break
    return {"q_final": np.asarray(Q, dtype=np.float64) / scale, "raw_final": [row[:] for row in Q],
            "saturations": int(saturations), "steps": t, "err_sum": int(err_sum),
            "mean_error_lsb": err_sum / float(1 << (2 * cb)) / max(t, 1)}


# --------------------------------------------------------------------------------------
# Batch engine
# --------------------------------------------------------------------------------------
def qlearning_batch(mdp: TabularMDP, cells, seeds, n_episodes: int, *, start_states=None, max_steps: int = 100,
                    cb: int = DEFAULT_COEF_BITS, progress=None) -> dict:
    """Q-learning for every (cell, seed) pair.  All cells fixed-point, or all floating-point.

    Returns arrays indexed [cell, seed, ...]; action values are in real units.
    """
    cells = list(cells)
    seeds = [int(s) for s in seeds]
    fixed = cells[0].is_fixed
    if any(c.is_fixed != fixed for c in cells):
        raise ValueError("mix of fixed-point and floating-point cells; call qlearning_batch once per kind")
    C, S, nS, nA = len(cells), len(seeds), mdp.n_states, mdp.n_actions
    R = C * S                                               # replicates, cell-major
    starts = mdp.start_states if start_states is None else np.asarray(start_states)
    out_thr, nxt, terminal = mdp.cum_thresholds, mdp.next_state, mdp.terminal
    seed_of = np.tile(np.arange(S), C)
    cell_of = np.repeat(np.arange(C), S)
    ar = np.arange(R)

    eps = np.array([c.eps for c in cells])[cell_of]
    tie_random = np.array([c.tie == "random" for c in cells])[cell_of]
    any_random = bool(tie_random.any())
    alpha_q = np.array([c.alpha_q(cb) for c in cells], dtype=np.int64)[cell_of]
    gamma_q = np.array([c.gamma_q(cb) for c in cells], dtype=np.int64)[cell_of]
    if fixed:
        for c in cells:
            check_int64_headroom(c.fmt.wl, cb)
        fl = np.array([c.fmt.fl for c in cells], dtype=np.int64)
        lo = np.array([c.fmt.min_int for c in cells], dtype=np.int64)[cell_of]
        hi = np.array([c.fmt.max_int for c in cells], dtype=np.int64)[cell_of]
        code = np.array([MODE_CODE[c.mode] for c in cells])[cell_of]
        rew = np.stack([_reward_int(mdp, c.fmt.fl) for c in cells])            # [C, nS, nA, K]
        Q = np.zeros((R, nS, nA), dtype=np.int64)
        scale = (2.0 ** fl)[cell_of][:, None, None]
    else:
        alpha = alpha_q / float(1 << cb)
        gamma = gamma_q / float(1 << cb)
        Q = np.zeros((R, nS, nA))
        scale = 1.0

    bank = StreamBank(seeds, WIDTH)
    state = np.zeros(R, dtype=np.int64)
    need_start = np.ones(R, dtype=bool)
    ep_steps = np.zeros(R, dtype=np.int64)
    ep_done = np.zeros(R, dtype=np.int64)
    steps = np.zeros(R, dtype=np.int64)
    saturations = np.zeros(R, dtype=np.int64)
    err_sum = np.zeros(R, dtype=np.int64)
    t = 0
    while True:
        active = ep_done < n_episodes
        if not active.any():
            break
        u = bank.rows(t)[seed_of]                           # [R, WIDTH]
        s = np.where(need_start, starts[(u[:, U_START] * len(starts)).astype(np.int64)], state)
        ep_steps = np.where(need_start, 0, ep_steps)
        qs = Q[ar, s]                                       # [R, nA]
        greedy = qs.argmax(1)
        if any_random:
            is_max = qs == qs.max(1, keepdims=True)
            pick = (u[:, U_TIE] * is_max.sum(1)).astype(np.int64) + 1
            chosen = ((np.cumsum(is_max, axis=1) == pick[:, None]) & is_max).argmax(1)
            greedy = np.where(tie_random, chosen, greedy)
        a = np.where(u[:, U_EPS] < eps, (u[:, U_ACTION] * nA).astype(np.int64), greedy)
        k = (u[:, U_OUTCOME, None] >= out_thr[s, a]).sum(1)
        s2 = nxt[s, a, k]
        term = terminal[s2]
        q_sa = qs[ar, a]
        best_next = np.where(term, 0, Q[ar, s2].max(1))
        if fixed:
            r = rew[cell_of, s, a, k]
            p = alpha_q * ((r << cb) + gamma_q * best_next - (q_sa << cb))
            inc = round_shift_array(p, 2 * cb, code, uniform_to_int_array(u[:, U_ROUND], 2 * cb))
            err_sum += np.where(active, p - (inc << (2 * cb)), 0)
            raw = q_sa + inc
            new = np.clip(raw, lo, hi)
            saturations += (new != raw) & active
        else:
            r = mdp.reward[s, a, k]
            new = q_sa + alpha * (r + gamma * best_next - q_sa)
        Q[ar, s, a] = np.where(active, new, q_sa)
        ep_steps = ep_steps + 1
        steps += active
        end = (term | (ep_steps >= max_steps)) & active
        ep_done = ep_done + end
        need_start = end | ~active
        state = s2
        t += 1
        if progress is not None and t % 50_000 == 0:
            progress(t, int(active.sum()))
    shape = (C, S)
    return {"q_final": (Q / scale).reshape(shape + (nS, nA)), "raw_final": Q.reshape(shape + (nS, nA)),
            "saturations": saturations.reshape(shape), "steps": steps.reshape(shape),
            "err_sum": err_sum.reshape(shape),
            "mean_error_lsb": (err_sum / float(1 << (2 * cb)) / np.maximum(steps, 1)).reshape(shape)}


# --------------------------------------------------------------------------------------
# Evaluation of the learned greedy policy (exact, no sampling)
# --------------------------------------------------------------------------------------
def evaluate_greedy(mdp: TabularMDP, q: np.ndarray, tie: str, start: int = 0, horizon: int = 100) -> dict:
    """Exact success probability of the greedy policy for ``q`` [..., nS, nA].

    The greedy policy breaks ties with the given rule (``'random'``: uniformly at every visit).
    ``success`` is the probability of entering a goal state within ``horizon`` steps from
    ``start``; ``tied`` is the number of non-terminal states with a tied greedy action.
    """
    pol = greedy_policy(q, tie)
    return {"success": success_probability(mdp, pol, start, horizon), "tied": tied_states(q, mdp)}
