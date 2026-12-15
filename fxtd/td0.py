"""TD(0) prediction in floating point and in bit-exact fixed point.

Two implementations of the same algorithm:

* :func:`td0_scalar` -- a plain Python loop over one run (Python integers).  It is the
  reference: short, slow, easy to audit, and it accepts a per-step hook.
* :func:`td0_batch`  -- NumPy ``int64`` / ``float64`` arrays over many cells and seeds at once.

Both read the same random-number rows (see :mod:`fxtd.streams`), so their value tables are
identical bit for bit; ``tests/test_td0.py`` checks it.

Random-number columns of a step: 0 start state, 1 action, 2 outcome, 3 stochastic rounding.
"""
from __future__ import annotations

import numpy as np

from .config import Cell
from .fixedpoint import (DEFAULT_COEF_BITS, MODE_CODE, check_int64_headroom, round_shift, round_shift_array,
                         saturate, td_product, uniform_to_int, uniform_to_int_array)
from .mdp import TabularMDP
from .streams import StreamBank, UniformStream

WIDTH = 4
U_START, U_ACTION, U_OUTCOME, U_ROUND = range(WIDTH)


def _policy_thresholds(policy: np.ndarray) -> np.ndarray:
    c = np.cumsum(policy, axis=-1)[..., :-1]
    total = policy.sum(-1, keepdims=True)
    return np.where(c >= total - 1e-12, 1.0, c)


def _reward_int(mdp: TabularMDP, fl: int) -> np.ndarray:
    """Rewards on the value grid.

    They must be exactly representable, unless the environment declares real-valued rewards with
    ``info['reward_rounding'] = 'nearest'``; the reward word then has the same ``fl`` fractional
    bits as the value word and each reward is rounded to the nearest grid point (half to even).
    """
    scaled = mdp.reward * float(1 << fl)
    r = np.rint(scaled).astype(np.int64)
    if mdp.info.get("reward_rounding") == "nearest":
        return r
    if not np.array_equal(r.astype(np.float64), scaled):
        raise ValueError(f"rewards are not representable with {fl} fractional bits")
    return r


# --------------------------------------------------------------------------------------
# Scalar reference
# --------------------------------------------------------------------------------------
def td0_scalar(mdp: TabularMDP, policy: np.ndarray, cell: Cell, seed: int, n_episodes: int, *, v0: float = 0.0,
               start_states=None, max_steps: int | None = None, tail_episodes: int = 0,
               cb: int = DEFAULT_COEF_BITS, hook=None) -> dict:
    """One run of TD(0).  Returns real-valued results (tables are divided by 2**fl).

    ``hook(t, s, r, s2, terminal, V)`` is called after every update with the raw table
    (a list of Python ints in LSBs for a fixed cell, of floats for a float cell).
    """
    starts = mdp.start_states if start_states is None else np.asarray(start_states)
    pol_thr = _policy_thresholds(policy)
    stream = UniformStream(seed, WIDTH)
    nS = mdp.n_states
    fixed = cell.is_fixed
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    if fixed:
        fmt = cell.fmt
        rew = _reward_int(mdp, fmt.fl)
        V = [0 if mdp.terminal[s] else fmt.from_real(v0) for s in range(nS)]
        one = 1 << fmt.fl
        scale = float(one)
    else:
        alpha, gamma = alpha_q / float(1 << cb), gamma_q / float(1 << cb)
        V = [0.0 if mdp.terminal[s] else float(v0) for s in range(nS)]
        scale = 1.0
    tail_sum = np.zeros(nS)
    n_changes = tail_changes = saturations = 0
    err_sum = tail_err_sum = tail_steps = 0          # rounding errors, in units of 2**-(2 cb) LSB
    last_change_episode = 0
    t = 0
    for ep in range(n_episodes):
        in_tail = ep >= n_episodes - tail_episodes
        steps = 0
        s = None
        while True:
            u = stream.row(t)
            if s is None:
                s = int(starts[int(u[U_START] * len(starts))])
            a = int(np.sum(u[U_ACTION] >= pol_thr[s]))
            k = mdp.sample_outcome(s, a, u[U_OUTCOME])
            s2 = int(mdp.next_state[s, a, k])
            term = bool(mdp.terminal[s2])
            v2 = 0 if term else V[s2]
            if fixed:
                r = one if cell.reward == "ones" else int(rew[s, a, k])
                p = td_product(V[s], r, v2, alpha_q, gamma_q, cb)
                inc = round_shift(p, 2 * cb, cell.mode, uniform_to_int(u[U_ROUND], 2 * cb))
                err_sum += p - (inc << (2 * cb))
                if in_tail:
                    tail_err_sum += p - (inc << (2 * cb))
                new = saturate(V[s] + inc, fmt.wl)
                saturations += new != V[s] + inc
            else:
                r = 1.0 if cell.reward == "ones" else float(mdp.reward[s, a, k])
                new = V[s] + alpha * (r + gamma * v2 - V[s])
            if new != V[s]:
                n_changes += 1
                tail_changes += in_tail
                last_change_episode = ep + 1
            V[s] = new
            if hook is not None:
                hook(t, s, r, s2, term, V)
            t += 1
            steps += 1
            tail_steps += in_tail
            s = s2
            if term or (max_steps is not None and steps >= max_steps):
                break
        if in_tail:
            tail_sum += np.asarray(V, dtype=np.float64)
    return {
        "v_final": np.asarray(V, dtype=np.float64) / scale,
        "v_tail_mean": tail_sum / scale / max(tail_episodes, 1),
        "raw_final": list(V),
        "n_changes": n_changes,
        "tail_changes": int(tail_changes),
        "last_change_episode": last_change_episode,
        "saturations": int(saturations),
        "steps": t,
        "tail_steps": int(tail_steps),
        "err_sum": int(err_sum),
        "tail_err_sum": int(tail_err_sum),
        "mean_error_lsb": err_sum / float(1 << (2 * cb)) / max(t, 1),
        "tail_mean_error_lsb": tail_err_sum / float(1 << (2 * cb)) / max(tail_steps, 1),
    }


# --------------------------------------------------------------------------------------
# Batch engine
# --------------------------------------------------------------------------------------
def td0_batch(mdp: TabularMDP, policy: np.ndarray, cells, seeds, n_episodes: int, *, v0: float = 0.0,
              start_states=None, max_steps: int | None = None, tail_episodes: int = 0,
              cb: int = DEFAULT_COEF_BITS) -> dict:
    """TD(0) for every (cell, seed) pair.  All cells must be fixed-point, or all floating-point.

    ``v0`` is the initial value of the non-terminal states: a number, or an array that broadcasts to
    [cell, seed, state] (to continue from the tables of an earlier run; for a fixed-point cell every
    entry must lie on that cell's grid).

    Returns arrays indexed [cell, seed, ...]; value tables are in real units.
    """
    cells = list(cells)
    seeds = [int(s) for s in seeds]
    fixed = cells[0].is_fixed
    if any(c.is_fixed != fixed for c in cells):
        raise ValueError("mix of fixed-point and floating-point cells; call td0_batch once per kind")
    C, S, nS = len(cells), len(seeds), mdp.n_states
    starts = mdp.start_states if start_states is None else np.asarray(start_states)
    pol_thr = _policy_thresholds(policy)
    out_thr, nxt, terminal = mdp.cum_thresholds, mdp.next_state, mdp.terminal
    arS = np.arange(S)
    live = ~terminal

    alpha_q = np.array([c.alpha_q(cb) for c in cells], dtype=np.int64)[:, None]
    gamma_q = np.array([c.gamma_q(cb) for c in cells], dtype=np.int64)[:, None]
    ones = np.array([c.reward == "ones" for c in cells])[:, None]
    if fixed:
        fl = np.array([c.fmt.fl for c in cells], dtype=np.int64)
        for c in cells:
            check_int64_headroom(c.fmt.wl, cb)
        lo = np.array([c.fmt.min_int for c in cells], dtype=np.int64)[:, None]
        hi = np.array([c.fmt.max_int for c in cells], dtype=np.int64)[:, None]
        code = np.array([MODE_CODE[c.mode] for c in cells])[:, None]
        rew = np.stack([_reward_int(mdp, c.fmt.fl) for c in cells])            # [C, nS, nA, K]
        one = (np.int64(1) << fl)[:, None]
        V = np.zeros((C, S, nS), dtype=np.int64)
        if np.ndim(v0) == 0:
            for i, c in enumerate(cells):
                V[i][:, live] = c.fmt.from_real(v0)
        else:
            scaled = np.broadcast_to(np.asarray(v0, dtype=np.float64), (C, S, nS)) * (2.0 ** fl)[:, None, None]
            ints = np.rint(scaled).astype(np.int64)
            if not np.array_equal(ints[:, :, live].astype(np.float64), scaled[:, :, live]):
                raise ValueError("initial table is not on the grid of its cell")
            if (ints < lo[:, :, None]).any() or (ints > hi[:, :, None]).any():
                raise ValueError("initial table is outside the range of its cell")
            V[:, :, live] = ints[:, :, live]
        scale = (2.0 ** fl)[:, None, None]
    else:
        alpha = alpha_q / float(1 << cb)
        gamma = gamma_q / float(1 << cb)
        V = np.zeros((C, S, nS))
        V[:, :, live] = float(v0) if np.ndim(v0) == 0 else np.broadcast_to(np.asarray(v0, dtype=np.float64), (C, S, nS))[:, :, live]
        scale = 1.0

    bank = StreamBank(seeds, WIDTH)
    state = np.zeros(S, dtype=np.int64)
    need_start = np.ones(S, dtype=bool)
    ep_steps = np.zeros(S, dtype=np.int64)
    ep_done = np.zeros(S, dtype=np.int64)
    steps = np.zeros(S, dtype=np.int64)
    tail_sum = np.zeros((C, S, nS))
    n_changes = np.zeros((C, S), dtype=np.int64)
    tail_changes = np.zeros((C, S), dtype=np.int64)
    last_change_episode = np.zeros((C, S), dtype=np.int64)
    saturations = np.zeros((C, S), dtype=np.int64)
    err_sum = np.zeros((C, S), dtype=np.int64)
    tail_err_sum = np.zeros((C, S), dtype=np.int64)
    tail_steps = np.zeros(S, dtype=np.int64)
    cap = np.iinfo(np.int64).max if max_steps is None else max_steps
    t = 0
    while True:
        active = ep_done < n_episodes
        if not active.any():
            break
        u = bank.rows(t)
        s = np.where(need_start, starts[(u[:, U_START] * len(starts)).astype(np.int64)], state)
        ep_steps = np.where(need_start, 0, ep_steps)
        a = (u[:, U_ACTION, None] >= pol_thr[s]).sum(1)
        k = (u[:, U_OUTCOME, None] >= out_thr[s, a]).sum(1)
        s2 = nxt[s, a, k]
        term = terminal[s2]
        v_s = V[:, arS, s]
        v_2 = np.where(term, 0, V[:, arS, s2])
        if fixed:
            r = np.where(ones, one, rew[:, s, a, k])
            p = alpha_q * ((r << cb) + gamma_q * v_2 - (v_s << cb))
            inc = round_shift_array(p, 2 * cb, code, uniform_to_int_array(u[:, U_ROUND], 2 * cb)[None, :])
            raw = v_s + inc
            new = np.clip(raw, lo, hi)
            saturations += (new != raw) & active
        else:
            r = np.where(ones, 1.0, mdp.reward[s, a, k][None, :])
            new = v_s + alpha * (r + gamma * v_2 - v_s)
        changed = (new != v_s) & active
        in_tail_ep = (ep_done >= n_episodes - tail_episodes) & active
        if fixed:
            err = np.where(active, p - (inc << (2 * cb)), 0)
            err_sum += err
            tail_err_sum += np.where(in_tail_ep, err, 0)
        tail_steps += in_tail_ep
        n_changes += changed
        tail_changes += changed & in_tail_ep
        last_change_episode = np.where(changed, ep_done + 1, last_change_episode)
        V[:, arS, s] = np.where(active, new, v_s)
        ep_steps = ep_steps + 1
        steps += active
        end = (term | (ep_steps >= cap)) & active
        if tail_episodes:
            add = end & in_tail_ep
            if add.any():
                tail_sum[:, add] += V[:, add]
        ep_done = ep_done + end
        need_start = end | ~active
        state = s2
        t += 1
    return {
        "v_final": V / scale,
        "v_tail_mean": tail_sum / scale / max(tail_episodes, 1),
        "raw_final": V,
        "n_changes": n_changes,
        "tail_changes": tail_changes,
        "last_change_episode": last_change_episode,
        "saturations": saturations,
        "steps": steps,
        "tail_steps": tail_steps,
        "err_sum": err_sum,
        "tail_err_sum": tail_err_sum,
        "mean_error_lsb": err_sum / float(1 << (2 * cb)) / np.maximum(steps, 1),
        "tail_mean_error_lsb": tail_err_sum / float(1 << (2 * cb)) / np.maximum(tail_steps, 1),
    }
