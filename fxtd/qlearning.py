from __future__ import annotations

import numpy as np

from .config import Cell
from .fixedpoint import (
    DEFAULT_COEF_BITS,
    MODE_CODE,
    check_int64_headroom,
    round_shift,
    round_shift_array,
    saturate,
    td_product,
    uniform_to_int,
    uniform_to_int_array,
)
from .mdp import TabularMDP, greedy_policy, success_probability, tied_states
from .streams import StreamBank, UniformStream
from .td0 import _reward_int

WIDTH = 6
U_START, U_EPS, U_ACTION, U_TIE, U_OUTCOME, U_ROUND = range(WIDTH)

def _greedy_scalar(q_row, tie, u_tie):
    best_value = max(q_row)
    best_actions = [
        action_index
        for action_index, action_value in enumerate(q_row)
        if action_value == best_value
    ]
    if tie == "first" or len(best_actions) == 1:
        return best_actions[0]
    return best_actions[int(u_tie * len(best_actions))]


def qlearning_scalar(
    mdp,
    cell,
    seed,
    n_episodes,
    *,
    start_states=None,
    max_steps=100,
    cb=DEFAULT_COEF_BITS,
    hook=None,
):
    available_start_states = mdp.start_states if start_states is None else np.asarray(start_states)
    stream = UniformStream(seed, WIDTH)
    num_states, num_actions = mdp.n_states, mdp.n_actions
    fixed = cell.is_fixed
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    if fixed:
        value_format = cell.fmt
        rewards = _reward_int(mdp, value_format.fl)
        Q = [[0] * num_actions for _ in range(num_states)]
        scale = float(1 << value_format.fl)
    else:
        alpha, gamma = alpha_q / float(1 << cb), gamma_q / float(1 << cb)
        Q = [[0.0] * num_actions for _ in range(num_states)]
        scale = 1.0
    saturations = 0
    err_sum = 0
    step_index = 0
    for _ in range(n_episodes):
        state = None
        for _step in range(max_steps):
            random_values = stream.row(step_index)
            if state is None:
                state = int(
                    available_start_states[
                        int(random_values[U_START] * len(available_start_states))
                    ]
                )
            if random_values[U_EPS] < cell.eps:
                action = int(random_values[U_ACTION] * num_actions)
            else:
                action = _greedy_scalar(Q[state], cell.tie, random_values[U_TIE])
            outcome = mdp.sample_outcome(state, action, random_values[U_OUTCOME])
            next_state = int(mdp.next_state[state, action, outcome])
            terminated = bool(mdp.terminal[next_state])
            if fixed:
                reward = int(rewards[state, action, outcome])
                best_next = 0 if terminated else max(Q[next_state])
                product = td_product(Q[state][action], reward, best_next, alpha_q, gamma_q, cb)
                increment = round_shift(
                    product, 2 * cb, cell.mode, uniform_to_int(random_values[U_ROUND], 2 * cb)
                )
                err_sum += product - (increment << (2 * cb))
                updated_value = saturate(Q[state][action] + increment, value_format.wl)
                saturations += updated_value != Q[state][action] + increment
            else:
                reward = float(mdp.reward[state, action, outcome])
                best_next = 0.0 if terminated else max(Q[next_state])
                updated_value = Q[state][action] + alpha * (
                    reward + gamma * best_next - Q[state][action]
                )
            Q[state][action] = updated_value
            if hook is not None:
                hook(step_index, state, action, reward, next_state, terminated, Q)
            step_index += 1
            state = next_state
            if terminated:
                break
    return {
        "q_final": np.asarray(Q, dtype=np.float64) / scale,
        "raw_final": [row[:] for row in Q],
        "saturations": int(saturations),
        "steps": step_index,
        "err_sum": int(err_sum),
        "mean_error_lsb": err_sum / float(1 << (2 * cb)) / max(step_index, 1),
    }


def qlearning_batch(
    mdp,
    cells,
    seeds,
    n_episodes,
    *,
    start_states=None,
    max_steps=100,
    cb=DEFAULT_COEF_BITS,
    progress=None,
):
    """Q-learning for every (cell, seed) pair.  All cells fixed-point, or all floating-point.

    Returns arrays indexed [cell, seed, ...]; action values are in real units.
    """
    cells = list(cells)
    seeds = [int(seed) for seed in seeds]
    fixed = cells[0].is_fixed
    if any(c.is_fixed != fixed for c in cells):
        raise ValueError(
            "mix of fixed-point and floating-point cells; call qlearning_batch once per kind"
        )
    num_cells, num_seeds, num_states, num_actions = (
        len(cells),
        len(seeds),
        mdp.n_states,
        mdp.n_actions,
    )
    num_runs = num_cells * num_seeds  # replicates, cell-major
    available_start_states = mdp.start_states if start_states is None else np.asarray(start_states)
    outcome_thresholds, next_states, terminal = mdp.cum_thresholds, mdp.next_state, mdp.terminal
    seed_indices = np.tile(np.arange(num_seeds), num_cells)
    cell_indices = np.repeat(np.arange(num_cells), num_seeds)
    run_indices = np.arange(num_runs)

    eps = np.array([c.eps for c in cells])[cell_indices]
    tie_random = np.array([c.tie == "random" for c in cells])[cell_indices]
    any_random = bool(tie_random.any())
    alpha_q = np.array([c.alpha_q(cb) for c in cells], dtype=np.int64)[cell_indices]
    gamma_q = np.array([c.gamma_q(cb) for c in cells], dtype=np.int64)[cell_indices]
    if fixed:
        for c in cells:
            check_int64_headroom(c.fmt.wl, cb)
        frac_bits = np.array([c.fmt.fl for c in cells], dtype=np.int64)
        min_values = np.array([c.fmt.min_int for c in cells], dtype=np.int64)[cell_indices]
        max_values = np.array([c.fmt.max_int for c in cells], dtype=np.int64)[cell_indices]
        mode_codes = np.array([MODE_CODE[c.mode] for c in cells])[cell_indices]
        rewards = np.stack([_reward_int(mdp, c.fmt.fl) for c in cells])  # [C, nS, nA, K]
        Q = np.zeros((num_runs, num_states, num_actions), dtype=np.int64)
        scale = (2.0**frac_bits)[cell_indices][:, None, None]
    else:
        alpha = alpha_q / float(1 << cb)
        gamma = gamma_q / float(1 << cb)
        Q = np.zeros((num_runs, num_states, num_actions))
        scale = 1.0

    bank = StreamBank(seeds, WIDTH)
    state = np.zeros(num_runs, dtype=np.int64)
    need_start = np.ones(num_runs, dtype=bool)
    episode_steps = np.zeros(num_runs, dtype=np.int64)
    episodes_done = np.zeros(num_runs, dtype=np.int64)
    steps = np.zeros(num_runs, dtype=np.int64)
    saturations = np.zeros(num_runs, dtype=np.int64)
    err_sum = np.zeros(num_runs, dtype=np.int64)
    step_index = 0
    while True:
        active = episodes_done < n_episodes
        if not active.any():
            break
        random_values = bank.rows(step_index)[seed_indices]  # [R, WIDTH]
        current_state = np.where(
            need_start,
            available_start_states[
                (random_values[:, U_START] * len(available_start_states)).astype(np.int64)
            ],
            state,
        )
        episode_steps = np.where(need_start, 0, episode_steps)
        state_values = Q[run_indices, current_state]  # [R, nA]
        greedy = state_values.argmax(1)
        if any_random:
            is_max = state_values == state_values.max(1, keepdims=True)
            pick = (random_values[:, U_TIE] * is_max.sum(1)).astype(np.int64) + 1
            chosen = ((np.cumsum(is_max, axis=1) == pick[:, None]) & is_max).argmax(1)
            greedy = np.where(tie_random, chosen, greedy)
        action = np.where(
            random_values[:, U_EPS] < eps,
            (random_values[:, U_ACTION] * num_actions).astype(np.int64),
            greedy,
        )
        outcome = (
            random_values[:, U_OUTCOME, None] >= outcome_thresholds[current_state, action]
        ).sum(1)
        next_state = next_states[current_state, action, outcome]
        terminated = terminal[next_state]
        current_values = state_values[run_indices, action]
        best_next = np.where(terminated, 0, Q[run_indices, next_state].max(1))
        if fixed:
            reward = rewards[cell_indices, current_state, action, outcome]
            product = alpha_q * ((reward << cb) + gamma_q * best_next - (current_values << cb))
            increment = round_shift_array(
                product, 2 * cb, mode_codes, uniform_to_int_array(random_values[:, U_ROUND], 2 * cb)
            )
            err_sum += np.where(active, product - (increment << (2 * cb)), 0)
            raw = current_values + increment
            updated_values = np.clip(raw, min_values, max_values)
            saturations += (updated_values != raw) & active
        else:
            reward = mdp.reward[current_state, action, outcome]
            updated_values = current_values + alpha * (reward + gamma * best_next - current_values)
        Q[run_indices, current_state, action] = np.where(active, updated_values, current_values)
        episode_steps = episode_steps + 1
        steps += active
        end = (terminated | (episode_steps >= max_steps)) & active
        episodes_done = episodes_done + end
        need_start = end | ~active
        state = next_state
        step_index += 1
        if progress is not None and step_index % 50_000 == 0:
            progress(step_index, int(active.sum()))
    shape = (num_cells, num_seeds)
    return {
        "q_final": (Q / scale).reshape(shape + (num_states, num_actions)),
        "raw_final": Q.reshape(shape + (num_states, num_actions)),
        "saturations": saturations.reshape(shape),
        "steps": steps.reshape(shape),
        "err_sum": err_sum.reshape(shape),
        "mean_error_lsb": (err_sum / float(1 << (2 * cb)) / np.maximum(steps, 1)).reshape(shape),
    }


def evaluate_greedy(mdp, q, tie, start=0, horizon=100):
    pol = greedy_policy(q, tie)
    return {"success": success_probability(mdp, pol, start, horizon), "tied": tied_states(q, mdp)}
