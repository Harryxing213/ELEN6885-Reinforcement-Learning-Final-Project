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
from .mdp import TabularMDP
from .streams import StreamBank, UniformStream

WIDTH = 4
U_START, U_ACTION, U_OUTCOME, U_ROUND = range(WIDTH)


def _policy_thresholds(policy):
    c = np.cumsum(policy, axis=-1)[..., :-1]
    total = policy.sum(-1, keepdims=True)
    return np.where(c >= total - 1e-12, 1.0, c)


def _reward_int(mdp, fl):
    scaled = mdp.reward * float(1 << fl)
    r = np.rint(scaled).astype(np.int64)
    if mdp.info.get("reward_rounding") == "nearest":
        return r
    if not np.array_equal(r.astype(np.float64), scaled):
        raise ValueError(f"rewards are not representable with {fl} fractional bits")
    return r

def td0_scalar(
    mdp,
    policy,
    cell,
    seed,
    n_episodes,
    *,
    v0=0.0,
    start_states=None,
    max_steps=None,
    tail_episodes=0,
    cb=DEFAULT_COEF_BITS,
    hook=None,
    ):
    available_start_states = mdp.start_states if start_states is None else np.asarray(start_states)
    policy_thresholds = _policy_thresholds(policy)
    stream = UniformStream(seed, WIDTH)
    num_states = mdp.n_states
    fixed = cell.is_fixed
    alpha_q, gamma_q = cell.alpha_q(cb), cell.gamma_q(cb)
    if fixed:
        value_format = cell.fmt
        rewards = _reward_int(mdp, value_format.fl)
        V = [
            0 if mdp.terminal[state] else value_format.from_real(v0) for state in range(num_states)
        ]
        one = 1 << value_format.fl
        scale = float(one)
    else:
        alpha, gamma = alpha_q / float(1 << cb), gamma_q / float(1 << cb)
        V = [0.0 if mdp.terminal[state] else float(v0) for state in range(num_states)]
        scale = 1.0
    tail_sum = np.zeros(num_states)
    n_changes = tail_changes = saturations = 0
    err_sum = tail_err_sum = tail_steps = 0  # rounding errors
    last_change_episode = 0
    step_index = 0
    for episode in range(n_episodes):
        in_tail = episode >= n_episodes - tail_episodes
        steps = 0
        state = None
        while True:
            random_values = stream.row(step_index)
            if state is None:
                state = int(
                    available_start_states[
                        int(random_values[U_START] * len(available_start_states))
                    ]
                )
            action = int(np.sum(random_values[U_ACTION] >= policy_thresholds[state]))
            outcome = mdp.sample_outcome(state, action, random_values[U_OUTCOME])
            next_state = int(mdp.next_state[state, action, outcome])
            terminated = bool(mdp.terminal[next_state])
            next_value = 0 if terminated else V[next_state]
            if fixed:
                reward = one if cell.reward == "ones" else int(rewards[state, action, outcome])
                product = td_product(V[state], reward, next_value, alpha_q, gamma_q, cb)
                increment = round_shift(
                    product, 2 * cb, cell.mode, uniform_to_int(random_values[U_ROUND], 2 * cb)
                )
                err_sum += product - (increment << (2 * cb))
                if in_tail:
                    tail_err_sum += product - (increment << (2 * cb))
                updated_value = saturate(V[state] + increment, value_format.wl)
                saturations += updated_value != V[state] + increment
            else:
                reward = 1.0 if cell.reward == "ones" else float(mdp.reward[state, action, outcome])
                updated_value = V[state] + alpha * (reward + gamma * next_value - V[state])
            if updated_value != V[state]:
                n_changes += 1
                tail_changes += in_tail
                last_change_episode = episode + 1
            V[state] = updated_value
            if hook is not None:
                hook(step_index, state, reward, next_state, terminated, V)
            step_index += 1
            steps += 1
            tail_steps += in_tail
            state = next_state
            if terminated or (max_steps is not None and steps >= max_steps):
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
        "steps": step_index,
        "tail_steps": int(tail_steps),
        "err_sum": int(err_sum),
        "tail_err_sum": int(tail_err_sum),
        "mean_error_lsb": err_sum / float(1 << (2 * cb)) / max(step_index, 1),
        "tail_mean_error_lsb": tail_err_sum / float(1 << (2 * cb)) / max(tail_steps, 1),
    }

def td0_batch(
    mdp,
    policy,
    cells,
    seeds,
    n_episodes,
    *,
    v0=0.0,
    start_states=None,
    max_steps=None,
    tail_episodes=0,
    cb=DEFAULT_COEF_BITS,
):
    cells = list(cells)
    seeds = [int(seed) for seed in seeds]
    fixed = cells[0].is_fixed
    if any(c.is_fixed != fixed for c in cells):
        raise ValueError(
            "mix of fixed-point and floating-point cells; call td0_batch once per kind"
        )
    num_cells, num_seeds, num_states = len(cells), len(seeds), mdp.n_states
    available_start_states = mdp.start_states if start_states is None else np.asarray(start_states)
    policy_thresholds = _policy_thresholds(policy)
    outcome_thresholds, next_states, terminal = mdp.cum_thresholds, mdp.next_state, mdp.terminal
    seed_indices = np.arange(num_seeds)
    live = ~terminal

    alpha_q = np.array([c.alpha_q(cb) for c in cells], dtype=np.int64)[:, None]
    gamma_q = np.array([c.gamma_q(cb) for c in cells], dtype=np.int64)[:, None]
    ones = np.array([c.reward == "ones" for c in cells])[:, None]
    if fixed:
        frac_bits = np.array([c.fmt.fl for c in cells], dtype=np.int64)
        for c in cells:
            check_int64_headroom(c.fmt.wl, cb)
        min_values = np.array([c.fmt.min_int for c in cells], dtype=np.int64)[:, None]
        max_values = np.array([c.fmt.max_int for c in cells], dtype=np.int64)[:, None]
        mode_codes = np.array([MODE_CODE[c.mode] for c in cells])[:, None]
        rewards = np.stack([_reward_int(mdp, c.fmt.fl) for c in cells])  # [C, nS, nA, K]
        one = (np.int64(1) << frac_bits)[:, None]
        V = np.zeros((num_cells, num_seeds, num_states), dtype=np.int64)
        if np.ndim(v0) == 0:
            for i, c in enumerate(cells):
                V[i][:, live] = c.fmt.from_real(v0)
        else:
            scaled = (
                np.broadcast_to(
                    np.asarray(v0, dtype=np.float64), (num_cells, num_seeds, num_states)
                )
                * (2.0**frac_bits)[:, None, None]
            )
            ints = np.rint(scaled).astype(np.int64)
            if not np.array_equal(ints[:, :, live].astype(np.float64), scaled[:, :, live]):
                raise ValueError("initial table is not on the grid of its cell")
            if (ints < min_values[:, :, None]).any() or (ints > max_values[:, :, None]).any():
                raise ValueError("initial table is outside the range of its cell")
            V[:, :, live] = ints[:, :, live]
        scale = (2.0**frac_bits)[:, None, None]
    else:
        alpha = alpha_q / float(1 << cb)
        gamma = gamma_q / float(1 << cb)
        V = np.zeros((num_cells, num_seeds, num_states))
        V[:, :, live] = (
            float(v0)
            if np.ndim(v0) == 0
            else np.broadcast_to(
                np.asarray(v0, dtype=np.float64), (num_cells, num_seeds, num_states)
            )[:, :, live]
        )
        scale = 1.0

    bank = StreamBank(seeds, WIDTH)
    state = np.zeros(num_seeds, dtype=np.int64)
    need_start = np.ones(num_seeds, dtype=bool)
    episode_steps = np.zeros(num_seeds, dtype=np.int64)
    episodes_done = np.zeros(num_seeds, dtype=np.int64)
    steps = np.zeros(num_seeds, dtype=np.int64)
    tail_sum = np.zeros((num_cells, num_seeds, num_states))
    n_changes = np.zeros((num_cells, num_seeds), dtype=np.int64)
    tail_changes = np.zeros((num_cells, num_seeds), dtype=np.int64)
    last_change_episode = np.zeros((num_cells, num_seeds), dtype=np.int64)
    saturations = np.zeros((num_cells, num_seeds), dtype=np.int64)
    err_sum = np.zeros((num_cells, num_seeds), dtype=np.int64)
    tail_err_sum = np.zeros((num_cells, num_seeds), dtype=np.int64)
    tail_steps = np.zeros(num_seeds, dtype=np.int64)
    cap = np.iinfo(np.int64).max if max_steps is None else max_steps
    step_index = 0
    while True:
        active = episodes_done < n_episodes
        if not active.any():
            break
        random_values = bank.rows(step_index)
        current_state = np.where(
            need_start,
            available_start_states[
                (random_values[:, U_START] * len(available_start_states)).astype(np.int64)
            ],
            state,
        )
        episode_steps = np.where(need_start, 0, episode_steps)
        action = (random_values[:, U_ACTION, None] >= policy_thresholds[current_state]).sum(1)
        outcome = (
            random_values[:, U_OUTCOME, None] >= outcome_thresholds[current_state, action]
        ).sum(1)
        next_state = next_states[current_state, action, outcome]
        terminated = terminal[next_state]
        current_values = V[:, seed_indices, current_state]
        next_values = np.where(terminated, 0, V[:, seed_indices, next_state])
        if fixed:
            reward = np.where(ones, one, rewards[:, current_state, action, outcome])
            product = alpha_q * ((reward << cb) + gamma_q * next_values - (current_values << cb))
            increment = round_shift_array(
                product,
                2 * cb,
                mode_codes,
                uniform_to_int_array(random_values[:, U_ROUND], 2 * cb)[None, :],
            )
            raw = current_values + increment
            updated_values = np.clip(raw, min_values, max_values)
            saturations += (updated_values != raw) & active
        else:
            reward = np.where(ones, 1.0, mdp.reward[current_state, action, outcome][None, :])
            updated_values = current_values + alpha * (
                reward + gamma * next_values - current_values
            )
        changed = (updated_values != current_values) & active
        in_tail_episode = (episodes_done >= n_episodes - tail_episodes) & active
        if fixed:
            err = np.where(active, product - (increment << (2 * cb)), 0)
            err_sum += err
            tail_err_sum += np.where(in_tail_episode, err, 0)
        tail_steps += in_tail_episode
        n_changes += changed
        tail_changes += changed & in_tail_episode
        last_change_episode = np.where(changed, episodes_done + 1, last_change_episode)
        V[:, seed_indices, current_state] = np.where(active, updated_values, current_values)
        episode_steps = episode_steps + 1
        steps += active
        end = (terminated | (episode_steps >= cap)) & active
        if tail_episodes:
            add = end & in_tail_episode
            if add.any():
                tail_sum[:, add] += V[:, add]
        episodes_done = episodes_done + end
        need_start = end | ~active
        state = next_state
        step_index += 1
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
