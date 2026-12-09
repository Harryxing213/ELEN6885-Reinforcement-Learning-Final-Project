from FrozenLake import *
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import csv, json
from pathlib import Path
from uuid import uuid4

PLOT_RMSE = False
FRAC_BITS = [4, 6, 8, 10, 12, 16]

def _get_policy(theta_state):
    weights = np.exp(theta_state - np.max(theta_state))
    policy = weights / np.sum(weights)
    return policy

def calculate_true_values(env, theta, gamma=1.0):
    model = env.unwrapped
    num_states = model.observation_space.n
    num_actions = model.action_space.n
    theta = np.asarray(theta, dtype=np.float64)

    P_pi = np.zeros((num_states, num_states), dtype=np.float64)
    r_pi = np.zeros(num_states, dtype=np.float64)

    for state in range(num_states):
        policy = _get_policy(theta[state])
        for action in range(num_actions):
            for prob, next_state, reward, terminated in model.P[state][action]:
                weight = policy[action] * prob
                r_pi[state] += weight * reward
                if not terminated:
                    P_pi[state, next_state] += weight

    try:
        return np.linalg.solve(np.eye(num_states) - gamma * P_pi, r_pi)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Cannot find a unique solution in this Bellman Equation; "
        ) from exc

def plot(rmse, title="FrozenLake TD(0) Value Estimation", ylabel="RMSE"):
    episodes = np.arange(1, len(rmse) + 1)
    if PLOT_RMSE:
        plt.figure(figsize=(8, 5))
        plt.plot(episodes, rmse, label="TD(0)")
        plt.xlabel("Training episode")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return rmse

def quantize(value, frac_bits):
    scale = 2 ** frac_bits
    return np.rint(value * scale)/scale

def main(frac_bits=8, seed=6885, policy_path=None):
    rng = np.random.default_rng(seed)
    env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True)
    num_states = env.observation_space.n
    num_actions = env.action_space.n
    V = np.zeros(num_states)
    Vq = np.zeros(num_states)
    theta = np.zeros((num_states, num_actions))
    train_actor = policy_path is None
    if not train_actor:
        theta = np.load(policy_path).copy()
        if theta.shape != (num_states, num_actions):
            raise ValueError("The policy doesn't fit the environment")
    rmse = []
    q_rmse = []
    nonterminal = ~np.isin(env.unwrapped.desc.flatten(), [b'H', b'G'])

    episode_num = 10000
    gamma = 1
    alpha = 0.1
    beta = 0.1
    success_count = 0
    window_size = 200
    feature_rows = []
    td_errors = []
    rounding_errors = []
    update_ratios = []
    window_visits = np.zeros(num_states, dtype=int)
    nonzero_updates = 0
    dropped_updates = 0
    last_switch_episode = 0
    window_start_episode = 0

    phase = "warmup" if train_actor else "collect"
    run_id = (f"{phase}_f{frac_bits}_seed{seed}_{uuid4().hex[:8]}")
    output_dir = (Path(__file__).resolve().parent/ "results"/ "feature_collection"/ run_id)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "run_id": run_id,
        "phase": phase,
        "action_seed": seed,
        "env_seed": seed,
        "map_name": "4x4",
        "is_slippery": True,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "frac_bits": frac_bits,
        "episode_num": episode_num,
        "window_size": window_size,
        "policy_path": str(policy_path) if policy_path else None,

        "candidate_frac_bits": FRAC_BITS,
        "trial_episodes": 200,
        "eval_tail_episodes": 50,
        "extra_rmse_tolerance": 0.01,
    }

    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    for episode in range(episode_num):
        state, _ = env.reset(seed = seed if episode == 0 else None)
        done = False
        while not done:
            policy = _get_policy(theta[state])
            action = rng.choice(num_actions, p=policy)
            next_state, reward, terminated, truncated, info = env.step(action)
            success_count += int(reward > 0)
            delta = (reward + gamma * V[next_state] - V[state])
            V[state] = V[state] + alpha * delta
            if frac_bits is not None:
                old_q = float(Vq[state])
                target_q = (reward if terminated else reward + gamma * Vq[next_state])
                delta_q = target_q - old_q
                update_q = alpha * delta_q
                candidate_q = old_q + update_q
                new_q = quantize(candidate_q, frac_bits)
                Vq[state] = new_q

                td_errors.append(float(delta_q))
                rounding_errors.append(float(abs(candidate_q - new_q)))

                grid_size = 2.0 ** (-frac_bits)
                update_ratios.append(float(abs(update_q) / grid_size))

                window_visits[state] += 1
                if update_q != 0.0:
                    nonzero_updates += 1
                    dropped_updates += int(new_q == old_q)
            if train_actor:
                grad_log_policy = -policy.copy()
                grad_log_policy[action] += 1
                theta[state] = theta[state] + beta * grad_log_policy * delta
            done = truncated or terminated
            if done:
                break
            state = next_state
        true_values = calculate_true_values(env, theta, gamma)
        rmse.append(np.sqrt(np.mean((V[nonterminal] - true_values[nonterminal]) ** 2)))
        if frac_bits is not None:
            q_rmse.append(np.sqrt(np.mean((Vq[nonterminal] - true_values[nonterminal]) ** 2)))
        completed = episode + 1
        if frac_bits is not None and (completed % window_size == 0 or completed == episode_num):
            values = Vq[nonterminal]
            td = np.asarray(td_errors)
            row = {
                "current_frac_bits": int(frac_bits),
                "alpha": float(alpha),
                "training_progress": completed / episode_num,
                "mean_Vq": float(np.mean(values)),
                "std_Vq": float(np.std(values)),
                "mean_abs_td_error": float(np.mean(np.abs(td))),
                "std_td_error": float(np.std(td)),
                "dropped_update_ratio": dropped_updates / nonzero_updates if nonzero_updates > 0 else 0.0,
                "mean_abs_rounding_error": float(np.mean(rounding_errors)),
                "median_update_to_grid": float(np.median(update_ratios)),
                "state_coverage": float(np.mean(window_visits[nonterminal] > 0)),
                "time_since_switch": completed - last_switch_episode,
            }

            checkpoint_id = f"{run_id}_ep{completed:05d}"
            tail_size = min(50, completed - window_start_episode)

            row.update({
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "phase": phase,
                "episode_start": window_start_episode + 1,
                "episode_end": completed,
                "window_steps": len(td_errors),
                "nonzero_update_count": nonzero_updates,

                "observed_tail_rmse": float(
                    np.mean(rmse[-tail_size:])
                ),
                "observed_tail_q_rmse": float(
                    np.mean(q_rmse[-tail_size:])
                ),
            })

            np.savez_compressed(
                checkpoint_dir / f"{checkpoint_id}.npz",
                V=V.copy(),
                Vq=Vq.copy(),
                theta=theta.copy(),
                true_values=true_values.copy(),
                visits=window_visits.copy(),
                episode=completed,
                frac_bits=frac_bits,
                alpha=alpha,
                gamma=gamma,

                action_rng_state=json.dumps(rng.bit_generator.state),
                env_rng_state=json.dumps(
                    env.unwrapped.np_random.bit_generator.state
                ),
            )

            feature_rows.append(row)
            window_start_episode = completed

            td_errors.clear()
            rounding_errors.clear()
            update_ratios.clear()
            window_visits.fill(0)
            nonzero_updates = 0
            dropped_updates = 0

    if feature_rows:
        with (output_dir / "features.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=list(feature_rows[0].keys()))
            writer.writeheader()
            writer.writerows(feature_rows)

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "rmse", "q_rmse"])

        for i, error in enumerate(rmse):
            quantized_error = q_rmse[i] if q_rmse else ""
            writer.writerow([i + 1, error, quantized_error])

    policy_file = output_dir / "policy.npy"
    np.save(policy_file, theta)

    np.savez_compressed(
        output_dir / "final_results.npz",
        V=V,
        Vq=Vq,
        theta=theta,
        true_values=true_values,
        rmse=np.asarray(rmse),
        q_rmse=np.asarray(q_rmse),
    )

    print(f"Data saved at：{output_dir}")
    print(f"Success count：{success_count}")
    print(f"Final RMSE：{rmse[-1]}")

    plot(rmse)

    if q_rmse:
        print(f"Final quantized RMSE：{q_rmse[-1]}")
        plot(q_rmse, "FrozenLake Quantized Value Estimation",ylabel="Quantized RMSE")

    env.close()
    return policy_file


if __name__ == "__main__":
    policy_file = main(frac_bits=16, seed=6885)

    for bits in FRAC_BITS:
        for seed in (6885, 6886, 6887, 6888):
            main(frac_bits=bits, seed=seed, policy_path=policy_file,)
