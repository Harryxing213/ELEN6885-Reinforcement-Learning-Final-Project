from networkx.algorithms.centrality import subgraph_centrality

from FrozenLake import *
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

PLOT_RMSE = True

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

def main():
    rng = np.random.default_rng(6885)
    env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True)
    num_states = env.observation_space.n
    num_actions = env.action_space.n
    V = np.zeros(num_states)
    Vq = np.zeros(num_states)
    theta = np.zeros((num_states, num_actions))
    rmse = []
    q_rmse = []
    nonterminal = ~np.isin(env.unwrapped.desc.flatten(), [b'H', b'G'])

    episode_num = 10000
    gamma = 1
    alpha = 0.1
    beta = 0.1
    success_count = 0
    frac_bits = 8
    for episode in range(episode_num):
        state, _ = env.reset(seed=6885)
        done = False
        while not done:
            policy = _get_policy(theta[state])
            action = rng.choice(num_actions, p=policy)
            next_state, reward, terminated, truncated, info = env.step(action)
            success_count += 1 if terminated else 0
            delta = (reward + gamma * V[next_state] - V[state])
            V[state] = V[state] + alpha * delta
            if frac_bits is not None:
                Vq[state] = Vq[state] + alpha * (reward + gamma * Vq[next_state] - Vq[state])
                Vq[state] = quantize(Vq[state], frac_bits)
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
    print(V)
    print(Vq)
    print(success_count)
    print(f"Current-policy True Value Function:\n{true_values}")
    print(f"Final RMSE: {rmse[-1]}")
    plot(rmse)
    if frac_bits is not None:
        print(f"Final Quantized RMSE: {q_rmse[-1]}")
        plot(q_rmse, "FrozenLake TD(0) Quantized Value Estimation", ylabel="Quantized RMSE")
    env.close()


if __name__ == "__main__":
    main()
