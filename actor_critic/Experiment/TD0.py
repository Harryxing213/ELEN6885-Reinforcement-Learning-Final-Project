from Environment import simple_line_environment as simple
import random
import numpy as np
import matplotlib.pyplot as plt

LEFT = 0
RIGHT = 1
ACTION = [LEFT,RIGHT]
TRUE_VALUE = [1/6,2/6,3/6,4/6,5/6]
FRAC_BITS = 4
PLOT_RMSE = True

def estimation(value_history):
    values = np.asarray(value_history)[:, 1:6]
    true_values = np.asarray(TRUE_VALUE)
    rmse = np.sqrt(np.mean((values - true_values) ** 2, axis=1))
    print(len(rmse))
    episodes = np.arange(1, len(rmse) + 1)

    if PLOT_RMSE:
        plt.figure(figsize=(8, 5))
        plt.plot(episodes, rmse, label="TD(0)")
        plt.xlabel("Training episode")
        plt.ylabel("RMSE")
        plt.title("TD(0) Value Estimation")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return rmse

def quantize(value, frac_bits):
    scale = 2 ** frac_bits
    return np.rint(value * scale)/scale

def main():
    alpha = 0.1
    gamma = 1.0
    num_episodes = 10000
    rng = random.Random(6885)
    V = np.zeros(7, dtype=np.float64)
    Vq = np.zeros(7, dtype=np.float64)
    value_history = []
    value_q_history = []
    frac_bits = FRAC_BITS
    env = simple.RandomWalkEnv()

    for episode in range(1, num_episodes+1):
        state = env.reset()
        done = False
        trajectory = [state]
        while not done:
            action = rng.choice([LEFT,RIGHT])
            # action = RIGHT
            state = env.get_state()
            next_state, reward, done = env.step(action)
            trajectory.append(next_state)
            V[state] = V[state] + alpha*(reward + gamma*V[next_state] - V[state])
            if frac_bits is not None:
                Vq[state] = Vq[state] + alpha * (reward + gamma * Vq[next_state] - Vq[state])
                Vq[state] = quantize(Vq[state], frac_bits)
            state = next_state
        value_history.append(V.copy())
        value_q_history.append(Vq.copy())
        path = " -> ".join(str(s) for s in trajectory)

        # print(f" Episode Index: {episode} ")
        # print(f"Trajectory: {path}")
    print(f"Estimated Value Function:\n {V}")
    print(f"Estimated Value Function:\n {Vq}")
    return V, value_history, value_q_history


if __name__ == '__main__':
    V, value_history,value_q_history = main()
    rmse = estimation(value_history)
    q_rmse = estimation(value_q_history)