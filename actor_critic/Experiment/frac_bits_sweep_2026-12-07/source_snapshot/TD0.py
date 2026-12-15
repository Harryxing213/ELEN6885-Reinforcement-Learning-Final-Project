from Environment import simple_line_environment as simple
import random
import numpy as np
import matplotlib.pyplot as plt

LEFT = 0
RIGHT = 1
ACTION = [LEFT,RIGHT]
TRUE_VALUE = [1/6,2/6,3/6,4/6,5/6]
FRAC_BITS = 8
PLOT_RMSE = True

def sigmoid(x):
    return 1/(1+np.exp(-x))

def calculate_true_values(theta, gamma=1.0):
    theta = np.asarray(theta, dtype=np.float64)
    p_right = sigmoid(theta[1:6])
    P_pi = np.zeros((5, 5), dtype=np.float64)
    r_pi = np.zeros(5, dtype=np.float64)

    for i in range(5):
        if i > 0:
            P_pi[i, i - 1] = 1 - p_right[i]
        if i < 4:
            P_pi[i, i + 1] = p_right[i]

    r_pi[4] = p_right[4]

    try:
        return np.linalg.solve(np.eye(5) - gamma * P_pi, r_pi)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Cannot find a unique solution in this Bellman Equation"
        ) from exc

def plot(rmse, title = "TD(0) Value Estimation", ylabel = "RMSE"):
    episodes = range(len(rmse))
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
    alpha = 0.1
    beta = 0.05
    gamma = 1.0
    num_episodes = 10000
    rng = random.Random(6885)
    V = np.zeros(7, dtype=np.float64)
    theta = np.zeros(7, dtype=np.float64)
    Vq = np.zeros(7, dtype=np.float64)
    rmse = []
    q_rmse = []
    frac_bits = FRAC_BITS
    env = simple.RandomWalkEnv()

    for episode in range(1, num_episodes+1):
        state = env.reset()
        done = False
        trajectory = [state]
        while not done:
            pr = sigmoid(theta[state])
            action = RIGHT if rng.random() < pr else LEFT
            state = env.get_state()
            next_state, reward, done = env.step(action)
            trajectory.append(next_state)
            delta = (reward + gamma*V[next_state] - V[state])
            V[state] = V[state] + alpha*delta
            if frac_bits is not None:
                Vq[state] = Vq[state] + alpha * (reward + gamma * Vq[next_state] - Vq[state])
                Vq[state] = quantize(Vq[state], frac_bits)
            theta[state] = theta[state] + beta*(action-pr)*delta
            state = next_state
        true_values = calculate_true_values(theta, gamma)

        rmse.append(np.sqrt(np.mean((V[1:6] - true_values) ** 2)))
        q_rmse.append(np.sqrt(np.mean((Vq[1:6] - true_values) ** 2)))

        # path = " -> ".join(str(s) for s in trajectory)

    print(f"Estimated Value Function:\n {V}")
    print(f"Estimated Value Function:\n {Vq}")
    print(f"Final Policy:\n {sigmoid(theta)}")
    plot(rmse)
    plot(q_rmse, "TD(0) Quantized Value Estimation", ylabel="Quantized RMSE")
    return V


if __name__ == '__main__':
    V = main()
