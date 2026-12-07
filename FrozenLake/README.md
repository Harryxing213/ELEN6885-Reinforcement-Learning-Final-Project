# FrozenLake: Tabular Reinforcement Learning

Implementations of **Policy Iteration, Value Iteration, Q-learning, and SARSA** on Gymnasium's FrozenLake environment, alongside bandit experiments on incremental estimation and exploration.

This educational project includes a walkthrough notebook and a Python script covering the same experiments. The algorithm implementations live in the `RLalgs` package.

## Algorithms and experiments

| Component | What it demonstrates | Implementation |
| --- | --- | --- |
| Incremental estimation | Sample averages versus a constant step size when rewards change | `RLalgs/utils.py` |
| ε-greedy action selection | Balancing exploration and exploitation | `RLalgs/utils.py` |
| Policy Iteration | Alternating policy evaluation and policy improvement | `RLalgs/pi.py` |
| Value Iteration | Bellman optimality updates and greedy policy extraction | `RLalgs/vi.py` |
| Q-learning | Off-policy temporal-difference updates | `RLalgs/ql.py` |
| SARSA | On-policy temporal-difference updates | `RLalgs/sarsa.py` |
| 10-armed bandit | Comparing ε = 0, 0.01, and 0.1 over 2,000 runs | `main.py` / `FrozenLake.ipynb` |

**Implementation detail:** Q-learning and SARSA use sample-based update rules, but this project obtains their transitions by sampling from `env.P`. They also choose a random starting state for each training episode. All four algorithms therefore require an unwrapped environment that exposes a discrete transition table.

## FrozenLake environment

The experiments use `gym.make("FrozenLake-v1")`: a slippery 4 × 4 grid with 16 states and four actions. The agent receives a reward of 1 for reaching the goal and 0 otherwise. Slippery transitions can move the agent perpendicular to its intended direction. See the [official FrozenLake documentation](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) for the environment specification.

```text
S F F F
F H F H
F F F H
H F F G
```

`S`: start · `F`: frozen surface · `H`: hole · `G`: goal

Action indices: **0 = left, 1 = down, 2 = right, 3 = up**. States are numbered row by row, starting at 0 in the top-left corner.

## Getting started

The four FrozenLake algorithms were checked locally with **Python 3.12.9**, **NumPy 2.3.5**, and **Gymnasium 1.4.0**.

From the project directory, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib gymnasium tqdm
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

### Run the Python script

```bash
python main.py
```

The script runs the estimation example, ε-greedy example, four FrozenLake algorithms, and the 10-armed bandit experiment. It prints state/action values and displays two plots. Close each plot window to continue if your Matplotlib backend blocks execution.

The final bandit experiment performs **6 million action selections** (2,000 runs × 3 exploration settings × 1,000 steps), so it takes longer than the FrozenLake examples. For a shorter exploratory run, reduce `numrun` or `numstep` in `main.py`; if changing `numstep`, also update the final plot's `range(1000)` to match.

### Run the notebook

With the virtual environment activated:

```bash
python -m pip install notebook ipykernel
python -m ipykernel install --user --name frozenlake --display-name "Python (FrozenLake)"
python -m notebook FrozenLake.ipynb
```

Select the **Python (FrozenLake)** kernel. The saved notebook refers to a local kernel named `harry` and contains an absolute `sys.path.append(...)` path. Remove that path cell when running the notebook from the project directory, where `RLalgs/` is already available for import.

Run the cells in order to regenerate the outputs. Some saved notebook outputs contain logs from an older Gym environment; the current source imports `gymnasium`.

## Use the algorithms directly

Run this example from the project directory:

```python
import gymnasium as gym
import numpy as np

from RLalgs.ql import QLearning
from RLalgs.utils import action_selection
from RLalgs.vi import value_iteration

env = gym.make("FrozenLake-v1")

# Dynamic programming: state values and a greedy policy.
V, policy, iterations = value_iteration(
    env=env.unwrapped, gamma=1, max_iteration=500, theta=1e-7
)
print("State values:\n", V.reshape(4, 4))

# Temporal-difference learning: action values and a greedy policy.
np.random.seed(6885)
Q = QLearning(
    env=env.unwrapped, num_episodes=1000, gamma=1, lr=0.1, e=0.1
)
learned_policy = action_selection(Q)
print("Learned action indices:\n", learned_policy.reshape(4, 4))

env.close()
```

`policy_iteration` accepts the same arguments as `value_iteration`. `SARSA` accepts the same arguments as `QLearning`. Policy Iteration and Value Iteration return `(V, policy, numIterations)`; Q-learning and SARSA return a Q-table of shape `(number_of_states, number_of_actions)`.

### Visualize a policy

Install the optional rendering dependencies using the [Gymnasium Toy Text installation command](https://gymnasium.farama.org/main/environments/toy_text/):

```bash
python -m pip install "gymnasium[toy-text]"
```

After computing `learned_policy` in the example above, run this in the same Python session:

```python
from RLalgs.utils import render

visual_env = gym.make("FrozenLake-v1", render_mode="human")
render(visual_env, learned_policy)
visual_env.close()
```

This opens a graphical window and plays one episode. To control the agent yourself, use `human_play(visual_env)` from `RLalgs.utils` in place of `render(...)`.

## Example results

### FrozenLake state values

With `gamma=1`, `theta=1e-7`, and `max_iteration=500`, Value Iteration produces approximately:

```text
[[0.82353  0.82353  0.82353  0.82353]
 [0.82353  0.00000  0.52941  0.00000]
 [0.82353  0.82353  0.76470  0.00000]
 [0.00000  0.88235  0.94118  0.00000]]
```

Policy Iteration produces similar values. Terminal states have zero future value; the goal reward is received on the transition into the goal.

### Tracking changing rewards

The reward mean changes from 1 to 3 halfway through a 10,000-step experiment. The constant step size (`0.5`, orange) responds quickly to the change, while the sample-average estimate (`1 / step`, blue) adjusts more slowly.

![Sample-average and constant-step-size estimates under changing rewards](docs/images/incremental-estimates.png)

### Exploration in a 10-armed bandit

Each run samples ten true action values from a standard normal distribution, then draws rewards around the selected action's true value with unit standard deviation. Average rewards are aggregated over 2,000 runs of 1,000 steps each. In the saved result, ε = 0.1 achieves the highest average reward among the three settings.

![Average bandit reward for epsilon values 0, 0.01, and 0.1](docs/images/bandit-exploration.png)

Both figures are exported from the notebook's saved outputs.

## Experiment settings

| Parameter | Value used by the script |
| --- | --- |
| FrozenLake environment | `FrozenLake-v1`, default slippery 4 × 4 map |
| Discount factor `gamma` | `1` |
| DP iteration limit `max_iteration` | `500` |
| DP convergence threshold `theta` | `1e-7` |
| Q-learning / SARSA episodes | `1000` each |
| Learning rate `lr` | `0.1` |
| Training exploration rate `e` | `0.1` |
| Bandit exploration rates | `0`, `0.01`, `0.1` |
| Bandit runs / steps per run | `2000` / `1000` |

The script sets Python and NumPy seeds to `6885` at selected points. Q-learning and SARSA consume the shared NumPy random state, so running notebook cells in a different order can change their results. A fixed budget of 1,000 training episodes does not guarantee an optimal learned policy.

Training samples transitions directly from `env.P`, so Gymnasium's episode time limit does not apply to those loops. Training episodes end when a sampled transition reaches a terminal state. The returned DP iteration counts also measure different operations: Policy Iteration counts evaluation/improvement cycles, while this Value Iteration implementation performs multiple value updates per outer iteration.

## Project structure

```text
FrozenLake/
├── README.md
├── FrozenLake.ipynb          # Guided experiments and saved outputs
├── main.py                   # Script version of the experiments
├── RLalgs/
│   ├── __init__.py
│   ├── utils.py              # Estimation, action selection, rendering, manual play
│   ├── pi.py                 # Policy iteration, evaluation, and improvement
│   ├── vi.py                 # Value iteration and policy extraction
│   ├── ql.py                 # Q-learning
│   └── sarsa.py              # SARSA
└── docs/
    └── images/               # Experiment figures exported from the notebook
```
