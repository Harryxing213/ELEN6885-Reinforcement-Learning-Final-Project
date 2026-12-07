# %%
import numpy as np
import random
import matplotlib.pyplot as plt
import gymnasium as gym

# %%
from RLalgs.utils import estimate
random.seed(6885)
numTimeStep = 10000
q_h = np.zeros(numTimeStep + 1) # Q Value estimate with 1/step step size
q_f = np.zeros(numTimeStep + 1) # Q value estimate with fixed step size
FixedStepSize = 0.5 #A large number to exaggerate the difference
for step in range(1, numTimeStep + 1):
    if step < numTimeStep / 2:
        r = random.gauss(mu = 1, sigma = 0.1)
    else:
        r = random.gauss(mu = 3, sigma = 0.1)

    #TIPS: Call function estimate defined in ./RLalgs/utils.py
    ############################
    # YOUR CODE STARTS HERE
    q_h[step] = estimate(q_h[step-1],1/step,r)
    q_f[step] = estimate(q_f[step-1],FixedStepSize,r)
    # YOUR CODE ENDS HERE
    ############################

q_h = q_h[1:]
q_f = q_f[1:]

# %%
############################
# YOUR CODE STARTS HERE
from matplotlib import pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot(range(0,numTimeStep),q_h,label='qh')
plt.plot(range(0,numTimeStep),q_f,label='qf')

plt.title('Q Value estimate with 1/step step size')
plt.xlabel('time step')
plt.ylabel('Q-Value')
plt.legend()
plt.show()
# YOUR CODE ENDS HERE
############################

# %%
from RLalgs.utils import epsilon_greedy
np.random.seed(6885) #Set the seed to cancel the randomness
q = np.random.normal(0, 1, size = 5)
############################
# YOUR CODE STARTS HERE
greedy_action = epsilon_greedy(q,0,6885) #Use epsilon = 0 for Greedy
e_greedy_action = epsilon_greedy(q,0.1,6885) #Use epsilon = 0.1
# YOUR CODE ENDS HERE
############################
print('Values:')
print(q)
print('Greedy Choice =', greedy_action)
print('Epsilon-Greedy Choice =', e_greedy_action)

# %%
env = gym.make('FrozenLake-v1')

# %%
from RLalgs.utils import action_evaluation
v = np.ones(16)
q = action_evaluation(env = env.unwrapped, gamma = 1, v = v)
print('Action values:')
print(q)

# %%
from RLalgs.utils import action_evaluation, action_selection, render

# %%
from RLalgs.pi import policy_iteration
V, policy, numIterations = policy_iteration(env = env.unwrapped, gamma = 1, max_iteration = 500, theta = 1e-7)
print('State values:')
print(V)
print('Number of iterations to converge =', numIterations)

# %%
#Uncomment and run the following to evaluate your result, comment them when you generate the pdf
# Q = action_evaluation(env = env.unwrapped, gamma = 1, v = V)
# policy_estimate = action_selection(Q)
# env = gym.make('FrozenLake-v1', render_mode='human')
# render(env, policy_estimate)
# env.close()

# %%
from RLalgs.vi import value_iteration
V, policy, numIterations = value_iteration(env = env.unwrapped, gamma = 1, max_iteration = 500, theta = 1e-7)
print('State values:')
print(V)
print('Number of iterations to converge =', numIterations)

# %%
#Uncomment and run the following to evaluate your result, comment them when you generate the pdf
# import numpy as np

# if not hasattr(np, "bool8"):
#     np.bool8 = np.bool_
# Q = action_evaluation(env = env.unwrapped, gamma = 1, v = V)
# policy_estimate = action_selection(Q)
# env = gym.make('FrozenLake-v1', render_mode='human')
# render(env, policy_estimate)
# env.close()

# %%
from RLalgs.ql import QLearning
Q = QLearning(env = env.unwrapped, num_episodes = 1000, gamma = 1, lr = 0.1, e = 0.1)
print('Action values:')
print(Q)

# %%
#Uncomment the following to evaluate your result, comment them when you generate the pdf
# import numpy as np

# if not hasattr(np, "bool8"):
#     np.bool8 = np.bool_
# env = gym.make('FrozenLake-v1', render_mode='human')
# policy_estimate = action_selection(Q)
# render(env, policy_estimate)
# env.close()

# %%
from RLalgs.sarsa import SARSA
Q = SARSA(env = env.unwrapped, num_episodes = 1000, gamma = 1, lr = 0.1, e = 0.1)
print('Action values:')
print(Q)

# %%
#Uncomment the following to evaluate your result, comment them when you generate the pdf
# env = gym.make('FrozenLake-v1', render_mode='human')
# policy_estimate = action_selection(Q)
# render(env, policy_estimate)
# env.close()

# %%
from RLalgs.utils import human_play
#Uncomment and run the following to play the game, comment it when you generate the pdf
#env = gym.make('FrozenLake-v1', render_mode='human')
#human_play(env)
#env.close()

# %%
# Do the experiment and record average reward acquired in each time step
############################
# YOUR CODE STARTS HERE
from RLalgs.utils import estimate, epsilon_greedy
import numpy as np
import random

np.random.seed(6885)

numrun = 2000
numstep = 1000
epsilon_list = [0, 0.01, 0.1]

rewards = np.zeros((numrun, 3, numstep))

for run in range(numrun):
    Q_real = np.zeros(10)
    for i in range(10):
        Q_real[i] = np.random.normal(loc=0, scale=1)

    for j, e in enumerate(epsilon_list):
        Q = np.zeros(10)
        N = np.zeros(10)

        for i in range(1, numstep + 1):
            a = epsilon_greedy(Q, e)
            r = np.random.normal(loc=Q_real[a], scale=1)

            N[a] += 1
            Q[a] = estimate(Q[a], 1 / N[a], r)
            rewards[run, j, i - 1] = r

average_rewards = np.mean(rewards, axis=0)

# YOUR CODE ENDS HERE
############################

# %%
# Plot the average reward
############################
# YOUR CODE STARTS HERE
from matplotlib import pyplot as plt

e = [0,0.01,0.1]
for i in range(3):
  plt.plot(range(1000),average_rewards[i],label=str(e[i]))
  plt.legend()
plt.title('Average reward')
plt.xlabel('time step')
plt.ylabel('average reward')
plt.show()
# YOUR CODE ENDS HERE
############################
