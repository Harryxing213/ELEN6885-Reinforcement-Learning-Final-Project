import numpy as np
from RLalgs.utils import epsilon_greedy
import random

def SARSA(env, num_episodes, gamma, lr, e):
    """
    Implement the SARSA algorithm following epsilon-greedy exploration.

    Inputs:
    env: OpenAI Gym environment 
            env.P: dictionary
                    P[state][action] are tuples of tuples tuples with (probability, nextstate, reward, terminal)
                    probability: float
                    nextstate: int
                    reward: float
                    terminal: boolean
            env.observation_space.n: int
                    number of states
            env.action_space.n: int
                    number of actions
    num_episodes: int
            Number of episodes of training
    gamma: float
            Discount factor.
    lr: float
            Learning rate.
    e: float
            Epsilon value used in the epsilon-greedy method.

    Outputs:
    Q: numpy.ndarray
            State-action values
    """
    
    Q = np.zeros((env.observation_space.n, env.action_space.n))
   
    #TIPS: Call function epsilon_greedy without setting the seed
    #      Choose the first state of each episode randomly for exploration.
    ############################
    # YOUR CODE STARTS HERE
    for _ in range(num_episodes):
        s = np.random.randint(env.observation_space.n)
        a = epsilon_greedy(Q[s, :], e)
        while True:
            transition = env.P[s][a]
            probability = [item[0] for item in transition]
            idx = np.random.choice(len(probability),p = probability)
            p, nextstate, r, terminal = transition[idx]
            next_a = epsilon_greedy(Q[nextstate,:],e)
            if terminal:
                target = r
            else:
                target = r + gamma*(Q[nextstate,next_a])
            Q[s,a] += lr*(target - Q[s,a])
            if terminal:
                break
            s = nextstate
            a = next_a
    # YOUR CODE ENDS HERE
    ############################

    return Q