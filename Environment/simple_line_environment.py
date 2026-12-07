import random

LEFT = 0
RIGHT = 1
ACTION = [LEFT,RIGHT]
class RandomWalkEnv:
    '''0 <-> 1 <-> 2 <-> 3 <-> 4 <-> 5 <-> 6'''
    def __init__(self):
        self.state = None
    def reset(self):
        self.state = 3
        return self.state
    def get_state(self):
        return self.state
    def step(self, action):
        '''Conduct an action'''
        '''input: action'''
        '''output: next_state, reward, done'''
        if self.state is None:
            raise RuntimeError("Reset the environment to start a new episode")
        if self.state in (0,6):
            raise RuntimeError("Episode ends, please reset the environment")
        if action not in ACTION:
            raise RuntimeError("Invalid action")
        if action == LEFT:
            self.state -= 1
        elif action == RIGHT:
            self.state += 1

        reward = 1.0 if self.state == 6 else 0.0
        done = self.state in (0,6)
        return self.state, reward, done

def main():
    env = RandomWalkEnv()
    rng = random.Random(6885)
    num_episodes = 3
    for episode in range(1, num_episodes+1):
        state = env.reset()
        done = False
        total_reward = 0.0
        trajectory = [state]

        while not done:
            action = rng.choice([LEFT,RIGHT])
            next_state, reward, done = env.step(action)
            trajectory.append(next_state)
            total_reward += reward
            state = next_state

        path = " -> ".join(str(s) for s in trajectory)

        print(f" Episode Index: {episode} ")
        print(f"Trajectory: {path}")
        print(f"Total Reward: {total_reward}")

if __name__ == '__main__':
    main()