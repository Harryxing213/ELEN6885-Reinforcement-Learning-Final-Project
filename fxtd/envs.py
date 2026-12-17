"""Self-contained environments (no gym needed), built as explicit transition tables.

* :func:`random_walk`  -- the A..E random walk of Lecture 5 / Sutton & Barto Example 6.2.
* :func:`frozen_lake`  -- FrozenLake, same map and dynamics as ``FrozenLake-v1`` (HW3).
* :func:`chain`        -- a deterministic corridor, where the dead-zone bound is attained.
* :func:`cliff_walking` -- the cliff of Sutton & Barto Example 6.6, as in ``CliffWalking-v1``.
* :func:`trading`      -- a continuing trading task estimated from daily stock prices.
"""

from __future__ import annotations

import numpy as np

from .mdp import TabularMDP

LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
FROZEN_LAKE_4x4 = ("SFFF", "FHFH", "FFFH", "HFFG")
FROZEN_LAKE_8x8 = (
    "SFFFFFFF",
    "FFFFFFFF",
    "FFFHFFFF",
    "FFFFFHFF",
    "FFFHFFFF",
    "FHHFFFHF",
    "FHFFHFHF",
    "FFFHFFFG",
)


def random_walk(n=5):
    """Random walk with ``n`` non-terminal states (default A..E) and one action.

    State 0 is the left terminal, states 1..n are the walk (A = 1), state n + 1 is the right
    terminal.  Each step moves left or right with probability 1/2; the reward is 1 on entering
    the right terminal and 0 otherwise.  With gamma = 1 the true values are k / (n + 1).
    Episodes start in the middle state.
    """
    num_states = n + 2
    next_state = np.zeros((num_states, 1, 2), dtype=np.int64)
    prob = np.zeros((num_states, 1, 2))
    reward = np.zeros((num_states, 1, 2))
    for state in range(1, n + 1):
        next_state[state, 0] = (state - 1, state + 1)
        prob[state, 0] = (0.5, 0.5)
        reward[state, 0, 1] = 1.0 if state + 1 == n + 1 else 0.0
    terminal = np.zeros(num_states, dtype=bool)
    terminal[[0, n + 1]] = True
    names = ("L",) + tuple(chr(ord("A") + i) for i in range(n)) + ("R",)
    return TabularMDP(
        name=f"random_walk_{n}",
        next_state=next_state,
        prob=prob,
        reward=reward,
        terminal=terminal,
        start_states=np.array([(n + 1) // 2]),
        goal_states=(n + 1,),
        state_names=names,
        action_names=("step",),
    )


def frozen_lake(desc=FROZEN_LAKE_4x4, slippery=True):
    """FrozenLake as in gym / gymnasium ``FrozenLake-v1``.

    Actions: LEFT 0, DOWN 1, RIGHT 2, UP 3.  When slippery, the move is the intended direction
    or one of the two perpendicular ones, 1/3 each, listed in the order (a-1, a, a+1) mod 4 as
    in gym's ``env.P``.  Reward 1 on entering G, 0 otherwise; H and G are terminal.
    ``start_states`` holds every non-terminal state (the HW3 rule for training episodes);
    evaluation starts from state 0.
    """
    desc = tuple(desc)
    num_rows, num_columns = len(desc), len(desc[0])
    num_states, num_actions = num_rows * num_columns, 4
    cell = [desc[state // num_columns][state % num_columns] for state in range(num_states)]

    def move(state, action):
        row, column = divmod(state, num_columns)
        if action == LEFT:
            column = max(column - 1, 0)
        elif action == DOWN:
            row = min(row + 1, num_rows - 1)
        elif action == RIGHT:
            column = min(column + 1, num_columns - 1)
        else:
            row = max(row - 1, 0)
        return row * num_columns + column

    num_outcomes = 3 if slippery else 1
    next_state = np.zeros((num_states, num_actions, num_outcomes), dtype=np.int64)
    prob = np.zeros((num_states, num_actions, num_outcomes))
    reward = np.zeros((num_states, num_actions, num_outcomes))
    terminal = np.array([ch in "HG" for ch in cell])
    for state in range(num_states):
        if terminal[state]:
            continue
        for action in range(num_actions):
            moves = [(action - 1) % 4, action, (action + 1) % 4] if slippery else [action]
            for outcome, chosen_action in enumerate(moves):
                next_index = move(state, chosen_action)
                next_state[state, action, outcome] = next_index
                prob[state, action, outcome] = 1.0 / num_outcomes
                reward[state, action, outcome] = 1.0 if cell[next_index] == "G" else 0.0
    goals = tuple(state for state in range(num_states) if cell[state] == "G")
    return TabularMDP(
        name=f"frozen_lake_{num_rows}x{num_columns}" + ("" if slippery else "_det"),
        next_state=next_state,
        prob=prob,
        reward=reward,
        terminal=terminal,
        start_states=np.flatnonzero(~terminal),
        goal_states=goals,
        state_names=tuple(str(state) for state in range(num_states)),
        action_names=("LEFT", "DOWN", "RIGHT", "UP"),
        info={"desc": desc, "slippery": slippery, "eval_start": 0},
    )


def chain(n=10, step_reward=0.0, final_reward=1.0):
    """Deterministic corridor: states 1..n move right one step at a time into the terminal n + 1.

    State 0 is an unused terminal so that the indexing matches :func:`random_walk`.  Every
    sample TD error equals the Bellman residual here, so round-to-nearest always stalls and the
    final error can reach (LSB / (2 alpha)) times the number of remaining steps.
    """
    num_states = n + 2
    next_state = np.zeros((num_states, 1, 1), dtype=np.int64)
    prob = np.zeros((num_states, 1, 1))
    reward = np.zeros((num_states, 1, 1))
    for state in range(1, n + 1):
        next_state[state, 0, 0] = state + 1
        prob[state, 0, 0] = 1.0
        reward[state, 0, 0] = final_reward if state == n else step_reward
    terminal = np.zeros(num_states, dtype=bool)
    terminal[[0, n + 1]] = True
    return TabularMDP(
        name=f"chain_{n}",
        next_state=next_state,
        prob=prob,
        reward=reward,
        terminal=terminal,
        start_states=np.array([1]),
        goal_states=(n + 1,),
        state_names=tuple(str(state) for state in range(num_states)),
        action_names=("step",),
    )


CLIFF_UP, CLIFF_RIGHT, CLIFF_DOWN, CLIFF_LEFT = 0, 1, 2, 3


def cliff_walking(nrow=4, ncol=12):
    """Cliff walking (Sutton & Barto, Example 6.6) with the table of gymnasium's ``CliffWalking-v1``.

    Actions: UP 0, RIGHT 1, DOWN 2, LEFT 3.  The start is the bottom-left cell and the goal the
    bottom-right one; the cells between them are the cliff.  Every step costs -1.  Stepping into
    the cliff costs -100 and puts the agent back on the start cell without ending the episode.
    Only the goal is terminal.  With gamma = 1 the optimal return from the start is -(ncol + 1).
    """
    num_states, num_actions = nrow * ncol, 4
    start, goal = (nrow - 1) * ncol, nrow * ncol - 1
    cliff = set(range(start + 1, goal))
    next_state = np.zeros((num_states, num_actions, 1), dtype=np.int64)
    prob = np.ones((num_states, num_actions, 1))
    reward = np.full((num_states, num_actions, 1), -1.0)
    for state in range(num_states):
        row, column = divmod(state, ncol)
        for action, (row_delta, column_delta) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
            next_row, next_column = min(max(row + row_delta, 0), nrow - 1), min(
                max(column + column_delta, 0), ncol - 1
            )
            next_index = next_row * ncol + next_column
            if next_index in cliff:
                next_state[state, action, 0], reward[state, action, 0] = start, -100.0
            else:
                next_state[state, action, 0] = next_index
    terminal = np.zeros(num_states, dtype=bool)
    terminal[goal] = True
    return TabularMDP(
        name=f"cliff_walking_{nrow}x{ncol}",
        next_state=next_state,
        prob=prob,
        reward=reward,
        terminal=terminal,
        start_states=np.array([start]),
        goal_states=(goal,),
        state_names=tuple(str(state) for state in range(num_states)),
        action_names=("UP", "RIGHT", "DOWN", "LEFT"),
        info={"eval_start": start, "cliff": tuple(sorted(cliff))},
    )


FLAT, LONG = 0, 1


def trading(cost=0.001, model_path=None):
    """Continuing trading task estimated from daily prices (``experiments/build_trading_mdp.py``).

    State = 2 * market_state + position, with six market states (volatility regime x trend) and
    position flat (0) or long (1).  Action: the position held over the next day, FLAT 0 or LONG 1.
    Reward: the next day's log return if long, minus ``cost`` when the position changes.  The next
    market state and the return are drawn from their empirical joint distribution given the market
    state (120 outcomes); the market does not react to the agent.  There are no terminal states.
    Rewards are real numbers, so a fixed-point learner rounds them to its grid.
    """
    import json
    import pathlib

    path = (
        pathlib.Path(model_path)
        if model_path
        else pathlib.Path(__file__).parent / "data" / "trading_mdp.json"
    )
    model = json.loads(path.read_text(encoding="utf-8"))
    market_probabilities, market_returns = np.array(model["prob"]), np.array(
        model["reward"]
    )  # [6, K]
    num_markets, num_outcomes = market_probabilities.shape
    bins = num_outcomes // num_markets
    num_states, num_actions = 2 * num_markets, 2
    next_state = np.zeros((num_states, num_actions, num_outcomes), dtype=np.int64)
    prob = np.zeros((num_states, num_actions, num_outcomes))
    reward = np.zeros((num_states, num_actions, num_outcomes))
    for market_state in range(num_markets):
        for position in (FLAT, LONG):
            state = 2 * market_state + position
            for action in (FLAT, LONG):
                next_state[state, action] = 2 * (np.arange(num_outcomes) // bins) + action
                prob[state, action] = market_probabilities[market_state]
                reward[state, action] = action * market_returns[market_state] - cost * abs(
                    action - position
                )
    names = tuple(
        f"{market_info['volatility']}-vol/{market_info['trend']}/{'long' if position else 'flat'}"
        for market_info in model["market_states"]
        for position in (0, 1)
    )
    return TabularMDP(
        name="trading",
        next_state=next_state,
        prob=prob,
        reward=reward,
        terminal=np.zeros(num_states, dtype=bool),
        start_states=np.arange(num_states),
        goal_states=(),
        state_names=names,
        action_names=("FLAT", "LONG"),
        info={
            "eval_start": 0,
            "reward_rounding": "nearest",
            "cost": cost,
            "model": {k: model[k] for k in ("tickers", "first_day", "last_day", "transitions")},
        },
    )
