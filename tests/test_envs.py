"""Environments and exact dynamic programming, checked against known values."""
import numpy as np
import pytest

from fxtd.envs import DOWN, FROZEN_LAKE_8x8, LEFT, RIGHT, UP, chain, frozen_lake, random_walk
from fxtd.mdp import (evaluate_policy, expected_steps, greedy_policy, q_from_v, success_probability, tied_states,
                      uniform_policy, value_iteration)


def test_random_walk_true_values_and_remaining_steps():
    mdp = random_walk()
    pol = uniform_policy(mdp)
    v = evaluate_policy(mdp, pol, 1.0)
    assert np.allclose(v[1:6], np.arange(1, 6) / 6)            # Lecture 5, slide 14
    assert v[0] == 0 and v[6] == 0
    assert np.allclose(expected_steps(mdp, pol, 1.0)[1:6], [5, 8, 9, 8, 5])
    assert mdp.start_states.tolist() == [3]                    # C
    assert mdp.state_names[1:6] == ("A", "B", "C", "D", "E")


def test_sampling_rule():
    mdp = random_walk()
    assert mdp.cum_thresholds[3, 0].tolist() == [0.5]
    assert mdp.sample_outcome(3, 0, 0.0) == 0 and mdp.sample_outcome(3, 0, 0.49999) == 0     # left
    assert mdp.sample_outcome(3, 0, 0.5) == 1 and mdp.sample_outcome(3, 0, 0.99999) == 1     # right
    lake = frozen_lake()
    assert np.allclose(lake.cum_thresholds[0, 0], [1 / 3, 2 / 3])
    assert [lake.sample_outcome(0, 0, u) for u in (0.0, 0.33, 0.34, 0.66, 0.67, 0.999)] == [0, 0, 1, 1, 2, 2]
    det = frozen_lake(slippery=False)
    assert det.n_outcomes == 1 and det.sample_outcome(0, RIGHT, 0.7) == 0


def test_frozen_lake_layout():
    lake = frozen_lake()
    assert lake.n_states == 16 and lake.n_actions == 4
    assert np.flatnonzero(lake.terminal).tolist() == [5, 7, 11, 12, 15]
    assert lake.goal_states == (15,)
    assert lake.start_states.tolist() == [0, 1, 2, 3, 4, 6, 8, 9, 10, 13, 14]
    # state 0, action LEFT: outcomes in gym's order UP, LEFT, DOWN -> states 0, 0, 4
    assert lake.next_state[0, LEFT].tolist() == [0, 0, 4]
    # state 14, action RIGHT: DOWN, RIGHT, UP -> 14, 15 (goal, reward 1), 10
    assert lake.next_state[14, RIGHT].tolist() == [14, 15, 10]
    assert lake.reward[14, RIGHT].tolist() == [0.0, 1.0, 0.0]
    assert lake.next_state[14, DOWN].tolist() == [13, 14, 15] and lake.next_state[14, UP].tolist() == [15, 10, 13]


def test_frozen_lake_matches_gymnasium():
    """The table must equal FrozenLake-v1's own model, outcome by outcome and in the same order."""
    gym = pytest.importorskip("gymnasium")
    for kwargs, mdp in (({}, frozen_lake()), ({"is_slippery": False}, frozen_lake(slippery=False)),
                        ({"map_name": "8x8"}, frozen_lake(desc=FROZEN_LAKE_8x8))):
        env = gym.make("FrozenLake-v1", **kwargs).unwrapped
        assert env.observation_space.n == mdp.n_states and env.action_space.n == mdp.n_actions
        for s in range(mdp.n_states):
            for a in range(mdp.n_actions):
                theirs = env.P[s][a]
                if mdp.terminal[s]:
                    assert [(float(p), int(s2), float(r), bool(d)) for p, s2, r, d in theirs] == [(1.0, s, 0.0, True)]
                    continue
                ours = [(float(mdp.prob[s, a, k]), int(mdp.next_state[s, a, k]), float(mdp.reward[s, a, k]),
                         bool(mdp.terminal[mdp.next_state[s, a, k]])) for k in range(mdp.n_outcomes)]
                assert len(theirs) == len(ours)
                for (p, s2, r, d), (p0, s20, r0, d0) in zip(theirs, ours):
                    assert abs(float(p) - p0) < 1e-12 and (int(s2), float(r), bool(d)) == (s20, r0, d0)


def test_frozen_lake_optimal_values_match_hw3():
    """gamma = 1: the values printed in the HW3 notebook, which are k/17 exactly."""
    lake = frozen_lake()
    q, v, _ = value_iteration(lake, 1.0, tol=1e-14)
    want = np.zeros(16)
    want[[0, 1, 2, 3, 4, 8, 9]] = 14 / 17
    want[6], want[10], want[13], want[14] = 9 / 17, 13 / 17, 15 / 17, 16 / 17
    assert np.allclose(v, want, atol=1e-9)
    pol = greedy_policy(np.round(q, 9), "first")
    hw3_policy = [0, 3, 3, 3, 0, 0, 0, 0, 3, 1, 0, 0, 0, 2, 1, 0]
    live = ~lake.terminal
    assert pol.argmax(-1)[live].tolist() == [a for a, ok in zip(hw3_policy, live) if ok]
    # the chance of ever reaching the goal under the optimal policy is V*(0)
    assert abs(success_probability(lake, pol, 0, horizon=None) - 14 / 17) < 1e-9
    assert success_probability(lake, pol, 0, horizon=100) < 14 / 17


def test_greedy_policy_and_ties():
    lake = frozen_lake()
    zero = np.zeros((16, 4))
    first = greedy_policy(zero, "first")
    assert np.array_equal(first.argmax(-1), np.zeros(16)) and np.allclose(first.sum(-1), 1)
    assert np.allclose(greedy_policy(zero, "random"), 0.25)
    assert tied_states(zero, lake) == 11
    # all-LEFT never leaves the first column and ends in the hole at 12
    assert success_probability(lake, first, 0, horizon=None) < 1e-12
    q = np.zeros((2, 16, 4)); q[1, :, RIGHT] = 1.0
    assert tied_states(q, lake).tolist() == [11, 0]
    assert greedy_policy(q, "random")[1, 3].tolist() == [0, 0, 1, 0]


def test_chain_and_reward_shift():
    mdp = chain(6)
    pol = uniform_policy(mdp)
    assert np.allclose(evaluate_policy(mdp, pol, 1.0)[1:7], 1.0)
    assert np.allclose(expected_steps(mdp, pol, 1.0)[1:7], [6, 5, 4, 3, 2, 1])
    assert np.allclose(evaluate_policy(mdp, pol, 0.5)[1:7], 0.5 ** np.arange(5, -1, -1))
    # a constant reward shift c moves v_pi by c times the expected (discounted) number of steps
    walk, c = random_walk(), -0.3
    for gamma in (1.0, 0.9):
        p = uniform_policy(walk)
        shifted = evaluate_policy(walk.with_reward_shift(c), p, gamma)
        assert np.allclose(shifted, evaluate_policy(walk, p, gamma) + c * expected_steps(walk, p, gamma))


def test_q_from_v_ignores_terminal_values():
    lake = frozen_lake()
    q = q_from_v(lake, np.ones(16), 1.0)
    # HW3's helper bootstraps from the goal as well and prints 4/3 at state 14; here a terminal
    # state is worth 0, so entering the goal gives 1 + 0
    assert np.allclose(q[14], 1.0)
    # state 4, RIGHT: outcomes 8, 5 (hole), 0 -> (1 + 0 + 1) / 3
    assert np.isclose(q[4, RIGHT], 2 / 3)


def test_cliff_walking_layout_and_optimum():
    from fxtd.envs import CLIFF_DOWN, CLIFF_RIGHT, CLIFF_UP, cliff_walking
    from fxtd.mdp import finite_horizon_return

    cw = cliff_walking()
    assert cw.n_states == 48 and cw.n_actions == 4 and cw.n_outcomes == 1
    assert np.flatnonzero(cw.terminal).tolist() == [47] and cw.goal_states == (47,)
    assert cw.start_states.tolist() == [36]
    # from the start: RIGHT walks off the cliff (-100, back to the start), UP costs -1
    assert cw.next_state[36, CLIFF_RIGHT, 0] == 36 and cw.reward[36, CLIFF_RIGHT, 0] == -100.0
    assert cw.next_state[36, CLIFF_UP, 0] == 24 and cw.reward[36, CLIFF_UP, 0] == -1.0
    # above the cliff: DOWN falls; the cell above the goal: DOWN reaches it
    assert cw.next_state[25, CLIFF_DOWN, 0] == 36 and cw.reward[25, CLIFF_DOWN, 0] == -100.0
    assert cw.next_state[35, CLIFF_DOWN, 0] == 47 and cw.reward[35, CLIFF_DOWN, 0] == -1.0
    q, v, _ = value_iteration(cw, 1.0)
    assert v[36] == pytest.approx(-13.0)                       # up, 11 to the right, down
    assert q.min() == pytest.approx(-113.0)                    # into the cliff from next to the start
    best = greedy_policy(np.round(q, 9), "first")
    assert finite_horizon_return(cw, best, 36, 100) == pytest.approx(-13.0)
    # a policy that always moves UP never terminates: -1 per step for the whole horizon
    up = np.zeros((48, 4)); up[:, CLIFF_UP] = 1.0
    assert finite_horizon_return(cw, up, 36, 100) == pytest.approx(-100.0)
    # a per-step penalty leaves the shortest path optimal
    q_pen, _, _ = value_iteration(cw.with_reward_shift(-0.5), 1.0)
    assert (greedy_policy(np.round(q_pen, 9), "first")[~cw.terminal] == best[~cw.terminal]).all()


def test_cliff_walking_matches_gymnasium():
    """Same table as gymnasium's CliffWalking-v1 (skipped when gymnasium is not installed)."""
    gym = pytest.importorskip("gymnasium")
    from fxtd.envs import cliff_walking

    env = gym.make("CliffWalking-v1").unwrapped
    cw = cliff_walking()
    for s in range(48):
        for a in range(4):
            (p, s2, r, term), = env.P[s][a]
            assert p == 1.0 and int(s2) == cw.next_state[s, a, 0] and float(r) == cw.reward[s, a, 0]
            assert bool(term) == bool(cw.terminal[s2])


def test_finite_horizon_return_matches_success_probability():
    """On FrozenLake the only reward is 1 on reaching the goal, so the two scores coincide."""
    from fxtd.mdp import finite_horizon_return

    lake = frozen_lake()
    q, _, _ = value_iteration(lake, 0.95)
    for tie in ("first", "random"):
        pol = greedy_policy(np.round(q, 9), tie)
        assert finite_horizon_return(lake, pol, 0, 100) == pytest.approx(float(success_probability(lake, pol, 0, 100)))
    batch = np.stack([greedy_policy(np.round(q, 9), "first"), uniform_policy(lake)])
    out = finite_horizon_return(lake, batch, 0, 100)
    assert out.shape == (2,) and out[1] == pytest.approx(float(success_probability(lake, batch[1], 0, 100)))


def test_trading_task():
    """The estimated trading MDP: a proper model whose optimum is to stay long."""
    from fxtd.envs import FLAT, LONG, trading
    from fxtd.mdp import discounted_start_value
    from fxtd.td0 import _reward_int

    m = trading()
    assert m.n_states == 12 and m.n_actions == 2 and m.n_outcomes == 120 and not m.terminal.any()
    assert np.allclose(m.prob.sum(-1), 1.0) and (m.prob >= 0).all()
    # the market does not react to the agent; the next position is the action
    assert np.array_equal(m.prob[:, FLAT], m.prob[:, LONG]) and np.array_equal(m.prob[0], m.prob[1])
    assert (m.next_state[:, LONG] % 2 == LONG).all() and (m.next_state[:, FLAT] % 2 == FLAT).all()
    # a flat agent that stays flat earns nothing; changing position costs 10 basis points
    assert (m.reward[0::2, FLAT] == 0).all() and np.allclose(m.reward[1::2, FLAT], -0.001)
    assert np.allclose(m.reward[0::2, LONG], m.reward[1::2, LONG] - 0.001)
    gamma = 64881 / 65536
    q, v, _ = value_iteration(m, gamma)
    assert (q[:, LONG] > q[:, FLAT]).all()                    # buy and hold is optimal in this model
    hold = np.zeros((12, 2)); hold[:, LONG] = 1.0
    flat = np.zeros((12, 2)); flat[:, FLAT] = 1.0
    assert discounted_start_value(m, hold, gamma) == pytest.approx(v.mean())
    assert discounted_start_value(m, flat, gamma) == pytest.approx(-0.0005)    # half the states pay the cost once
    assert discounted_start_value(m, np.stack([hold, flat]), gamma).shape == (2,)
    # real-valued rewards are rounded to the grid instead of being rejected
    r8 = _reward_int(m, 8)
    assert r8.dtype == np.int64 and np.abs(r8 / 256.0 - m.reward).max() <= 1 / 512 + 1e-12
    with pytest.raises(ValueError):
        _reward_int(random_walk().with_reward_shift(0.3), 2)
