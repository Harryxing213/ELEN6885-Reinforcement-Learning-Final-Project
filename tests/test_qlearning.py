"""Q-learning: scalar reference vs batch engine vs float-rounding model, ties, evaluation, sandwich."""
import math

import numpy as np
import pytest

from fxtd import Cell, evaluate_greedy, frozen_lake, qlearning_batch, qlearning_scalar, value_iteration
from fxtd.fixedpoint import MODES, NEAREST, STOCHASTIC, TRUNCATE
from fxtd.mdp import greedy_policy, success_probability, uniform_policy
from fxtd.qlearning import U_ACTION, U_EPS, U_OUTCOME, U_ROUND, U_START, U_TIE, WIDTH
from fxtd.streams import UniformStream
from fxtd.theory import ERROR_RANGE

LAKE = frozen_lake()


def float_rounding_model(mdp, cell, seed, n_episodes, max_steps=100, cb=16):
    """Quick-check style Q-learning: float arithmetic, then round the new value to the grid."""
    alpha = cell.alpha_q(cb) / 2.0 ** cb
    gamma = cell.gamma_q(cb) / 2.0 ** cb
    scale = 2.0 ** cell.fl
    stream = UniformStream(seed, WIDTH)
    starts = mdp.start_states
    Q = np.zeros((mdp.n_states, mdp.n_actions))
    t = 0
    for _ in range(n_episodes):
        s = None
        for _step in range(max_steps):
            u = stream.row(t); t += 1
            if s is None:
                s = int(starts[int(u[U_START] * len(starts))])
            if u[U_EPS] < cell.eps:
                a = int(u[U_ACTION] * mdp.n_actions)
            elif cell.tie == "first":
                a = int(np.argmax(Q[s]))
            else:
                idx = np.flatnonzero(Q[s] == Q[s].max())
                a = int(idx[int(u[U_TIE] * len(idx))])
            s2 = int(mdp.next_state[s, a, mdp.sample_outcome(s, a, u[U_OUTCOME])])
            r = 1.0 if s2 in mdp.goal_states else 0.0
            target = r if mdp.terminal[s2] else r + gamma * Q[s2].max()
            y = (Q[s, a] + alpha * (target - Q[s, a])) * scale
            if cell.mode == NEAREST:
                y = math.floor(y + 0.5)
            elif cell.mode == TRUNCATE:
                y = math.floor(y)
            else:
                f = math.floor(y)
                y = f + (math.floor(u[U_ROUND] * 2.0 ** (2 * cb)) < (y - f) * 2.0 ** (2 * cb))
            Q[s, a] = y / scale
            s = s2
            if mdp.terminal[s]:
                break
    return Q


@pytest.mark.parametrize("mode", [TRUNCATE, NEAREST, STOCHASTIC])
@pytest.mark.parametrize("tie", ["first", "random"])
@pytest.mark.parametrize("fl", [6, 10])
def test_integer_engine_equals_float_rounding_model(mode, tie, fl):
    cell = Cell(alpha=0.1, gamma=0.95, fl=fl, mode=mode, tie=tie)
    ref = float_rounding_model(LAKE, cell, seed=3, n_episodes=400)
    got = qlearning_scalar(LAKE, cell, seed=3, n_episodes=400)
    assert np.array_equal(got["q_final"], ref)
    assert got["saturations"] == 0


def test_batch_equals_scalar_bit_for_bit():
    cells = [Cell(alpha=0.1, gamma=0.95, fl=fl, mode=m, tie=tie, eps=eps)
             for fl in (5, 8) for m in MODES for tie in ("first", "random") for eps in (0.1, 0.3)]
    seeds = [0, 7, 21]
    batch = qlearning_batch(LAKE, cells, seeds, 150, max_steps=40)
    for i, cell in enumerate(cells):
        for j, seed in enumerate(seeds):
            one = qlearning_scalar(LAKE, cell, seed, 150, max_steps=40)
            assert batch["raw_final"][i, j].tolist() == one["raw_final"]
            assert batch["steps"][i, j] == one["steps"] and batch["saturations"][i, j] == one["saturations"]
            assert batch["err_sum"][i, j] == one["err_sum"]


def test_batch_equals_scalar_float_cells():
    cells = [Cell(alpha=0.1, gamma=0.95, tie=tie) for tie in ("first", "random")] + [Cell(alpha=0.5, gamma=0.9, eps=0.5)]
    seeds = [1, 2]
    batch = qlearning_batch(LAKE, cells, seeds, 300)
    for i, cell in enumerate(cells):
        for j, seed in enumerate(seeds):
            one = qlearning_scalar(LAKE, cell, seed, 300)
            assert np.array_equal(batch["q_final"][i, j], one["q_final"])
    with pytest.raises(ValueError):
        qlearning_batch(LAKE, [Cell(0.1, 0.95), Cell(0.1, 0.95, fl=8)], seeds, 5)


def test_float_qlearning_learns_the_lake():
    """Sanity: floating-point Q-learning gets well above the random policy's success rate."""
    cells = [Cell(alpha=0.1, gamma=0.95, tie="random")]
    out = qlearning_batch(LAKE, cells, range(8), 4000)
    success = evaluate_greedy(LAKE, out["q_final"], "random")["success"]
    random_rate = success_probability(LAKE, uniform_policy(LAKE), 0, 100)
    assert success.mean() > 0.3 > 10 * random_rate


def test_evaluate_greedy_exact():
    q_star, _, _ = value_iteration(LAKE, 0.95)
    res = evaluate_greedy(LAKE, q_star, "first")
    best = success_probability(LAKE, greedy_policy(q_star, "first"), 0, 100)
    assert res["success"] == best
    # one structural tie: at state 6 (holes on both sides) LEFT and RIGHT have the same outcomes
    assert res["tied"] == 1 and q_star[6, 0] == q_star[6, 2] > max(q_star[6, 1], q_star[6, 3])
    assert 0.70 < best < 0.75                               # optimal for gamma = 0.95, 100-step cap
    zero = np.zeros((16, 4))
    assert evaluate_greedy(LAKE, zero, "first")["success"] < 1e-12          # all-LEFT ends in a hole
    r = evaluate_greedy(LAKE, zero, "random")
    assert r["tied"] == 11 and 0.005 < r["success"] < 0.03                  # uniformly random policy
    # Monte-Carlo cross-check of the exact evaluator
    rng = np.random.default_rng(0)
    pol = greedy_policy(q_star, "first").argmax(-1)
    wins = 0
    for _ in range(20000):
        s = 0
        for _step in range(100):
            s = int(LAKE.next_state[s, pol[s], rng.integers(3)])
            if LAKE.terminal[s]:
                wins += s == 15
                break
    assert abs(wins / 20000 - best) < 4 * math.sqrt(best * (1 - best) / 20000)


@pytest.mark.parametrize("mode", MODES)
def test_proposition3_sandwich_for_qlearning(mode):
    """On the transitions the fixed-point learner actually experiences,
    Q^(c_lo) <= Q_fixed <= Q^(c_hi), where Q^(c) is float Q-learning with rewards r + c,
    c_lo = -e_hi * lsb / alpha and c_hi = -e_lo * lsb / alpha."""
    fl = 7
    cell = Cell(alpha=0.1, gamma=0.95, fl=fl, mode=mode, tie="random")
    a, g, lsb = cell.alpha_q() / 65536.0, cell.gamma_q() / 65536.0, 2.0 ** -fl
    e_lo, e_hi = ERROR_RANGE[mode]
    c_lo, c_hi = -e_hi * lsb / a, -e_lo * lsb / a
    q_lo, q_hi = np.zeros((16, 4)), np.zeros((16, 4))
    worst = [0.0]

    def hook(t, s, act, r_int, s2, term, Q):
        r = r_int * lsb
        for q, c in ((q_lo, c_lo), (q_hi, c_hi)):
            q[s, act] += a * (r + c + (0.0 if term else g * q[s2].max()) - q[s, act])
        qf = np.asarray(Q, dtype=float) * lsb
        worst[0] = max(worst[0], float(np.max(q_lo - qf)), float(np.max(qf - q_hi)))

    out = qlearning_scalar(LAKE, cell, seed=9, n_episodes=600, hook=hook)
    assert out["saturations"] == 0 and worst[0] <= 1e-9
