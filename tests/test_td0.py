"""TD(0): scalar reference vs batch engine vs an independent float-rounding model, and Theorem 1."""
import math

import numpy as np
import pytest

from fxtd import Cell, chain, frozen_lake, random_walk, td0_batch, td0_scalar, uniform_policy
from fxtd.fixedpoint import MODES, NEAREST, STOCHASTIC, TRUNCATE
from fxtd.streams import UniformStream
from fxtd.td0 import U_ACTION, U_OUTCOME, U_ROUND, U_START, WIDTH
from fxtd.theory import ERROR_RANGE, is_frozen

WALK = random_walk()
WALK_POLICY = uniform_policy(WALK)


def float_rounding_model(mdp, policy, cell, seed, n_episodes, v0, cb=16):
    """The Nov 13 quick-check style: float arithmetic, then round the new value to the grid.

    Written independently of the integer data path.  All quantities are dyadic rationals well
    inside 53 bits, so float64 is exact here and the result must equal the integer engine.
    """
    alpha = cell.alpha_q(cb) / 2.0 ** cb
    gamma = cell.gamma_q(cb) / 2.0 ** cb
    scale = 2.0 ** cell.fl
    stream = UniformStream(seed, WIDTH)
    pol_thr = np.cumsum(policy, -1)[..., :-1]
    V = np.where(mdp.terminal, 0.0, math.floor(v0 * scale + 0.5) / scale)
    t = 0
    for _ in range(n_episodes):
        s = None
        while True:
            u = stream.row(t); t += 1
            if s is None:
                s = int(mdp.start_states[int(u[U_START] * len(mdp.start_states))])
            a = int(np.sum(u[U_ACTION] >= pol_thr[s]))
            k = mdp.sample_outcome(s, a, u[U_OUTCOME])
            s2 = int(mdp.next_state[s, a, k])
            target = mdp.reward[s, a, k] + (0.0 if mdp.terminal[s2] else gamma * V[s2])
            y = (V[s] + alpha * (target - V[s])) * scale
            if cell.mode == NEAREST:
                y = math.floor(y + 0.5)
            elif cell.mode == TRUNCATE:
                y = math.floor(y)
            else:                                       # stochastic: up with probability frac(y)
                f = math.floor(y)
                y = f + (math.floor(u[U_ROUND] * 2.0 ** (2 * cb)) < (y - f) * 2.0 ** (2 * cb))
            V[s] = y / scale
            s = s2
            if mdp.terminal[s]:
                break
    return V


@pytest.mark.parametrize("mode", [TRUNCATE, NEAREST, STOCHASTIC])
@pytest.mark.parametrize("alpha,gamma,fl", [(0.1, 1.0, 8), (0.01, 1.0, 10), (0.125, 0.9, 6), (0.3, 0.95, 12)])
def test_integer_engine_equals_float_rounding_model(mode, alpha, gamma, fl):
    cell = Cell(alpha=alpha, gamma=gamma, fl=fl, mode=mode)
    for seed in (0, 1):
        ref = float_rounding_model(WALK, WALK_POLICY, cell, seed, 300, v0=0.5)
        got = td0_scalar(WALK, WALK_POLICY, cell, seed, 300, v0=0.5)
        assert np.array_equal(got["v_final"], ref)


def test_batch_equals_scalar_bit_for_bit():
    cells = [Cell(alpha=a, gamma=g, fl=fl, mode=m)
             for a, g in ((0.1, 1.0), (0.01, 1.0), (0.2, 0.9)) for fl in (4, 8, 12) for m in MODES]
    seeds = [0, 5, 11]
    for mdp, pol, v0, cap in ((WALK, WALK_POLICY, 0.5, None), (frozen_lake(), uniform_policy(frozen_lake()), 0.0, 60)):
        batch = td0_batch(mdp, pol, cells, seeds, 250, v0=v0, max_steps=cap, tail_episodes=40)
        for i, cell in enumerate(cells):
            for j, seed in enumerate(seeds):
                one = td0_scalar(mdp, pol, cell, seed, 250, v0=v0, max_steps=cap, tail_episodes=40)
                assert batch["raw_final"][i, j].tolist() == one["raw_final"]
                assert np.array_equal(batch["v_tail_mean"][i, j], one["v_tail_mean"])
                for key in ("n_changes", "tail_changes", "last_change_episode", "saturations", "err_sum", "tail_err_sum"):
                    assert batch[key][i, j] == one[key], key
                assert batch["steps"][j] == one["steps"] and batch["tail_steps"][j] == one["tail_steps"]


def test_batch_equals_scalar_float_cells():
    cells = [Cell(alpha=0.1, gamma=1.0), Cell(alpha=0.01, gamma=0.9), Cell(alpha=0.1, gamma=1.0, reward="ones")]
    seeds = [2, 3]
    batch = td0_batch(WALK, WALK_POLICY, cells, seeds, 400, v0=0.5, tail_episodes=100)
    for i, cell in enumerate(cells):
        for j, seed in enumerate(seeds):
            one = td0_scalar(WALK, WALK_POLICY, cell, seed, 400, v0=0.5, tail_episodes=100)
            assert np.array_equal(batch["v_final"][i, j], one["v_final"])
            assert np.allclose(batch["v_tail_mean"][i, j], one["v_tail_mean"], rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        td0_batch(WALK, WALK_POLICY, [Cell(0.1, 1.0), Cell(0.1, 1.0, fl=8)], seeds, 5)


def test_float_td0_converges_to_true_values():
    out = td0_batch(WALK, WALK_POLICY, [Cell(alpha=0.02, gamma=1.0)], range(20), 6000, v0=0.5, tail_episodes=2000)
    v = out["v_tail_mean"][0].mean(0)
    assert np.allclose(v[1:6], np.arange(1, 6) / 6, atol=0.01)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", ["walk", "lake", "chain"])
def test_theorem1_pathwise_sandwich(mode, case):
    """V_float - (e_hi/alpha) M <= V_fixed <= V_float - (e_lo/alpha) M at every step of every path."""
    mdp, gamma, v0, alpha, fl = {
        "walk": (WALK, 1.0, 0.5, 0.05, 6),
        "lake": (frozen_lake(), 0.95, 0.0, 0.1, 7),
        "chain": (chain(8), 0.9, 0.0, 0.25, 5),
    }[case]
    pol = uniform_policy(mdp)
    cell = Cell(alpha=alpha, gamma=gamma, fl=fl, mode=mode)
    a, g = cell.alpha_q() / 65536.0, cell.gamma_q() / 65536.0
    lsb = 2.0 ** -fl
    lo, hi = ERROR_RANGE[mode]
    vf = np.where(mdp.terminal, 0.0, v0)        # float TD(0) on the same transitions
    m = np.zeros(mdp.n_states)                  # float TD(0) with reward 1 per step, from 0
    worst = [0.0]

    def hook(t, s, r_int, s2, term, V):
        r = r_int * lsb
        vf[s] += a * (r + (0.0 if term else g * vf[s2]) - vf[s])
        m[s] += a * (1.0 + (0.0 if term else g * m[s2]) - m[s])
        v = np.asarray(V, dtype=float) * lsb
        lower, upper = vf - hi * lsb / a * m, vf - lo * lsb / a * m
        worst[0] = max(worst[0], float(np.max(lower - v)), float(np.max(v - upper)))

    out = td0_scalar(mdp, pol, cell, seed=4, n_episodes=400, v0=v0, max_steps=80, hook=hook)
    assert out["saturations"] == 0
    assert worst[0] <= 1e-9


def test_stochastic_rounding_is_unbiased_and_truncation_is_not():
    """Sub-LSB regime: alpha * |delta| << LSB.  Compare with the float run on the same paths."""
    seeds = range(600)
    alpha, fl, n_ep = 1 / 32, 4, 60
    flt = td0_batch(WALK, WALK_POLICY, [Cell(alpha=alpha, gamma=1.0)], seeds, n_ep, v0=0.5)["v_final"][0]
    fx = td0_batch(WALK, WALK_POLICY, [Cell(alpha=alpha, gamma=1.0, fl=fl, mode=m) for m in (STOCHASTIC, TRUNCATE)],
                   seeds, n_ep, v0=0.5)["v_final"]
    d = (fx - flt)[:, :, 1:6]                                   # [mode, seed, state]
    mean, se = d.mean(1), d.std(1, ddof=1) / math.sqrt(len(seeds))
    assert np.all(np.abs(mean[0]) < 4 * se[0])                  # stochastic: no bias
    assert np.all(mean[1] < -10 * se[1])                        # truncation: biased down


def test_dead_zone_freezes_round_to_nearest():
    """alpha = 0.01, 6 fractional bits, V0 = 0.5: every |alpha * delta| is below half an LSB."""
    cell = Cell(alpha=0.01, gamma=1.0, fl=6, mode=NEAREST)
    out = td0_scalar(WALK, WALK_POLICY, cell, seed=0, n_episodes=300, v0=0.5)
    assert out["n_changes"] == 0 and out["raw_final"][1:6] == [32] * 5
    assert is_frozen(WALK, WALK_POLICY, out["raw_final"], cell)
    # with alpha = 0.1 the same table is not frozen and learning proceeds
    cell = Cell(alpha=0.1, gamma=1.0, fl=6, mode=NEAREST)
    assert not is_frozen(WALK, WALK_POLICY, [0, 32, 32, 32, 32, 32, 0], cell)
    assert td0_scalar(WALK, WALK_POLICY, cell, seed=0, n_episodes=300, v0=0.5)["n_changes"] > 0


def test_truncation_sinks_to_zero_when_alpha_is_below_the_lsb():
    """alpha = 0.01 < LSB = 1/64: negative TD errors cost a full LSB, positive ones are dropped."""
    cell = Cell(alpha=0.01, gamma=1.0, fl=6, mode=TRUNCATE)
    out = td0_scalar(WALK, WALK_POLICY, cell, seed=0, n_episodes=3000, v0=0.5)
    assert out["raw_final"] == [0] * 7
    assert is_frozen(WALK, WALK_POLICY, out["raw_final"], cell)


def test_saturation_is_counted():
    cell = Cell(alpha=0.5, gamma=1.0, fl=6, mode=NEAREST, wl=7)        # range [-1, 63/64]: 1.0 does not fit
    out = td0_scalar(WALK, WALK_POLICY, cell, seed=1, n_episodes=200, v0=0.0)
    assert out["saturations"] > 0 and max(out["raw_final"]) <= 63
    batch = td0_batch(WALK, WALK_POLICY, [cell], [1], 200, v0=0.0)
    assert batch["saturations"][0, 0] == out["saturations"]


def test_batch_continues_from_a_table():
    """An array v0 restarts the batch engine from given tables: two halves equal one run with fresh streams."""
    from fxtd.fixedpoint import NEAREST, TRUNCATE

    mdp = random_walk(5)
    pol = uniform_policy(mdp)
    cells = [Cell(alpha=0.1, gamma=1.0, fl=F, mode=m) for m in (NEAREST, TRUNCATE) for F in (6, 9)]
    first = td0_batch(mdp, pol, cells, range(3), 40, v0=0.5)
    again = td0_batch(mdp, pol, cells, range(3), 40, v0=first["v_final"])
    # the scalar reference started from the same table gives the same result
    for ci, cell in enumerate(cells):
        for s in range(3):
            v = first["v_final"][ci, s]
            ref = td0_batch(mdp, pol, [cell], [s], 40, v0=v[None, None, :])
            assert np.array_equal(ref["v_final"][0, 0], again["v_final"][ci, s])
    # a table of a coarser grid is accepted by a finer cell, the reverse is rejected
    fine = [Cell(alpha=0.1, gamma=1.0, fl=F + 1, mode=m) for m in (NEAREST, TRUNCATE) for F in (6, 9)]
    td0_batch(mdp, pol, fine, range(3), 5, v0=first["v_final"])
    coarse = [Cell(alpha=0.1, gamma=1.0, fl=4, mode=NEAREST)]
    with pytest.raises(ValueError):
        td0_batch(mdp, pol, coarse, range(3), 5, v0=np.full((1, 3, mdp.n_states), 0.51))
    # floating-point cells take an array as well
    fl = td0_batch(mdp, pol, [Cell(alpha=0.1, gamma=1.0)], range(3), 5, v0=np.full((1, 3, mdp.n_states), 0.25))
    assert np.isfinite(fl["v_final"]).all()
