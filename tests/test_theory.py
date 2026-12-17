"""Closed-form predictions checked on cases that can be worked out by hand."""
import math

import numpy as np
import pytest

from fxtd import Cell, chain, frozen_lake, random_walk, td0_scalar, uniform_policy
from fxtd.fixedpoint import NEAREST, STOCHASTIC, TRUNCATE, coefficient
from fxtd.mdp import TabularMDP
from fxtd.theory import (critical_shift, is_frozen, max_stalling_fl, mean_error_grid, predicted_bias, reward_shift,
                         sandwich, shifted_success, stall_threshold, worst_case_fl)

WALK = random_walk()
POL = uniform_policy(WALK)


def test_reward_shift_and_bias_formula():
    lsb, alpha = 2.0 ** -12, 0.01
    assert reward_shift(TRUNCATE, lsb, alpha) == -lsb / (2 * alpha)
    assert reward_shift(NEAREST, lsb, alpha) == 0 and reward_shift(STOCHASTIC, lsb, alpha) == 0
    bias = predicted_bias(WALK, POL, 1.0, TRUNCATE, lsb, alpha)
    # -(LSB / 2 alpha) * (5, 8, 9, 8, 5); the mean over the five states is -(LSB / 2 alpha) * 7 = -0.0854
    assert np.allclose(bias[1:6], -lsb / (2 * alpha) * np.array([5, 8, 9, 8, 5]))
    assert abs(bias[1:6].mean() + 0.08545) < 1e-5
    with pytest.raises(ValueError):
        reward_shift("toward_zero", lsb, alpha)


def test_mean_error_on_the_grid():
    assert mean_error_grid(coefficient(1 / 8)) == 0.5 * (1 - 1 / 8)          # alpha = 2**-3
    assert mean_error_grid(coefficient(1.0)) == 0.0                          # alpha = 1: nothing is dropped
    assert abs(mean_error_grid(coefficient(0.1)) - 0.5) < 1e-4               # 6554/65536 = 3277/32768


def test_sandwich_helper():
    v, m = np.array([0.5, 0.2]), np.array([4.0, 2.0])
    lo, hi = sandwich(v, m, TRUNCATE, lsb=0.01, alpha=0.1)
    assert np.allclose(lo, v - 0.1 * m) and np.allclose(hi, v)
    lo, hi = sandwich(v, m, NEAREST, lsb=0.01, alpha=0.1)
    assert np.allclose(lo, v - 0.05 * m) and np.allclose(hi, v + 0.05 * m)


def test_stall_thresholds_random_walk():
    pytest.importorskip("scipy")
    # nearest: the rise from 0 to 1 is split over 6 edges, so the largest |TD error| is at least 1/6
    assert abs(stall_threshold(WALK, POL, 1.0, NEAREST) - 1 / 6) < 1e-9
    # truncate: every TD error must be >= 0, which forces a flat table at or below 0, so the
    # exit on the right has TD error >= 1
    assert abs(stall_threshold(WALK, POL, 1.0, TRUNCATE) - 1.0) < 1e-9
    # deterministic chain: the exact values have zero TD error everywhere
    assert stall_threshold(chain(6), uniform_policy(chain(6)), 0.9, NEAREST) < 1e-9


def test_max_stalling_fl():
    # nearest: frozen tables need lsb > 2 alpha / 6;  truncate: lsb > alpha
    assert max_stalling_fl(1 / 6, 0.1, NEAREST) == 4 and max_stalling_fl(1 / 6, 0.01, NEAREST) == 8
    assert max_stalling_fl(1.0, 0.1, TRUNCATE) == 3 and max_stalling_fl(1.0, 0.01, TRUNCATE) == 6
    assert max_stalling_fl(1.0, 0.125, TRUNCATE) == 2                        # strict: 1/8 is not > 1/8
    assert max_stalling_fl(0.0, 0.1, NEAREST) is None


@pytest.mark.parametrize("alpha,mode,fl_max", [(0.1, NEAREST, 4), (0.01, NEAREST, 8), (0.1, TRUNCATE, 3), (0.01, TRUNCATE, 6)])
def test_stall_threshold_is_sharp_on_the_grid(alpha, mode, fl_max):
    """At fl_max the run ends in a frozen table; one more fractional bit and it keeps moving."""
    def run(fl):
        cell = Cell(alpha=alpha, gamma=1.0, fl=fl, mode=mode)
        out = td0_scalar(WALK, POL, cell, seed=0, n_episodes=6000, v0=0.5, tail_episodes=500)
        return out, is_frozen(WALK, POL, out["raw_final"], cell)
    out, frozen = run(fl_max)
    assert frozen and out["tail_changes"] == 0
    out, frozen = run(fl_max + 1)
    assert not frozen and out["tail_changes"] > 0


def _two_path_mdp(final_reward):
    """State 1: action 0 exits with reward 1; action 1 goes to state 2, which exits with final_reward."""
    next_state = np.array([[[0], [0]], [[3], [2]], [[3], [3]], [[0], [0]]])
    prob = np.array([[[0.0], [0.0]], [[1.0], [1.0]], [[1.0], [1.0]], [[0.0], [0.0]]])
    reward = np.array([[[0.0], [0.0]], [[1.0], [0.0]], [[final_reward], [final_reward]], [[0.0], [0.0]]])
    terminal = np.array([True, False, False, True])
    return TabularMDP("two_path", next_state, prob, reward, terminal, start_states=np.array([1]), goal_states=(3,))


def test_critical_shift_by_hand():
    # gamma = 1, long path worth 2: with a penalty c per step, 2 - 2c >= 1 - c  <=>  c <= 1
    assert abs(critical_shift(_two_path_mdp(2.0), 1.0) - 1.0) < 1e-6
    # gamma = 1/2, long path worth 3: -c + (3 - c)/2 >= 1 - c  <=>  c <= 1
    assert abs(critical_shift(_two_path_mdp(3.0), 0.5) - 1.0) < 1e-6
    # gamma = 0.9, long path worth 3: -c + 0.9 (3 - c) >= 1 - c  <=>  c <= 17/9
    assert abs(critical_shift(_two_path_mdp(3.0), 0.9) - 17 / 9) < 1e-6


def test_shifted_success_frozen_lake():
    lake = frozen_lake()
    base = shifted_success(lake, 0.95, 0.0)
    assert 0.70 < base < 0.75
    assert abs(shifted_success(lake, 0.95, -1e-6) - base) < 1e-9       # a tiny penalty changes nothing
    assert shifted_success(lake, 0.95, -1.0) < 0.1                     # a large one makes holes attractive
    c_star = critical_shift(lake, 0.95)
    assert 0 < c_star < 0.1
    assert shifted_success(lake, 0.95, -0.9 * c_star) == pytest.approx(base, abs=1e-9)


def test_worst_case_rule():
    out = worst_case_fl(frozen_lake(), 0.95, 0.1)
    assert out["n_max"] == pytest.approx(20.0) and out["min_gap"] > 0
    assert out["fl"] == math.floor(math.log2(20.0 / (0.1 * out["min_gap"]))) + 1
