from dataclasses import FrozenInstanceError, replace
import pickle

import numpy as np
import pytest

from fxtd.config import Cell
from fxtd.envs import random_walk
from fxtd.fixedpoint import QFormat


def test_cell_construction_and_frozen_interface():
    cell = Cell(0.1, 0.95, 8, "nearest", 3, None, 0.1, "first", "env", "test")
    assert cell == Cell(alpha=0.1, gamma=0.95, fl=8, label="test")
    assert cell.name == "test"
    assert cell.fmt == QFormat(12, 8)
    assert replace(cell, fl=6).fl == 6
    assert pickle.loads(pickle.dumps(cell)) == cell
    with pytest.raises(FrozenInstanceError):
        cell.fl = 4
    with pytest.raises(ValueError, match="unknown rounding mode"):
        Cell(0.1, 0.95, mode="invalid")


def test_qformat_construction_and_frozen_interface():
    fmt = QFormat(16, 8)
    assert fmt == QFormat(wl=16, fl=8)
    assert repr(fmt) == "QFormat(wl=16, fl=8)"
    assert replace(fmt, fl=7) == QFormat(16, 7)
    with pytest.raises(FrozenInstanceError):
        fmt.fl = 7
    with pytest.raises(ValueError, match="need wl"):
        QFormat(8, 8)


def test_mdp_constructor_defaults_and_frozen_interface():
    mdp = random_walk()
    positional = type(mdp)(
        mdp.name, mdp.next_state, mdp.prob, mdp.reward, mdp.terminal, mdp.start_states
    )
    other = type(mdp)(
        mdp.name, mdp.next_state, mdp.prob, mdp.reward, mdp.terminal, mdp.start_states
    )
    assert positional.goal_states == positional.state_names == positional.action_names == ()
    assert positional.info == {} and positional.info is not other.info
    assert replace(positional, name="copy").name == "copy"
    assert np.array_equal(pickle.loads(pickle.dumps(positional)).prob, positional.prob)
    with pytest.raises(FrozenInstanceError):
        positional.name = "changed"
    with pytest.raises(AssertionError):
        replace(positional, prob=np.zeros_like(positional.prob))
