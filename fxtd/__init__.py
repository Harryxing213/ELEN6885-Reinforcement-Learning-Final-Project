"""fxtd: bit-exact fixed-point TD learning for the finite-wordlength study (ELEN E6885 final project)."""

from .config import Cell
from .fixedpoint import (
    MODES,
    NEAREST,
    NEAREST_EVEN,
    STOCHASTIC,
    TOWARD_ZERO,
    TRUNCATE,
    QFormat,
    coefficient,
    quantize_real,
    round_shift,
    round_shift_array,
    saturate,
    td_increment,
)
from .mdp import (
    TabularMDP,
    discounted_start_value,
    evaluate_policy,
    expected_steps,
    finite_horizon_return,
    greedy_policy,
    success_probability,
    uniform_policy,
    value_iteration,
)
from .envs import (
    FROZEN_LAKE_4x4,
    FROZEN_LAKE_8x8,
    chain,
    cliff_walking,
    frozen_lake,
    random_walk,
    trading,
)
from .td0 import td0_batch, td0_scalar
from .qlearning import evaluate_greedy, qlearning_batch, qlearning_scalar

__version__ = "0.2.0"
