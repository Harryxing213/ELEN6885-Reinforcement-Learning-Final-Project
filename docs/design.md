# Design: fixed-point format, rounding rules, engines

This file fixes the numerical conventions of the project. Change it before changing the code.

## 1. Number formats

| Quantity | Format | Notes |
|---|---|---|
| Value table (V or Q) | signed two's complement, `wl` bits in total, `fl` fractional bits | real value = integer x 2^-fl; LSB = 2^-fl; range -2^(wl-1) .. 2^(wl-1)-1 LSBs |
| Step size alpha, discount gamma | unsigned, `cb` = 16 fractional bits | 0.1 -> 6554/65536, 0.95 -> 62259/65536, 2^-k and 1 are exact |
| Rewards | on the value grid | must be exactly representable (0, 1, -1, -100 are) |

`Cell(alpha, gamma, fl, mode, int_bits=3)` describes one configuration; the word length is
`fl + int_bits + 1` unless `wl` is given. `fl=None` means float64. Float cells use the same
quantized alpha and gamma, so a float cell and a fixed cell differ only in the value word.

## 2. The update data path

```
d   = (r << cb) + gamma_q * v_next - (v << cb)    # TD error, fl + cb fractional bits, exact
p   = alpha_q * d                                  # alpha * delta, fl + 2 cb fractional bits, exact
inc = round(p / 2^(2 cb))                          # the only rounding
v   = saturate(v + inc)
```

`v_next` is V(s') for TD(0) and max_a Q(s', a) for Q-learning; it is 0 on a terminal transition.
Products are kept at full precision and the increment is rounded once at the write-back. Since
`v` is on the grid, this equals rounding the new value. The array engine needs
`wl + 2 cb + 2 <= 63` (int64); the scalar engine has no limit.

Other data paths (rounding the gamma product, the form (1 - alpha) v + alpha target with two
rounded products) are covered by the same theory with a different error range; they are not
implemented.

## 3. Rounding modes

`p` is divided by `2^shift`; `base = p >> shift` (floor), `rem` = the dropped bits.

| Mode | Result | Rounding error e = x - round(x), in LSBs | Hardware |
|---|---|---|---|
| `truncate` | base | [0, 1) | drop the low bits |
| `nearest` | base + (rem >= half) | [-1/2, 1/2) | add half an LSB, then truncate; ties go up |
| `nearest_even` | ties to the even neighbour | [-1/2, 1/2] | convergent rounding |
| `toward_zero` | base + (p < 0 and rem != 0) | sign of x times [0, 1) | sign-magnitude truncation |
| `stochastic` | base + (u < rem), u uniform on 0 .. 2^shift - 1 | (-1, 1), mean 0 for every input | compare the dropped bits with a random word |

Saturation clips to the word range and is counted. The experiments require zero saturations.

## 4. Two engines, one result

- `td0_scalar`, `qlearning_scalar`: plain Python loops on Python integers. The reference.
- `td0_batch`, `qlearning_batch`: NumPy int64 arrays over all cells and seeds at once.

Tests require the two to give identical tables, bit for bit, and both to equal an independent
"float arithmetic, then round" model (exact in float64 for these sizes).

## 5. Random numbers

Each seed owns one NumPy PCG64 generator (`np.random.default_rng(seed)`). Step `t` of a run
reads row `t` of that stream; each column has one job.

| Engine | Columns |
|---|---|
| TD(0) | start state, action, outcome, stochastic rounding |
| Q-learning | start state, exploration coin, exploratory action, tie-break, outcome, stochastic rounding |

Consequences: scalar and batch engines see the same numbers; all cells of a seed see the same
numbers (common random numbers). In prediction the trajectory does not depend on the table, so
the float run, the step-count run and every fixed-point run of a seed share one trajectory, and
the deviation from float is measured path by path.

## 6. Protocols

**Prediction (random walk).** gamma = 1, V0 = 0.5, 20,000 episodes; the estimate is the table
averaged over the ends of the last 2,000 episodes. Sampling at episode ends biases the states
next to the terminals by O(alpha); the E1 sweeps should average over steps.

**Control (FrozenLake).** gamma = 0.95, epsilon = 0.1 spread over all actions (Lecture 2, slide 7),
every training episode starts in a uniformly drawn non-terminal state (the HW3 rule), 100-step
cap, target = r on a terminal transition. Score: exact probability that the greedy policy reaches
the goal from state 0 within 100 steps (`evaluate_greedy`), computed by dynamic programming.
With `tie='random'` the evaluated policy also breaks ties at random, at every visit.

**Statistics.** 30 seeds per cell (seeds 0..29); mean and standard error over seeds.

## 7. Environments

Environments are `TabularMDP` objects: outcome lists `next_state[s, a, k]`, `prob`, `reward`,
a terminal mask, start states and goal states. `frozen_lake()` is tested against gymnasium's
`FrozenLake-v1` model outcome by outcome (4x4 slippery, 4x4 deterministic, 8x8). A new
environment needs a test against known values (exact DP).

## Additions in version 0.2 (Dec 14 to 15, 2026)

* **Environments.** `cliff_walking()` (the 4x12 cliff of Sutton and Barto, identical to Gymnasium's
  `CliffWalking-v1`) and `trading()` (a continuing 12-state task estimated from daily stock prices; the
  model is stored in `fxtd/data/trading_mdp.json`).
* **Real-valued rewards.** An environment may declare `info["reward_rounding"] = "nearest"`. Its rewards
  are then rounded to the grid of the value word (half to even) before the update. All other
  environments must have rewards that are exactly representable, as before.
* **Exact scores.** `finite_horizon_return` (expected return of a policy over a fixed number of steps)
  and `discounted_start_value` (discounted value averaged over the start states, for continuing tasks).
* **Continuing from a table.** `td0_batch(..., v0=array)` starts every (cell, seed) pair from a given
  table, which must lie on the grid of its cell. Used by the decaying-step-size experiment.
* **Trial runs.** `--quick` on a sweep writes to files with a `_quick` or `_smoke` tag and never
  overwrites the real outputs.
