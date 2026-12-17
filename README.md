# How Many Bits Does TD Learning Need?

Final project for ELEN E6885 Reinforcement Learning, Columbia University, Fall 2026.
Yen Chung (Ryan) Lo and Hanyang (Harry) Xing.

Tabular TD learning is cheap enough for microcontrollers and FPGAs, where the value table is stored
in fixed point. This project asks how many fractional bits the value word needs and which rounding
mode to use. Everything rests on one identity: a fixed-point TD(0) or Q-learning update is the exact
update with the reward changed by the rounding error divided by the step size. Rounding is a
perturbation of the reward, amplified by 1/alpha. From this we derive word-length rules and test them
with a bit-exact simulator.

* Report: [`paper/main.pdf`](paper/main.pdf)
* Supplement with the proofs, the experimental details and the full tables: [`paper/supplement.pdf`](paper/supplement.pdf)
* All numbers in the report come from the files in [`results/`](results/). The check sheet
  [`docs/number_check.md`](docs/number_check.md) compares the numbers stated in the report with their
  result files (88 of 88 statements match; `docs/number_check.csv` is the same sheet for Excel).

## Main results

F is the number of fractional bits of the value word, LSB = 2^-F, alpha the step size. The tabular
sweeps use 30 seeds for every setting; the actor-critic study uses four sampling seeds.

| Question | Prediction | Measurement | Details |
|---|---|---|---|
| When does round-to-nearest stop learning? | The table can freeze only if F <= log2(1 / (2 alpha delta*)); one more bit for each halving of alpha | Frozen in all seeds or in none, as predicted, in 429 of 429 settings on random walks | `results/prediction.md` |
| How large is the bias of truncation? | A penalty of LSB / (2 alpha) on every step, so the table is low by that penalty times the expected number of remaining steps | Within 0.6% in the 34 settings with a shift below 0.05, within 7% in the 53 settings below 0.15 | `results/prediction.md` |
| How does the best achievable error fall with the word length? | Like 2^(-F/2) with stochastic rounding and 2^(-F/3) with truncation | Fitted slopes -0.47 and -0.33 | `results/prediction.md` |
| When does truncated Q-learning lose the policy? | When the penalty reaches the value at which the optimal policy of the penalised task loses its score | Within one bit on FrozenLake 4x4 and 8x8 (table below) | `results/control_thresholds.md` |
| Is truncation always the worst mode? | No: harmless when no per-step penalty changes the optimal policy | Cliff walking: truncation is optimal down to 0 fractional bits, round-to-nearest fails below 3 bits at alpha = 0.1 | `results/control_cliff.md` |
| What happens when rewards are tiny? | Bits scale with 1 / (alpha x reward) | Trading task at alpha = 0.001: truncation needs 21 bits, round-to-nearest 20, stochastic rounding 14 | `results/control_trading.md` |
| What if the step size decays? | A fixed word length sets a floor | Round-to-nearest freezes at the predicted stage in 28 of 28 cases; one more bit per halving keeps stochastic rounding on the float64 curve | `results/precision_schedule.md` |
| Can a classifier choose the word length from training statistics? | The required precision depends on the step size and the learning phase | On 1,200 checkpoints, three classifiers reach 93.8 to 93.9%, a three-entry lookup 94.0% | `results/precision_selection.md` |

Smallest F from which the mean score stays at or above 80% of the float64 score (cliff walking: from
which all seeds learn the optimal policy):

| Task | alpha | Truncation, predicted | Truncation, measured | Nearest, worst case | Nearest, measured | Stochastic, measured |
|---|---|---|---|---|---|---|
| FrozenLake 4x4 | 0.2 | 8 to 9 | 10 | at most 8 | 5 | 6 |
| FrozenLake 4x4 | 0.1 | 9 to 10 | 10 | at most 9 | 6 | 6 |
| FrozenLake 4x4 | 0.05 | 10 to 11 | 11 | at most 10 | 7 | 7 |
| FrozenLake 8x8 | 0.1 | 11 to 12 | 12 | at most 11 | 8 or fewer | 8 or fewer |
| Cliff walking | 0.5 | any | 0 | at most 1 | 1 | 0 |
| Cliff walking | 0.1 | any | 0 | at most 3 | 3 | 0 |
| Trading | 0.004 | 18 to 19 | 19 | at most 18 | 18 | 13 |
| Trading | 0.001 | 20 to 21 | 21 | at most 20 | 20 | 14 |

## Repository layout

```
fxtd/           fixed-point TD(0) and Q-learning library: bit-exact, with a scalar reference
                implementation and a vectorised NumPy engine that agree bit for bit
tests/          110 unit tests (pytest)
experiments/    one script per experiment; each writes CSV files and a Markdown summary to results/
results/        the outputs of those scripts, as used in the report
actor_critic/   the actor-critic study: environment, experiment and label scripts, collected data
paper/          the report in ICML 2025 style and the supplement, with figures and tables
docs/           design notes, the number-check sheet, work plan, the theory notes of Nov 22
```

## Setup

Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # Windows;  on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # 110 tests, about half a minute
```

## Reproducing the results

Run the scripts from the repository root. Seeds are fixed. Times are for two CPU cores.

| Experiment | Command | Output in `results/` | Time |
|---|---|---|---|
| E1 prediction: dead zone, reward shift, error floor | `python experiments/sweep_prediction.py` | `prediction.md` | 20 min |
| E2 control: FrozenLake 4x4 | `python experiments/sweep_control.py --env lake4` | `control_lake4.md` | 12 min |
| E2 control: FrozenLake 8x8 | `python experiments/sweep_control.py --env lake8 --ties random` | `control_lake8.md` | 11 min |
| E2 control: cliff walking | `python experiments/sweep_control.py --env cliff` | `control_cliff.md` | 14 min |
| E5 control: trading | `python experiments/sweep_control.py --env trading --ties random --modes truncate nearest stochastic` | `control_trading.md` | 25 min |
| Thresholds, predicted and measured | `python experiments/control_thresholds.py` | `control_thresholds.md` | 1 min |
| E4 decaying step size | `python experiments/precision_schedule.py` | `precision_schedule.md` | 6 min |
| E3 precision selection | `python experiments/precision_selection.py` | `precision_selection.md` | 1 min |
| Figures and tables of the report | `python experiments/make_figures.py` | `paper/figures/` | seconds |
| Tables of the supplement | `python experiments/make_supplement_tables.py` | `paper/supp/` | seconds |
| Check of the numbers in the report | `python experiments/check_report_numbers.py` | `docs/number_check.md`, `.csv` | 20 s |

Add `--quick` to a sweep for a short trial run; it writes to separate files. The earlier checks of
Nov 22 (`repro_randomwalk.py`, `repro_frozenlake.py`, `shift_fit.py`, `band_usage.py`,
`tie_bias_check.py`, `action_gaps.py`) still run and their outputs are in `results/` as well.

To build the report: `cd paper`, then `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`; the
supplement: `pdflatex supplement` twice. The `paper/` folder can also be uploaded to Overleaf as it is.

## The actor-critic study

`actor_critic/` holds Harry's pipeline. A softmax actor is trained on FrozenLake 4x4 with a float64
critic and then frozen. A float64 critic and a quantised critic then learn on the same path, for six
word lengths and four sampling seeds. Every 200 episodes the scripts record 12 statistics of the
quantised critic and an oracle label: the smallest candidate word length whose mean RMSE against the
reference values is at most 0.01 above that of the float64 critic after 200 further episodes.

* `actor_critic/Experiment/FrozenLake_Experiment.py` collects the runs, `generate_labels.py` computes
  the labels, and `results.zip` holds the collected data (24 collection runs and the warm-up run).
* `actor_critic/labels_complete/` is the output of `generate_labels.py` over all 1,200 checkpoints.
* `experiments/precision_selection.py` analyses the labels.
* The original notes on the pipeline, in Chinese, are in `actor_critic/README_zh.md`.

## Data

* The FrozenLake and cliff-walking transition tables are rebuilt in `fxtd/envs.py`; the tests compare
  them entry by entry with Gymnasium.
* The trading task is the model in `fxtd/data/trading_mdp.json`. It was estimated by
  `experiments/build_trading_mdp.py` from daily adjusted closing prices of 21 US stocks
  (AAPL, AMZN, BAC, CAT, CVX, DUK, GE, GOOGL, HD, JNJ, JPM, KO, MCD, META, MSFT, NEE, PFE, PG, UNH,
  WMT, XOM; 2012 to 2025, downloaded from Yahoo Finance with `yfinance`; the first 270 trading days
  only warm up the indicators, so the model uses 68,134 stock-days from 2013 on). The price files are not
  redistributed. The task tests the arithmetic on small, noisy rewards. It is not a trading strategy:
  in the estimated model the optimal policy is simply to stay invested.
