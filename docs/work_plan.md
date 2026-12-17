# Work plan and status (final, Dec 16, 2026)

The project is Proposal 3, fixed-point TD learning. Two lines of work are merged in this repository:
the theory and the `fxtd` simulator (Ryan), and the actor-critic pipeline with the
precision-selection data (Harry, under `actor_critic/`).

## Done

| Part | Content | Where |
|---|---|---|
| Theory | Reward-perturbation identity, pathwise bound, dead zone, reward shift, control threshold, error floor | `docs/theory_notes.pdf`, Section 3 of the report |
| Simulator | Bit-exact fixed-point TD(0) and Q-learning, scalar reference and batch engine, 110 tests | `fxtd/`, `tests/` |
| E1 | Prediction on random walks: dead zone, truncation bias, error floor | `results/prediction.md` |
| E2 | Control on FrozenLake 4x4, 8x8 and cliff walking | `results/control_*.md`, `results/control_thresholds.md` |
| E3 | Precision selection on the actor-critic data, all 1,200 labels | `results/precision_selection.md` |
| E4 | Decaying step size: fixed word length against one more bit per halving | `results/precision_schedule.md` |
| E5 | Trading task estimated from daily stock prices | `results/control_trading.md` |
| Report | ICML format, five pages of main text | `paper/main.pdf` |
| Supplement | Proofs, experimental details, full tables (11 pages) | `paper/supplement.pdf` |
| Number check | The numbers stated in the report recomputed from their result files, 88 of 88 statements match | `docs/number_check.md`, `.csv` |

## Not in scope

Function approximation, eligibility traces, a hardware core, and any claim that the trading task makes
money.
