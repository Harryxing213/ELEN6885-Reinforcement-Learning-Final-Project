# Work plan (updated Dec 15, 2026; report due Wed Dec 16, 11:59 pm)

The project is Proposal 3, fixed-point TD learning. Since Dec 14 the two lines of work are merged in this
repository: the theory and the `fxtd` simulator (Ryan), and the actor-critic pipeline with the
precision-selection data (Harry, under `actor_critic/`).

## Done

| Part | Content | Where |
|---|---|---|
| Theory | Reward-perturbation identity, pathwise bound, dead zone, reward shift, control threshold, error floor | `docs/theory_notes.pdf`, Section 3 of the report |
| Simulator | Bit-exact fixed-point TD(0) and Q-learning, scalar reference and batch engine, 107 tests | `fxtd/`, `tests/` |
| E1 | Prediction on random walks: dead zone, truncation bias, error floor | `results/prediction.md` |
| E2 | Control on FrozenLake 4x4, 8x8 and cliff walking | `results/control_*.md`, `results/control_thresholds.md` |
| E3 | Precision selection on the actor-critic data, all 1,200 labels | `results/precision_selection.md` |
| E4 | Decaying step size: fixed word length against one more bit per halving | `results/precision_schedule.md` |
| E5 | Trading task estimated from daily stock prices | `results/control_trading.md` |
| Report | Draft 1 (Dec 15) in ICML format, five pages of main text | `paper/main.pdf` |
| Supplement | Draft 1: proofs, experimental details, full tables (11 pages) | `paper/supplement.pdf` |
| Number check | Every number in the report recomputed from its result file, 90 of 90 match | `docs/number_check.md`, `.csv` |

## To do before submission

| When | Task | Who |
|---|---|---|
| Tue Dec 15 | Read the draft; check the description of the actor-critic pipeline in Section 4.4 | Harry |
| Tue Dec 15 | Confirm or correct the contribution statement and the AI usage statement | Ryan, Harry |
| Tue Dec 15 | Run the tests and one quick sweep on a second machine | Harry |
| Tue Dec 15 | Read Draft 1 and the supplement; mark changes; go through the number-check sheet | Ryan, Harry |
| Wed Dec 16 | Last pass over every number in the report against `results/`; final PDF | Ryan |
| Wed Dec 16 | Remove the `FrozenLake/` homework folder from the repository and from its history, then set the repository to public (only the owner can change the visibility) | Harry, Ryan |
| Wed Dec 16, by 6 pm | Submit on Courseworks: report PDF, repository link, supplement | Ryan |

## Not in scope

Function approximation, eligibility traces, a hardware core, and any claim that the trading task makes
money.
