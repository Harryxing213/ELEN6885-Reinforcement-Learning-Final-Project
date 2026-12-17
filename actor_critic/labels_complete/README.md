# Complete oracle labels

Output of the unmodified `actor_critic/Experiment/generate_labels.py`, run over all 1,200 checkpoints
of `results/feature_collection` in `actor_critic/Experiment/results.zip` (Dec 14, 2026; Python 3.13,
NumPy 2.5; about 1.4 s per checkpoint).

| File | Content |
|---|---|
| `labels.csv` | one row per checkpoint: the oracle label and the selected gap |
| `training_data.csv` | the 12 features of each checkpoint joined with its label |
| `candidate_summary.csv` | mean extra RMSE of every candidate word length at every checkpoint |
| `candidate_results.csv` | the same, for each of the three trial seeds |

An earlier partial run of 434 labels was reproduced exactly. It is no longer part of `results.zip`,
which now holds only the collection runs. The run manifest is left out because it only lists local
paths.

`experiments/precision_selection.py` reads this folder and writes `results/precision_selection.md`.
