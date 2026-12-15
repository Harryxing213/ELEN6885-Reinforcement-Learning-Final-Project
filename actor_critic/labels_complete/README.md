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

The 434 labels of the partial run stored inside `results.zip` (`results/labeled_data/`) are reproduced
exactly. The run manifest is left out because it only lists local paths.

`experiments/precision_selection.py` reads this folder and writes `results/precision_selection.md`.
