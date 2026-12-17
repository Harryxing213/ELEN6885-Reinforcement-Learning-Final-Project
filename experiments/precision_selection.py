import argparse
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict

import numpy as np

from _util import RESULTS, ROOT, md_table, write_csv
from fxtd import evaluate_policy, expected_steps, frozen_lake
from fxtd.theory import max_stalling_fl, stall_threshold

FEATURES = [
    "current_frac_bits",
    "alpha",
    "training_progress",
    "mean_Vq",
    "std_Vq",
    "mean_abs_td_error",
    "std_td_error",
    "dropped_update_ratio",
    "mean_abs_rounding_error",
    "median_update_to_grid",
    "state_coverage",
    "time_since_switch",
]
NONE = 0  # class used for "no candidate within tolerance"


def read_zip_csv(zf, name):
    with zf.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))


def load_runs(zf):
    runs = []
    for name in sorted(
        n
        for n in zf.namelist()
        if n.endswith("/config.json") and n.startswith("results/feature_collection/")
    ):
        config = json.loads(zf.read(name))
        base = name[: -len("config.json")]
        metrics = np.genfromtxt(
            io.BytesIO(zf.read(base + "metrics.csv")), delimiter=",", names=True
        )
        runs.append(dict(cfg=config, base=base, rmse=metrics["rmse"], q_rmse=metrics["q_rmse"]))
    return runs


def label_of(row):
    return (
        int(float(row["best_next_frac_bits"]))
        if row["best_next_frac_bits"] not in ("", None)
        else NONE
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--zip",
        default=None,
        help="Harry's results.zip (default: actor_critic/Experiment/ or Experiment/)",
    )
    parser.add_argument("--labels", default=str(ROOT / "actor_critic" / "labels_complete"))
    args = parser.parse_args()
    if args.zip is None:
        args.zip = next(
            (
                str(c)
                for c in (
                    ROOT / "actor_critic" / "Experiment" / "results.zip",
                    ROOT / "Experiment" / "results.zip",
                )
                if c.exists()
            ),
            None,
        )
        if args.zip is None:
            raise SystemExit("results.zip not found; pass --zip")

    archive = zipfile.ZipFile(args.zip)
    runs = load_runs(archive)
    collection_runs = [record for record in runs if record["cfg"]["phase"] == "collect"]
    warmup_run = next(record for record in runs if record["cfg"]["phase"] == "warmup")
    alpha, gamma = float(collection_runs[0]["cfg"]["alpha"]), float(
        collection_runs[0]["cfg"]["gamma"]
    )
    tolerance = float(collection_runs[0]["cfg"]["extra_rmse_tolerance"])

    runs_by_bits = defaultdict(list)
    for record in collection_runs:
        runs_by_bits[int(record["cfg"]["frac_bits"])].append(
            (record["rmse"][-1000:].mean(), record["q_rmse"][-1000:].mean())
        )
    scratch_results = []
    for frac_bits in sorted(runs_by_bits):
        values = np.array(runs_by_bits[frac_bits])
        gap = values[:, 1] - values[:, 0]
        scratch_results.append(
            [
                frac_bits,
                len(values),
                f"{values[:, 0].mean():.4f}",
                f"{values[:, 1].mean():.4f}",
                f"{gap.mean():+.4f}",
                f"{gap.min():+.4f} to {gap.max():+.4f}",
                "yes" if gap.mean() <= tolerance else "no",
            ]
        )
    scratch_ok = min(
        frac_bits
        for frac_bits in runs_by_bits
        if all(
            np.mean([q - f for f, q in runs_by_bits[larger_bits]]) <= tolerance
            for larger_bits in runs_by_bits
            if larger_bits >= frac_bits
        )
    )

    theta = np.load(io.BytesIO(archive.read(warmup_run["base"] + "policy.npy")))
    weights = np.exp(theta - theta.max(1, keepdims=True))
    policy = weights / weights.sum(1, keepdims=True)
    lake = frozen_lake()
    live = ~lake.terminal
    policy_values = evaluate_policy(lake, policy, gamma)
    remaining_steps = expected_steps(lake, policy, gamma)
    stall_delta = stall_threshold(lake, policy, gamma, "nearest")
    frozen_limit = max_stalling_fl(stall_delta, alpha, "nearest")
    sandwich_bits = int(np.ceil(np.log2(remaining_steps[live].max() / (2 * alpha * tolerance))))
    requant_bits = int(np.ceil(np.log2(1 / (np.sqrt(12) * tolerance))))

    import pathlib

    label_dir = pathlib.Path(args.labels)
    if (label_dir / "training_data.csv").exists():
        train = list(csv.DictReader(open(label_dir / "training_data.csv", encoding="utf-8")))
        candidate_rows = list(
            csv.DictReader(open(label_dir / "candidate_summary.csv", encoding="utf-8"))
        )
        source = (
            f"`{label_dir.relative_to(ROOT).as_posix()}` (complete run, {len(train)} checkpoints)"
        )
        part = next(
            (
                n
                for n in archive.namelist()
                if n.startswith("results/labeled_data/") and n.endswith("labels.csv")
            ),
            None,
        )
        if part:
            full = {
                record["checkpoint_id"]: record
                for record in csv.DictReader(open(label_dir / "labels.csv", encoding="utf-8"))
            }
            his = read_zip_csv(archive, part)
            same = sum(
                full[record["checkpoint_id"]]["best_next_frac_bits"]
                == record["best_next_frac_bits"]
                and full[record["checkpoint_id"]]["feasible"] == record["feasible"]
                for record in his
            )
            source += f"; the {len(his)} labels of the partial run inside the zip are reproduced in {same} of {len(his)} cases"
    else:
        base = next(
            n
            for n in archive.namelist()
            if n.endswith("training_data.csv") and n.startswith("results/labeled_data/")
        )[: -len("training_data.csv")]
        train, candidate_rows = read_zip_csv(archive, base + "training_data.csv"), read_zip_csv(
            archive, base + "candidate_summary.csv"
        )
        source = f"the partial run inside the zip ({len(train)} checkpoints)"
    labels = np.array([label_of(record) for record in train])
    current_bits = np.array([int(float(record["current_frac_bits"])) for record in train])
    sampling_groups = np.array([record["split_group"] for record in train])
    features = np.array([[float(record[k]) for k in FEATURES] for record in train])
    classes = sorted(set(labels))

    def name(c):
        return "none" if c == NONE else str(c)

    label_distribution = [
        [frac_bits, int((current_bits == frac_bits).sum())]
        + [int(((current_bits == frac_bits) & (labels == c)).sum()) for c in classes]
        for frac_bits in sorted(set(current_bits))
    ]
    label_distribution.append(["all", len(labels)] + [int((labels == c).sum()) for c in classes])
    gaps_by_bits = defaultdict(list)
    for record in candidate_rows:
        gaps_by_bits[
            (int(float(record["current_frac_bits"])), int(float(record["candidate_frac_bits"])))
        ].append(float(record["mean_rmse_gap"]))
    candidate_bits = sorted({k[1] for k in gaps_by_bits})
    gap_table = [
        [frac_bits] + [f"{np.mean(gaps_by_bits[(frac_bits, c)]):+.4f}" for c in candidate_bits]
        for frac_bits in sorted(set(current_bits))
    ]

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text

    def history_rule(train_idx):
        table = {
            frac_bits: Counter(labels[train_idx][current_bits[train_idx] == frac_bits]).most_common(
                1
            )[0][0]
            for frac_bits in set(current_bits[train_idx])
        }

        def predict(indices):
            return np.array(
                [
                    table.get(frac_bits, Counter(labels[train_idx]).most_common(1)[0][0])
                    for frac_bits in current_bits[indices]
                ]
            )

        return predict

    def majority_rule(train_indices):
        most_common_label = Counter(labels[train_indices]).most_common(1)[0][0]

        def predict(indices):
            return np.full(len(indices), most_common_label)

        return predict

    models = {
        "majority class": majority_rule,
        "learned-with word length only": history_rule,
        "logistic regression, 12 features": None,
        "decision tree (depth 3), 12 features": None,
        "random forest (200 trees), 12 features": None,
    }
    folds = sorted(set(sampling_groups))
    rows, accuracies = [], defaultdict(list)
    for held_out_group in folds:
        test_indices = np.flatnonzero(sampling_groups == held_out_group)
        train_indices = np.flatnonzero(sampling_groups != held_out_group)
        for model_name in models:
            if model_name.startswith("logistic"):
                classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(
                    features[train_indices], labels[train_indices]
                )
                predictions = classifier.predict(features[test_indices])
            elif model_name.startswith("decision"):
                classifier = DecisionTreeClassifier(max_depth=3, random_state=0).fit(
                    features[train_indices], labels[train_indices]
                )
                predictions = classifier.predict(features[test_indices])
            elif model_name.startswith("random forest"):
                classifier = RandomForestClassifier(n_estimators=200, random_state=0).fit(
                    features[train_indices], labels[train_indices]
                )
                predictions = classifier.predict(features[test_indices])
            else:
                predictions = models[model_name](train_indices)(test_indices)
            accuracy = float((predictions == labels[test_indices]).mean())
            over = (
                float(
                    np.mean(
                        [
                            (prediction - target)
                            for prediction, target in zip(predictions, labels[test_indices])
                            if prediction != NONE and target != NONE
                        ]
                    )
                )
                if len(test_indices)
                else 0.0
            )
            unsafe = float(
                np.mean(
                    [
                        (prediction != NONE and target != NONE and prediction < target)
                        or (target == NONE and prediction != NONE)
                        for prediction, target in zip(predictions, labels[test_indices])
                    ]
                )
            )
            accuracies[model_name].append(accuracy)
            rows.append(
                dict(
                    model=model_name,
                    held_out_group=held_out_group,
                    n_test=len(test_indices),
                    accuracy=accuracy,
                    share_too_few_bits=unsafe,
                    mean_bits_minus_label=over,
                )
            )
    write_csv(RESULTS / "precision_selection_cv.csv", rows)
    validation_table = []
    for model_name in models:
        model_rows = [record for record in rows if record["model"] == model_name]
        validation_table.append(
            [
                model_name,
                f"{np.mean(accuracies[model_name]):.3f}",
                f"{min(accuracies[model_name]):.3f} to {max(accuracies[model_name]):.3f}",
                f"{np.mean([record['share_too_few_bits'] for record in model_rows]):.3f}",
            ]
        )
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(features, labels)
    tree_txt = export_text(tree, feature_names=FEATURES)

    out = [
        "# E3: choosing the word length from the training state",
        "",
        "Generated by `experiments/precision_selection.py` from Harry's actor-critic data "
        f"(`results.zip`; FrozenLake 4x4 slippery, frozen softmax policy, alpha = {alpha:g}, gamma = {gamma:g}, "
        f"round-to-nearest, {len(collection_runs)} collection runs of 10,000 episodes). Labels: {source}. Tolerance on the extra "
        f"RMSE: {tolerance:g}.",
        "",
        "## 1. A critic trained from scratch",
        "",
        "RMSE against the exact value of the frozen policy, averaged over the last 1,000 episodes and over the sampling seeds.",
        "",
        md_table(
            [
                "Frac. bits",
                "Runs",
                "Float critic",
                "Quantized critic",
                "Extra RMSE",
                "Range over seeds",
                "Within tolerance",
            ],
            scratch_results,
        ),
        "",
        f"From scratch the smallest word length within tolerance is {scratch_ok} bits.",
        "",
        "## 2. What the theory says for this policy",
        "",
        md_table(
            ["Quantity", "Value"],
            [
                [
                    "Value of the start state, mean value",
                    f"{policy_values[0]:.4f}, {policy_values[live].mean():.4f}",
                ],
                [
                    "Remaining steps N: mean, largest",
                    f"{remaining_steps[live].mean():.1f}, {remaining_steps[live].max():.1f}",
                ],
                ["Dead-zone constant delta* (linear program)", f"{stall_delta:.4f}"],
                ["A table can be strictly frozen only up to", f"{frozen_limit} bits"],
                ["Sandwich bound: extra error at most the tolerance from", f"{sandwich_bits} bits"],
                [
                    "Re-quantizing a converged table costs LSB / sqrt(12) RMS: within tolerance from",
                    f"{requant_bits} bits",
                ],
            ],
        ),
        "",
        "## 3. Oracle labels",
        "",
        "Number of checkpoints by the word length the table was learned with (rows) and by label (columns).",
        "",
        md_table(
            ["Learned with", "Checkpoints"] + [f"label {name(c)}" for c in classes],
            label_distribution,
        ),
        "",
        "Mean extra RMSE over the next 200 episodes, by the word length the table was learned with (rows) and the "
        "candidate word length it continues with (columns).",
        "",
        md_table(["Learned with"] + [f"continue at {c}" for c in candidate_bits], gap_table),
        "",
        "## 4. Predicting the label",
        "",
        f"Leave-one-group-out over the {len(folds)} sampling seeds. \"Too few bits\" is the share of test checkpoints for "
        "which the prediction is below the label.",
        "",
        md_table(
            ["Selector", "Mean accuracy", "Range over folds", "Too few bits"], validation_table
        ),
        "",
        "Decision tree fitted to all checkpoints:",
        "",
        "```",
        tree_txt.rstrip(),
        "```",
        "",
    ]
    groups_tex = [
        ("4", [4]),
        ("6", [6]),
        ("8 to 16", [frac_bits for frac_bits in sorted(set(current_bits)) if frac_bits >= 8]),
    ]
    tex = []
    for label, Fs in groups_tex:
        sel = np.isin(current_bits, Fs)
        top, cnt = Counter(labels[sel]).most_common(1)[0]
        gaps = [
            np.mean([g for frac_bits in Fs for g in gaps_by_bits[(frac_bits, c)]])
            for c in (4, 6, 8)
        ]
        tex.append(
            f"{label} & {name(top)} ({cnt}/{int(sel.sum())}) & "
            + " & ".join(f"${g:+.3f}$" for g in gaps)
            + " \\\\"
        )
    (ROOT / "paper" / "tab_selection.tex").write_text(
        "% generated by experiments/precision_selection.py\n"
        "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
        "Learned & Most frequent & \\multicolumn{3}{c}{Extra RMSE when continuing at} \\\\\n"
        "with (bits) & label & 4 bits & 6 bits & 8 bits \\\\\n\\midrule\n"
        + "\n".join(tex)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )
    drop = {
        frac_bits: float(
            np.mean(
                [
                    float(record["dropped_update_ratio"])
                    for record in train
                    if int(float(record["current_frac_bits"])) == frac_bits
                    and float(record["training_progress"]) > 0.5
                ]
            )
        )
        for frac_bits in sorted(set(current_bits))
    }
    td16 = float(
        np.mean(
            [
                float(record["mean_abs_td_error"])
                for record in train
                if int(float(record["current_frac_bits"])) == max(current_bits)
                and float(record["training_progress"]) > 0.5
            ]
        )
    )
    out += [
        "## 5. Two statistics of the second half of training",
        "",
        "Share of updates that round to zero, by word length: "
        + ", ".join(f"{frac_bits} bits {v:.3f}" for frac_bits, v in drop.items())
        + ". "
        f"Mean absolute TD error at {max(current_bits)} bits: {td16:.4f}, so the dead band LSB / (2 alpha) falls below it from "
        f"{np.log2(1 / (2 * alpha * td16)):.2f} fractional bits.",
        "",
    ]
    (RESULTS / "precision_selection.md").write_text("\n".join(out), encoding="utf-8")
    summary = dict(
        checkpoints=len(train),
        tolerance=tolerance,
        alpha=alpha,
        gamma=gamma,
        word_lengths=sorted(int(frac_bits) for frac_bits in set(current_bits)),
        sampling_seeds=len(folds),
        features=list(FEATURES),
        candidates=[int(c) for c in candidate_bits],
        scratch={
            int(frac_bits): dict(
                runs=len(runs_by_bits[frac_bits]),
                float_rmse=float(np.mean([f for f, _ in runs_by_bits[frac_bits]])),
                quantized_rmse=float(np.mean([q for _, q in runs_by_bits[frac_bits]])),
            )
            for frac_bits in sorted(runs_by_bits)
        },
        scratch_smallest_within_tolerance=int(scratch_ok),
        theory=dict(
            delta_star=float(stall_delta),
            largest_bits_that_can_freeze=int(frozen_limit),
            sandwich_bits=int(sandwich_bits),
            requantisation_bits=int(requant_bits),
            steps_mean=float(remaining_steps[live].mean()),
            steps_max=float(remaining_steps[live].max()),
        ),
        labels={
            int(frac_bits): {
                name(c): int(((current_bits == frac_bits) & (labels == c)).sum()) for c in classes
            }
            for frac_bits in sorted(set(current_bits))
        },
        mean_gap={
            int(frac_bits): {
                int(c): float(np.mean(gaps_by_bits[(frac_bits, c)])) for c in candidate_bits
            }
            for frac_bits in sorted(set(current_bits))
        },
        accuracy={model_name: float(np.mean(accuracies[model_name])) for model_name in models},
        accuracy_by_fold={
            model_name: [float(v) for v in accuracies[model_name]] for model_name in models
        },
        share_of_updates_rounded_to_zero={int(frac_bits): v for frac_bits, v in drop.items()},
        mean_abs_td_error_at_largest_word=td16,
        dead_band_below_td_error_from_bits=float(np.log2(1 / (2 * alpha * td16))),
    )
    (RESULTS / "precision_selection_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print("\n".join(out))


if __name__ == "__main__":
    main()
