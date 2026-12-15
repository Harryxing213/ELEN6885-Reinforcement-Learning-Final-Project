"""E3: can the word length be chosen from the training state?  (Harry's actor-critic data)

Input: the data collected with Harry's `Experiment/FrozenLake_Experiment.py` (a softmax actor
trained on FrozenLake 4x4 with a float critic, then frozen; a float and a quantized TD(0) critic on
the same path, round-to-nearest; 6 word lengths x 4 sampling seeds x 10,000 episodes; 12 features
and a checkpoint every 200 episodes) and the oracle labels of `generate_labels.py` (from every
checkpoint, 200 more episodes at each candidate word length; label = fewest fractional bits whose
RMSE exceeds the float critic's by at most 0.01).

The script reads the CSV files straight from `actor_critic/Experiment/results.zip` and the completed
label run (the same label script, run over all 1,200 checkpoints) from `actor_critic/labels_complete/`,
and reports

  1. the error of a critic trained from scratch at each word length,
  2. what the theory says for this policy (dead-zone constant, remaining steps, the two bounds),
  3. the oracle labels, by the word length the table was learned with,
  4. how well the label can be predicted: majority class, a lookup that only uses the word length
     the table was learned with, and three classifiers on the 12 features, with whole sampling
     seeds held out (leave-one-group-out).

    python experiments/precision_selection.py         # a few seconds; needs scikit-learn

Writes results/precision_selection.md and results/precision_selection_cv.csv.
"""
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

FEATURES = ["current_frac_bits", "alpha", "training_progress", "mean_Vq", "std_Vq", "mean_abs_td_error", "std_td_error",
            "dropped_update_ratio", "mean_abs_rounding_error", "median_update_to_grid", "state_coverage", "time_since_switch"]
NONE = 0                                    # class used for "no candidate within tolerance"


def read_zip_csv(zf, name):
    with zf.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))


def load_runs(zf):
    runs = []
    for name in sorted(n for n in zf.namelist() if n.endswith("/config.json") and n.startswith("results/feature_collection/")):
        cfg = json.loads(zf.read(name))
        base = name[: -len("config.json")]
        m = np.genfromtxt(io.BytesIO(zf.read(base + "metrics.csv")), delimiter=",", names=True)
        runs.append(dict(cfg=cfg, base=base, rmse=m["rmse"], q_rmse=m["q_rmse"]))
    return runs


def label_of(row):
    return int(float(row["best_next_frac_bits"])) if row["best_next_frac_bits"] not in ("", None) else NONE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=None, help="Harry's results.zip (default: actor_critic/Experiment/ or Experiment/)")
    ap.add_argument("--labels", default=str(ROOT / "actor_critic" / "labels_complete"))
    args = ap.parse_args()
    if args.zip is None:
        args.zip = next((str(c) for c in (ROOT / "actor_critic" / "Experiment" / "results.zip", ROOT / "Experiment" / "results.zip")
                         if c.exists()), None)
        if args.zip is None:
            raise SystemExit("results.zip not found; pass --zip")

    zf = zipfile.ZipFile(args.zip)
    runs = load_runs(zf)
    collect = [r for r in runs if r["cfg"]["phase"] == "collect"]
    warm = next(r for r in runs if r["cfg"]["phase"] == "warmup")
    alpha, gamma = float(collect[0]["cfg"]["alpha"]), float(collect[0]["cfg"]["gamma"])
    tol = float(collect[0]["cfg"]["extra_rmse_tolerance"])

    # ---- 1. from scratch
    by_bits = defaultdict(list)
    for r in collect:
        by_bits[int(r["cfg"]["frac_bits"])].append((r["rmse"][-1000:].mean(), r["q_rmse"][-1000:].mean()))
    scratch = []
    for F in sorted(by_bits):
        a = np.array(by_bits[F])
        gap = a[:, 1] - a[:, 0]
        scratch.append([F, len(a), f"{a[:, 0].mean():.4f}", f"{a[:, 1].mean():.4f}", f"{gap.mean():+.4f}",
                        f"{gap.min():+.4f} to {gap.max():+.4f}", "yes" if gap.mean() <= tol else "no"])
    scratch_ok = min(F for F in by_bits if all(np.mean([q - f for f, q in by_bits[G]]) <= tol for G in by_bits if G >= F))

    # ---- 2. theory for the frozen policy
    theta = np.load(io.BytesIO(zf.read(warm["base"] + "policy.npy")))
    z = np.exp(theta - theta.max(1, keepdims=True))
    pi = z / z.sum(1, keepdims=True)
    lake = frozen_lake()
    live = ~lake.terminal
    v_pi = evaluate_policy(lake, pi, gamma)
    n_pi = expected_steps(lake, pi, gamma)
    d_star = stall_threshold(lake, pi, gamma, "nearest")
    f_strict = max_stalling_fl(d_star, alpha, "nearest")
    f_sandwich = int(np.ceil(np.log2(n_pi[live].max() / (2 * alpha * tol))))
    f_requant = int(np.ceil(np.log2(1 / (np.sqrt(12) * tol))))

    # ---- 3. labels
    import pathlib
    lab_dir = pathlib.Path(args.labels)
    if (lab_dir / "training_data.csv").exists():
        train = list(csv.DictReader(open(lab_dir / "training_data.csv", encoding="utf-8")))
        cand = list(csv.DictReader(open(lab_dir / "candidate_summary.csv", encoding="utf-8")))
        source = f"`{lab_dir.relative_to(ROOT).as_posix()}` (complete run, {len(train)} checkpoints)"
        part = next((n for n in zf.namelist() if n.startswith("results/labeled_data/") and n.endswith("labels.csv")), None)
        if part:
            full = {r["checkpoint_id"]: r for r in csv.DictReader(open(lab_dir / "labels.csv", encoding="utf-8"))}
            his = read_zip_csv(zf, part)
            same = sum(full[r["checkpoint_id"]]["best_next_frac_bits"] == r["best_next_frac_bits"]
                       and full[r["checkpoint_id"]]["feasible"] == r["feasible"] for r in his)
            source += f"; the {len(his)} labels of the partial run inside the zip are reproduced in {same} of {len(his)} cases"
    else:
        base = next(n for n in zf.namelist() if n.endswith("training_data.csv") and n.startswith("results/labeled_data/"))[: -len("training_data.csv")]
        train, cand = read_zip_csv(zf, base + "training_data.csv"), read_zip_csv(zf, base + "candidate_summary.csv")
        source = f"the partial run inside the zip ({len(train)} checkpoints)"
    y = np.array([label_of(r) for r in train])
    cur = np.array([int(float(r["current_frac_bits"])) for r in train])
    groups = np.array([r["split_group"] for r in train])
    X = np.array([[float(r[k]) for k in FEATURES] for r in train])
    classes = sorted(set(y))
    name = lambda c: "none" if c == NONE else str(c)
    dist = [[F, int((cur == F).sum())] + [int(((cur == F) & (y == c)).sum()) for c in classes] for F in sorted(set(cur))]
    dist.append(["all", len(y)] + [int((y == c).sum()) for c in classes])
    gap_by = defaultdict(list)
    for r in cand:
        gap_by[(int(float(r["current_frac_bits"])), int(float(r["candidate_frac_bits"])))].append(float(r["mean_rmse_gap"]))
    cands = sorted({k[1] for k in gap_by})
    gap_tab = [[F] + [f"{np.mean(gap_by[(F, c)]):+.4f}" for c in cands] for F in sorted(set(cur))]

    # ---- 4. predicting the label
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text

    def history_rule(train_idx):
        """Label = the most frequent label of the training folds for that learned-with word length."""
        table = {F: Counter(y[train_idx][cur[train_idx] == F]).most_common(1)[0][0] for F in set(cur[train_idx])}
        return lambda idx: np.array([table.get(F, Counter(y[train_idx]).most_common(1)[0][0]) for F in cur[idx]])

    models = {
        "majority class": lambda tr: (lambda idx, c=Counter(y[tr]).most_common(1)[0][0]: np.full(len(idx), c)),
        "learned-with word length only": history_rule,
        "logistic regression, 12 features": None,
        "decision tree (depth 3), 12 features": None,
        "random forest (200 trees), 12 features": None,
    }
    folds = sorted(set(groups))
    rows, acc = [], defaultdict(list)
    for g in folds:
        te, tr = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
        for m in models:
            if m.startswith("logistic"):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
                pred = clf.predict(X[te])
            elif m.startswith("decision"):
                clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[tr], y[tr])
                pred = clf.predict(X[te])
            elif m.startswith("random forest"):
                clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X[tr], y[tr])
                pred = clf.predict(X[te])
            else:
                pred = models[m](tr)(te)
            a = float((pred == y[te]).mean())
            over = float(np.mean([(p - t) for p, t in zip(pred, y[te]) if p != NONE and t != NONE])) if len(te) else 0.0
            unsafe = float(np.mean([(p != NONE and t != NONE and p < t) or (t == NONE and p != NONE) for p, t in zip(pred, y[te])]))
            acc[m].append(a)
            rows.append(dict(model=m, held_out_group=g, n_test=len(te), accuracy=a, share_too_few_bits=unsafe, mean_bits_minus_label=over))
    write_csv(RESULTS / "precision_selection_cv.csv", rows)
    cv_tab = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        cv_tab.append([m, f"{np.mean(acc[m]):.3f}", f"{min(acc[m]):.3f} to {max(acc[m]):.3f}",
                       f"{np.mean([r['share_too_few_bits'] for r in rs]):.3f}"])
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    tree_txt = export_text(tree, feature_names=FEATURES)

    out = ["# E3: choosing the word length from the training state", "",
           "Generated by `experiments/precision_selection.py` from Harry's actor-critic data "
           f"(`results.zip`; FrozenLake 4x4 slippery, frozen softmax policy, alpha = {alpha:g}, gamma = {gamma:g}, "
           f"round-to-nearest, {len(collect)} collection runs of 10,000 episodes). Labels: {source}. Tolerance on the extra "
           f"RMSE: {tol:g}.", "",
           "## 1. A critic trained from scratch", "",
           "RMSE against the exact value of the frozen policy, averaged over the last 1,000 episodes and over the sampling seeds.", "",
           md_table(["Frac. bits", "Runs", "Float critic", "Quantized critic", "Extra RMSE", "Range over seeds", "Within tolerance"], scratch), "",
           f"From scratch the smallest word length within tolerance is {scratch_ok} bits.", "",
           "## 2. What the theory says for this policy", "",
           md_table(["Quantity", "Value"], [
               ["Value of the start state, mean value", f"{v_pi[0]:.4f}, {v_pi[live].mean():.4f}"],
               ["Remaining steps N: mean, largest", f"{n_pi[live].mean():.1f}, {n_pi[live].max():.1f}"],
               ["Dead-zone constant delta* (linear program)", f"{d_star:.4f}"],
               ["A table can be strictly frozen only up to", f"{f_strict} bits"],
               ["Sandwich bound: extra error at most the tolerance from", f"{f_sandwich} bits"],
               ["Re-quantizing a converged table costs LSB / sqrt(12) RMS: within tolerance from", f"{f_requant} bits"]]), "",
           "## 3. Oracle labels", "",
           "Number of checkpoints by the word length the table was learned with (rows) and by label (columns).", "",
           md_table(["Learned with", "Checkpoints"] + [f"label {name(c)}" for c in classes], dist), "",
           "Mean extra RMSE over the next 200 episodes, by the word length the table was learned with (rows) and the "
           "candidate word length it continues with (columns).", "",
           md_table(["Learned with"] + [f"continue at {c}" for c in cands], gap_tab), "",
           "## 4. Predicting the label", "",
           f"Leave-one-group-out over the {len(folds)} sampling seeds. \"Too few bits\" is the share of test checkpoints for "
           "which the prediction is below the label.", "",
           md_table(["Selector", "Mean accuracy", "Range over folds", "Too few bits"], cv_tab), "",
           "Decision tree fitted to all checkpoints:", "", "```", tree_txt.rstrip(), "```", ""]
    # ---- LaTeX table for the report: labels and continuation gaps by the word length the table was learned with
    groups_tex = [("4", [4]), ("6", [6]), ("8 to 16", [F for F in sorted(set(cur)) if F >= 8])]
    tex = []
    for label, Fs in groups_tex:
        sel = np.isin(cur, Fs)
        top, cnt = Counter(y[sel]).most_common(1)[0]
        gaps = [np.mean([g for F in Fs for g in gap_by[(F, c)]]) for c in (4, 6, 8)]
        tex.append(f"{label} & {name(top)} ({cnt}/{int(sel.sum())}) & " + " & ".join(f"${g:+.3f}$" for g in gaps) + " \\\\")
    (ROOT / "paper" / "tab_selection.tex").write_text(
        "% generated by experiments/precision_selection.py\n"
        "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
        "Learned & Most frequent & \\multicolumn{3}{c}{Extra RMSE when continuing at} \\\\\n"
        "with (bits) & label & 4 bits & 6 bits & 8 bits \\\\\n\\midrule\n" + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8")
    drop = {F: float(np.mean([float(r["dropped_update_ratio"]) for r in train
                              if int(float(r["current_frac_bits"])) == F and float(r["training_progress"]) > 0.5])) for F in sorted(set(cur))}
    td16 = float(np.mean([float(r["mean_abs_td_error"]) for r in train
                          if int(float(r["current_frac_bits"])) == max(cur) and float(r["training_progress"]) > 0.5]))
    out += ["## 5. Two statistics of the second half of training", "",
            "Share of updates that round to zero, by word length: " + ", ".join(f"{F} bits {v:.3f}" for F, v in drop.items()) + ". "
            f"Mean absolute TD error at {max(cur)} bits: {td16:.4f}, so the dead band LSB / (2 alpha) falls below it from "
            f"{np.log2(1 / (2 * alpha * td16)):.2f} fractional bits.", ""]
    (RESULTS / "precision_selection.md").write_text("\n".join(out), encoding="utf-8")
    # ---- the same quantities as one machine-readable file (used by the supplement and the number check)
    summary = dict(
        checkpoints=len(train), tolerance=tol, alpha=alpha, gamma=gamma, word_lengths=sorted(int(F) for F in set(cur)),
        sampling_seeds=len(folds), features=list(FEATURES), candidates=[int(c) for c in cands],
        scratch={int(F): dict(runs=len(by_bits[F]), float_rmse=float(np.mean([f for f, _ in by_bits[F]])),
                              quantized_rmse=float(np.mean([q for _, q in by_bits[F]]))) for F in sorted(by_bits)},
        scratch_smallest_within_tolerance=int(scratch_ok),
        theory=dict(delta_star=float(d_star), largest_bits_that_can_freeze=int(f_strict), sandwich_bits=int(f_sandwich),
                    requantisation_bits=int(f_requant), steps_mean=float(n_pi[live].mean()), steps_max=float(n_pi[live].max())),
        labels={int(F): {name(c): int(((cur == F) & (y == c)).sum()) for c in classes} for F in sorted(set(cur))},
        mean_gap={int(F): {int(c): float(np.mean(gap_by[(F, c)])) for c in cands} for F in sorted(set(cur))},
        accuracy={m: float(np.mean(acc[m])) for m in models},
        accuracy_by_fold={m: [float(v) for v in acc[m]] for m in models},
        share_of_updates_rounded_to_zero={int(F): v for F, v in drop.items()},
        mean_abs_td_error_at_largest_word=td16, dead_band_below_td_error_from_bits=float(np.log2(1 / (2 * alpha * td16))),
    )
    (RESULTS / "precision_selection_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
