import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

import gymnasium as gym
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from Experiment.FrozenLake_Experiment import (
    _get_policy, calculate_true_values, quantize,
)

FEATURE_NAMES = [
    "current_frac_bits", "alpha", "training_progress", "mean_Vq", "std_Vq",
    "mean_abs_td_error", "std_td_error", "dropped_update_ratio",
    "mean_abs_rounding_error", "median_update_to_grid", "state_coverage",
    "time_since_switch",
]

def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def derive_trial_seeds(checkpoint_id, trial_seed):
    salt = int.from_bytes(hashlib.sha256(checkpoint_id.encode()).digest()[:8], "little")
    seeds = np.random.SeedSequence([int(trial_seed), salt]).generate_state(2)
    return int(seeds[0]), int(seeds[1])


def select_label(candidate_summary, tolerance):
    """Mean-gap rule; training RMSE is not assumed monotonic in bit count."""
    feasible = [row for row in candidate_summary if row["mean_rmse_gap"] <= tolerance]
    return min(feasible, key=lambda row: row["candidate_frac_bits"]) if feasible else None


def evaluate_checkpoint(checkpoint_path, config, *, candidate_bits=None,
                        trial_seeds=(9001, 9002, 9003), trial_episodes=None,
                        eval_tail=None, tolerance=None):
    """Evaluate future precisions without modifying the source checkpoint.

    Float reference starts from saved V; every quantized candidate starts from
    the SAME saved Vq, immediately re-quantized to its candidate grid. Increasing
    bits never restores Vq from the float reference. Actor parameters stay fixed.

    Fresh reproducible future RNG streams are derived for each checkpoint/trial;
    this estimates performance on new future trajectories rather than replaying
    the collector's saved RNG continuation. Trajectories are shared by every
    precision and the float reference within each trial.

    Returns (per_trial_rows, per_candidate_summary, checkpoint_label).
    """
    checkpoint_path = Path(checkpoint_path)
    if config.get("phase") != "collect":
        raise ValueError("Only phase='collect' checkpoints are eligible for labels.")
    bits = sorted(set(int(b) for b in (
        candidate_bits if candidate_bits is not None else config["candidate_frac_bits"])))
    seeds = list(trial_seeds)
    horizon = int(config["trial_episodes"] if trial_episodes is None else trial_episodes)
    tail = int(config["eval_tail_episodes"] if eval_tail is None else eval_tail)
    tol = float(config["extra_rmse_tolerance"] if tolerance is None else tolerance)
    if not bits or any(b < 1 or b > 30 for b in bits):
        raise ValueError("Candidate fractional bits must be integers between 1 and 30.")
    if (not seeds or any(int(s) != s or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Trial seeds must be distinct nonnegative integers.")
    if not 1 <= tail <= horizon or not np.isfinite(tol) or tol < 0:
        raise ValueError("Require 1 <= eval_tail <= trial_episodes and tolerance >= 0.")

    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        initial_float = np.array(checkpoint["V"], dtype=np.float64, copy=True)
        initial_quantized = np.array(checkpoint["Vq"], dtype=np.float64, copy=True)
        theta = np.array(checkpoint["theta"], dtype=np.float64, copy=True)
        alpha = float(checkpoint["alpha"])
        gamma = float(checkpoint["gamma"])
        source_bits = int(checkpoint["frac_bits"])
        checkpoint_episode = int(checkpoint["episode"])
    if (not np.isfinite(alpha) or not 0 < alpha <= 1
            or not np.isfinite(gamma) or not 0 <= gamma <= 1):
        raise ValueError("Invalid checkpoint learning rate or discount.")

    checkpoint_id = checkpoint_path.stem
    policy_id = hashlib.sha256(theta.tobytes()).hexdigest()[:16]
    # Different bit settings with the same frozen policy and sampling seeds
    # share an experience stream: keep them together in train/test splitting.
    group_context = dict(policy_id=policy_id, map_name=config["map_name"],
                         is_slippery=config["is_slippery"],
                         action_seed=config["action_seed"], env_seed=config["env_seed"])
    split_group = hashlib.sha256(json.dumps(group_context, sort_keys=True).encode()).hexdigest()[:16]
    env = gym.make("FrozenLake-v1", map_name=config["map_name"],
                   is_slippery=config["is_slippery"])
    try:
        num_states, num_actions = env.observation_space.n, env.action_space.n
        if (initial_float.shape != (num_states,)
                or initial_quantized.shape != (num_states,)
                or theta.shape != (num_states, num_actions)):
            raise ValueError("Checkpoint arrays do not match the configured environment.")
        if not all(np.isfinite(x).all() for x in (initial_float, initial_quantized, theta)):
            raise ValueError("Checkpoint contains non-finite values.")
        nonterminal = ~np.isin(env.unwrapped.desc.flatten(), [b"H", b"G"])
        if not nonterminal.any():
            raise ValueError("No nonterminal states available for RMSE.")
        if (np.any(initial_float[~nonterminal] != 0)
                or np.any(initial_quantized[~nonterminal] != 0)):
            raise ValueError("Terminal-state values must be zero.")
        policy = np.array([_get_policy(row) for row in theta])
        truth = calculate_true_values(env, theta, gamma)
        bit_array = np.asarray(bits, dtype=np.int64)
        trial_rows = []

        for trial_seed in seeds:
            action_seed, env_seed = derive_trial_seeds(checkpoint_id, trial_seed)
            rng = np.random.default_rng(action_seed)
            V = initial_float.copy()
            Vq = np.stack([quantize(initial_quantized, b) for b in bits])
            float_errors = np.empty(horizon)
            quantized_errors = np.empty((horizon, len(bits)))

            for episode in range(horizon):
                state, _ = env.reset(seed=env_seed if episode == 0 else None)
                done = False
                while not done:
                    action = int(rng.choice(num_actions, p=policy[state]))
                    next_state, reward, terminated, truncated, _ = env.step(action)

                    # One sampled transition updates every branch, preserving
                    # paired experience even though their value estimates differ.
                    target = reward if terminated else reward + gamma * V[next_state]
                    V[state] += alpha * (target - V[state])
                    targets = (np.full(len(bits), reward) if terminated
                               else reward + gamma * Vq[:, next_state])
                    candidates = Vq[:, state] + alpha * (targets - Vq[:, state])
                    Vq[:, state] = quantize(candidates, bit_array)

                    done = terminated or truncated
                    state = next_state

                float_errors[episode] = np.sqrt(np.mean((V[nonterminal] - truth[nonterminal]) ** 2))
                quantized_errors[episode] = np.sqrt(np.mean(
                    (Vq[:, nonterminal] - truth[nonterminal]) ** 2, axis=1))

            float_mean = float(float_errors[-tail:].mean())
            quantized_mean = quantized_errors[-tail:].mean(axis=0)
            if not np.isfinite(float_mean) or not np.isfinite(quantized_mean).all():
                raise ValueError(f"Non-finite rollout score at {checkpoint_id}.")
            for index, b in enumerate(bits):
                trial_rows.append(dict(
                    run_id=config["run_id"], checkpoint_id=checkpoint_id,
                    checkpoint_episode=checkpoint_episode, current_frac_bits=source_bits,
                    candidate_frac_bits=b, trial_seed=int(trial_seed),
                    action_seed=action_seed, env_seed=env_seed,
                    trial_episodes=horizon, eval_tail_episodes=tail,
                    float_mean_rmse=float_mean,
                    quantized_mean_rmse=float(quantized_mean[index]),
                    rmse_gap=float(quantized_mean[index] - float_mean)))

        summaries = []
        for b in bits:
            rows = [row for row in trial_rows if row["candidate_frac_bits"] == b]
            gaps = np.array([row["rmse_gap"] for row in rows])
            mean_gap = float(gaps.mean())
            summaries.append(dict(
                run_id=config["run_id"], checkpoint_id=checkpoint_id,
                checkpoint_episode=checkpoint_episode, current_frac_bits=source_bits,
                candidate_frac_bits=b, n_trials=len(rows),
                trial_episodes=horizon, eval_tail_episodes=tail,
                mean_float_rmse=float(np.mean([row["float_mean_rmse"] for row in rows])),
                mean_quantized_rmse=float(np.mean([row["quantized_mean_rmse"] for row in rows])),
                mean_rmse_gap=mean_gap,
                std_rmse_gap=float(gaps.std(ddof=1)) if len(rows) > 1 else 0.0,
                tolerance=tol, feasible=bool(mean_gap <= tol)))

        best = select_label(summaries, tol)
        label = dict(
            run_id=config["run_id"], checkpoint_id=checkpoint_id,
            policy_id=policy_id, split_group=split_group,
            checkpoint_episode=checkpoint_episode, current_frac_bits=source_bits,
            tolerance=tol, trial_episodes=horizon, eval_tail_episodes=tail,
            n_trials=len(seeds), feasible=best is not None,
            best_next_frac_bits=best["candidate_frac_bits"] if best else "",
            selected_mean_q_rmse=best["mean_quantized_rmse"] if best else "",
            reference_mean_rmse=summaries[0]["mean_float_rmse"],
            selected_mean_rmse_gap=best["mean_rmse_gap"] if best else "",
            tolerance_margin=tol - best["mean_rmse_gap"] if best else "",
            status="feasible" if best else "no_candidate_within_tolerance")
        return trial_rows, summaries, label
    finally:
        env.close()


def discover_checkpoints(data_root):
    """Read a single run or a feature_collection directory; skip warmup."""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")
    configs = ([root / "config.json"] if (root / "config.json").is_file()
               else sorted(root.glob("*/config.json")))
    jobs, seen = [], set()
    for config_path in configs:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("phase") != "collect":
            continue
        run_policy = None
        for feature in read_csv(config_path.parent / "features.csv"):
            checkpoint_id = feature["checkpoint_id"]
            if feature.get("phase") != "collect" or feature["run_id"] != config["run_id"]:
                raise ValueError(f"Feature/config identity mismatch: {checkpoint_id}")
            if checkpoint_id in seen:
                raise ValueError(f"Duplicate checkpoint ID: {checkpoint_id}")
            seen.add(checkpoint_id)
            checkpoint = config_path.parent / "checkpoints" / f"{checkpoint_id}.npz"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            with np.load(checkpoint, allow_pickle=False) as snapshot:
                if (int(snapshot["episode"]) != int(feature["episode_end"])
                        or int(snapshot["frac_bits"]) != int(feature["current_frac_bits"])
                        or not np.isclose(float(snapshot["alpha"]), float(feature["alpha"]))):
                    raise ValueError(f"Feature/checkpoint mismatch: {checkpoint_id}")
                policy_hash = hashlib.sha256(snapshot["theta"].tobytes()).hexdigest()
                if run_policy is not None and policy_hash != run_policy:
                    raise ValueError(f"Actor changed within collect run: {config['run_id']}")
                run_policy = policy_hash
            features = {name: float(feature[name]) for name in FEATURE_NAMES}
            if not np.isfinite(list(features.values())).all():
                raise ValueError(f"Invalid feature values: {checkpoint_id}")
            jobs.append((checkpoint, config, features))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=PROJECT_ROOT / "Experiment/results/feature_collection")
    parser.add_argument("--output", type=Path, help="New output directory; existing paths are refused")
    parser.add_argument("--bits", type=int, nargs="+", help="Override candidate bits in config.json")
    parser.add_argument("--trial-seeds", type=int, nargs="+", default=[9001, 9002, 9003])
    parser.add_argument("--trial-episodes", type=int, help="Default: the run's config.json")
    parser.add_argument("--eval-tail", type=int, help="Default: the run's config.json")
    parser.add_argument("--tolerance", type=float, help="Default: extra_rmse_tolerance in config.json")
    parser.add_argument("--max-checkpoints", type=int, help="Small initial test; default processes all")
    args = parser.parse_args()
    if args.max_checkpoints is not None and args.max_checkpoints < 1:
        parser.error("--max-checkpoints must be positive.")
    try:
        jobs = discover_checkpoints(args.data_root)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not jobs:
        parser.error("No collect checkpoints found. Run the data collector first.")
    if args.max_checkpoints is not None:
        jobs = jobs[:args.max_checkpoints]
    output = (args.output.resolve() if args.output else
              args.data_root.resolve().parent / "labeled_data" / ("labels_" + uuid4().hex[:8]))
    output.mkdir(parents=True, exist_ok=False)
    source_before = file_hash(Path(__file__))
    collector_before = file_hash(PROJECT_ROOT / "Experiment/FrozenLake_Experiment.py")
    manifest = dict(
        status="running", data_root=str(args.data_root.resolve()), output=str(output),
        checkpoint_count=len(jobs), completed_checkpoints=0,
        trial_seeds=args.trial_seeds, trial_episodes_override=args.trial_episodes,
        eval_tail_override=args.eval_tail, tolerance_override=args.tolerance,
        candidate_bits_override=args.bits, feature_names=FEATURE_NAMES,
        target="best_next_frac_bits", label_rule="smallest candidate with mean RMSE gap <= tolerance",
        reference_initialization="saved float V", quantized_initialization="saved Vq for all candidates",
        policy="frozen", future_sampling="fresh paired RNG streams, stable per checkpoint/trial",
        error_target="nonterminal-state RMSE against the base-environment frozen-policy V^pi",
        label_script_sha256=source_before, collector_sha256=collector_before,
        numpy=np.__version__, gymnasium=gym.__version__,
        note="Mean-gap labels are finite-trial empirical labels, not accuracy guarantees. "
             "No feasible candidate is stored with an empty target and feasible=False.",
        inputs=[])
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    try:
        with CsvOutputs(output) as write_rows:
            for index, (checkpoint, config, features) in enumerate(jobs, 1):
                before = file_hash(checkpoint)
                trials, summaries, label = evaluate_checkpoint(
                    checkpoint, config, candidate_bits=args.bits,
                    trial_seeds=args.trial_seeds, trial_episodes=args.trial_episodes,
                    eval_tail=args.eval_tail, tolerance=args.tolerance)
                if file_hash(checkpoint) != before:
                    raise RuntimeError(f"Checkpoint changed during evaluation: {checkpoint}")
                training_row = dict(
                    run_id=config["run_id"], checkpoint_id=checkpoint.stem,
                    policy_id=label["policy_id"], split_group=label["split_group"],
                    **features, tolerance=label["tolerance"],
                    best_next_frac_bits=label["best_next_frac_bits"], feasible=label["feasible"])
                write_rows("candidate_results.csv", trials)
                write_rows("candidate_summary.csv", summaries)
                write_rows("labels.csv", [label])
                write_rows("training_data.csv", [training_row])
                manifest["completed_checkpoints"] = index
                manifest["inputs"].append(dict(
                    checkpoint=str(checkpoint.resolve()), sha256=before,
                    run_id=config["run_id"], collector_episode_num=config["episode_num"]))
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                chosen = label["best_next_frac_bits"] if label["feasible"] else "NONE"
                print(f"[{index}/{len(jobs)}] {checkpoint.stem}: label={chosen}", flush=True)
        if (file_hash(Path(__file__)) != source_before
                or file_hash(PROJECT_ROOT / "Experiment/FrozenLake_Experiment.py") != collector_before):
            raise RuntimeError("A source file changed during labeling; review the saved source hashes.")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    manifest.update(status="complete", source_files_unchanged=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved labels to:", output, flush=True)


class CsvOutputs:
    """Stream four tables so completed checkpoints survive interruption."""
    def __init__(self, directory):
        self.directory, self.files, self.writers = directory, {}, {}

    def __enter__(self):
        return self.write

    def write(self, name, rows):
        if name not in self.files:
            file = (self.directory / name).open("w", newline="", encoding="utf-8")
            self.files[name] = file
            self.writers[name] = csv.DictWriter(file, fieldnames=list(rows[0]))
            self.writers[name].writeheader()
        self.writers[name].writerows(rows)
        self.files[name].flush()

    def __exit__(self, *args):
        for file in self.files.values():
            file.close()


if __name__ == "__main__":
    main()
