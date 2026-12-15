"""Run the original TD0.py with in-memory FRAC_BITS overrides.

Example reproduction (choose a new output directory):
    python run_sweep.py --output ../frac_bits_reproduction

Training functions and source files are not rewritten. Python profiling observes
episode-end values and function-return locals that main() does not return.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import runpy
import sys

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_SOURCE = Path("/Users/kaziren/PycharmProjects/PythonProject/ELEN6885/Experiment/TD0.py")
BITS = [2, 3, 4, 6, 8, 10, 12, 16]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def combine_saved_tables(output):
    combined = []
    shared_policy = None
    for bits in BITS:
        with (output / f"frac_bits_{bits:02d}" / "final_values_policy.csv").open() as f:
            rows = list(csv.DictReader(f))
        combined.extend(dict(frac_bits=bits, **row) for row in rows)
        if shared_policy is None:
            shared_policy = [{key: row[key] for key in
                              ("state", "theta", "p_left", "p_right")} for row in rows]
    write_csv(output / "final_values_all_bits.csv", combined)
    write_csv(output / "final_policy.csv", shared_policy)


def execute_original(source, bits, directory):
    directory.mkdir(exist_ok=False)
    namespace = runpy.run_path(str(source), run_name=f"td0_sweep_{bits}")
    main = namespace["main"]
    globals_ = main.__globals__
    globals_["FRAC_BITS"] = bits
    true_value_code = globals_["calculate_true_values"].__code__
    main_code = main.__code__
    history = {name: [] for name in ("V", "Vq", "theta", "true_values")}
    captured = {}
    original_figures = []

    def observe(frame, event, value):
        if event != "return":
            return
        if (frame.f_code is true_value_code and frame.f_back is not None
                and frame.f_back.f_code is main_code and value is not None):
            local = frame.f_back.f_locals
            for name in ("V", "Vq", "theta"):
                history[name].append(local[name].copy())
            history["true_values"].append(np.asarray(value).copy())
        elif frame.f_code is main_code:
            for name in ("V", "Vq", "theta", "rmse", "q_rmse"):
                captured[name] = np.array(frame.f_locals[name], copy=True)
            for name in ("alpha", "beta", "gamma", "num_episodes"):
                captured[name] = frame.f_locals[name]

    def save_show(*args, **kwargs):
        names = ["rmse.png", "q_rmse.png"]
        for number in list(plt.get_fignums()):
            figure = plt.figure(number)
            filename = names[len(original_figures)]
            figure.savefig(directory / filename, dpi=180)
            original_figures.append(filename)
            plt.close(figure)

    output = io.StringIO()
    previous_profile, previous_show = sys.getprofile(), plt.show
    plt.show = save_show
    try:
        with contextlib.redirect_stdout(output):
            sys.setprofile(observe)
            try:
                returned = main()
            finally:
                sys.setprofile(previous_profile)
    finally:
        plt.show = previous_show
        plt.close("all")

    (directory / "stdout.txt").write_text(output.getvalue(), encoding="utf-8")
    arrays = {name: np.stack(values) for name, values in history.items()}
    count = captured["num_episodes"]
    assert len(arrays["V"]) == count
    assert len(original_figures) == 2
    np.testing.assert_array_equal(returned, captured["V"])
    for name in ("V", "Vq", "theta"):
        np.testing.assert_array_equal(arrays[name][-1], captured[name])

    # Verify the metrics saved by the user's original implementation.
    for name, metric in (("V", "rmse"), ("Vq", "q_rmse")):
        expected = np.sqrt(np.mean(
            (arrays[name][:, 1:6] - arrays["true_values"]) ** 2, axis=1))
        np.testing.assert_allclose(expected, captured[metric], rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(arrays["V"][:, [0, 6]], 0)
    np.testing.assert_array_equal(arrays["Vq"][:, [0, 6]], 0)
    scaled = arrays["Vq"] * (2 ** bits)
    np.testing.assert_array_equal(scaled, np.rint(scaled))

    p = globals_["sigmoid"](arrays["theta"][:, 1:6])
    policy = np.stack((1 - p, p), axis=-1)
    # Independently check Bellman residuals for every recorded true-value vector.
    next_value = np.zeros_like(arrays["true_values"])
    next_value[:, :-1] += p[:, :-1] * arrays["true_values"][:, 1:]
    next_value[:, 1:] += (1 - p[:, 1:]) * arrays["true_values"][:, :-1]
    target = captured["gamma"] * next_value
    target[:, -1] += p[:, -1]
    residual = float(np.max(np.abs(target - arrays["true_values"])))
    assert residual < 1e-10

    episodes = np.arange(1, count + 1)
    np.savez_compressed(
        directory / "history.npz", episodes=episodes,
        V_history=arrays["V"], Vq_history=arrays["Vq"],
        theta_history=arrays["theta"], policy_history=policy,
        true_value_history=arrays["true_values"],
        rmse=captured["rmse"], q_rmse=captured["q_rmse"])
    np.savetxt(directory / "metrics.csv",
               np.column_stack((episodes, captured["rmse"], captured["q_rmse"])),
               delimiter=",", header="episode,rmse,q_rmse", comments="",
               fmt=["%d", "%.17g", "%.17g"])
    states = []
    for state in range(1, 6):
        states.append(dict(
            state=state, V=float(captured["V"][state]),
            Vq=float(captured["Vq"][state]),
            true_value=float(arrays["true_values"][-1, state - 1]),
            theta=float(captured["theta"][state]),
            p_left=float(policy[-1, state - 1, 0]),
            p_right=float(policy[-1, state - 1, 1])))
    write_csv(directory / "final_values_policy.csv", states)
    final = dict(frac_bits=bits, alpha=captured["alpha"], beta=captured["beta"],
                 gamma=captured["gamma"], episodes=count, seed=6885,
                 V=captured["V"].tolist(), Vq=captured["Vq"].tolist(),
                 theta=captured["theta"].tolist(),
                 true_values=arrays["true_values"][-1].tolist(),
                 policy=policy[-1].tolist(),
                 final_rmse=float(captured["rmse"][-1]),
                 final_q_rmse=float(captured["q_rmse"][-1]))
    (directory / "final.json").write_text(json.dumps(final, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(1, 6)
    axes[0].plot(x, arrays["true_values"][-1], "k--o", label="Current-policy true value")
    axes[0].plot(x, captured["V"][1:6], "s-", label="Float V")
    axes[0].plot(x, captured["Vq"][1:6], "^-", label=f"Quantized V ({bits} fractional bits)")
    axes[0].set(xlabel="State", ylabel="Value", xticks=x, title="Final value functions")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[1].bar(x, policy[-1, :, 0], label="Left", color="#e7a64b")
    axes[1].bar(x, policy[-1, :, 1], bottom=policy[-1, :, 0],
                label="Right", color="#437fa8")
    axes[1].set(xlabel="State", ylabel="Action probability", xticks=x,
                ylim=(0, 1), title="Final actor policy")
    axes[1].legend()
    fig.suptitle(f"Original TD0.py | frac_bits={bits} | seed=6885 | {count:,} episodes")
    fig.tight_layout()
    fig.savefig(directory / "value_policy.png", dpi=180)
    plt.close(fig)

    row = dict(frac_bits=bits, seed=6885, episodes=count,
               alpha=captured["alpha"], beta=captured["beta"], gamma=captured["gamma"],
               final_rmse=float(captured["rmse"][-1]),
               final_q_rmse=float(captured["q_rmse"][-1]),
               tail1000_mean_rmse=float(np.mean(captured["rmse"][-1000:])),
               tail1000_mean_q_rmse=float(np.mean(captured["q_rmse"][-1000:])),
               max_bellman_residual=residual,
               start_state_true_value=float(arrays["true_values"][-1, 2]))
    return row, arrays, captured, policy


def overview(output, results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    first = results[0]
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(results)))
    episodes = np.arange(1, first[0]["episodes"] + 1)
    states = np.arange(1, 6)
    for color, (row, arrays, captured, policy) in zip(colors, results):
        label = f"{row['frac_bits']} frac bits"
        axes[0, 0].plot(episodes, captured["q_rmse"], color=color, label=label, linewidth=1)
        axes[1, 0].plot(states, captured["Vq"][1:6], "o-", color=color, label=label)
    axes[0, 0].plot(episodes, first[2]["rmse"], "k--", label="Float V", linewidth=1.4)
    axes[0, 0].set(xlabel="Training episode", ylabel="RMSE (log scale)",
                   title="RMSE against each episode's current policy", yscale="log")
    axes[0, 0].legend(ncol=3, fontsize=8)
    axes[0, 0].grid(alpha=0.2)
    bits = [item[0]["frac_bits"] for item in results]
    axes[0, 1].plot(bits, [r[0]["final_q_rmse"] for r in results], "o-", label="Final quantized RMSE")
    axes[0, 1].plot(bits, [r[0]["tail1000_mean_q_rmse"] for r in results], "s-",
                    label="Last 1,000 episodes: mean quantized RMSE")
    axes[0, 1].axhline(first[0]["final_rmse"], color="black", linestyle="--", label="Final float RMSE")
    axes[0, 1].axhline(first[0]["tail1000_mean_rmse"], color="gray", linestyle=":", label="Tail mean float RMSE")
    axes[0, 1].set(xlabel="Fractional bits", ylabel="RMSE (log scale)",
                   title="Precision versus error", xticks=bits, yscale="log")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.2)
    axes[1, 0].plot(states, first[1]["true_values"][-1], "k--", linewidth=2, label="Current-policy true V")
    axes[1, 0].plot(states, first[2]["V"][1:6], "x:", color="gray", label="Float V")
    axes[1, 0].set(xlabel="State", ylabel="Value", title="Final value functions", xticks=states)
    axes[1, 0].grid(alpha=0.2)
    axes[1, 0].legend(ncol=3, fontsize=8)
    policy = first[3][-1]
    axes[1, 1].bar(states, policy[:, 0], label="Left", color="#e7a64b")
    axes[1, 1].bar(states, policy[:, 1], bottom=policy[:, 0], label="Right", color="#437fa8")
    for x, p in zip(states, policy[:, 1]):
        axes[1, 1].text(x, 0.5, f"P(right)\n{p:.4f}", ha="center", va="center", fontsize=9)
    axes[1, 1].set(xlabel="State", ylabel="Action probability", xticks=states,
                   ylim=(0, 1), title="Final policy shared by all runs")
    axes[1, 1].legend(loc="lower right")
    fig.suptitle("TD(0) fractional-precision sweep: original training implementation", fontsize=15)
    fig.text(0.5, 0.015,
             "Single seed 6885; 10,000 episodes; alpha=0.1; beta=0.05; gamma=1. "
             "Actor updates use the float critic in every run.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = source.parent.parent / "Environment/simple_line_environment.py"
    original_hashes = {str(path): digest(path) for path in (source, environment)}
    snapshots = output / "source_snapshot"
    snapshots.mkdir(exist_ok=False)
    for path in (source, environment):
        (snapshots / path.name).write_bytes(path.read_bytes())
    sys.path.insert(0, str(source.parent.parent))
    results = []
    for bits in BITS:
        for path, expected in original_hashes.items():
            assert digest(Path(path)) == expected, "A source file changed during the sweep."
        result = execute_original(source, bits, output / f"frac_bits_{bits:02d}")
        if results:
            # Vq is passive in this implementation: float values and actor are identical.
            for name in ("V", "theta", "true_values"):
                np.testing.assert_array_equal(result[1][name], results[0][1][name])
            np.testing.assert_array_equal(result[2]["rmse"], results[0][2]["rmse"])
            np.testing.assert_array_equal(result[3], results[0][3])
        results.append(result)
        row = result[0]
        print(f"frac_bits={bits:2d}: RMSE={row['final_rmse']:.8f}, "
              f"q_RMSE={row['final_q_rmse']:.8f}, "
              f"tail_q_RMSE={row['tail1000_mean_q_rmse']:.8f}", flush=True)

    write_csv(output / "summary.csv", [r[0] for r in results])
    combine_saved_tables(output)
    overview(output, results)
    final_hashes = {path: digest(Path(path)) for path in original_hashes}
    assert original_hashes == final_hashes
    manifest = dict(
        source=str(source), fractional_bits=BITS, seed=6885,
        alpha=results[0][0]["alpha"], beta=results[0][0]["beta"],
        gamma=results[0][0]["gamma"], episodes=results[0][0]["episodes"],
        python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__,
        sha256_before=original_hashes, sha256_after=final_hashes, source_unchanged=True,
        all_float_histories_identical=True, all_policy_histories_identical=True,
        rmse_definition="sqrt(mean((V[1:6] - current_policy_true_values)**2))",
        q_rmse_definition="sqrt(mean((Vq[1:6] - current_policy_true_values)**2))",
        original_plot_names=["rmse.png", "q_rmse.png"],
        note="Only the in-memory FRAC_BITS global is overridden. Original main(), "
             "quantize(), policy updates and per-episode true-value calculations are executed unchanged.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Source SHA-256 checks: unchanged. All result checks passed.", flush=True)
    print("Output:", output, flush=True)


if __name__ == "__main__":
    main()
