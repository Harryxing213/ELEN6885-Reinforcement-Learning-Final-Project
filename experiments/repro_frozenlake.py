"""Reproduce the Nov 13 FrozenLake quick check with the bit-exact library, and test H2 for control.

Q-learning on FrozenLake 4x4 slippery (gamma = 0.95, alpha = 0.1, epsilon = 0.1, random
non-terminal start state per training episode, 20,000 episodes, 100-step cap), under
first-index and random tie-breaking, 30 seeds.  The learned greedy policy is scored by its
exact probability of reaching the goal from state 0 within 100 steps (Nov 13 estimated it
from 2,000 sampled episodes).

Cells: truncation with 6..12 fractional bits; round-to-nearest and stochastic rounding with
5, 6, 7, 8 and 10; float64.  Nov 13 had 6 and 8 bits for the three modes.

Prediction tested (H2): truncation acts like a reward of -LSB/(2 alpha) per step, so the
learned policy should be the optimal policy of that shifted MDP; it stops being the original
optimal policy once LSB/(2 alpha) exceeds the critical shift c*.

    python experiments/repro_frozenlake.py            # about ten minutes on two cores
    python experiments/repro_frozenlake.py --quick    # 4 seeds, 1,500 episodes (smoke test)

Writes results/repro_frozenlake_runs.csv, _summary.csv, .md and _q.npz (final tables).
"""
import argparse
import time
from multiprocessing import Pool, cpu_count

import numpy as np

from _util import RESULTS, md_table, mean_se, write_csv
from fxtd import Cell, evaluate_greedy, frozen_lake, qlearning_batch, value_iteration
from fxtd.fixedpoint import NEAREST, STOCHASTIC, TRUNCATE
from fxtd.theory import critical_shift, shifted_success

ALPHA, GAMMA, EPS = 0.1, 0.95, 0.1
TIES = ("first", "random")
BITS = {TRUNCATE: (6, 7, 8, 9, 10, 11, 12), NEAREST: (5, 6, 7, 8, 10), STOCHASTIC: (5, 6, 7, 8, 10)}
# Nov 13 quick check, 30 seeds: mean success, s.e., median, share of seeds below 0.5, tied states
NOV13 = {
    ("first", "float64"): (0.650, 0.025, 0.725, 0.20, 0.0), ("random", "float64"): (0.624, 0.023, 0.663, 0.20, 0.0),
    ("first", 8, NEAREST): (0.692, 0.012, 0.728, 0.00, 0.0), ("random", 8, NEAREST): (0.702, 0.014, 0.735, 0.03, 0.1),
    ("first", 8, STOCHASTIC): (0.615, 0.022, 0.637, 0.17, 0.1), ("random", 8, STOCHASTIC): (0.620, 0.023, 0.689, 0.23, 0.2),
    ("first", 8, TRUNCATE): (0.213, 0.037, 0.177, 0.87, 4.8), ("random", 8, TRUNCATE): (0.069, 0.004, 0.065, 1.00, 4.7),
    ("first", 6, NEAREST): (0.687, 0.012, 0.715, 0.03, 0.4), ("random", 6, NEAREST): (0.570, 0.021, 0.583, 0.27, 0.5),
    ("first", 6, STOCHASTIC): (0.549, 0.032, 0.517, 0.33, 0.9), ("random", 6, STOCHASTIC): (0.515, 0.032, 0.514, 0.47, 0.8),
    ("first", 6, TRUNCATE): (0.000, 0.000, 0.000, 1.00, 9.1), ("random", 6, TRUNCATE): (0.024, 0.001, 0.025, 1.00, 8.4),
}


def cells_for(tie, fixed):
    if not fixed:
        return [Cell(alpha=ALPHA, gamma=GAMMA, eps=EPS, tie=tie)]
    return [Cell(alpha=ALPHA, gamma=GAMMA, eps=EPS, tie=tie, fl=F, mode=m) for m in (NEAREST, STOCHASTIC, TRUNCATE) for F in BITS[m]]


def run_job(job):
    tie, fixed, n_seeds, n_episodes = job
    mdp = frozen_lake()
    cells = cells_for(tie, fixed)
    out = qlearning_batch(mdp, cells, range(n_seeds), n_episodes, max_steps=100)
    ev = evaluate_greedy(mdp, out["q_final"], tie, start=0, horizon=100)
    return dict(tie=tie, fixed=fixed, cells=cells, q=out["q_final"], success=ev["success"], tied=ev["tied"],
                steps=out["steps"], saturations=out["saturations"], mean_error_lsb=out["mean_error_lsb"])


def key_of(tie, cell):
    return (tie, "float64") if cell.fl is None else (tie, cell.fl, cell.mode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(2, cpu_count()))
    ap.add_argument("--tag", default="repro_frozenlake")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.episodes, args.tag = 4, 1500, args.tag + "_quick"

    t0 = time.time()
    jobs = [(tie, fixed, args.seeds, args.episodes) for tie in TIES for fixed in (True, False)]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(run_job, jobs, chunksize=1)
    else:
        results = [run_job(j) for j in jobs]
    elapsed = time.time() - t0

    mdp = frozen_lake()
    a_q = Cell(alpha=ALPHA, gamma=GAMMA).alpha_q() / 65536.0
    g_q = Cell(alpha=ALPHA, gamma=GAMMA).gamma_q() / 65536.0
    q_star, _, _ = value_iteration(mdp, g_q)
    best = float(evaluate_greedy(mdp, q_star, "random")["success"])
    c_star = critical_shift(mdp, g_q)

    runs, summary, tables = [], {}, {}
    for res in results:
        assert res["saturations"].sum() == 0, "a value saturated: add integer bits"
        for i, cell in enumerate(res["cells"]):
            key = key_of(res["tie"], cell)
            s = res["success"][i]
            tables["|".join(str(k) for k in key)] = res["q"][i]
            for j in range(args.seeds):
                runs.append(dict(tie=res["tie"], fl="float64" if cell.fl is None else cell.fl, mode=cell.mode if cell.fl is not None else "-",
                                 seed=j, success=s[j], tied_states=int(res["tied"][i, j]), q_start=res["q"][i, j, 0].max(),
                                 q_max=res["q"][i, j].max(), steps=int(res["steps"][i, j]),
                                 mean_error_lsb=res["mean_error_lsb"][i, j] if cell.fl is not None else ""))
            m, se = mean_se(s)
            summary[key] = dict(tie=res["tie"], fl="float64" if cell.fl is None else cell.fl, mode=cell.mode if cell.fl is not None else "-",
                                success=m, success_se=se, median=float(np.median(s)), share_below_half=float((s < 0.5).mean()),
                                tied_states=float(res["tied"][i].mean()), q_start=float(res["q"][i, :, 0].max(-1).mean()),
                                steps_per_episode=float(res["steps"][i].mean() / args.episodes),
                                mean_error_lsb=float(res["mean_error_lsb"][i].mean()) if cell.fl is not None else "")
    write_csv(RESULTS / f"{args.tag}_runs.csv", runs)
    order = sorted(summary, key=lambda k: (k[0], 0 if k[1] == "float64" else 1, str(k[2:]) , k[1] if k[1] != "float64" else 0))
    write_csv(RESULTS / f"{args.tag}_summary.csv", [summary[k] for k in order])
    np.savez_compressed(RESULTS / f"{args.tag}_q.npz", **tables)

    def cellstr(key):
        r = summary[key]
        return f"{r['success']:.3f} +/- {r['success_se']:.3f}"

    out = [f"# FrozenLake: Q-learning in fixed point ({args.seeds} seeds, {args.episodes} episodes)", "",
           "Generated by `experiments/repro_frozenlake.py`. FrozenLake 4x4 slippery, gamma = 0.95 (62259/65536), "
           "alpha = 0.1 (6554/65536), epsilon = 0.1, random non-terminal start state per training episode, 100-step cap. "
           "Score: exact probability that the greedy policy reaches the goal from state 0 within 100 steps. "
           f"The optimal policy scores {best:.4f}. Entries are means over seeds; +/- is one standard error.", ""]

    # ---- 1. reproduction ---------------------------------------------------------------
    out += ["## 1. Reproduction of the Nov 13 quick check", "",
            "z is the difference from the Nov 13 mean divided by the combined standard error.", ""]
    rows, worst = [], 0.0
    for tie in TIES:
        for key in [(tie, "float64")] + [(tie, F, m) for F in (8, 6) for m in (NEAREST, STOCHASTIC, TRUNCATE)]:
            r, old = summary[key], NOV13[key]
            se = float(np.hypot(r["success_se"], old[1]))
            z = (r["success"] - old[0]) / se if se > 0 else 0.0
            worst = max(worst, abs(z))
            name = "float64" if key[1] == "float64" else f"{key[1]} bits, {key[2]}"
            rows.append([tie, name, cellstr(key), f"{old[0]:.3f} +/- {old[1]:.3f}", f"{z:+.1f}", f"{r['median']:.3f}", f"{old[2]:.3f}",
                         f"{r['share_below_half']:.2f}", f"{old[3]:.2f}", f"{r['tied_states']:.1f}", f"{old[4]:.1f}"])
    out += [md_table(["Ties", "Value table", "Success", "Nov 13", "z", "Median", "Nov 13", "Seeds < 0.5", "Nov 13",
                      "Tied states", "Nov 13"], rows), "", f"Largest |z|: {worst:.1f}.", ""]

    # ---- 2. all cells ------------------------------------------------------------------
    out += ["## 2. All cells", ""]
    for tie in TIES:
        rows = []
        f = summary[(tie, "float64")]
        rows.append(["float64", "-", cellstr((tie, "float64")), f"{f['median']:.3f}", f"{f['share_below_half']:.2f}",
                     f"{f['tied_states']:.1f}", f"{f['q_start']:.4f}", f"{f['steps_per_episode']:.1f}", "-"])
        for m in (NEAREST, STOCHASTIC, TRUNCATE):
            for F in BITS[m]:
                r = summary[(tie, F, m)]
                rows.append([m, F, cellstr((tie, F, m)), f"{r['median']:.3f}", f"{r['share_below_half']:.2f}", f"{r['tied_states']:.1f}",
                             f"{r['q_start']:.4f}", f"{r['steps_per_episode']:.1f}", f"{r['mean_error_lsb']:+.3f}"])
        out += [f"**{tie} ties**", "",
                md_table(["Mode", "Frac. bits", "Success", "Median", "Seeds < 0.5", "Tied states", "Mean max Q(start)",
                          "Steps per training episode", "Mean rounding error (LSB)"], rows), ""]

    # ---- 3. H2 for control -------------------------------------------------------------
    f_crit = int(np.floor(-np.log2(2 * a_q * c_star))) + 1
    out += ["## 3. H2: truncation as a per-step penalty", "",
            f"Critical shift of this task: c* = {c_star:.5f} per step (the optimal policy stays optimal for penalties below it). "
            f"Truncation shifts every reward by about -LSB/(2 alpha), so the prediction is that the learned policy changes when "
            f"LSB/(2 alpha) > c*, i.e. below {f_crit} fractional bits at alpha = 0.1. \"Predicted\" is the exact score of the policy "
            "that is optimal for the shifted MDP (ties broken at random).", ""]
    rows = []
    for F in BITS[TRUNCATE]:
        lsb = 2.0 ** -F
        c = lsb / (2 * a_q)
        pred = shifted_success(mdp, g_q, -c, tie="random")
        pred_full = shifted_success(mdp, g_q, -2 * c, tie="random")
        rows.append([F, f"{c:.5f}", f"{c / c_star:.2f}", f"{pred:.3f}", f"{pred_full:.3f}",
                     cellstr(("random", F, TRUNCATE)), cellstr(("first", F, TRUNCATE)),
                     f"{summary[('random', F, TRUNCATE)]['mean_error_lsb']:.3f}"])
    out += [md_table(["Frac. bits", "LSB/(2 alpha)", "Ratio to c*", "Predicted (shift LSB/2alpha)", "Predicted (shift LSB/alpha)",
                      "Measured, random ties", "Measured, first-index ties", "Mean rounding error (LSB)"], rows), "",
            f"Run time {elapsed:.0f} s on {args.workers} worker(s)."]
    text = "\n".join(out) + "\n"
    (RESULTS / f"{args.tag}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
