"""E2: fixed-point Q-learning across word lengths, rounding modes, step sizes and environments.

For every environment the script (a) computes by exact dynamic programming the per-step penalties
at which the optimal policy of the task changes, which the reward-shift model turns into a
predicted word length for truncation, and (b) trains Q-learning in float64 and in fixed point on
the same random streams and scores the learned greedy policy exactly (no sampled evaluation).

Environments and protocol:

  lake4   FrozenLake 4x4 slippery, gamma = 0.95, random non-terminal start, 100-step cap.
          Score: probability of reaching the goal from state 0 within 100 steps.
  lake8   FrozenLake 8x8 slippery, gamma = 0.95, random non-terminal start, 200-step cap.
          Score: probability of reaching the goal from state 0 within 200 steps.
  cliff   Cliff walking 4x12, gamma = 1, start cell, 200-step cap.
          Score: expected return of the greedy policy over 100 steps from the start (optimum -13);
          the summary also gives the share of seeds whose greedy policy is optimal.
  trading Continuing trading task estimated from daily prices (fxtd.trading), gamma = 0.99,
          random start state, restarts every 250 steps.  Score: return of the greedy policy in
          per cent per year, 252 (1 - gamma) times its discounted value averaged over the states.

Behaviour is epsilon-greedy with epsilon = 0.1.  The number of episodes is scaled with 1 / alpha.

    python experiments/sweep_control.py --env lake4                # about 15 minutes on two cores
    python experiments/sweep_control.py --env cliff
    python experiments/sweep_control.py --env lake8                # about 20 minutes
    python experiments/sweep_control.py --env trading              # about 25 minutes
    python experiments/sweep_control.py --env lake4 --quick        # trial run, writes control_lake4_quick*

Writes results/control_<env>_runs.csv, _summary.csv, _theory.csv and .md.
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from _util import RESULTS, md_table, mean_se, write_csv
from fxtd import (FROZEN_LAKE_8x8, Cell, cliff_walking, discounted_start_value, finite_horizon_return, frozen_lake,
                  greedy_policy, qlearning_batch, success_probability, trading)
from fxtd.fixedpoint import NEAREST, NEAREST_EVEN, STOCHASTIC, TRUNCATE
from fxtd.theory import shifted_optimum

EPS = 0.1
ENVS = {
    #        builder,                                  gamma, cap, horizon, int_bits, episodes at alpha = 0.1, bits
    "lake4": (lambda: frozen_lake(),                   0.95, 100, 100, 3, 20_000, range(4, 15)),
    "lake8": (lambda: frozen_lake(FROZEN_LAKE_8x8),    0.95, 200, 200, 3, 30_000, range(8, 19)),
    "cliff": (lambda: cliff_walking(),                 1.0,  200, 100, 9, 5_000, range(0, 9)),
    "trading": (lambda: trading(),                     0.99, 250, None, 6, 80, range(12, 23)),
}
MODES = (TRUNCATE, NEAREST, NEAREST_EVEN, STOCHASTIC)


def gamma_real(gamma):
    return round(gamma * 65536) / 65536


def write_rows(path, header, rows):
    if rows:
        write_csv(path, [dict(zip(header, r)) for r in rows])


def score(env, mdp, q, tie, horizon):
    pol = greedy_policy(q, tie)
    start = mdp.info["eval_start"]
    if env == "cliff":
        return finite_horizon_return(mdp, pol, start, horizon)
    if env == "trading":
        g = gamma_real(ENVS[env][1])
        return 100.0 * 252.0 * (1.0 - g) * discounted_start_value(mdp, pol, g)
    return success_probability(mdp, pol, start, horizon)


def penalty_breakpoints(env, mdp, gamma, horizon, top, step):
    """Per-step penalties at which the optimal policy changes, with the score of the policy beyond each."""
    def pol_of(c):
        q = shifted_optimum(mdp, gamma, -c)[0]
        return greedy_policy(np.round(q, 9), "first").argmax(-1), q

    prev, q = pol_of(0.0)
    rows = [[0.0, "", float(score(env, mdp, np.round(q, 9), "random", horizon))]]
    last = 0.0
    c = step
    while c <= top + step / 2:
        cur, q = pol_of(c)
        live = ~mdp.terminal
        if (cur[live] != prev[live]).any():
            lo, hi = last, c
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if (pol_of(mid)[0][live] == prev[live]).all():
                    lo = mid
                else:
                    hi = mid
            changed = " ".join(str(i) for i in np.flatnonzero(live & (cur != prev)))
            rows.append([hi, changed, float(score(env, mdp, np.round(q, 9), "random", horizon))])
            prev = cur
        last = c
        c += step
    return rows


def run_job(job):
    env, alpha, tie, fixed, bits, modes, seeds, episodes = job
    builder, gamma, cap, horizon, int_bits, _, _ = ENVS[env]
    mdp = builder()
    if fixed:
        cells = [Cell(alpha=alpha, gamma=gamma, eps=EPS, tie=tie, fl=F, mode=m, int_bits=int_bits) for m in modes for F in bits]
    else:
        cells = [Cell(alpha=alpha, gamma=gamma, eps=EPS, tie=tie)]
    t0 = time.time()
    out = qlearning_batch(mdp, cells, range(seeds), episodes, max_steps=cap)
    sc = score(env, mdp, out["q_final"], tie, horizon)
    rows = []
    for ci, cell in enumerate(cells):
        for s in range(seeds):
            rows.append([env, alpha, tie, cell.mode if fixed else "float64", cell.fl if fixed else "", s, float(sc[ci, s]),
                         int(out["steps"][ci, s]), int(out["saturations"][ci, s]),
                         float(out["mean_error_lsb"][ci, s]) if fixed else ""])
    return rows, time.time() - t0, job[:4]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=sorted(ENVS), required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=None)
    ap.add_argument("--ties", nargs="+", default=["random", "first"], choices=["random", "first"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=None, help="episodes at alpha = 0.1 (scaled with 1/alpha)")
    ap.add_argument("--bits", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    env = args.env
    builder, gamma, cap, horizon, int_bits, base_eps, bits = ENVS[env]
    alphas = args.alphas or {"lake4": [0.2, 0.1, 0.05], "lake8": [0.1], "cliff": [0.5, 0.1], "trading": [0.004, 0.001]}[env]
    bits = list(range(args.bits[0], args.bits[1] + 1)) if args.bits else list(bits)
    seeds = 4 if args.quick else args.seeds
    if args.quick and not args.tag:
        args.tag = "_quick"                             # a trial run never overwrites the real outputs
    base_eps = args.episodes or base_eps
    mdp = builder()
    g = gamma_real(gamma)

    # ---- theory: where a per-step penalty changes the optimal policy
    if env == "trading":                                  # continuing task: a constant shift cannot change the policy
        q0 = shifted_optimum(mdp, g, 0.0)[0]
        bps = [[0.0, "", float(score(env, mdp, np.round(q0, 12), "random", horizon))]]
    else:
        top, step = {"lake4": (0.12, 1e-4), "lake8": (0.02, 2e-5), "cliff": (8.0, 5e-3)}[env]
        bps = penalty_breakpoints(env, mdp, g, horizon, top, step)
    base_score = bps[0][2]
    theory_rows = []
    for alpha in alphas:
        a = round(alpha * 65536) / 65536
        for c, changed, sc in bps[1:]:
            theory_rows.append([env, alpha, c, changed, sc, np.log2(1 / (2 * a * c)), np.log2(1 / (a * c))])
    write_rows(RESULTS / f"control_{env}{args.tag}_theory.csv",
              ["env", "alpha", "penalty", "states_changed", "score_beyond", "bits_mean_model", "bits_largest_shift"], theory_rows)

    # ---- experiment
    jobs = []
    for alpha in alphas:
        episodes = 300 if args.quick else int(round(base_eps * 0.1 / alpha))
        for tie in args.ties:
            jobs.append((env, alpha, tie, True, tuple(bits), tuple(args.modes), seeds, episodes))
            jobs.append((env, alpha, tie, False, (), (), seeds, episodes))
    jobs.sort(key=lambda j: (not j[3], -j[7]))            # long fixed-point jobs first
    rows = []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for part, dt, tag in pool.imap_unordered(run_job, jobs):
            rows += part
            print(f"  done {tag} in {dt:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r[1], r[2], str(r[3]), r[4] if r[4] != "" else 99, r[5]))
    write_rows(RESULTS / f"control_{env}{args.tag}_runs.csv",
              ["env", "alpha", "tie", "mode", "fl", "seed", "score", "steps", "saturations", "mean_error_lsb"], rows)

    # ---- summary
    arr = {}
    for r in rows:
        arr.setdefault((r[1], r[2], r[3], r[4]), []).append(r)
    summ = []
    for (alpha, tie, mode, fl), rs in arr.items():
        sc = np.array([r[6] for r in rs])
        m, se = mean_se(sc)
        opt = float(np.mean(sc >= base_score - 1e-9))
        sat = int(sum(r[8] for r in rs))
        err = float(np.mean([r[9] for r in rs])) if mode != "float64" else ""
        summ.append([env, alpha, tie, mode, fl, len(rs), m, se, float(np.median(sc)), opt, sat, err])
    write_rows(RESULTS / f"control_{env}{args.tag}_summary.csv",
              ["env", "alpha", "tie", "mode", "fl", "seeds", "score_mean", "score_se", "score_median", "share_at_optimum",
               "saturations", "mean_error_lsb"], summ)

    # ---- markdown
    lines = [f"# E2 control sweep: {mdp.name}", "",
             f"Generated by `experiments/sweep_control.py --env {env}`. gamma = {gamma}, epsilon = {EPS}, {seeds} seeds, "
             f"{base_eps} episodes at alpha = 0.1 (scaled with 1/alpha), {cap}-step cap. Score: "
             + ("expected return of the greedy policy over 100 steps from the start" if env == "cliff"
                else "return of the greedy policy in per cent per year" if env == "trading"
                else f"probability of reaching the goal from state 0 within {horizon} steps")
             + f"; optimal policy {base_score:.4f}. Cells show mean ± standard error over seeds.", "",
             "## Theory: per-step penalties at which the optimal policy changes", "",
             md_table(["Penalty", "States that change", "Score of the optimum beyond it"],
                      [[f"{c:.5f}", ch, f"{sc:.4f}"] for c, ch, sc in bps[1:12]]), ""]
    if len(bps) > 1:
        lines += ["Predicted fractional bits for truncation, from the first penalty c*: more than log2(1 / (2 alpha c*)) "
                  "(mean model) to log2(1 / (alpha c*)) (largest shift):", "",
                  md_table(["alpha", "c*", "Mean model", "Largest shift"],
                           [[a, f"{bps[1][0]:.5f}", f"{np.log2(1 / (2 * round(a * 65536) / 65536 * bps[1][0])):.2f}",
                             f"{np.log2(1 / (round(a * 65536) / 65536 * bps[1][0])):.2f}"] for a in alphas]), ""]
    else:
        lines += ["No per-step penalty in the scanned range changes the optimal policy.", ""]
    for alpha in alphas:
        for tie in args.ties:
            fl_m, fl_se = next((s[6], s[7]) for s in summ if s[1] == alpha and s[2] == tie and s[3] == "float64")
            lines += [f"## alpha = {alpha}, {tie} ties (float64: {fl_m:.4f} ± {fl_se:.4f})", ""]
            table = []
            for F in bits:
                row = [F]
                for m in args.modes:
                    s = next(x for x in summ if x[1] == alpha and x[2] == tie and x[3] == m and x[4] == F)
                    row.append(f"{s[6]:.4f} ± {s[7]:.4f}" + (" (sat)" if s[10] else ""))
                table.append(row)
            lines += [md_table(["Fractional bits"] + list(args.modes), table), ""]
    (RESULTS / f"control_{env}{args.tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
