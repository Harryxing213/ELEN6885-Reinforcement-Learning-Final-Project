"""E1: fixed-point TD(0) prediction across word lengths, rounding modes, step sizes and horizons.

Random walks with 5 and 19 non-terminal states (gamma = 1, V0 = 0.5, start in the middle), the
uniform policy, 30 seeds.  Every cell of one step size reads the same random paths, so a
fixed-point table can be compared with the float64 table of the same path.  The number of
episodes is 400 / alpha and the estimate is the average over the last tenth of them.

Tested predictions (paper/supplement.pdf):

  H1 dead zone.   Round-to-nearest can freeze only with F <= log2(1 / (2 alpha delta*)) fractional
                  bits and truncation only with F < log2(1 / (alpha delta+)); delta* = 1 / (n + 1)
                  and delta+ = 1 for an n-state walk.  One more bit for each halving of alpha.
  H2 reward shift. V_fixed - V_float = -(mean rounding error / alpha) x (step-count table):
                  -(LSB / 2 alpha) N for truncation, 0 for round-half-even and stochastic rounding.
  Error floor.    At the best step size for a word length the RMS error falls like 2^(-F/2) for
                  stochastic rounding (rounding noise against sampling noise) and like 2^(-F/3) for
                  truncation (the bias (LSB / 2 alpha) N against sampling noise).  Round-to-nearest
                  is not covered: its best step size is the first one above the dead zone.

    python experiments/sweep_prediction.py            # about 25 minutes on two cores
    python experiments/sweep_prediction.py --quick    # smoke test

Writes results/prediction_runs.csv, prediction_summary.csv and prediction.md.
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from _util import RESULTS, md_table, mean_se, write_csv
from fxtd import Cell, random_walk, td0_batch, uniform_policy
from fxtd.fixedpoint import NEAREST, NEAREST_EVEN, STOCHASTIC, TRUNCATE
from fxtd.theory import max_stalling_fl

MODES = (TRUNCATE, NEAREST, NEAREST_EVEN, STOCHASTIC)
WALKS = {5: (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125), 19: (0.2, 0.1, 0.05)}
EPISODES = 400                                       # episodes = EPISODES / alpha
BITS = range(2, 15)


def run_job(job):
    n, alpha, seeds, episodes = job
    mdp = random_walk(n)
    pol = uniform_policy(mdp)
    live = slice(1, n + 1)
    true = np.arange(1, n + 1) / (n + 1.0)
    tail = max(episodes // 10, 1)
    kw = dict(v0=0.5, tail_episodes=tail)
    t0 = time.time()
    cells = [Cell(alpha=alpha, gamma=1.0, fl=F, mode=m) for m in MODES for F in BITS]
    fx = td0_batch(mdp, pol, cells, range(seeds), episodes, **kw)
    fl = td0_batch(mdp, pol, [Cell(alpha=alpha, gamma=1.0)], range(seeds), episodes, **kw)
    mm = td0_batch(mdp, pol, [Cell(alpha=alpha, gamma=1.0, reward="ones")], range(seeds), episodes, v0=0.0, tail_episodes=tail)
    assert fx["saturations"].sum() == 0, "a value saturated: add integer bits"
    a_q = cells[0].alpha_q() / 65536.0
    v_float = fl["v_tail_mean"][0][:, live]
    m_bar = mm["v_tail_mean"][0][:, live]
    rows = []
    rms_f = np.sqrt(((v_float - true) ** 2).mean(1))
    mse_f = ((fl["v_final"][0][:, live] - true) ** 2).mean(1)        # final table, not time-averaged
    for s in range(seeds):
        rows.append(dict(n=n, alpha=alpha, mode="float64", fl="", seed=s, rms=rms_f[s], mse_final=mse_f[s], dev="", rho="",
                         mean_error_lsb="", frozen="", m_mean=m_bar[s].mean()))
    for ci, c in enumerate(cells):
        lsb = 2.0 ** -c.fl
        v = fx["v_tail_mean"][ci][:, live]
        dev = v - v_float
        rho = -a_q * dev / (lsb * m_bar)
        rms = np.sqrt(((v - true) ** 2).mean(1))
        mse = ((fx["v_final"][ci][:, live] - true) ** 2).mean(1)
        for s in range(seeds):
            rows.append(dict(n=n, alpha=alpha, mode=c.mode, fl=c.fl, seed=s, rms=rms[s], mse_final=mse[s], dev=dev[s].mean(),
                             rho=rho[s].mean(),
                             mean_error_lsb=fx["tail_mean_error_lsb"][ci, s], frozen=int(fx["tail_changes"][ci, s] == 0),
                             m_mean=m_bar[s].mean()))
    return rows, time.time() - t0, (n, alpha)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="prediction", help="prefix of the output files")
    args = ap.parse_args()
    if args.quick and args.tag == "prediction":
        args.tag = "prediction_smoke"
    seeds = 4 if args.quick else args.seeds
    jobs = [(n, a, seeds, 300 if args.quick else int(round(EPISODES / a))) for n, alphas in WALKS.items() for a in alphas]
    jobs.sort(key=lambda j: -j[3] * (j[0] + 1) ** 2)
    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for part, dt, tag in pool.imap_unordered(run_job, jobs):
            rows += part
            print(f"  done n={tag[0]} alpha={tag[1]} in {dt:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["n"], -r["alpha"], r["mode"], r["fl"] if r["fl"] != "" else 99, r["seed"]))
    write_csv(RESULTS / f"{args.tag}_runs.csv", rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["n"], r["alpha"], r["mode"], r["fl"]), []).append(r)
    summary = []
    for (n, alpha, mode, F), rs in groups.items():
        a_q = round(alpha * 65536) / 65536
        row = dict(n=n, alpha=alpha, mode=mode, fl=F, seeds=len(rs))
        row["rms"], row["rms_se"] = mean_se([r["rms"] for r in rs])
        row["rms_final"] = float(np.sqrt(np.mean([r["mse_final"] for r in rs])))
        if mode != "float64":
            lsb = 2.0 ** -F
            m_mean = float(np.mean([r["m_mean"] for r in rs]))
            row["dev"], row["dev_se"] = mean_se([r["dev"] for r in rs])
            row["rho"], row["rho_se"] = mean_se([r["rho"] for r in rs])
            row["mean_error_lsb"] = float(np.mean([r["mean_error_lsb"] for r in rs]))
            row["frozen_share"] = float(np.mean([r["frozen"] for r in rs]))
            row["dev_pred"] = -(lsb / (2 * a_q)) * m_mean if mode == TRUNCATE else 0.0
            if mode != STOCHASTIC:
                thr = 1.0 if mode == TRUNCATE else 1.0 / (n + 1)
                row["frozen_pred"] = int(F <= max_stalling_fl(thr, a_q, mode))
            else:
                row["frozen_pred"] = 0
        summary.append(row)
    keys = ["n", "alpha", "mode", "fl", "seeds", "rms", "rms_se", "rms_final", "dev", "dev_se", "dev_pred", "rho", "rho_se",
            "mean_error_lsb", "frozen_share", "frozen_pred"]
    write_csv(RESULTS / f"{args.tag}_summary.csv", [{k: r.get(k, "") for k in keys} for r in summary])

    by = {(r["n"], r["alpha"], r["mode"], r["fl"]): r for r in summary}
    out = ["# E1 prediction sweep: TD(0) on random walks", "",
           f"Generated by `experiments/sweep_prediction.py`. gamma = 1, V0 = 0.5, {seeds} seeds, 400 / alpha episodes, "
           "estimate averaged over the last tenth of the episodes. Step sizes are "
           "quantized to 16 fractional bits.", ""]

    # ---- H1
    out += ["## 1. Dead zone (H1): largest word length at which every seed is frozen", "",
            "A run is frozen if no table entry changed during the last tenth of the episodes. \"Predicted\" is "
            "floor(log2(1 / (2 alpha delta*))) for round-to-nearest with delta* = 1 / (n + 1), and the largest F below "
            "log2(1 / alpha) for truncation.", ""]
    tab, agree, total = [], 0, 0
    for n, alphas in WALKS.items():
        for a in alphas:
            row = [n, a]
            for m in (NEAREST, NEAREST_EVEN, TRUNCATE):
                frozen = [F for F in BITS if by[(n, a, m, F)]["frozen_share"] == 1.0]
                partly = [F for F in BITS if 0.0 < by[(n, a, m, F)]["frozen_share"] < 1.0]
                pred = max_stalling_fl(1.0 if m == TRUNCATE else 1.0 / (n + 1), round(a * 65536) / 65536, m)
                meas = max(frozen) if frozen else "none"
                row += [pred, meas if not partly else f"{meas} (partly: {partly})"]
                for F in BITS:
                    total += 1
                    agree += int(by[(n, a, m, F)]["frozen_share"] == by[(n, a, m, F)]["frozen_pred"])
            tab.append(row)
    out += [md_table(["States", "alpha", "nearest: predicted", "measured", "nearest-even: predicted", "measured",
                      "truncate: predicted", "measured"], tab), "",
            f"Cells in which the frozen share equals the prediction (0 or 1): {agree} of {total}. Stochastic rounding: "
            f"frozen share {max(by[(n, a, STOCHASTIC, F)]['frozen_share'] for n, al in WALKS.items() for a in al for F in BITS):.2f} at most.", ""]

    # ---- H2
    out += ["## 2. Reward shift (H2): deviation from the float64 table on the same paths", "",
            "Mean over states and seeds. rho = -alpha (V_fixed - V_float) / (LSB x step-count table) is the share of the "
            "truncation band that is used; the mean-field prediction is 1/2 for truncation and 0 for round-half-even and "
            "stochastic rounding. Cells at or below the dead-zone threshold are left out.", ""]
    for n, alphas in WALKS.items():
        tab = []
        for a in alphas:
            a_q = round(a * 65536) / 65536
            f_stall = max_stalling_fl(1.0 / (n + 1), a_q, NEAREST)
            for F in BITS:
                if F <= f_stall + 2 or F % 2:
                    continue
                t, e, st = by[(n, a, TRUNCATE, F)], by[(n, a, NEAREST_EVEN, F)], by[(n, a, STOCHASTIC, F)]
                tab.append([a, F, f"{t['dev']:+.5f} ± {t['dev_se']:.5f}", f"{t['dev_pred']:+.5f}", f"{t['rho']:.3f}",
                            f"{e['rho']:+.3f}", f"{st['rho']:+.3f}"])
        out += [f"**{n} states**", "",
                md_table(["alpha", "Frac. bits", "truncate: measured", "predicted -(LSB / 2 alpha) M", "rho truncate",
                          "rho nearest-even", "rho stochastic"], tab), ""]

    # ---- RMS
    out += ["## 3. RMS error against the true values", "",
            "Smallest number of fractional bits from which the RMS error stays within 10% of the float64 value.", ""]
    tab = []
    for n, alphas in WALKS.items():
        for a in alphas:
            f = by[(n, a, "float64", "")]
            row = [n, a, f"{f['rms']:.4f}"]
            for m in MODES:
                ok = [by[(n, a, m, F)]["rms"] <= 1.1 * f["rms"] for F in BITS]
                need = next((F for i, F in enumerate(BITS) if all(ok[i:])), None)
                row.append(need if need is not None else f"> {max(BITS)}")
            tab.append(row)
    out += [md_table(["States", "alpha", "float64 RMS"] + list(MODES), tab), ""]
    # ---- error floor
    out += ["## 4. Error floor: the best step size for each word length (5-state walk)", "",
            "RMS error of the final table (not time-averaged) over states and seeds, minimised over the step sizes of the "
            "grid. A row is marked \"edge\" when the best step size is the smallest or largest of the grid, so the true "
            "optimum may lie outside. Slopes are least-squares fits of log2(RMS) against F over the interior rows.", ""]
    alphas5 = WALKS[5]
    tab, slopes = [], {}
    for m in MODES:
        pts = []
        for F in BITS:
            vals = [(by[(5, a, m, F)]["rms_final"], a) for a in alphas5]
            best, a_best = min(vals)
            edge = a_best in (min(alphas5), max(alphas5))
            if not edge:
                pts.append((F, np.log2(best)))
        slopes[m] = float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0]) if len(pts) >= 3 else float("nan")
    for F in BITS:
        row = [F]
        for m in MODES:
            best, a_best = min((by[(5, a, m, F)]["rms_final"], a) for a in alphas5)
            row.append(f"{best:.4f} at {a_best:g}" + (" (edge)" if a_best in (min(alphas5), max(alphas5)) else ""))
        tab.append(row)
    fbest = min((by[(5, a, "float64", "")]["rms_final"], a) for a in alphas5)
    out += [md_table(["Frac. bits"] + [f"{m}: best RMS at alpha" for m in MODES], tab), "",
            "Fitted slopes of log2(RMS) per bit: " + ", ".join(f"{m} {slopes[m]:+.3f}" for m in MODES)
            + ". Predicted: -1/2 for stochastic rounding, -1/3 for truncation; round-to-nearest is not covered by the prediction. float64 at the smallest step size of the grid: "
            f"{fbest[0]:.4f}.", ""]
    (RESULTS / f"{args.tag}.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
