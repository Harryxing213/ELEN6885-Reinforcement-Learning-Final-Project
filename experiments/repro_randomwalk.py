"""Reproduce the Nov 13 random-walk quick check with the bit-exact library, and test H1 and H2.

TD(0) on the A..E random walk (gamma = 1, V0 = 0.5, 20,000 episodes, estimate time-averaged
over the last 2,000 episodes), for alpha in {0.1, 0.01}, 3..12 fractional bits and three
rounding modes, on 30 seeds.  The Nov 13 check used floats rounded to a grid, 10 seeds and
the cells F in {4, 6, 8, 10, 12}.

Every fixed-point run shares its trajectory with a floating-point run and with the
"step-count" run M_t of the same seed, so the deviation from float is measured path by path.

    python experiments/repro_randomwalk.py            # about one minute
    python experiments/repro_randomwalk.py --quick    # 4 seeds, 2,000 episodes (smoke test)

Writes results/repro_randomwalk_runs.csv, results/repro_randomwalk_summary.csv and
results/repro_randomwalk.md.
"""
import argparse
import time

import numpy as np

from _util import RESULTS, md_table, mean_se, write_csv
from fxtd import Cell, expected_steps, random_walk, td0_batch, uniform_policy
from fxtd.fixedpoint import NEAREST, STOCHASTIC, TRUNCATE
from fxtd.theory import max_stalling_fl, stall_threshold

MODES = (NEAREST, TRUNCATE, STOCHASTIC)
ALPHAS = (0.1, 0.01)
# Nov 13 quick check (ELEN6885_fp_quickcheck_code.md, section 5): RMS error and mean signed error, 10 seeds
NOV13 = {
    (0.1, 4): {NEAREST: (0.1294, +0.0125), TRUNCATE: (0.4836, -0.4493), STOCHASTIC: (0.0303, -0.0020)},
    (0.1, 6): {NEAREST: (0.0735, +0.0643), TRUNCATE: (0.3385, -0.3218), STOCHASTIC: (0.0258, -0.0022)},
    (0.1, 8): {NEAREST: (0.0277, +0.0117), TRUNCATE: (0.1263, -0.1202), STOCHASTIC: (0.0252, -0.0043)},
    (0.1, 10): {NEAREST: (0.0250, +0.0027), TRUNCATE: (0.0389, -0.0303), STOCHASTIC: (0.0251, -0.0046)},
    (0.1, 12): {NEAREST: (0.0248, +0.0002), TRUNCATE: (0.0257, -0.0080), STOCHASTIC: (0.0251, -0.0047)},
    (0.01, 4): {NEAREST: (0.2357, +0.0000), TRUNCATE: (0.5528, -0.5000), STOCHASTIC: (0.0458, +0.0011)},
    (0.01, 6): {NEAREST: (0.2357, +0.0000), TRUNCATE: (0.5528, -0.5000), STOCHASTIC: (0.0210, -0.0108)},
    (0.01, 8): {NEAREST: (0.0379, +0.0025), TRUNCATE: (0.4712, -0.4385), STOCHASTIC: (0.0136, +0.0018)},
    (0.01, 10): {NEAREST: (0.0171, +0.0092), TRUNCATE: (0.3056, -0.2936), STOCHASTIC: (0.0090, -0.0038)},
    (0.01, 12): {NEAREST: (0.0100, -0.0004), TRUNCATE: (0.0878, -0.0855), STOCHASTIC: (0.0088, -0.0052)},
}
NOV13_FLOAT = {0.1: 0.0248, 0.01: 0.0097}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="repro_randomwalk")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.episodes, args.tail, args.tag = 4, 2000, 500, args.tag + "_quick"
    seeds = list(range(args.seeds))
    bits = list(range(3, 13))
    mdp = random_walk()
    pol = uniform_policy(mdp)
    live = slice(1, 6)                                   # states A..E
    true = np.arange(1, 6) / 6.0
    n_true = expected_steps(mdp, pol, 1.0)[live]         # 5, 8, 9, 8, 5
    kw = dict(v0=0.5, tail_episodes=args.tail)

    t0 = time.time()
    fixed_cells = [Cell(alpha=a, gamma=1.0, fl=F, mode=m) for a in ALPHAS for F in bits for m in MODES]
    fx = td0_batch(mdp, pol, fixed_cells, seeds, args.episodes, **kw)
    fl = td0_batch(mdp, pol, [Cell(alpha=a, gamma=1.0) for a in ALPHAS], seeds, args.episodes, **kw)
    mm = td0_batch(mdp, pol, [Cell(alpha=a, gamma=1.0, reward="ones") for a in ALPHAS], seeds, args.episodes,
                   v0=0.0, tail_episodes=args.tail)
    elapsed = time.time() - t0
    assert fx["saturations"].sum() == 0, "a value saturated: add integer bits"

    try:
        thr = {NEAREST: stall_threshold(mdp, pol, 1.0, NEAREST), TRUNCATE: stall_threshold(mdp, pol, 1.0, TRUNCATE)}
    except ImportError:                                  # SciPy missing: values for this walk, derived by hand
        thr = {NEAREST: 1 / 6, TRUNCATE: 1.0}

    def err_stats(vbar):                                 # vbar [seed, state]
        e = vbar - true
        return np.sqrt((e ** 2).mean(1)), e.mean(1)

    runs, summary = [], []
    float_rms = {}
    for ia, a in enumerate(ALPHAS):
        v_float = fl["v_tail_mean"][ia][:, live]
        rms, signed = err_stats(v_float)
        float_rms[a] = mean_se(rms)
        summary.append(dict(alpha=a, fl="float64", mode="-", rms=float_rms[a][0], rms_se=float_rms[a][1],
                            signed=mean_se(signed)[0], signed_se=mean_se(signed)[1]))
        for j, sd in enumerate(seeds):
            runs.append(dict(alpha=a, fl="float64", mode="-", seed=sd, rms=rms[j], signed=signed[j]))
    for ic, c in enumerate(fixed_cells):
        ia = ALPHAS.index(c.alpha)
        a_q = c.alpha_q() / 65536.0
        lsb = 2.0 ** -c.fl
        vbar = fx["v_tail_mean"][ic][:, live]
        v_float = fl["v_tail_mean"][ia][:, live]
        m_bar = mm["v_tail_mean"][ia][:, live]
        rms, signed = err_stats(vbar)
        dev = vbar - v_float                              # deviation from float on the same paths [seed, state]
        rho = -a_q * dev / (lsb * m_bar)                  # share of the band lsb/alpha * M that is used
        ebar = fx["tail_mean_error_lsb"][ic]              # measured mean rounding error, in LSBs
        frozen = fx["tail_changes"][ic] == 0
        for j, sd in enumerate(seeds):
            runs.append(dict(alpha=c.alpha, fl=c.fl, mode=c.mode, seed=sd, rms=rms[j], signed=signed[j],
                             dev_from_float=dev[j].mean(), rho=rho[j].mean(), mean_error_lsb=ebar[j],
                             tail_changes=int(fx["tail_changes"][ic, j]),
                             last_change_episode=int(fx["last_change_episode"][ic, j])))
        row = dict(alpha=c.alpha, fl=c.fl, mode=c.mode)
        row["rms"], row["rms_se"] = mean_se(rms)
        row["signed"], row["signed_se"] = mean_se(signed)
        row["dev"], row["dev_se"] = mean_se(dev.mean(1))
        row["rho"], row["rho_se"] = mean_se(rho.mean(1))
        row["mean_error_lsb"], row["mean_error_lsb_se"] = mean_se(ebar)
        row["dev_pred_half_lsb"] = float(-(lsb / (2 * a_q)) * n_true.mean()) if c.mode == TRUNCATE else 0.0
        row["dev_pred_measured_e"] = float((-(ebar[:, None] * lsb / a_q) * m_bar).mean())
        row["frozen_share"] = float(frozen.mean())
        row["last_change_episode_median"] = float(np.median(fx["last_change_episode"][ic]))
        if c.mode != STOCHASTIC:
            fl_max = max_stalling_fl(thr[c.mode], a_q, c.mode)
            row["frozen_predicted"] = int(c.fl <= fl_max)
        summary.append(row)
    write_csv(RESULTS / f"{args.tag}_runs.csv", [{k: r.get(k, "") for k in runs[-1]} for r in runs])
    keys = list(summary[-2].keys()) + ["frozen_predicted"]
    write_csv(RESULTS / f"{args.tag}_summary.csv", [{k: r.get(k, "") for k in dict.fromkeys(keys)} for r in summary])

    by = {(r["alpha"], r["fl"], r["mode"]): r for r in summary}
    out = [f"# Random walk: TD(0) in fixed point ({args.seeds} seeds, {args.episodes} episodes)",
           "", "Generated by `experiments/repro_randomwalk.py`. gamma = 1, V0 = 0.5, estimate time-averaged over the "
           f"last {args.tail} episodes. Step sizes are quantized to 16 fractional bits "
           "(0.1 -> 6554/65536, 0.01 -> 655/65536). Entries are means over seeds; +/- is one standard error.", ""]

    # ---- 1. reproduction of the Nov 13 table -------------------------------------------
    out += ["## 1. Reproduction of the Nov 13 quick check", "",
            "RMS error of the time-averaged estimate, with the mean signed error in brackets. "
            "\"Nov 13\" is the earlier float-rounding check (10 seeds).", ""]
    worst = 0.0
    for a in ALPHAS:
        out += [f"**alpha = {a}** (float64: {float_rms[a][0]:.4f} +/- {float_rms[a][1]:.4f}; Nov 13: {NOV13_FLOAT[a]:.4f})", ""]
        rows = []
        for F in (4, 6, 8, 10, 12):
            row = [F, f"{2.0 ** -F / (2 * a):.4f}"]
            for m in MODES:
                r = by[(a, F, m)]
                old = NOV13[(a, F)][m]
                row += [f"{r['rms']:.4f} ({r['signed']:+.4f})", f"{old[0]:.4f} ({old[1]:+.4f})"]
                worst = max(worst, abs(r["rms"] - old[0]))
            rows.append(row)
        hdr = ["Frac. bits", "LSB/(2 alpha)"] + [x for m in MODES for x in (m, "Nov 13")]
        out += [md_table(hdr, rows), ""]
    out += [f"Largest difference in RMS error from the Nov 13 table: {worst:.4f}.", ""]

    # ---- 2. H2: truncation as a reward shift -------------------------------------------
    out += ["## 2. H2: truncation acts as a reward shift", "",
            "Deviation of the fixed-point estimate from the floating-point estimate on the same paths, averaged over "
            "the five states. Prediction A: -(LSB / (2 alpha)) x 7, where 7 is the mean number of remaining steps "
            "(5, 8, 9, 8, 5). Prediction B replaces LSB/2 by the mean rounding error measured in the run and 7 by the "
            "measured step-count table. rho is the share of the worst-case band (LSB/alpha) x M that is used "
            "(Theorem 1 gives 0 <= rho < 1 for truncation).", ""]
    for ia, a in enumerate(ALPHAS):
        m_mean, m_se = mean_se(mm["v_tail_mean"][ia][:, live].mean(1))
        out += [f"Measured step-count table at alpha = {a}, mean over the five states: {m_mean:.3f} +/- {m_se:.3f} "
                f"(per state: {', '.join(f'{x:.2f}' for x in mm['v_tail_mean'][ia][:, live].mean(0))}; exact 5, 8, 9, 8, 5).", ""]
    for a in ALPHAS:
        rows = []
        for F in bits:
            r = by[(a, F, TRUNCATE)]
            rows.append([F, f"{r['dev']:+.4f} +/- {r['dev_se']:.4f}", f"{r['dev_pred_half_lsb']:+.4f}",
                         f"{r['dev_pred_measured_e']:+.4f}", f"{r['mean_error_lsb']:.3f}", f"{r['rho']:.3f}",
                         f"{r['frozen_share']:.2f}"])
        out += [f"**alpha = {a}, truncation**", "",
                md_table(["Frac. bits", "Measured deviation", "Prediction A", "Prediction B", "Mean rounding error (LSB)",
                          "rho", "Share of seeds frozen"], rows), ""]
    rows = []
    for a in ALPHAS:
        for m in (NEAREST, STOCHASTIC):
            for F in bits:
                r = by[(a, F, m)]
                rows.append([a, m, F, f"{r['dev']:+.4f} +/- {r['dev_se']:.4f}", f"{r['mean_error_lsb']:+.3f}", f"{r['rho']:+.3f}"])
    out += ["**Round-to-nearest and stochastic rounding** (prediction: no systematic deviation once the table moves; "
            "stochastic rounding is unbiased at every step)", "",
            md_table(["alpha", "Mode", "Frac. bits", "Measured deviation", "Mean rounding error (LSB)", "rho"], rows), ""]

    # ---- 3. H1: dead zone --------------------------------------------------------------
    out += ["## 3. H1: the dead zone", "",
            f"Stall thresholds of this walk: delta* = {thr[NEAREST]:.4f} (round-to-nearest), delta+ = {thr[TRUNCATE]:.4f} "
            "(truncation). A frozen table can exist only if LSB > 2 alpha delta* (nearest) or LSB > alpha delta+ "
            "(truncation). \"Frozen\" means that no update changed the table during the last "
            f"{args.tail} episodes.", ""]
    rows = []
    for a in ALPHAS:
        for m in (NEAREST, TRUNCATE):
            a_q = Cell(alpha=a, gamma=1.0).alpha_q() / 65536.0
            fl_max = max_stalling_fl(thr[m], a_q, m)
            for F in bits:
                r = by[(a, F, m)]
                rows.append([a, m, F, "yes" if F <= fl_max else "no", f"{r['frozen_share']:.2f}",
                             f"{r['last_change_episode_median']:.0f}", f"{r['rms']:.4f}"])
    out += [md_table(["alpha", "Mode", "Frac. bits", "Freeze predicted", "Share of seeds frozen",
                      "Median episode of last change", "RMS error"], rows), ""]
    agree = all(by[(a, F, m)]["frozen_share"] == by[(a, F, m)]["frozen_predicted"]
                for a in ALPHAS for m in (NEAREST, TRUNCATE) for F in bits)
    out += [f"Prediction and measurement agree in every cell and every seed: **{'yes' if agree else 'NO'}**.", "",
            f"Run time {elapsed:.0f} s."]
    text = "\n".join(out) + "\n"
    (RESULTS / f"{args.tag}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
