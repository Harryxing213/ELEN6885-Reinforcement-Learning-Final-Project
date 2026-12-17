"""Predicted and measured word-length thresholds of the control sweeps (Table 1 of the report).

Reads results/control_<env>_summary.csv and control_<env>_theory.csv (written by sweep_control.py)
and compares, for every task and step size,

  measured   the smallest number of fractional bits F from which the mean score stays at or above
             80% of the float64 score, within one standard error (cliff walking: from which every
             seed learns the optimal policy);
  predicted  truncation: the per-step penalty c* at which the optimal policy of the penalised task
             scores less than 80% of the optimum gives F > log2(1 / (2 alpha c*)) in the mean model
             and F > log2(1 / (alpha c*)) for the largest shift;
             round-to-nearest: its rounding error acts like a reward error of at most LSB / (2 alpha)
             in either direction, so the worst case is safe once that is below c* and below the
             smallest per-step bonus b* that spoils the policy: F > log2(1 / (2 alpha min(c*, b*))).
             This is an upper bound on the threshold, not an estimate of it.

Cliff walking: no penalty changes the shortest path, and a bonus does once it cancels the step cost,
b* = 1.  The same number follows from the dead zone: an all-zero table ignores the step cost while
alpha < LSB / 2.

For the trading task the penalty is not uniform: staying flat has reward zero and its increment is
exactly zero, so truncation never touches that entry.  The penalised task therefore charges c on every
step except "stay flat".

    python experiments/control_thresholds.py          # a few seconds

Writes results/control_thresholds.md, control_thresholds.csv and paper/tab_thresholds.tex.
"""
import csv

import numpy as np

from _util import RESULTS, ROOT, md_table, write_csv
from fxtd import discounted_start_value, greedy_policy, trading
from fxtd.theory import shifted_optimum
from sweep_control import ENVS, gamma_real, score

SHARE = 0.8
TASKS = [("lake4", "FrozenLake $4{\\times}4$", "FrozenLake 4x4"), ("lake8", "FrozenLake $8{\\times}8$", "FrozenLake 8x8"),
         ("cliff", "Cliff walking", "Cliff walking"), ("trading", "Trading", "Trading")]
MODES = ("truncate", "nearest", "stochastic")


def read(name):
    p = RESULTS / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def first_above(x):
    """Smallest integer F with F > x."""
    return int(np.floor(x)) + 1


def measured(rows, env, alpha, mode, f_ref):
    cell = sorted((int(r["fl"]), r) for r in rows if float(r["alpha"]) == alpha and r["mode"] == mode and r["tie"] == "random")
    ok = [(float(r["share_at_optimum"]) == 1.0) if env == "cliff"
          else (float(r["score_mean"]) + float(r["score_se"]) >= SHARE * f_ref) for _, r in cell]
    Fs = [F for F, _ in cell]
    if not any(ok):
        return f"> {Fs[-1]}", None
    last_bad = max([i for i, o in enumerate(ok) if not o], default=-1)
    if last_bad == len(ok) - 1:
        return f"> {Fs[-1]}", None
    if last_bad == -1:
        return (f"{Fs[0]}" if Fs[0] == 0 else f"<= {Fs[0]}"), Fs[0]
    return str(Fs[last_bad + 1]), Fs[last_bad + 1]


def first_moving_bits(alpha, rewards, lo, hi):
    """First F at which one of ``rewards`` moves an all-zero table under round-to-nearest (half up)."""
    aq = int(round(alpha * 65536))
    for F in range(lo, hi + 1):
        r = np.rint(np.asarray(rewards, dtype=float) * (1 << F)).astype(np.int64)      # rewards on the grid
        if np.any((aq * r + 32768) // 65536 != 0):
            return F
    return None


def lake_bonus(env):
    """Smallest per-step bonus at which the optimal policy of the task with that bonus scores below SHARE of the optimum."""
    builder, gamma, _, horizon, _, _, _ = ENVS[env]
    mdp, g = builder(), gamma_real(gamma)
    sc = lambda b: float(score(env, mdp, np.round(shifted_optimum(mdp, g, b)[0], 9), "random", horizon))
    opt = sc(0.0)
    grid = np.geomspace(1e-5, 1.0, 120)
    hi_i = next(i for i, b in enumerate(grid) if sc(b) < SHARE * opt)
    lo, hi = (grid[hi_i - 1] if hi_i else 0.0), grid[hi_i]
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sc(mid) >= SHARE * opt else (lo, mid)
    return hi


def trading_penalty(gamma=64881 / 65536):
    """Penalty on every step except 'stay flat' at which the penalised optimum scores below SHARE of the optimum."""
    m = trading()
    exempt = np.zeros((m.n_states, m.n_actions), dtype=bool)
    exempt[0::2, 0] = True
    R, P = m.R, m.P

    def solve(c):
        Rc = R - c * (~exempt)
        q = np.zeros_like(Rc)
        for _ in range(20000):
            new = Rc + gamma * P @ q.max(1)
            if np.abs(new - q).max() < 1e-13:
                break
            q = new
        return greedy_policy(np.round(new, 11), "first")

    score = lambda pol: float(discounted_start_value(m, pol, gamma))
    opt = score(solve(0.0))
    lo, hi = 0.0, 0.002
    assert score(solve(hi)) < SHARE * opt
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if score(solve(mid)) >= SHARE * opt else (lo, mid)
    return hi, 100 * 252 * (1 - gamma) * opt, 100 * 252 * (1 - gamma) * score(solve(hi))


def main():
    out_rows, tex, md, bonus = [], [], [], {}
    for env, tex_name, name in TASKS:
        rows = read(f"control_{env}_summary.csv")
        if not rows:
            continue
        theory = read(f"control_{env}_theory.csv")
        alphas = sorted({float(r["alpha"]) for r in rows}, reverse=True)
        if env == "trading":
            c_tr, opt_tr, beyond_tr = trading_penalty()
        if env in ("lake4", "lake8"):
            bonus[env] = lake_bonus(env)
        for alpha in alphas:
            fl = next(r for r in rows if float(r["alpha"]) == alpha and r["mode"] == "float64" and r["tie"] == "random")
            f_ref = float(fl["score_mean"])
            a = round(alpha * 65536) / 65536
            pred_tr, pred_nr, c_s, b_s, moves = "--", "--", "", "", ""
            if env in ("lake4", "lake8"):
                th = [r for r in theory if float(r["alpha"]) == alpha]
                best = max(float(r["score_beyond"]) for r in th)                 # the optimum's own score
                c_s = next(float(r["penalty"]) for r in th if float(r["score_beyond"]) < SHARE * best)
                b_s = bonus[env]
            elif env == "trading":
                c_s, b_s = c_tr, np.inf                                           # a bonus on holding only helps
                tr = trading()
                moves = first_moving_bits(alpha, tr.reward[tr.prob > 0], 4, 26)
            elif env == "cliff":
                c_s, b_s = np.inf, 1.0
                moves = first_moving_bits(alpha, [-1.0], 0, 12)
            pred_tr = "any" if np.isinf(c_s) else f"{first_above(np.log2(1 / (2 * a * c_s)))}--{first_above(np.log2(1 / (a * c_s)))}"
            worst = max(first_above(np.log2(1 / (2 * a * min(c_s, b_s)))), 0)
            pred_nr = f"$\\leq${worst}"
            meas = {m: measured(rows, env, alpha, m, f_ref)[0] for m in MODES}
            fl_txt = (f"{float(fl['share_at_optimum']):.2f}" if env == "cliff" else f"{f_ref:.3f}" if env != "trading" else f"{f_ref:.1f}")
            fmt = lambda v: "none" if v == "" or np.isinf(v) else f"{v:.5f}"
            out_rows.append(dict(task=name, alpha=alpha, float64=fl_txt, penalty=fmt(c_s), bonus=fmt(b_s),
                                 truncation_predicted=pred_tr.replace("--", "-"), truncation_measured=meas["truncate"],
                                 nearest_worst_case=pred_nr.replace("$\\leq$", "<= "), nearest_measured=meas["nearest"],
                                 stochastic_measured=meas["stochastic"], zero_table_moves_from=moves))
            short = lambda s: s.replace("<= ", "$\\leq$").replace("> ", "$>$")
            pred_tr_tex = pred_tr.replace("--", " to ")
            tex.append(f"{tex_name if alpha == alphas[0] else ''} & {alpha:g} & {pred_tr_tex} & {short(meas['truncate'])} & {pred_nr} & "
                       f"{short(meas['nearest'])} & {short(meas['stochastic'])} \\\\")
        tex.append("\\addlinespace[2pt]")
    write_csv(RESULTS / "control_thresholds.csv", out_rows)
    hdr = ["Task", "alpha", "float64", "penalty c*", "bonus b*", "truncation: predicted", "measured", "nearest: worst case", "measured",
           "stochastic: measured", "zero table moves from"]
    md = ["# Word-length thresholds in control: predicted and measured", "",
          "Generated by `experiments/control_thresholds.py` from the control sweeps (random tie-breaking, 30 seeds). "
          f"\"Measured\" is the smallest number of fractional bits from which the mean score stays at or above {SHARE:.0%} of the "
          "float64 score, within one standard error (cliff walking: from which all seeds learn the optimal policy); \"<= F\" means "
          "every swept word length qualifies. The truncation prediction is the pair (mean model, largest shift) for the penalty c* "
          f"at which the optimal policy of the penalised task scores less than {SHARE:.0%} of the optimum. The round-to-nearest "
          "column is the worst case: the first word length with LSB / (2 alpha) below both c* and the smallest harmful bonus b*; "
          "the measured threshold should not exceed it. The last column is the first word length at which a reward moves an "
          "all-zero table under round-to-nearest (cliff walking: the step cost; trading: the largest return). The float64 column "
          "is the score (cliff walking: share of seeds with the optimal policy; trading: per cent per year).", "",
          md_table(hdr, [list(r.values()) for r in out_rows]), ""]
    if any(r["task"] == "Trading" for r in out_rows):
        md += [f"Trading: the penalty is charged on every step except staying flat; the penalised optimum earns {opt_tr:.2f}% per year "
               f"without penalty and {beyond_tr:.2f}% just beyond c = {c_tr:.6f} ({c_tr * 1e4:.2f} basis points).", ""]
    (RESULTS / "control_thresholds.md").write_text("\n".join(md), encoding="utf-8")
    body = "\n".join(tex[:-1])
    (ROOT / "paper" / "tab_thresholds.tex").write_text(
        "% generated by experiments/control_thresholds.py\n"
        "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{Truncation} & \\multicolumn{2}{c}{Nearest} & Stoch. \\\\\n"
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-7}\n"
        "Task & $\\alpha$ & pred. & meas. & pred. & meas. & meas. \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
