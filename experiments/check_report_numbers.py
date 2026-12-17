"""Check every number in the report against the result files, and write the check sheet.

For each statement the script (1) confirms that the quoted words are still in the LaTeX source of the
report, (2) recomputes the number from the file named in the "Source" column, and (3) compares.

    python experiments/check_report_numbers.py        # about 20 seconds

Writes docs/number_check.md and docs/number_check.csv.  The CSV has three empty columns for a manual
check by the authors.  Exit code 1 if a statement is missing from the source or a number does not match.
"""
import csv
import re
import subprocess
import sys

import numpy as np

import control_thresholds as ct
import sweep_control as sc
import sweep_prediction as sp
from _util import ROOT
from fxtd import cliff_walking, frozen_lake, random_walk, uniform_policy
from fxtd.fixedpoint import DEFAULT_COEF_BITS
from fxtd.theory import stall_threshold
from report_stats import Control, Prediction, labels, schedule, selection, thresholds, trading_facts

PAPER = ROOT / "paper"
TEX = " ".join(re.sub(r"\s+", " ", (PAPER / f).read_text(encoding="utf-8"))
               for f in ("main.tex", "abstract.tex", "experiments.tex", "trading.tex", "conclusion.tex", "numbers.tex"))

P = Prediction()
L4, L8, CL, TR = Control("lake4"), Control("lake8"), Control("cliff"), Control("trading")
TH = thresholds()
SCH_ROWS, SCH = schedule()
SEL = selection()
LAB = labels()
TF = trading_facts()
F = lambda r, k="score_mean": float(r[k])
num = lambda s: int(re.sub(r"[^0-9]", "", s))


def th_bracket(task, alpha):
    lo, hi = TH[(task, alpha)]["truncation_predicted"].split("-")
    return int(lo), int(hi)


CLAIMS = []


def claim(cid, where, quote, source):
    def deco(fn):
        CLAIMS.append((cid, where, quote, source, fn))
        return fn
    return deco


# ---------------------------------------------------------------------------------------------- abstract
@claim("A1", "Abstract", "the stall threshold in 429 of 429 settings", "results/prediction_summary.csv: frozen_share = frozen_pred, deterministic modes")
def _():
    n, m = P.deterministic_cells()
    return n == m == 429, f"{m} of {n}"

@claim("A2", "Abstract", r"the truncation bias within 7\% where it is small", "results/prediction_summary.csv: dev / dev_pred, truncation, |dev_pred| < 0.15")
def _():
    r = P.shift_ratios(0, 0.15)
    return np.abs(r - 1).max() <= 0.07, f"measured/predicted {r.min():.3f} to {r.max():.3f} in {len(r)} settings"

@claim("A3", "Abstract", "within one bit, on two FrozenLake maps", "results/control_thresholds.csv: truncation measured minus upper end of the prediction")
def _():
    d = [int(TH[k]["truncation_measured"]) - th_bracket(*k)[1] for k in TH if k[0].startswith("FrozenLake")]
    return all(x in (0, 1) for x in d), f"differences {d} bits"

@claim("A4", "Abstract", "stochastic rounding needs six to seven bits fewer than either", "results/control_thresholds.csv: Trading, alpha = 0.001")
def _():
    t = TH[("Trading", 0.001)]
    d = (int(t["nearest_measured"]) - int(t["stochastic_measured"]), int(t["truncation_measured"]) - int(t["stochastic_measured"]))
    return d == (6, 7), f"nearest {t['nearest_measured']}, truncation {t['truncation_measured']}, stochastic {t['stochastic_measured']}"

@claim("A5", "Abstract, Sec. 4.4", r"\newcommand{\numCheckpoints}{1,200}", "actor_critic/labels_complete/labels.csv: number of rows")
def _():
    return len(LAB) == SEL["checkpoints"] == 1200, f"{len(LAB)} rows"

@claim("A6", "Abstract", "recover a three-entry lookup and nothing more", "results/precision_selection_summary.json: accuracy")
def _():
    a = SEL["accuracy"]
    best = max(v for k, v in a.items() if "12 features" in k)
    return a["learned-with word length only"] >= best, f"lookup {a['learned-with word length only']:.4f}, best classifier {best:.4f}"

# ---------------------------------------------------------------------------------------------- section 3
@claim("T1", "Sec. 3, after Lemma 1", r"at $\alpha=0.01$, half an LSB of rounding acts like 50 LSBs of reward", "arithmetic: 0.5 / alpha")
def _():
    return abs(0.5 / 0.01 - 50) < 1e-9, "0.5 / 0.01 = 50"

@claim("T2", "Sec. 3, Control", r"(20\% in our experiments)", "experiments/control_thresholds.py: SHARE")
def _():
    return ct.SHARE == 0.8, f"SHARE = {ct.SHARE}"

@claim("T3", "Sec. 3, dead zone", r"$\delta^*=1/(n+1)$ and $\delta^+=1$", "fxtd.theory.stall_threshold (linear program), n = 5 and 19")
def _():
    out = []
    for n in (5, 19):
        m = random_walk(n)
        out.append((stall_threshold(m, uniform_policy(m), 1.0, "nearest"), stall_threshold(m, uniform_policy(m), 1.0, "truncate")))
    ok = all(abs(a - 1 / (n + 1)) < 1e-7 and abs(b - 1) < 1e-7 for n, (a, b) in zip((5, 19), out))
    return ok, "; ".join(f"n={n}: {a:.4f}, {b:.1f}" for n, (a, b) in zip((5, 19), out))

# ---------------------------------------------------------------------------------------------- 4, opening
@claim("E1", "Sec. 4, opening", r"$\alpha$ and $\gamma$ have 16 fractional bits", "fxtd/fixedpoint.py: DEFAULT_COEF_BITS")
def _():
    return DEFAULT_COEF_BITS == 16, f"{DEFAULT_COEF_BITS}"

@claim("E2", "Sec. 4, opening", r"\newcommand{\numTests}{107}", "pytest --collect-only")
def _():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], cwd=ROOT, capture_output=True, text=True).stdout
    n = int(re.search(r"(\d+) tests? collected", out).group(1))
    return n == 107, f"{n} tests collected"

@claim("E3", "Sec. 4, opening", "Each setting has 30 seeds", "seeds column of every summary file; SEEDS in precision_schedule.py")
def _():
    import precision_schedule as ps
    s = {int(r["seeds"]) for c in (L4, L8, CL, TR) for r in c.rows} | {int(r["seeds"]) for r in P.rows} | {ps.SEEDS}
    return s == {30}, f"seed counts found: {sorted(s)}"

@claim("E4", "Sec. 4, opening", "Round-half-even behaved like round-half-up", "thresholds of nearest_even against nearest in the lake and cliff sweeps and in prediction")
def _():
    same, total = 0, 0
    for c, task in ((L4, "FrozenLake 4x4"), (L8, "FrozenLake 8x8"), (CL, "Cliff walking")):
        for a in c.alphas():
            fl = c.cell(a, "float64")
            ref = F(fl)
            total += 1
            same += ct.measured(c.rows, c.env, a, "nearest_even", ref)[0] == ct.measured(c.rows, c.env, a, "nearest", ref)[0]
    for n, al in P.walks.items():
        for a in al:
            total += 1
            same += P.within10(n, a, "nearest_even") == P.within10(n, a, "nearest")
    return same == total, f"same threshold in {same} of {total} settings"

# ---------------------------------------------------------------------------------------------- 4.1
@claim("P1", "Sec. 4.1", "random walks with 5 and 19 states", "results/prediction_summary.csv: column n")
def _():
    return sorted(P.walks) == [5, 19], f"{sorted(P.walks)}"

@claim("P2", "Sec. 4.1", r"with step sizes from 0.4 down to 0.003125, $F=2$ to 14 and $400/\alpha$ episodes", "prediction_summary.csv: alpha, fl; sweep_prediction.py: EPISODES")
def _():
    al = P.walks[5]
    return (max(al), min(al), P.bits[0], P.bits[-1], sp.EPISODES) == (0.4, 0.003125, 2, 14, 400), \
        f"alpha {max(al)} to {min(al)} ({len(al)} values; 19 states: {P.walks[19]}), F {P.bits[0]} to {P.bits[-1]}, EPISODES {sp.EPISODES}"

@claim("P3", "Sec. 4.1, dead zone", "all 429 settings with deterministic rounding", "results/prediction_summary.csv (as A1)")
def _():
    n, m = P.deterministic_cells()
    return n == m == 429, f"{m} of {n}"

@claim("P4", "Sec. 4.1, dead zone", r"one more bit for each halving of $\alpha$", "prediction_summary.csv: largest frozen F by step size")
def _():
    ok, txt = True, []
    for n in P.walks:
        for mode in ("nearest", "truncate"):
            fr = [P.largest_frozen(n, a, mode) for a in P.walks[n]]
            fr = [x for x in fr if x is not None]
            ok &= all(b - a == 1 for a, b in zip(fr, fr[1:]))
            txt.append(f"{mode}, {n} states: {fr}")
    return ok, "; ".join(txt)

@claim("P5", "Sec. 4.1, dead zone", "two more bits for 19 states than for 5 under round-to-nearest", "prediction_summary.csv: largest frozen F")
def _():
    d = [P.largest_frozen(19, a, "nearest") - P.largest_frozen(5, a, "nearest") for a in P.walks[19]]
    return set(d) == {2}, f"differences {d}"

@claim("P6", "Sec. 4.1, dead zone", "no dependence on the number of states under truncation", "prediction_summary.csv: largest frozen F")
def _():
    d = [(P.largest_frozen(19, a, "truncate"), P.largest_frozen(5, a, "truncate")) for a in P.walks[19]]
    return all(a == b for a, b in d), f"(19 states, 5 states): {d}"

@claim("P7", "Sec. 4.1, dead zone", "Stochastic rounding never froze", "prediction_summary.csv: frozen_share, stochastic")
def _():
    m = max(float(r["frozen_share"]) for r in P.rows if r["mode"] == "stochastic")
    return m == 0.0, f"largest frozen share {m}"

@claim("P8", "Sec. 4.1, reward shift", r"to within 0.6\% in the 34 settings where that shift is below 0.05", "prediction_summary.csv: dev / dev_pred")
def _():
    r = P.shift_ratios(0, 0.05)
    return len(r) == 34 and np.abs(r - 1).max() <= 0.006, f"{len(r)} settings, ratio {r.min():.4f} to {r.max():.4f}"

@claim("P9", "Sec. 4.1, reward shift", r"to within 7\% in the 53 settings where it is below 0.15", "prediction_summary.csv: dev / dev_pred")
def _():
    r = P.shift_ratios(0, 0.15)
    return len(r) == 53 and np.abs(r - 1).max() <= 0.07, f"{len(r)} settings, ratio {r.min():.4f} to {r.max():.4f}"

@claim("P10", "Sec. 4.1, reward shift", "Larger shifts fall short of the prediction", "prediction_summary.csv: dev / dev_pred for |dev_pred| >= 0.15")
def _():
    r = P.shift_ratios(0.15, 1e9)
    return r.max() < 1.0, f"{len(r)} settings, ratio {r.min():.3f} to {r.max():.3f}"

@claim("P11", "Sec. 4.1, reward shift", "The unbiased modes stay within 0.018 of the floating-point table", "prediction_summary.csv: |dev|, nearest_even and stochastic, unfrozen")
def _():
    a, b = P.max_deviation("nearest_even"), P.max_deviation("stochastic")
    return max(a, b) <= 0.018, f"half-even {a:.4f}, stochastic {b:.4f}"

@claim("P12", "Sec. 4.1, reward shift", "from 6 bits with stochastic rounding, 7 with round-to-nearest and 12 with truncation", "prediction_summary.csv: rms against 1.1 x float64, 5 states, alpha = 0.1")
def _():
    v = [P.within10(5, 0.1, m) for m in ("stochastic", "nearest", "truncate")]
    return v == [6, 7, 12], f"{v}"

@claim("P13", "Sec. 4.1, error floor", r"The fitted slopes are $-0.33$ for truncation and $-0.47$ for stochastic rounding", "prediction_summary.csv: rms_final, best step size per F, least squares over interior rows")
def _():
    a, b = P.slope("truncate"), P.slope("stochastic")
    return (f"{a:.2f}", f"{b:.2f}") == ("-0.33", "-0.47"), f"{a:.3f}, {b:.3f}"

@claim("P14", "Sec. 4.1, error floor", r"(fitted slope $-0.23$)", "as P13, round-to-nearest")
def _():
    a = P.slope("nearest")
    return f"{a:.2f}" == "-0.23", f"{a:.3f}"

@claim("P15", "Sec. 4.1, error floor", "Round-to-nearest has the smallest error up to 9 bits", "prediction_summary.csv: best rms_final per F")
def _():
    fl = {m: {Fb: b for Fb, b, _, _ in P.floor(m)} for m in ("nearest", "stochastic", "truncate")}
    win = [Fb for Fb in P.bits if fl["nearest"][Fb] < min(fl["stochastic"][Fb], fl["truncate"][Fb])]
    return win[:8] == list(range(2, 10)) and 11 not in win, f"nearest is strictly best at F = {win}"

@claim("P16", "Sec. 4.1, error floor", "its best step size is always the first one above the dead zone", "prediction_summary.csv: best step size against the smallest unfrozen one, F = 3 to 10")
def _():
    out = []
    for Fb, b, a, _ in P.floor("nearest"):
        unfrozen = [x for x in P.walks[5] if float(P.by[(5, x, "nearest", Fb)]["frozen_share"]) == 0.0]
        if 3 <= Fb <= 10:
            out.append((Fb, a, min(unfrozen)))
    return all(a == u for _, a, u in out), "; ".join(f"F={Fb}: best {a:g}, smallest unfrozen {u:g}" for Fb, a, u in out)

@claim("P17", "Sec. 4.1, error floor", "(RMS 0.013 to 0.014 from 7 to 10 bits)", "prediction_summary.csv: best rms_final, round-to-nearest")
def _():
    v = [b for Fb, b, _, _ in P.floor("nearest") if 7 <= Fb <= 10]
    return all(0.0125 <= x < 0.0145 for x in v), ", ".join(f"{x:.4f}" for x in v)

@claim("P18", "Sec. 4.1, decaying step size", "(28 of 28 cases)", "results/precision_schedule.csv: unchanged_share against predicted_frozen")
def _():
    fr = [r for r in SCH_ROWS if r["predicted_frozen"] != ""]
    ok = sum((float(r["unchanged_share"]) == 1.0) == (r["predicted_frozen"] == "1") and float(r["unchanged_share"]) in (0.0, 1.0) for r in fr)
    return ok == len(fr) == 28, f"{ok} of {len(fr)}"

@claim("P19", "Sec. 4.1, decaying step size", "(RMS 0.055 with 6 bits, 0.026 with 8)", "precision_schedule.csv: stochastic, fixed word length, last stage")
def _():
    a, b = F(SCH["stochastic, 6 bits"][6], "rms"), F(SCH["stochastic, 8 bits"][6], "rms")
    return (f"{a:.3f}", f"{b:.3f}") == ("0.055", "0.026"), f"{a:.4f}, {b:.4f}"

@claim("P20", "Sec. 4.1, decaying step size", "truncation ends up nearly doubling its error per stage", "precision_schedule.csv: truncation, 12 bits, ratio of the RMS of successive stages")
def _():
    v = [F(SCH["truncation, 12 bits"][k], "rms") for k in range(7)]
    r = [b / a for a, b in zip(v, v[1:])]
    return all(1.8 <= x <= 2.0 for x in r[-2:]), "ratios " + ", ".join(f"{x:.2f}" for x in r)

@claim("P21", "Sec. 4.1, decaying step size", "(0.0109 against 0.0108 after seven stages)", "precision_schedule.csv: stochastic with one more bit per halving, and float64, last stage")
def _():
    a, b = F(SCH["stochastic, 6 bits + 1 per halving"][6], "rms"), F(SCH["float64"][6], "rms")
    return (f"{a:.4f}", f"{b:.4f}") == ("0.0109", "0.0108") and len(SCH["float64"]) == 7, f"{a:.4f}, {b:.4f}, {len(SCH['float64'])} stages"

@claim("P22", "Sec. 4.1, decaying step size", "but not round-to-nearest (0.024)", "precision_schedule.csv: nearest with one more bit per halving, last stage")
def _():
    a = F(SCH["nearest, 6 bits + 1 per halving"][6], "rms")
    return f"{a:.3f}" == "0.024", f"{a:.4f}"

# ---------------------------------------------------------------------------------------------- 4.2
@claim("C1", "Sec. 4.2", r"Q-learning with $\varepsilon=0.1$ runs on FrozenLake", "experiments/sweep_control.py: EPS")
def _():
    return sc.EPS == 0.1, f"EPS = {sc.EPS}"

@claim("C2", "Sec. 4.2", r"(slippery, $\gamma=0.95$) and on cliff walking ($\gamma=1$)", "sweep_control.py: ENVS")
def _():
    g = [sc.ENVS[e][1] for e in ("lake4", "lake8", "cliff")]
    return g == [0.95, 0.95, 1.0], f"{g}"

@claim("C3", "Sec. 4.2", "within 100 (200) steps", "sweep_control.py: ENVS, scoring horizon")
def _():
    h = [sc.ENVS[e][3] for e in ("lake4", "lake8")]
    return h == [100, 200], f"{h}"

@claim("C4", "Sec. 4.2, FrozenLake", "first changes at a penalty of 0.0106 per step", "results/control_lake4_theory.csv: first penalty")
def _():
    c = float(L4.theory[0]["penalty"])
    return f"{c:.4f}" == "0.0106", f"{c:.5f}"

@claim("C5", "Sec. 4.2, FrozenLake", r"at $c^*=0.0116$ its success probability has fallen from 0.73 to 0.17", "control_lake4_theory.csv: first penalty with score below 80% of the optimum; control_thresholds.csv: penalty")
def _():
    th = [r for r in L4.theory if float(r["alpha"]) == 0.1]
    best = max(float(r["score_beyond"]) for r in th)
    row = next(r for r in th if float(r["score_beyond"]) < 0.8 * best)
    return (f"{float(row['penalty']):.4f}", f"{best:.2f}", f"{float(row['score_beyond']):.2f}") == ("0.0116", "0.73", "0.17"), \
        f"c* = {float(row['penalty']):.5f}, optimum {best:.4f}, beyond {float(row['score_beyond']):.4f}"

@claim("C6", "Sec. 4.2, FrozenLake", "the first changes, from 0.0006, are immaterial", "results/control_lake8_theory.csv: first penalty and the score beyond it")
def _():
    th = [r for r in L8.theory if float(r["alpha"]) == 0.1]
    best = max(float(r["score_beyond"]) for r in th)
    c, s = float(th[0]["penalty"]), float(th[0]["score_beyond"])
    return f"{c:.4f}" == "0.0006" and s > 0.99 * best, f"{c:.5f}; score {s:.4f} of {best:.4f}"

@claim("C7", "Sec. 4.2, FrozenLake", r"falls below 80\% of the optimum at $c^*=0.0026$", "control_lake8_theory.csv; control_thresholds.csv: penalty")
def _():
    c = float(TH[("FrozenLake 8x8", 0.1)]["penalty"])
    return f"{c:.4f}" == "0.0026", f"{c:.5f}"

@claim("C8", "Sec. 4.2, FrozenLake", r"predicts 9 to 10 bits for $\alpha=0.1$ on the small map and 11 to 12 on the large one", "results/control_thresholds.csv: truncation predicted")
def _():
    a, b = th_bracket("FrozenLake 4x4", 0.1), th_bracket("FrozenLake 8x8", 0.1)
    return (a, b) == ((9, 10), (11, 12)), f"{a}, {b}"

@claim("C9", "Sec. 4.2, FrozenLake", "The measured thresholds are 10 and 12", "control_thresholds.csv: truncation measured")
def _():
    v = (TH[("FrozenLake 4x4", 0.1)]["truncation_measured"], TH[("FrozenLake 8x8", 0.1)]["truncation_measured"])
    return v == ("10", "12"), f"{v}"

@claim("C10", "Sec. 4.2, FrozenLake", r"and one bit more at $\alpha=0.2$", "control_thresholds.csv: FrozenLake 4x4, alpha = 0.2")
def _():
    m, hi = int(TH[("FrozenLake 4x4", 0.2)]["truncation_measured"]), th_bracket("FrozenLake 4x4", 0.2)[1]
    return m - hi == 1, f"measured {m}, predicted up to {hi}"

@claim("C11", "Sec. 4.2, FrozenLake", r"Round-to-nearest works from 5, 6 and 7 bits at $\alpha=0.2$, 0.1 and 0.05", "control_thresholds.csv: nearest measured")
def _():
    v = [TH[("FrozenLake 4x4", a)]["nearest_measured"] for a in (0.2, 0.1, 0.05)]
    return v == ["5", "6", "7"], f"{v}"

@claim("C12", "Sec. 4.2, FrozenLake", "four to five bits below truncation", "control_thresholds.csv: truncation minus nearest, FrozenLake 4x4")
def _():
    d = [int(TH[("FrozenLake 4x4", a)]["truncation_measured"]) - int(TH[("FrozenLake 4x4", a)]["nearest_measured"]) for a in (0.2, 0.1, 0.05)]
    return set(d) == {4, 5}, f"{d}"

@claim("C13", "Sec. 4.2, FrozenLake", "Below the threshold the learner is consistently wrong, not noisy", "control_lake4/lake8_summary.csv: standard error of the truncation cells below the threshold, alpha = 0.1")
def _():
    se = []
    for c, task in ((L4, "FrozenLake 4x4"), (L8, "FrozenLake 8x8")):
        t = int(TH[(task, 0.1)]["truncation_measured"])
        se += [(F(c.cell(0.1, "truncate", b)), F(c.cell(0.1, "truncate", b), "score_se")) for b in c.bits(0.1) if b < t - 1]
    return max(s for _, s in se) < 0.02, f"scores {min(m for m, _ in se):.3f} to {max(m for m, _ in se):.3f}, standard errors at most {max(s for _, s in se):.4f} ({len(se)} cells, two or more bits below)"

@claim("C14", "Sec. 4.2, FrozenLake", r"$0.717\pm0.008$ against $0.637\pm0.023$ at 7 bits on the small map", "results/control_lake4_summary.csv: alpha = 0.1, random ties")
def _():
    a, b = L4.cell(0.1, "nearest", 7), L4.cell(0.1, "float64")
    v = (f"{F(a):.3f}", f"{F(a, 'score_se'):.3f}", f"{F(b):.3f}", f"{F(b, 'score_se'):.3f}")
    return v == ("0.717", "0.008", "0.637", "0.023"), " ".join(v)

@claim("C15", "Sec. 4.2, FrozenLake", r"$0.783\pm0.016$ against $0.657\pm0.025$ at 8 bits on the large one", "results/control_lake8_summary.csv: alpha = 0.1, random ties")
def _():
    a, b = L8.cell(0.1, "nearest", 8), L8.cell(0.1, "float64")
    v = (f"{F(a):.3f}", f"{F(a, 'score_se'):.3f}", f"{F(b):.3f}", f"{F(b, 'score_se'):.3f}")
    return v == ("0.783", "0.016", "0.657", "0.025"), " ".join(v)

@claim("C16", "Sec. 4.2, cliff walking", r"all 30 seeds learn the optimal path at every word length down to $F=0$, for both step sizes", "results/control_cliff_summary.csv: share_at_optimum, truncation and stochastic")
def _():
    v = [float(CL.cell(a, m, b)["share_at_optimum"]) for a in CL.alphas() for m in ("truncate", "stochastic") for b in CL.bits(a)]
    return min(v) == 1.0 and CL.bits(0.1)[0] == 0 and CL.alphas() == [0.5, 0.1], f"{len(v)} cells, smallest share {min(v)}, F from {CL.bits(0.1)[0]} to {CL.bits(0.1)[-1]}"

@claim("C17", "Sec. 4.2, cliff walking", r"no seed finds the path at $F\le2$ for $\alpha=0.1$ or at $F=0$ for $\alpha=0.5$, and all seeds do from one bit more", "control_cliff_summary.csv: share_at_optimum, round-to-nearest")
def _():
    s1 = {b: float(CL.cell(0.1, "nearest", b)["share_at_optimum"]) for b in CL.bits(0.1)}
    s5 = {b: float(CL.cell(0.5, "nearest", b)["share_at_optimum"]) for b in CL.bits(0.5)}
    ok = all(s1[b] == 0 for b in (0, 1, 2)) and all(s1[b] == 1 for b in s1 if b >= 3) and s5[0] == 0 and all(s5[b] == 1 for b in s5 if b >= 1)
    return ok, f"alpha 0.1: {[s1[b] for b in sorted(s1)]}; alpha 0.5: {[s5[b] for b in sorted(s5)]}"

@claim("C18", "Table 1", r"\input{tab_thresholds}", "paper/tab_thresholds.tex against results/control_thresholds.csv")
def _():
    tex = [l for l in (PAPER / "tab_thresholds.tex").read_text(encoding="utf-8").split("\n") if "&" in l and "\\\\" in l and "pred." not in l and "multicolumn" not in l]
    ok = len(tex) == len(TH)
    for line, (key, r) in zip(tex, TH.items()):
        cells = [re.sub(r"\$|\\\\|\\leq|\\geq|>|\s", "", c).replace("--", "-").replace("to", "-") for c in line.split("&")]
        want = [f"{key[1]:g}", r["truncation_predicted"], r["truncation_measured"].replace("<= ", ""), r["nearest_worst_case"].replace("<= ", ""),
                r["nearest_measured"].replace("<= ", ""), r["stochastic_measured"].replace("<= ", "")]
        ok &= cells[1:] == want
    return ok, f"{len(tex)} rows compared cell by cell"

# ---------------------------------------------------------------------------------------------- 4.3
@claim("R1", "Sec. 4.3", "The tasks above have rewards of 0, 1 and 100", "fxtd/envs.py: reward tables of FrozenLake and cliff walking")
def _():
    a = sorted(set(np.unique(frozen_lake().reward)))
    b = sorted(set(np.unique(cliff_walking().reward)))
    return a == [0.0, 1.0] and b == [-100.0, -1.0], f"FrozenLake {a}; cliff walking {b} (step cost and cliff penalty)"

@claim("R2", "Sec. 4.3", "with a standard deviation of 130 to 230 bp", "fxtd/data/trading_mdp.json: std_return by market state")
def _():
    lo, hi = min(TF["std"]) * 1e4, max(TF["std"]) * 1e4
    return 125 <= lo < 135 and 225 <= hi < 235, f"{lo:.0f} to {hi:.0f} bp"

@claim("R3", "Sec. 4.3", "21 large US stocks (2013 to 2025, 68,134 stock-days)", "trading_mdp.json: tickers, first_day, last_day, transitions")
def _():
    m = TF["model"]
    return (len(m["tickers"]), m["first_day"][:4], m["last_day"][:4], m["transitions"]) == (21, "2013", "2025", 68134), \
        f"{len(m['tickers'])} tickers, {m['first_day']} to {m['last_day']}, {m['transitions']} transitions"

@claim("R4", "Sec. 4.3", "a continuing MDP with 12 states: six market states", "fxtd.trading(): number of states, terminal states; trading_mdp.json: market_states")
def _():
    m = TF["mdp"]
    return m.n_states == 12 and not m.terminal.any() and len(TF["model"]["market_states"]) == 6, f"{m.n_states} states, {int(m.terminal.sum())} terminal, {len(TF['model']['market_states'])} market states"

@claim("R5", "Sec. 4.3", "minus 10 bp when the position changes", "fxtd.trading(): info['cost']")
def _():
    return TF["mdp"].info["cost"] == 0.001, f"cost = {TF['mdp'].info['cost']}"

@claim("R6", "Sec. 4.3", "positive in every market state (3.8 to 7.6 bp)", "trading_mdp.json: mean_return by market state")
def _():
    lo, hi = min(TF["mean"]) * 1e4, max(TF["mean"]) * 1e4
    return (f"{lo:.1f}", f"{hi:.1f}") == ("3.8", "7.6"), f"{lo:.2f} to {hi:.2f} bp"

@claim("R7", "Sec. 4.3", r"the optimal policy stays long and earns 14.0\% per year", "exact dynamic programming on fxtd.trading()")
def _():
    return f"{TF['optimum']:.1f}" == "14.0" and (TF["optimal_actions"] == 1).all(), f"{TF['optimum']:.2f}% per year; optimal action LONG in {int((TF['optimal_actions'] == 1).sum())} of 12 states"

@claim("R8", "Sec. 4.3", r"$\gamma=0.99$, $\varepsilon=0.1$ and $\alpha=0.001$ for $2\cdot10^6$ steps", "sweep_control.py: ENVS; results/control_trading_runs.csv: steps")
def _():
    steps = {int(r["steps"]) for r in TR.runs if float(r["alpha"]) == 0.001}
    return sc.ENVS["trading"][1] == 0.99 and steps == {2_000_000}, f"gamma {sc.ENVS['trading'][1]}, steps {sorted(steps)}"

@claim("R9", "Sec. 4.3", r"13.6$\,\pm\,$0.2\% for float64", "results/control_trading_summary.csv: float64, alpha = 0.001")
def _():
    r = TR.cell(0.001, "float64")
    return (f"{F(r):.1f}", f"{F(r, 'score_se'):.1f}") == ("13.6", "0.2"), f"{F(r):.2f} +/- {F(r, 'score_se'):.2f}"

@claim("R10", "Sec. 4.3, truncation", r"never takes a position up to 19 fractional bits: its score is $-0.13\%$ in all 30 seeds, with no variance", "control_trading_runs.csv: truncation, alpha = 0.001, F <= 19; exact score of the always-flat policy")
def _():
    v = np.array([float(r["score"]) for r in TR.runs if float(r["alpha"]) == 0.001 and r["mode"] == "truncate" and int(r["fl"]) <= 19])
    return np.ptp(v) < 1e-9 and abs(v[0] - TF["always_flat"]) < 1e-9 and f"{v[0]:.2f}" == "-0.13" and F(TR.cell(0.001, "truncate", 20)) > 1, \
        f"{len(v)} runs, all {v[0]:.4f}; always flat {TF['always_flat']:.4f}; at 20 bits {F(TR.cell(0.001, 'truncate', 20)):.2f}"

@claim("R11", "Sec. 4.3, truncation", r"loses 20\% of its return at $c^*=5.6$ bp, close to the mean daily return", "control_thresholds.trading_penalty(); (1 - gamma) x value of always long")
def _():
    c, opt, beyond = ct.trading_penalty()
    mean = TF["always_long"] / 252 / 100 * 1e4
    return f"{c * 1e4:.1f}" == "5.6" and abs(c * 1e4 - mean) < 0.3, f"c* = {c * 1e4:.2f} bp; mean daily return when always long {mean:.2f} bp"

@claim("R12", "Sec. 4.3, truncation", "then gives 20 to 21 bits; the measured threshold is 21", "results/control_thresholds.csv: Trading, alpha = 0.001")
def _():
    return th_bracket("Trading", 0.001) == (20, 21) and TH[("Trading", 0.001)]["truncation_measured"] == "21", \
        f"predicted {th_bracket('Trading', 0.001)}, measured {TH[('Trading', 0.001)]['truncation_measured']}"

@claim("R13", "Sec. 4.3, round-to-nearest", "leaves the table at zero up to 13 bits, and it first moves at 14", "control_thresholds.csv: zero_table_moves_from (exact arithmetic); control_trading_summary.csv: score at 12 and 13 bits equals the random policy's")
def _():
    v = [(F(TR.cell(0.001, "nearest", b)), F(TR.cell(0.001, "nearest", b), "score_se")) for b in (12, 13)]
    ok = TH[("Trading", 0.001)]["zero_table_moves_from"] == "14" and all(abs(m - TF["random"]) < 1e-6 and s == 0 for m, s in v)
    return ok and abs(F(TR.cell(0.001, "nearest", 14)) - TF["random"]) > 1, f"moves from {TH[('Trading', 0.001)]['zero_table_moves_from']} bits; scores at 12, 13: {v[0][0]:.3f}, {v[1][0]:.3f} (random policy {TF['random']:.3f}); at 14: {F(TR.cell(0.001, 'nearest', 14)):.2f}"

@claim("R14", "Sec. 4.3, round-to-nearest", "optimal in all seeds at 15 bits", "control_trading_runs.csv: nearest, alpha = 0.001, 15 bits")
def _():
    v = np.array([float(r["score"]) for r in TR.runs if float(r["alpha"]) == 0.001 and r["mode"] == "nearest" and r["fl"] == "15"])
    return len(v) == 30 and np.abs(v - TF["optimum"]).max() < 1e-9, f"{len(v)} runs, all {v.mean():.4f} (optimum {TF['optimum']:.4f})"

@claim("R15", "Sec. 4.3, round-to-nearest", r"30\% below float64 at 19", "control_trading_summary.csv: nearest at 19 bits against float64")
def _():
    a, b = F(TR.cell(0.001, "nearest", 19)), F(TR.cell(0.001, "float64"))
    return f"{100 * (1 - a / b):.0f}" == "30", f"{a:.2f} against {b:.2f}: {100 * (1 - a / b):.1f}% below"

@claim("R16", "Sec. 4.3, round-to-nearest", "It is reliable from 20 bits", "control_thresholds.csv: nearest measured and worst case, Trading, alpha = 0.001")
def _():
    t = TH[("Trading", 0.001)]
    return t["nearest_measured"] == "20" and t["nearest_worst_case"] == "<= 20", f"measured {t['nearest_measured']}, worst case {t['nearest_worst_case']}"

@claim("R17", "Sec. 4.3, stochastic rounding", r"reaches 80\% of float64 at 14 bits and matches it from 16", "control_trading_summary.csv: stochastic against float64, alpha = 0.001")
def _():
    fl = TR.cell(0.001, "float64")
    s = {b: TR.cell(0.001, "stochastic", b) for b in TR.bits(0.001)}
    ok = F(s[13]) < 0.8 * F(fl) <= F(s[14])
    ok &= all(abs(F(s[b]) - F(fl)) <= 2 * np.hypot(F(s[b], "score_se"), F(fl, "score_se")) for b in s if b >= 16)
    return ok, f"13 bits {F(s[13]):.2f}, 14 bits {F(s[14]):.2f} (80% of float64 = {0.8 * F(fl):.2f}); 16 to 22 bits: {min(F(s[b]) for b in s if b >= 16):.2f} to {max(F(s[b]) for b in s if b >= 16):.2f}"

@claim("R18", "Sec. 4.3, stochastic rounding", "six to seven bits fewer than the deterministic modes", "control_thresholds.csv (as A4)")
def _():
    t = TH[("Trading", 0.001)]
    return (int(t["nearest_measured"]) - int(t["stochastic_measured"]), int(t["truncation_measured"]) - int(t["stochastic_measured"])) == (6, 7), \
        f"{t['nearest_measured']} and {t['truncation_measured']} against {t['stochastic_measured']}"

@claim("R19", "Sec. 4.3, stochastic rounding", "about 12 bits would store the table, whose smallest action gap is 3.7 bp", "exact dynamic programming on fxtd.trading(): smallest Q(long) - Q(flat)")
def _():
    g = TF["gap_min"]
    return f"{g * 1e4:.1f}" == "3.7" and int(np.ceil(np.log2(1 / g))) == 12, f"gap {g * 1e4:.2f} bp; log2(1 / gap) = {np.log2(1 / g):.2f}"

@claim("R20", "Sec. 4.3", r"At $\alpha=0.004$ the deterministic thresholds are two bits lower", "control_thresholds.csv: Trading, both step sizes")
def _():
    a, b = TH[("Trading", 0.004)], TH[("Trading", 0.001)]
    d = (int(b["truncation_measured"]) - int(a["truncation_measured"]), int(b["nearest_measured"]) - int(a["nearest_measured"]))
    return d == (2, 2), f"truncation {a['truncation_measured']} against {b['truncation_measured']}, nearest {a['nearest_measured']} against {b['nearest_measured']}"

@claim("R21", "Sec. 4.3", r"reaches only 9.3$\,\pm\,$0.7\%", "control_trading_summary.csv: float64, alpha = 0.004")
def _():
    r = TR.cell(0.004, "float64")
    return (f"{F(r):.1f}", f"{F(r, 'score_se'):.1f}") == ("9.3", "0.7"), f"{F(r):.2f} +/- {F(r, 'score_se'):.2f}"

# ---------------------------------------------------------------------------------------------- 4.4
@claim("S1", "Sec. 4.4", r"FrozenLake $4{\times}4$ ($\gamma=1$, $\alpha=0.1$)", "results/precision_selection_summary.json: gamma, alpha (from the run configuration)")
def _():
    return (SEL["gamma"], SEL["alpha"]) == (1.0, 0.1), f"gamma {SEL['gamma']}, alpha {SEL['alpha']}"

@claim("S2", "Sec. 4.4", "for six word lengths from 4 to 16 bits and four sampling seeds", "precision_selection_summary.json: word_lengths, sampling_seeds")
def _():
    return SEL["word_lengths"] == [4, 6, 8, 10, 12, 16] and SEL["sampling_seeds"] == 4, f"{SEL['word_lengths']}, {SEL['sampling_seeds']} seeds"

@claim("S3", "Sec. 4.4", "Every 200 episodes we record 12 statistics", "labels_complete/labels.csv: checkpoint_episode; precision_selection_summary.json: features")
def _():
    ep = sorted({int(r["checkpoint_episode"]) for r in LAB})
    return set(np.diff(ep)) == {200} and len(SEL["features"]) == 12, f"checkpoints at {ep[0]}, {ep[1]}, ..., {ep[-1]}; {len(SEL['features'])} features"

@claim("S4", "Sec. 4.4", "the smallest of six candidate word lengths with which 200 further episodes end within 0.01 RMSE", "labels.csv: trial_episodes, tolerance; summary.json: candidates")
def _():
    v = ({int(r["trial_episodes"]) for r in LAB}, {float(r["tolerance"]) for r in LAB}, len(SEL["candidates"]))
    return v == ({200}, {0.01}, 6), f"trial episodes {sorted(v[0])}, tolerance {sorted(v[1])}, candidates {SEL['candidates']}"

@claim("S5", "Sec. 4.4", "(200 of 200 checkpoints)", "precision_selection_summary.json: labels, learned with 4 bits")
def _():
    d = SEL["labels"]["4"]
    return d["none"] == 200 == sum(d.values()), f"none {d['none']} of {sum(d.values())}"

@claim("S6", "Sec. 4.4", "needs 8 (177 of 200)", "precision_selection_summary.json: labels, learned with 6 bits")
def _():
    d = SEL["labels"]["6"]
    return d["8"] == 177 and sum(d.values()) == 200, f"label 8: {d['8']} of {sum(d.values())}"

@claim("S7", "Sec. 4.4", "can continue with 6 (751 of 800)", "precision_selection_summary.json: labels, learned with 8, 10, 12, 16 bits")
def _():
    n = sum(SEL["labels"][k]["6"] for k in ("8", "10", "12", "16"))
    tot = sum(sum(SEL["labels"][k].values()) for k in ("8", "10", "12", "16"))
    return (n, tot) == (751, 800), f"label 6: {n} of {tot}"

@claim("S8", "Sec. 4.4", r"a lookup on that variable predicts 94.0\% of the labels", "results/precision_selection_summary.json: accuracy (leave one seed out)")
def _():
    a = SEL["accuracy"]["learned-with word length only"]
    return f"{100 * a:.1f}" == "94.0", f"{100 * a:.2f}%"

@claim("S9", "Sec. 4.4", r"reach 93.9\%, 93.8\% and 93.8\%, and the majority class 63.2\%", "precision_selection_summary.json: accuracy")
def _():
    a = SEL["accuracy"]
    v = [a["logistic regression, 12 features"], a["decision tree (depth 3), 12 features"], a["random forest (200 trees), 12 features"], a["majority class"]]
    return [f"{100 * x:.1f}" for x in v] == ["93.9", "93.8", "93.8", "63.2"], ", ".join(f"{100 * x:.2f}%" for x in v)

@claim("S10", "Sec. 4.4", "From scratch, 8 bits are needed", "precision_selection_summary.json: scratch (smallest word length within the tolerance)")
def _():
    s = SEL["scratch"]
    return SEL["scratch_smallest_within_tolerance"] == 8, "extra RMSE " + ", ".join(f"{k} bits {s[k]['quantized_rmse'] - s[k]['float_rmse']:+.4f}" for k in ("4", "6", "8"))

@claim("S11", "Sec. 4.4", "the table can freeze strictly only up to 3", "precision_selection_summary.json: theory (linear program for the frozen policy)")
def _():
    t = SEL["theory"]
    return t["largest_bits_that_can_freeze"] == 3, f"delta* = {t['delta_star']:.4f}, largest F that can freeze: {t['largest_bits_that_can_freeze']}"

@claim("S12", "Sec. 4.4", "the typical TD error, 0.026 here, which gives 7.6 bits", "precision_selection_summary.json: mean |TD error| at 16 bits, second half of training")
def _():
    a, b = SEL["mean_abs_td_error_at_largest_word"], SEL["dead_band_below_td_error_from_bits"]
    return (f"{a:.3f}", f"{b:.1f}") == ("0.026", "7.6"), f"{a:.4f}; log2(1 / (2 x 0.1 x {a:.4f})) = {b:.2f}"

@claim("S13", "Sec. 4.4", "0.0002 at 6 bits against a tolerance of 0.01", "arithmetic with the float64 RMSE in precision_selection_summary.json: sqrt(rmse^2 + LSB^2 / 12) - rmse")
def _():
    r = SEL["scratch"]["16"]["float_rmse"]
    d = np.hypot(r, 2.0 ** -6 / np.sqrt(12)) - r
    return f"{d:.4f}" == "0.0002" and SEL["tolerance"] == 0.01, f"float64 RMSE {r:.4f}; added {d:.5f}"

# ---------------------------------------------------------------------------------------------- conclusion
@claim("K1", "Conclusion", "Stochastic rounding was never the worst mode", "control_thresholds.csv (all rows) and the within-10% thresholds of prediction_summary.csv")
def _():
    val = lambda s, big: big if s.startswith(">") else int(s.replace("<= ", ""))
    bad = [k for k, r in TH.items() if val(r["stochastic_measured"], 99) > max(val(r["truncation_measured"], 99), val(r["nearest_measured"], 99))]
    worse = 0
    for n, al in P.walks.items():
        for a in al:
            w = {m: (P.within10(n, a, m) or 99) for m in ("stochastic", "nearest", "truncate")}
            worse += w["stochastic"] > max(w["nearest"], w["truncate"])
    return not bad and worse == 0, f"worst in {len(bad)} of {len(TH)} control rows and in {worse} of {sum(len(a) for a in P.walks.values())} prediction settings"

@claim("K2", "Conclusion", "was the best by six bits when the rewards were small", "control_thresholds.csv: Trading, alpha = 0.001")
def _():
    t = TH[("Trading", 0.001)]
    d = min(int(t["nearest_measured"]), int(t["truncation_measured"])) - int(t["stochastic_measured"])
    return d == 6, f"{d} bits (at alpha = 0.004: {min(int(TH[('Trading', 0.004)]['nearest_measured']), int(TH[('Trading', 0.004)]['truncation_measured'])) - int(TH[('Trading', 0.004)]['stochastic_measured'])})"

@claim("K3", "Conclusion", r"each halving of $\alpha$ costs one bit", "largest frozen F (P4) and the thresholds of control_thresholds.csv across step sizes")
def _():
    lake = [int(TH[("FrozenLake 4x4", a)]["nearest_measured"]) for a in (0.2, 0.1, 0.05)]
    pred = [th_bracket("FrozenLake 4x4", a)[0] for a in (0.2, 0.1, 0.05)]
    trade = int(TH[("Trading", 0.001)]["truncation_measured"]) - int(TH[("Trading", 0.004)]["truncation_measured"])
    return lake == [5, 6, 7] and pred == [8, 9, 10] and trade == 2, f"FrozenLake nearest {lake}; predicted truncation {pred}; trading, alpha / 4: +{trade} bits"


def detex(s):
    for a, b in ((r"\newcommand{\numCheckpoints}{1,200}", "1,200 checkpoints"), (r"\newcommand{\numTests}{107}", "107 unit tests"),
                 (r"\input{tab_thresholds}", "all entries of Table 1"), (r"$\,\pm\,$", " ± "), (r"\pm", " ± "), (r"\%", "%"), (r"\alpha", "α"),
                 (r"\gamma", "γ"), (r"\varepsilon", "ε"), (r"\Delta", "Δ"), (r"\delta", "δ"), (r"{\times}", "×"), (r"\cdot", "·"),
                 (r"\le", "≤"), ("^*", "*"), ("^+", "⁺"), ("^6", "⁶"), ("$", ""), ("{", ""), ("}", "")):
        s = s.replace(a, b)
    return s


def main():
    rows, bad = [], 0
    for cid, where, quote, source, fn in CLAIMS:
        in_tex = re.sub(r"\s+", " ", quote) in TEX
        ok, found = fn()
        status = "yes" if (ok and in_tex) else ("NOT IN THE TEXT" if not in_tex else "NO")
        bad += status != "yes"
        rows.append(dict(ID=cid, Where=where, Statement=detex(quote), Source=source, Recomputed=found, Match=status))
    docs = ROOT / "docs"
    with open(docs / "number_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["Checked by Ryan", "Checked by Harry", "Note"])
        w.writeheader()
        w.writerows(rows)
    esc = lambda s: str(s).replace("|", "\\|")
    md = ["# Number check: every number in the report against its result file", "",
          "Generated by `python experiments/check_report_numbers.py`. For each statement the script confirms that the quoted words "
          "are in the LaTeX source of the report, recomputes the number from the file in the \"Source\" column and compares. "
          f"**{len(rows) - bad} of {len(rows)} statements match.** Figures 1 and 2 are drawn directly from the same CSV files by "
          "`experiments/make_figures.py`, and Table 1 is written by `experiments/control_thresholds.py`; no number in them is typed by hand.", "",
          "For a manual check, open `docs/number_check.csv` in Excel: it has the same rows and three empty columns "
          "(Checked by Ryan, Checked by Harry, Note). All paths are relative to the repository root.", "",
          "| ID | Where | Statement in the report | Source | Recomputed from the source | Match |", "|---|---|---|---|---|---|"]
    md += [f"| {r['ID']} | {esc(r['Where'])} | {esc(r['Statement'])} | {esc(r['Source'])} | {esc(r['Recomputed'])} | {r['Match']} |" for r in rows]
    (docs / "number_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for r in rows:
        if r["Match"] != "yes":
            print(f"{r['ID']:4s} {r['Match']}: {r['Statement'][:70]} -> {r['Recomputed']}")
    print(f"{len(rows) - bad} of {len(rows)} statements match; sheet written to docs/number_check.md and .csv")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
