"""Figures and tables of the report, drawn from the CSV files in results/.

    python experiments/make_figures.py        # a few seconds; needs matplotlib

Writes paper/figures/fig_prediction.pdf and fig_control.pdf (and .png previews).  Run
control_thresholds.py first: the shaded predictions of the control figure are read from its output.
Nothing is simulated here: every mark is a number from a result file.

Colour follows the rounding mode in every panel (round-to-nearest blue, truncation orange,
stochastic rounding green); marker shape repeats it, so the figures also read in grey.
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _util import RESULTS, ROOT

FIG = ROOT / "paper" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
COL = {"nearest": "#257de0", "truncate": "#f47230", "stochastic": "#00b894"}
MRK = {"nearest": "o", "truncate": "v", "stochastic": "s"}
NAME = {"nearest": "nearest rounding", "truncate": "truncation", "stochastic": "stochastic rounding"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.5, "lines.markersize": 3.0,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def read(name):
    p = RESULTS / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def style(ax, title, xlabel, ylabel, grid="y"):
    ax.set_title(title, loc="left", pad=4, color=INK)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(axis=grid); ax.set_axisbelow(True)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(INK)


def series(ax, x, y, mode, label=None, se=None, hollow=None, ls="-", **kw):
    """One rounding mode: line, markers with a white ring, optional standard-error band."""
    c = COL[mode]
    if se is not None:
        ax.fill_between(x, np.array(y) - se, np.array(y) + se, color=c, alpha=0.16, lw=0)
    ax.plot(x, y, ls, color=c, marker=MRK[mode], mfc=c, mec="white", mew=0.45, label=label, **kw)
    if hollow is not None and np.any(hollow):
        xs, ys = np.array(x)[hollow], np.array(y)[hollow]
        ax.plot(xs, ys, "none", marker=MRK[mode], mfc="white", mec=c, mew=0.65, ls="none")


# ----------------------------------------------------------------------------------------------
def fig_prediction():
    rows = read("prediction_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.72), gridspec_kw=dict(wspace=0.42))
    # (a) dead zone: largest frozen word length against the step size
    ax = axes[0]
    frozen = defaultdict(dict)
    for r in rows:
        if r["mode"] in ("nearest", "truncate"):
            key = (int(r["n"]), r["mode"], float(r["alpha"]))
            frozen[key][int(r["fl"])] = (float(r["frozen_share"]), int(float(r["frozen_pred"])))
    for n, mode, ls, lab, dy in ((5, "nearest", "-", "nearest, 5 states", 0), (19, "nearest", "--", "nearest, 19 states", 0),
                                 (5, "truncate", "-", "truncation, 5 and 19 states", 0)):
        al = sorted({k[2] for k in frozen if k[0] == n and k[1] == mode})
        meas = [max([F for F, (sh, _) in frozen[(n, mode, a)].items() if sh == 1.0], default=np.nan) for a in al]
        pred = [max([F for F, (_, pr) in frozen[(n, mode, a)].items() if pr == 1], default=np.nan) for a in al]
        ax.plot(al, pred, ls, color=COL[mode], lw=1.5, zorder=2)
        ax.plot(al, meas, "none", marker=MRK[mode], mfc=COL[mode] if n == 5 else "white", mec="white" if n == 5 else COL[mode],
                mew=0.45 if n == 5 else 0.65, ls="none", zorder=3)
    al19 = sorted({k[2] for k in frozen if k[0] == 19 and k[1] == "truncate"})
    m19 = [max([F for F, (sh, _) in frozen[(19, "truncate", a)].items() if sh == 1.0], default=np.nan) for a in al19]
    ax.plot(al19, m19, "none", marker="v", mfc="white", mec=COL["truncate"], mew=0.65, ls="none", ms=4.5, zorder=2.5)
    ax.set_xscale("log", base=2); ax.invert_xaxis()
    ax.set_xticks([0.4, 0.1, 0.025, 0.00625]); ax.set_xticklabels(["0.4", "0.1", "0.025", "0.00625"])
    ax.set_ylim(0.5, 10.6); ax.set_yticks(range(2, 10, 2))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL["nearest"], marker="o", mfc=COL["nearest"], mec="white", mew=0.6, label="nearest, 5 states"),
         Line2D([], [], color=COL["nearest"], ls="--", marker="o", mfc="white", mec=COL["nearest"], mew=0.9, label="nearest, 19 states"),
         Line2D([], [], color=COL["truncate"], marker="v", mfc=COL["truncate"], mec="white", mew=0.6, label="truncation, both")]
    ax.legend(handles=h, loc="upper left", frameon=False, borderpad=0.0, handlelength=2.2, labelspacing=0.25, bbox_to_anchor=(-0.02, 1.03))
    style(ax, "(a) Dead zone", r"step size $\alpha$", "largest frozen word length $F$ (bits)", grid="both")
    # (b) truncation bias against the mean-field prediction
    ax = axes[1]
    for n, hollow in ((5, False), (19, True)):
        pts = [(abs(float(r["dev_pred"])), abs(float(r["dev"]))) for r in rows
               if r["mode"] == "truncate" and int(r["n"]) == n and float(r["frozen_share"]) == 0.0 and r["dev_pred"] not in ("", "0.0")]
        x, y = np.array(pts).T
        ax.plot(x, y, "none", marker="v", mfc="white" if hollow else COL["truncate"], mec=COL["truncate"] if hollow else "white",
                mew=0.65 if hollow else 0.4, ls="none", ms=2.8, label=f"{n} states", zorder=3)
    lim = (3e-4, 3.0)
    ax.plot(lim, lim, color=MUTED, lw=0.8, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.text(4e-4, 1.6, "line: measured = predicted", color=MUTED, fontsize=6.5, va="center")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2, borderpad=0.1)
    style(ax, "(b) Truncation bias", r"predicted shift $(\Delta/2\alpha)\,\bar N$", "measured shift of the value table", grid="both")
    # (c) error floor: best step size per word length (5-state walk)
    ax = axes[2]
    al5 = sorted({float(r["alpha"]) for r in rows if int(r["n"]) == 5})
    best = {}
    for mode in ("truncate", "stochastic", "nearest"):
        Fs = sorted({int(r["fl"]) for r in rows if r["mode"] == mode and int(r["n"]) == 5})
        val, edge = [], []
        for F in Fs:
            b, a = min((float(r["rms_final"]), float(r["alpha"])) for r in rows if r["mode"] == mode and int(r["n"]) == 5 and int(r["fl"]) == F)
            val.append(b); edge.append(a in (al5[0], al5[-1]))
        best[mode] = (np.array(Fs), np.array(val), np.array(edge))
        series(ax, Fs, val, mode, hollow=np.array(edge), lw=1.2, label=NAME[mode])
    fl = min(float(r["rms_final"]) for r in rows if r["mode"] == "float64" and int(r["n"]) == 5 and float(r["alpha"]) == al5[0])
    ax.axhline(fl, color=MUTED, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(14.3, fl * 0.93, "float64, smallest $\\alpha$", color=MUTED, fontsize=6.5, va="top", ha="right")
    for mode, slope, F0, lab in (("truncate", -1 / 3, 8, "$-1/3$"), ("stochastic", -1 / 2, 2, "$-1/2$")):
        Fs, val, edge = best[mode]
        i0 = list(Fs).index(F0)
        xs = np.array([F0, F0 + 6.0])
        ys = val[i0] * 2.0 ** (slope * (xs - F0)) * 1.5
        ax.plot(xs, ys, color=MUTED, lw=0.8, ls="--")
        ax.text(xs[1] + 0.15, ys[1], lab, color=MUTED, fontsize=6.5, ha="left", va="center")
    ax.set_yscale("log", base=2); ax.set_yticks([0.5, 0.125, 0.03125, 0.0078125]); ax.set_yticklabels(["0.5", "0.125", "0.031", "0.008"])
    ax.set_ylim(0.006, 1.6); ax.set_xticks(range(2, 15, 2))
    ax.legend(loc="upper right", frameon=False, borderpad=0.0, handlelength=1.6, labelspacing=0.25, bbox_to_anchor=(1.04, 1.04))
    style(ax, "(c) Error floor", "fractional bits $F$", r"RMS error at the best $\alpha$", grid="both")
    fig.savefig(FIG / "fig_prediction.pdf"); fig.savefig(FIG / "fig_prediction.png", dpi=220)
    plt.close(fig)


def control_rows(env, alpha, tie="random"):
    out = defaultdict(dict)
    for r in read(f"control_{env}_summary.csv"):
        if float(r["alpha"]) == alpha and r["tie"] == tie:
            key = "float64" if r["mode"] == "float64" else int(r["fl"])
            out[r["mode"]][key] = r
    return out


def thresholds(task, alpha):
    """Row of results/control_thresholds.csv (written by control_thresholds.py)."""
    return next(r for r in read("control_thresholds.csv") if r["task"] == task and float(r["alpha"]) == alpha)


def bracket(row, alpha):
    a = round(alpha * 65536) / 65536
    c = float(row["penalty"])
    return float(np.log2(1 / (2 * a * c))), float(np.log2(1 / (a * c)))


TASK = {"lake4": "FrozenLake 4x4", "lake8": "FrozenLake 8x8", "cliff": "Cliff walking", "trading": "Trading"}


def fig_control():
    panels = [("lake4", 0.1, "(a) FrozenLake 4x4", "P(goal within 100 steps)", "score_mean"),
              ("lake8", 0.1, "(b) FrozenLake 8x8", "P(goal within 200 steps)", "score_mean"),
              ("cliff", 0.1, "(c) Cliff walking", "share of runs, optimal policy", "share_at_optimum"),
              ("trading", 0.001, "(d) Trading", "return of greedy policy (%/yr)", "score_mean")]
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.64), gridspec_kw=dict(wspace=0.52))
    handles = None
    for ax, (env, alpha, title, ylabel, col) in zip(axes, panels):
        d = control_rows(env, alpha)
        if not d:
            ax.set_axis_off(); continue
        Fs = sorted(k for k in d["nearest"] if k != "float64")
        fl = d["float64"]["float64"]
        f_mean, f_se = float(fl[col]), (float(fl["score_se"]) if col == "score_mean" else 0.0)
        ax.axhspan(f_mean - f_se, f_mean + f_se, color=MUTED, alpha=0.18, lw=0)
        hf, = ax.plot([Fs[0] - 0.4, Fs[-1] + 0.4], [f_mean, f_mean], color=MUTED, lw=1.0, ls=(0, (4, 2)), label="float64")
        hs = []
        for mode in ("nearest", "truncate", "stochastic"):
            y = np.array([float(d[mode][F][col]) for F in Fs])
            se = np.array([float(d[mode][F]["score_se"]) for F in Fs]) if col == "score_mean" else None
            if env == "cliff" and mode == "truncate":          # coincides with stochastic rounding: a wide line underneath
                ax.plot(Fs, y, color=COL[mode], lw=3.4, solid_capstyle="round", zorder=2)
                hs.append(plt.Line2D([], [], color=COL[mode], marker=MRK[mode], mfc=COL[mode], mec="white", mew=0.45, lw=1.3, ms=2.6,
                                     label=NAME[mode]))
                continue
            series(ax, Fs, y, mode, se=se, label=NAME[mode], lw=1.3, ms=2.6, zorder=3)
            hs.append(ax.lines[-1])
        handles = hs + [hf]
        row = thresholds(TASK[env], alpha)
        note = dict(color=MUTED, fontsize=6.0, ha="center", linespacing=0.95)
        if env in ("lake4", "lake8"):
            b0, b1 = bracket(row, alpha)
            ax.axvspan(b0, b1, color=COL["truncate"], alpha=0.16, lw=0)
            ax.set_ylim(-0.02, 0.86)
            ax.text((b0 + b1) / 2, 0.85, "predicted", va="top", **note)
        elif env == "cliff":
            dz = int(row["zero_table_moves_from"]) - 0.5
            ax.axvspan(Fs[0] - 0.4, dz, color=COL["nearest"], alpha=0.10, lw=0)
            ax.text((Fs[0] - 0.4 + dz) / 2, 0.5, "predicted\ndead\nzone", va="center", **note)
            ax.set_ylim(-0.05, 1.12)
        else:
            dz = int(row["zero_table_moves_from"]) - 0.5
            b0, b1 = bracket(row, alpha)
            ax.axvspan(Fs[0] - 0.4, dz, color=COL["nearest"], alpha=0.10, lw=0)
            ax.axvspan(b0, b1, color=COL["truncate"], alpha=0.16, lw=0)
            ax.set_ylim(-7.5, 17.5)
            ax.text((b0 + b1) / 2, 17.2, "predicted", va="top", **note)
            ax.text(17.0, -1.9, "never invested", va="center", **note)
            ax.text(13.9, -6.4, "table still zero", va="center", **{**note, "ha": "left"})
        ax.set_xlim(Fs[0] - 0.4, Fs[-1] + 0.4)
        ax.set_xticks([F for F in Fs if F % 2 == 0])
        style(ax, title, "fractional bits $F$", ylabel)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.12), columnspacing=1.6, handlelength=2.0)
    fig.savefig(FIG / "fig_control.pdf"); fig.savefig(FIG / "fig_control.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_prediction()
    fig_control()
    print("figures written to", FIG)
