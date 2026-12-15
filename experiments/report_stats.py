"""Derived statistics of the result files, shared by the number check and the supplement tables.

Nothing is simulated here.  Every function reads files in results/ (or the model and label files) and
applies the same definitions as the script that produced them.
"""
import csv
import json
from collections import defaultdict

import numpy as np

from _util import RESULTS, ROOT

DET = ("nearest", "nearest_even", "truncate")


def read(name):
    return list(csv.DictReader(open(RESULTS / name, encoding="utf-8")))


# ------------------------------------------------------------------------------------------ prediction (E1)
class Prediction:
    def __init__(self):
        self.rows = read("prediction_summary.csv")
        self.by = {(int(r["n"]), float(r["alpha"]), r["mode"], int(r["fl"]) if r["fl"] else None): r for r in self.rows}
        self.walks = {n: sorted({float(r["alpha"]) for r in self.rows if int(r["n"]) == n}, reverse=True)
                      for n in sorted({int(r["n"]) for r in self.rows})}
        self.bits = sorted({int(r["fl"]) for r in self.rows if r["fl"]})
        self.modes = [m for m in ("truncate", "nearest", "nearest_even", "stochastic") if any(r["mode"] == m for r in self.rows)]

    def deterministic_cells(self):
        cells = [r for r in self.rows if r["mode"] in DET]
        match = sum(float(r["frozen_share"]) == float(r["frozen_pred"]) for r in cells)
        return len(cells), match

    def largest_frozen(self, n, alpha, mode, predicted=False):
        col = "frozen_pred" if predicted else "frozen_share"
        Fs = [F for F in self.bits if float(self.by[(n, alpha, mode, F)][col]) == 1.0]
        return max(Fs) if Fs else None

    def shift_ratios(self, lo, hi):
        """measured / predicted shift of the truncated table, for unfrozen settings with lo <= |predicted| < hi."""
        out = []
        for r in self.rows:
            if r["mode"] == "truncate" and float(r["frozen_share"]) == 0.0 and r["dev_pred"] not in ("", "0.0"):
                p = float(r["dev_pred"])
                if lo <= abs(p) < hi:
                    out.append(float(r["dev"]) / p)
        return np.array(out)

    def max_deviation(self, mode):
        return max(abs(float(r["dev"])) for r in self.rows if r["mode"] == mode and float(r["frozen_share"]) == 0.0 and r["dev"] != "")

    def within10(self, n, alpha, mode):
        """Smallest F from which the RMS error stays within 10% of the float64 value (None if never)."""
        f = float(self.by[(n, alpha, "float64", None)]["rms"])
        ok = [float(self.by[(n, alpha, mode, F)]["rms"]) <= 1.1 * f for F in self.bits]
        return next((F for i, F in enumerate(self.bits) if all(ok[i:])), None)

    def floor(self, mode, n=5):
        """Per word length: (F, best final RMS over the step-size grid, its step size, at the edge of the grid?)."""
        al = self.walks[n]
        out = []
        for F in self.bits:
            best, a = min((float(self.by[(n, a, mode, F)]["rms_final"]), a) for a in al)
            out.append((F, best, a, a in (min(al), max(al))))
        return out

    def slope(self, mode):
        pts = [(F, np.log2(b)) for F, b, _, edge in self.floor(mode) if not edge]
        return float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0])

    def float_floor(self, n=5):
        return min(float(self.by[(n, a, "float64", None)]["rms_final"]) for a in self.walks[n])


# ------------------------------------------------------------------------------------------ control (E2, E5)
class Control:
    def __init__(self, env):
        self.env = env
        self.rows = read(f"control_{env}_summary.csv")
        self.runs = read(f"control_{env}_runs.csv")
        try:
            self.theory = read(f"control_{env}_theory.csv")
        except FileNotFoundError:
            self.theory = []

    def cell(self, alpha, mode, F=None, tie="random"):
        return next(r for r in self.rows if float(r["alpha"]) == alpha and r["mode"] == mode and r["tie"] == tie
                    and (r["fl"] == "" if F is None else r["fl"] == str(F)))

    def bits(self, alpha, mode="nearest"):
        return sorted(int(r["fl"]) for r in self.rows if float(r["alpha"]) == alpha and r["mode"] == mode and r["tie"] == "random")

    def alphas(self):
        return sorted({float(r["alpha"]) for r in self.rows}, reverse=True)


def thresholds():
    return {(r["task"], float(r["alpha"])): r for r in read("control_thresholds.csv")}


# ------------------------------------------------------------------------------------------ schedule (E4)
def schedule():
    rows = read("precision_schedule.csv")
    by = defaultdict(dict)
    for r in rows:
        by[r["learner"]][int(r["stage"])] = r
    return rows, by


# ------------------------------------------------------------------------------------------ selection (E3)
def selection():
    return json.loads((RESULTS / "precision_selection_summary.json").read_text(encoding="utf-8"))


def labels():
    return list(csv.DictReader(open(ROOT / "actor_critic" / "labels_complete" / "labels.csv", encoding="utf-8")))


# ------------------------------------------------------------------------------------------ trading model
def trading_facts():
    from fxtd import discounted_start_value, greedy_policy, trading, value_iteration
    model = json.loads((ROOT / "fxtd" / "data" / "trading_mdp.json").read_text(encoding="utf-8"))
    m, g = trading(), 64881 / 65536
    q, v, _ = value_iteration(m, g)
    ann = lambda pol: 100 * 252 * (1 - g) * float(discounted_start_value(m, pol, g))
    one = lambda a: np.eye(2)[np.full(m.n_states, a)]
    return dict(model=model, mdp=m, optimum=ann(greedy_policy(np.round(q, 12), "first")), always_long=ann(one(1)), always_flat=ann(one(0)),
                random=ann(np.full((m.n_states, 2), 0.5)), optimal_actions=q.argmax(1), gap_min=float((q[:, 1] - q[:, 0]).min()),
                std=[s["std_return"] for s in model["market_states"]], mean=[s["mean_return"] for s in model["market_states"]])
