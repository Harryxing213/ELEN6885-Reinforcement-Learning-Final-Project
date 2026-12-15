"""FrozenLake: how a constant reward shift changes the optimal policy and its action gaps.

Fixed-point Q-learning behaves like Q-learning with every reward shifted by -(mean rounding
error) / alpha (docs/theory_notes.pdf, Section 5).  Truncation gives a penalty of about
LSB / (2 alpha) per step; round-to-nearest gave a small bonus at 6 to 8 fractional bits
(results/shift_fit.md).  This script evaluates such shifts by exact dynamic programming
(no sampling): the action gap at every state, the optimal policy of the shifted task and its
score in the original task, and every shift size at which that policy changes.  It then
counts the greedy actions of the learned tables of repro_frozenlake.py at the two states
with the smallest gaps.

    python experiments/action_gaps.py        # a few seconds; needs results/repro_frozenlake_q.npz

Writes results/action_gaps.md.
"""
import numpy as np

from _util import RESULTS, md_table
from fxtd import frozen_lake, greedy_policy, success_probability
from fxtd.theory import critical_shift, shifted_optimum

GAMMA = 62259 / 65536
ALPHA = 6554 / 65536
TOL = 1e-9
ACTIONS = "LDRU"
# Shifts predicted from the mean rounding error measured in training (results/shift_fit.md, random ties)
BONUSES = ((6, 0.0039), (8, 0.0057), (7, 0.0065))
PENALTY_BITS = (12, 11, 10, 9)
# Learned tables to inspect: (label, key suffix in repro_frozenlake_q.npz)
LEARNED = (("float64", "float64"), ("nearest, 10 bits", "10|nearest"), ("nearest, 8 bits", "8|nearest"),
           ("nearest, 7 bits", "7|nearest"), ("nearest, 6 bits", "6|nearest"), ("stochastic, 8 bits", "8|stochastic"),
           ("truncate, 12 bits", "12|truncate"), ("truncate, 10 bits", "10|truncate"))


def gaps(q, live):
    """Per live state: (best value minus the best strictly lower value, greedy actions tied?)."""
    out = {}
    for s in live:
        row = np.sort(q[s])[::-1]
        lower = row[row < row[0] - TOL]
        out[int(s)] = (float(row[0] - lower[0]), bool(row[0] - row[1] < TOL))
    return out


def policy_string(mdp, q):
    pol = greedy_policy(np.round(q, 9), "first").argmax(-1)
    return "".join("." if mdp.terminal[s] else ACTIONS[a] for s, a in enumerate(pol))


def score(mdp, q):
    return float(success_probability(mdp, greedy_policy(np.round(q, 9), "random"), 0, 100))


def breakpoints(mdp, sign, top, step=1e-4):
    """Every |c| in (0, top] at which the optimal policy of the MDP shifted by sign * |c| changes."""
    prev, last, out = policy_string(mdp, shifted_optimum(mdp, GAMMA, 0.0)[0]), 0.0, []
    for c in np.arange(step, top + step / 2, step):
        q = shifted_optimum(mdp, GAMMA, sign * c)[0]
        cur = policy_string(mdp, q)
        if cur != prev:
            lo, hi = last, c
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if policy_string(mdp, shifted_optimum(mdp, GAMMA, sign * mid)[0]) == prev else (lo, mid)
            changed = ", ".join(str(i) for i, (x, y) in enumerate(zip(prev, cur)) if x != y)
            out.append([f"{hi:.5f}", changed, f"`{cur}`", f"{score(mdp, q):.4f}"])
            prev = cur
        last = c
    return out


def main():
    lake = frozen_lake()
    live = np.flatnonzero(~lake.terminal)
    q0, _ = shifted_optimum(lake, GAMMA, 0.0)
    g0 = gaps(q0, live)
    untied = [int(s) for s in live if not g0[int(s)][1]]
    tied = [int(s) for s in live if g0[int(s)][1]]
    base = policy_string(lake, q0)
    base_pol = greedy_policy(np.round(q0, 9), "first")

    # 1. gaps of the unshifted task and the cost of taking the runner-up action at one state
    per_state = []
    for s in live:
        order = np.argsort(-q0[s], kind="stable")
        lower = [a for a in order if q0[s, a] < q0[s, order[0]] - TOL]
        dev = base_pol.copy()
        dev[s] = 0.0
        dev[s, lower[0]] = 1.0
        per_state.append([s, ACTIONS[order[0]], f"{g0[int(s)][0]:.4f}", "yes" if g0[int(s)][1] else "no", ACTIONS[lower[0]],
                          f"{float(success_probability(lake, dev, 0, 100)):.4f}"])

    # 2. the shifts that fixed-point Q-learning produced
    shifts = [("none", 0.0)]
    shifts += [(f"bonus, round to nearest at {b} bits", c) for b, c in BONUSES]
    shifts += [(f"penalty, truncation at {b} bits", -(2.0 ** -b) / (2 * ALPHA)) for b in PENALTY_BITS]
    rows = []
    for label, c in shifts:
        q, _ = shifted_optimum(lake, GAMMA, c)
        gc = gaps(q, live)
        wider = [s for s in untied if gc[s][0] > g0[s][0] + 1e-12]
        narrower = [s for s in untied if gc[s][0] < g0[s][0] - 1e-12]
        smallest = min(untied, key=lambda s: gc[s][0])
        rows.append([label, f"{c:+.4f}", "yes" if policy_string(lake, q) == base else "no", f"{score(lake, q):.4f}",
                     f"{len(wider)} of {len(untied)}" if c else "-",
                     ", ".join(map(str, narrower)) if narrower else ("-" if c == 0 else "none"),
                     f"{gc[0][0]:.4f}", f"{gc[2][0]:.4f}", f"{gc[smallest][0]:.4f} (state {smallest})"])

    # 3. every change of the optimal policy along the two axes
    pen, bon = breakpoints(lake, -1.0, 0.12), breakpoints(lake, +1.0, 0.06)
    c_star = critical_shift(lake, GAMMA)
    assert abs(float(pen[0][0]) - c_star) < 1e-5, (pen[0], c_star)

    # 4. greedy actions of the learned tables at states 0 and 2
    learned = []
    tables = np.load(RESULTS / "repro_frozenlake_q.npz")
    for tie in ("first", "random"):
        for label, key in LEARNED:
            Q = tables[f"{tie}|{key}"]
            cells = [tie, label]
            for s in (0, 2):
                top = Q[:, s, :].max(-1, keepdims=True)
                is_top = Q[:, s, :] >= top - 1e-12
                unique = is_top.sum(-1) == 1
                cells.append(" ".join(f"{ACTIONS[a]} {int((is_top[:, a] & unique).sum())}" for a in range(4))
                             + f", tied {int((~unique).sum())}")
            cells.append(f"{float((Q[:, 0, 0] - Q[:, 0, 1:].max(-1)).mean()):+.4f}")
            cells.append(f"{float((Q[:, 2, 3] - Q[:, 2, 0]).mean()):+.4f}")
            learned.append(cells)
    uniform = []
    for c in (0.0, 0.0057, 0.0065, 0.0084, 0.0120, 0.0200, 0.0400):
        q = shifted_optimum(lake, GAMMA, c)[0]
        uniform.append([f"{c:+.4f}", f"{q[0, 0] - q[0, 1:].max():+.4f}", f"{q[2, 3] - q[2, 0]:+.4f}"])

    text = "\n".join([
        "# FrozenLake: action gaps under a constant reward shift", "",
        "Generated by `experiments/action_gaps.py`. Sections 1 to 3 are exact dynamic programming (no sampling). "
        "FrozenLake 4x4 slippery, gamma = 0.95 (62259/65536). Every reward out of a non-terminal state is shifted by c. "
        "The gap of a state is its best action value minus the best strictly lower one. Score: probability of reaching "
        "the goal from state 0 within 100 steps in the original task. Policies are written row by row "
        "(L, D, R, U; a dot marks a hole or the goal).", "",
        f"Optimal policy without a shift: `{base}`, score {score(lake, q0):.4f}. States with a unique greedy action: "
        f"{len(untied)} ({', '.join(map(str, untied))}). State {', '.join(map(str, tied))} has two greedy actions with "
        "identical outcomes.", "",
        "## 1. Gaps without a shift, and the cost of one wrong action", "",
        "The last column is the score of the optimal policy with the runner-up action taken at that one state.", "",
        md_table(["State", "Greedy action", "Gap", "Greedy actions tied", "Runner-up", "Score with the runner-up"], per_state), "",
        "## 2. The shifts that fixed-point Q-learning produced", "",
        "Bonuses are the shifts predicted from the mean rounding error of round-to-nearest in training "
        "(`shift_fit.md`, random ties); penalties are -LSB / (2 alpha) for truncation at alpha = 0.1. "
        "\"Score\" is that of the optimal policy of the shifted task.", "",
        md_table(["Shift", "c", "Optimal policy unchanged", "Score", "States with a wider gap", "States with a narrower gap",
                  "Gap at state 0", "Gap at state 2", "Smallest gap"], rows), "",
        "## 3. Every change of the optimal policy", "",
        f"Per-step penalty (the first row is the critical shift c* = {c_star:.5f} of `fxtd.theory.critical_shift`), "
        "scanned up to 0.12:", "",
        md_table(["Penalty", "States that change", "Optimal policy beyond it", "Score"], pen), "",
        "Per-step bonus, scanned up to 0.06:", "",
        md_table(["Bonus", "States that change", "Optimal policy beyond it", "Score"], bon), "",
        "## 4. Greedy actions of the learned tables at states 0 and 2", "",
        "From the final Q-tables of `repro_frozenlake.py` (30 seeds per cell): number of seeds per greedy action, and the "
        "mean learned margin. A positive margin at state 2 means U is preferred to L, the choice of the task with a bonus "
        "above the first row of the bonus table.", "",
        md_table(["Ties", "Value table", "Greedy action at state 0", "Greedy action at state 2",
                  "Mean Q(0,L) - best other", "Mean Q(2,U) - Q(2,L)"], learned), "",
        "The same two margins in the optimal action values of the task with a uniform shift c:", "",
        md_table(["c", "Q(0,L) - best other", "Q(2,U) - Q(2,L)"], uniform), ""])
    (RESULTS / "action_gaps.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
