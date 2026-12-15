"""Estimate a small trading MDP from daily prices (the task of experiment E5).

Every trading day is one step.  The market state is known at the close: the trend (the 5-day
log return divided by its 20-day volatility: down, flat or up) and the volatility regime (the
20-day volatility against its median over the previous 250 days: low or high), six market states
in all.  The agent is flat or long, so there are 12 states, and it chooses its position for the
next day.  The reward is the next day's log return if long, minus a proportional cost when the
position changes.  The market moves on its own: the next market state and the next return are
drawn from their empirical joint distribution given the current market state, with the returns
grouped into 20 quantile bins and each bin represented by its mean.

The price files are daily CSVs with the columns date and close (adjusted closes downloaded with
yfinance for the team's trading prototype); they are not redistributed with the repository.
What is stored is the estimated model, fxtd/data/trading_mdp.json, which is all the experiments use.

    python experiments/build_trading_mdp.py --data-dir path/to/csv/folder
"""
import argparse
import csv
import json
import pathlib

import numpy as np

from _util import ROOT

TREND_Z, N_BINS, WARMUP = 0.5, 20, 270


def market_states(close):
    """Causal market state per day (-1 where undefined) and the next-day log return."""
    r1 = np.diff(np.log(close), prepend=np.nan)
    n = len(close)
    m = np.full(n, -1)
    vol = np.full(n, np.nan)
    for t in range(20, n):
        vol[t] = r1[t - 19: t + 1].std()
    for t in range(WARMUP, n):
        med = np.median(vol[t - 250: t])
        z = np.log(close[t] / close[t - 5]) / (vol[t] * np.sqrt(5.0))
        trend = 0 if z < -TREND_Z else (2 if z > TREND_Z else 1)
        m[t] = 3 * int(vol[t] > med) + trend
    nxt = np.append(r1[1:], np.nan)
    return m, nxt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "fxtd" / "data" / "trading_mdp.json"))
    args = ap.parse_args()
    files = sorted(pathlib.Path(args.data_dir).glob("*.csv"))
    cur, nxt_m, ret, first, last = [], [], [], None, None
    tickers = []
    for f in files:
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        dates = [r["date"][:10] for r in rows]
        close = np.array([float(r["close"]) for r in rows])
        m, r = market_states(close)
        ok = (m[:-1] >= 0) & (m[1:] >= 0)
        cur.append(m[:-1][ok]); nxt_m.append(m[1:][ok]); ret.append(r[:-1][ok])
        tickers.append(f.stem)
        first = min(first or dates[WARMUP], dates[WARMUP]); last = max(last or dates[-1], dates[-1])
    cur, nxt_m, ret = np.concatenate(cur), np.concatenate(nxt_m), np.concatenate(ret)
    prob = np.zeros((6, 6 * N_BINS)); rew = np.zeros((6, 6 * N_BINS)); stats = []
    for m in range(6):
        sel = cur == m
        r = ret[sel]
        edges = np.quantile(r, np.linspace(0, 1, N_BINS + 1)[1:-1])
        b = np.searchsorted(edges, r, side="right")
        for m2 in range(6):
            for k in range(N_BINS):
                cell = (nxt_m[sel] == m2) & (b == k)
                if cell.any():
                    prob[m, m2 * N_BINS + k] = cell.mean()
                    rew[m, m2 * N_BINS + k] = r[cell].mean()
        stats.append(dict(market_state=m, volatility="high" if m >= 3 else "low", trend=("down", "flat", "up")[m % 3],
                          days=int(sel.sum()), mean_return=float(r.mean()), std_return=float(r.std())))
    model = dict(description="Trading MDP estimated from daily adjusted closes; see experiments/build_trading_mdp.py",
                 tickers=tickers, first_day=first, last_day=last, transitions=int(len(cur)), trend_z=TREND_Z, return_bins=N_BINS,
                 market_states=stats, prob=prob.tolist(), reward=rew.tolist())
    pathlib.Path(args.out).write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"{len(tickers)} tickers, {len(cur)} transitions, {first} to {last}")
    for s in stats:
        print(f"  m={s['market_state']} vol {s['volatility']:4s} trend {s['trend']:4s}: {s['days']:6d} days, mean return {s['mean_return']*1e4:+6.2f} bp, std {s['std_return']*100:.2f}%")
    print("check: sum of probabilities per market state:", np.round(prob.sum(1), 12))
    print("model mean return per state:", np.round((prob * rew).sum(1) * 1e4, 2), "bp")


if __name__ == "__main__":
    main()
