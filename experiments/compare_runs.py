"""Compare two result CSV files cell by cell (cross-reproduction check).

    python experiments/compare_runs.py results/repro_randomwalk_runs.csv other/repro_randomwalk_runs.csv

Integer and text columns must be identical; floating-point columns must agree to a relative
tolerance (default 1e-9; different BLAS builds can change the last digits of the exact DP).
Exits with status 1 if anything differs.
"""
import argparse
import csv
import math
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-12)
    args = ap.parse_args()
    ra, rb = list(csv.DictReader(open(args.a))), list(csv.DictReader(open(args.b)))
    if len(ra) != len(rb) or (ra and ra[0].keys() != rb[0].keys()):
        print(f"different shape: {len(ra)} rows vs {len(rb)} rows, or different columns")
        sys.exit(1)
    bad, worst = 0, 0.0
    for i, (x, y) in enumerate(zip(ra, rb)):
        for k in x:
            if x[k] == y[k]:
                continue
            try:
                fx, fy = float(x[k]), float(y[k])
            except ValueError:
                fx = fy = None
            if fx is None or "." not in x[k] + y[k] and "e" not in (x[k] + y[k]).lower():
                bad += 1
                print(f"row {i + 2}, {k}: {x[k]!r} != {y[k]!r}")
                continue
            diff = abs(fx - fy)
            worst = max(worst, diff)
            if not math.isclose(fx, fy, rel_tol=args.rtol, abs_tol=args.atol):
                bad += 1
                print(f"row {i + 2}, {k}: {fx!r} vs {fy!r}")
    print(f"{len(ra)} rows compared, {bad} differences, largest float difference {worst:.3g}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
