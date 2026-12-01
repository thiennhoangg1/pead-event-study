"""Placebo (pseudo-event) test for the D10-D1 CAR spread — the workload where the
C++ kernel actually matters.

For each replication, every real event keeps its stock and its decile label but is
moved to a uniformly random trading day for that stock (shifted by an offset drawn
in [-500, +500] days, kept in range). The market-model ARs are recomputed for all
~64k pseudo-events, and the D10-D1 mean CAR[+1,+20] spread is recorded. The share
of placebo spreads at least as large as the real one gives an empirical p-value
that controls for any composition effect (e.g. high-beta or small names clustering
in one decile) that a mis-specified market model would turn into fake "drift".

Each replication = one full pass of the AR kernel, so B replications run the
kernel B times; both NumPy and C++ are timed on the identical workload.

usage: python scripts/placebo.py [--reps 200] [--signal dec_ear]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pead import abnormal  # noqa: E402
from run_study import WINSOR, load  # noqa: E402


def spread(car, dec):
    c = pd.Series(car)
    c = c.clip(*c.quantile([WINSOR, 1 - WINSOR]))
    return np.nanmean(c[dec == 10]) - np.nanmean(c[dec == 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    _, rets, M, _, _ = load()
    ev = pd.read_parquet(ROOT / "data" / "events_processed.parquet")
    R, Mv = np.ascontiguousarray(rets.values), np.ascontiguousarray(M.values)
    T = R.shape[0]
    nthreads = os.cpu_count() or 1
    report = {"reps": args.reps, "n_events": int(len(ev)), "threads": nthreads, "signals": {}}

    rng = np.random.default_rng(args.seed)
    sidx = ev["sidx"].values.astype(np.int64)
    d0_real = ev["d0"].values.astype(np.int64)
    draws = [np.clip(d0_real + rng.integers(-500, 501, len(ev)), 260, T - 21).astype(np.int64)
             for _ in range(args.reps)]

    def run(kernel):
        out = []
        t0 = time.perf_counter()
        for d in draws:
            *_, AR = kernel(d)
            out.append(abnormal.car(AR, 1, 20))
        return out, time.perf_counter() - t0

    cars_cpp, t_cpp = run(lambda d: abnormal.market_model_cpp(R, Mv, sidx, d, threads=nthreads))
    cars_np, t_np = run(lambda d: abnormal.market_model_numpy(R, Mv, sidx, d))
    maxdiff = max(float(np.nanmax(np.abs(a - b))) for a, b in zip(cars_cpp, cars_np))
    report["timing_s"] = {"numpy": t_np, f"cpp_{nthreads}threads": t_cpp, "speedup": t_np / t_cpp,
                          "max_abs_diff_car": maxdiff}

    for sig in ["dec_ear", "dec_sur"]:
        dec = ev[sig].values
        real = spread(ev["car_1_20"].values, dec)
        null = np.array([spread(c, dec) for c in cars_cpp])
        report["signals"][sig] = {
            "real_spread_pct": 100 * real,
            "placebo_mean_pct": 100 * null.mean(),
            "placebo_sd_pct": 100 * null.std(ddof=1),
            "placebo_p5_p95_pct": [100 * np.percentile(null, 5), 100 * np.percentile(null, 95)],
            "p_value_one_sided": float((1 + (null >= real).sum()) / (1 + len(null))),
        }
    print(json.dumps(report, indent=2))
    (ROOT / "results" / "placebo.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
