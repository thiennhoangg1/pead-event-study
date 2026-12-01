"""Benchmark the market-model abnormal-return kernel on the full event set.

Compares: pure-Python loop, vectorised NumPy, C++ (1 thread), C++ (N threads).
Reports the median wall time over several runs and checks numerical agreement.

usage: python scripts/benchmark.py [--runs 7] [--loop-runs 3]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pead import abnormal  # noqa: E402
from run_study import build_events, load  # noqa: E402


def timeit(fn, runs):
    ts, out = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--loop-runs", type=int, default=3)
    args = ap.parse_args()

    _, rets, M, er, _ = load()
    ev = build_events(rets, er)
    R, Mv = np.ascontiguousarray(rets.values), np.ascontiguousarray(M.values)
    s, d = ev["sidx"].values.astype(np.int64), ev["d0"].values.astype(np.int64)
    nthreads = os.cpu_count() or 1
    print(f"R {R.shape}, events {len(s)}")

    impls = {
        "numpy": lambda: abnormal.market_model_numpy(R, Mv, s, d),
        "cpp_1thread": lambda: abnormal.market_model_cpp(R, Mv, s, d, threads=1),
        f"cpp_{nthreads}threads": lambda: abnormal.market_model_cpp(R, Mv, s, d, threads=nthreads),
        "python_loop": lambda: abnormal.market_model_loop(R, Mv, s, d),
    }
    res, outs = {}, {}
    for name, fn in impls.items():
        runs = args.loop_runs if name == "python_loop" else args.runs
        fn()  # warm-up
        med, ts, out = timeit(fn, runs)
        res[name] = {"median_s": med, "runs": [round(x, 5) for x in ts]}
        outs[name] = out
        print(f"{name:16s} median {med:.4f}s over {runs} runs")

    ref = outs["numpy"]
    agree = {}
    for name, out in outs.items():
        diffs = []
        for x, y in zip(ref, out):
            x, y = np.asarray(x, float), np.asarray(y, float)
            assert np.array_equal(np.isnan(x), np.isnan(y)), name
            m = ~np.isnan(x)
            diffs.append(float(np.max(np.abs(x[m] - y[m]))) if m.any() else 0.0)
        agree[name] = max(diffs)
    base = res["cpp_1thread"]["median_s"]
    report = {
        "machine": f"{platform.machine()} {platform.processor()} {platform.platform()}",
        "cpu_count": nthreads,
        "n_events": int(len(s)),
        "matrix_shape": list(R.shape),
        "timings": res,
        "speedup_cpp1_vs_numpy": res["numpy"]["median_s"] / base,
        "speedup_cpp1_vs_python_loop": res["python_loop"]["median_s"] / base,
        f"speedup_cpp{nthreads}_vs_numpy": res["numpy"]["median_s"] / res[f"cpp_{nthreads}threads"]["median_s"],
        f"speedup_cpp{nthreads}_vs_python_loop": res["python_loop"]["median_s"] / res[f"cpp_{nthreads}threads"]["median_s"],
        "max_abs_diff_vs_numpy": agree,
    }
    print(json.dumps(report, indent=2))
    (ROOT / "results" / "benchmark.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
