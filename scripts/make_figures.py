"""README figures, built only from the committed files in results/.

usage: python scripts/make_figures.py      -> figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
TEXT, GRID = "#191919", "#e6e6e6"
SIGNALS = [("dec_sur", "EPS surprise %"), ("dec_ear", "Announcement return AR[-1,0]")]

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRAY, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.dpi": 160,
})


def car_by_decile():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    for ax, (sig, name) in zip(axes, SIGNALS):
        t = pd.read_csv(RES / f"car_by_decile_{sig}.csv")
        d = t[t["decile"] != "D10-D1"]
        x = d["decile"].astype(int).values
        ax.bar(x, d["CAR[+1,+20] %"].values, color=BLUE, width=0.8, edgecolor="white", linewidth=1)
        ax.axhline(0, color=GRAY, lw=0.8)
        sp = t[t["decile"] == "D10-D1"].iloc[0]
        ax.set_title(f"{name}\nD10-D1 = {sp['CAR[+1,+20] %']:+.2f}% "
                     f"(t NW-weekly {sp['t_NW_weekly[20]']:.2f})", fontsize=9)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("signal decile (walk-forward breakpoints)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean CAR[+1,+20] (%)")
    fig.tight_layout()
    fig.savefig(FIG / "car_by_decile.png")
    plt.close(fig)


def equity_curves():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    for ax, (sig, name) in zip(axes, SIGNALS):
        d = pd.read_csv(RES / f"daily_{sig}.csv", parse_dates=["Date"], index_col="Date")
        # same convention as pead.backtest.perf: net = gross - turnover * bp / 1e4
        bt = sorted(RES.glob(f"backtest_{sig}_*_2026-11-27.csv"))
        full = pd.read_csv([p for p in bt if "2015" not in p.name and "2016" not in p.name][0])
        start = pd.Timestamp(full["period"].iloc[0].split("..")[0])
        d = d[d.index >= start]
        for bp, color, label in [(0, BLUE, "gross"), (5, ORANGE, "net of 5 bp one-way")]:
            eq = np.cumprod(1 + d["gross"] - d["turnover"] * bp / 1e4)
            expect = full.loc[full["cost_bp"] == bp, "total_return"].iloc[0]
            assert abs(eq.iloc[-1] - 1 - expect) < 1e-9, (sig, bp, eq.iloc[-1] - 1, expect)
            ax.plot(eq.index, eq.values, color=color, lw=1.4, label=label)
        ax.axhline(1, color=GRAY, lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"D10-D1 long-short, {name}", fontsize=9)
    axes[0].set_ylabel("growth of $1 (log scale)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "long_short_equity.png")
    plt.close(fig)


def benchmark():
    b = json.loads((RES / "benchmark.json").read_text())
    rows = [("pure-Python loop", "python_loop"), ("NumPy (vectorised)", "numpy"),
            ("C++ 1 thread", "cpp_1thread"), (f"C++ {b['cpu_count']} threads", f"cpp_{b['cpu_count']}threads")]
    labels = [r[0] for r in rows]
    t = [b["timings"][k]["median_s"] for _, k in rows]
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, t, color=BLUE, height=0.6, edgecolor="white")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    for yi, ti in zip(y, t):
        ax.text(ti * 1.15, yi, f"{ti:.3g} s", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(min(t) / 2, max(t) * 6)
    ax.set_xlabel(f"median wall time, {b['n_events']:,} event windows (log scale)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    car_by_decile()
    equity_curves()
    benchmark()
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))
