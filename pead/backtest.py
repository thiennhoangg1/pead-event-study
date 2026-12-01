"""Calendar-time long-short PEAD backtest.

On each trading day t the long book holds every stock whose most recent event is
in the top decile and satisfies d0 <= t-1 and t <= d0 + hold, i.e. it is held for
relative days +1..+hold (entered at the close of day 0, when the signal is first
fully known). The short book is the same for the bottom decile. Each book is
equal-weighted and rebalanced daily; the strategy return is
    r_t = mean(long returns) - mean(short returns)
(one unit of capital per side, dollar neutral). If either book is empty the
strategy is flat that day.

Costs: turnover_t = sum_i |w_{i,t} - w_{i,t-1}| over both books (target
weights; intra-day drift ignored), and cost_t = turnover_t * bps / 1e4.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def book_weights(T: int, N: int, sidx: np.ndarray, d0: np.ndarray, hold: int) -> np.ndarray:
    """(T x N) equal weights for one side. Membership on day t requires d0 < t <= d0+hold."""
    member = np.zeros((T, N), dtype=np.int32)
    for s, d in zip(sidx, d0):
        a, b = d + 1, min(d + hold, T - 1)
        if a <= b:
            member[a : b + 1, s] += 1
    member = (member > 0).astype(float)
    cnt = member.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(cnt > 0, member / cnt, 0.0)
    return w


def run(R: np.ndarray, sidx: np.ndarray, d0: np.ndarray, decile: np.ndarray, hold: int = 20,
        top: int = 10, bottom: int = 1) -> dict:
    T, N = R.shape
    wl = book_weights(T, N, sidx[decile == top], d0[decile == top], hold)
    ws = book_weights(T, N, sidx[decile == bottom], d0[decile == bottom], hold)
    active = (wl.sum(1) > 0) & (ws.sum(1) > 0)
    wl[~active] = 0.0
    ws[~active] = 0.0
    Rz = np.nan_to_num(R, nan=0.0)  # missing return on a held day treated as 0
    gross = (wl * Rz).sum(1) - (ws * Rz).sum(1)
    dw_l = np.abs(np.diff(wl, axis=0, prepend=0.0)).sum(1)
    dw_s = np.abs(np.diff(ws, axis=0, prepend=0.0)).sum(1)
    turnover = dw_l + dw_s
    return {"gross": gross, "turnover": turnover, "active": active,
            "n_long": (wl > 0).sum(1), "n_short": (ws > 0).sum(1)}


def perf(ret: np.ndarray, turnover: np.ndarray, active: np.ndarray, bps: float) -> dict:
    net = ret - turnover * bps / 1e4
    ann_ret = net.mean() * 252
    ann_vol = net.std(ddof=1) * math.sqrt(252)
    eq = np.cumprod(1 + net)
    dd = eq / np.maximum.accumulate(eq) - 1
    return {
        "cost_bp": bps,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else float("nan"),
        "max_drawdown": dd.min(),
        "total_return": eq[-1] - 1,
        "ann_turnover": turnover.mean() * 252,
        "pct_days_active": active.mean(),
    }
