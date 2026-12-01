"""Inference for CARs that is robust to cross-sectional correlation.

Earnings announcements cluster in calendar time (most firms report in the same
few weeks each quarter), so events on nearby dates share market/industry shocks
and their ARs are positively correlated. Treating 50k events as independent
overstates t-stats badly.

Approach ("calendar aggregation + Newey-West"):
  1. average CARs of all events (in a group, e.g. a decile) whose day 0 falls in
     the same calendar week -> one observation per week;
  2. t-test the mean of that weekly series with Newey-West (HAC) standard errors,
     lags = ceil(horizon_days / 5) to cover overlap between adjacent weeks'
     event windows (a +20-day CAR spans ~4 weeks).
Step 1 absorbs within-week cross-sectional correlation; step 2 absorbs serial
correlation from overlapping windows. Naive (iid) t-stats are reported alongside
for comparison.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def newey_west_mean(x: np.ndarray, lags: int) -> tuple[float, float, float]:
    """Mean, HAC std error, t-stat of a 1-D series (Bartlett kernel)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    mu = x.mean()
    u = x - mu
    s = u @ u / n
    for L in range(1, min(lags, n - 1) + 1):
        w = 1.0 - L / (lags + 1.0)
        s += 2.0 * w * (u[L:] @ u[:-L]) / n
    se = math.sqrt(max(s, 0.0) / n)
    return mu, se, (mu / se if se > 0 else float("nan"))


def naive_t(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))


def weekly_nw_t(car: np.ndarray, dates: pd.Series, horizon: int) -> tuple[float, float, int]:
    """Weekly-aggregated CAR mean and Newey-West t-stat. Returns (mean, t, n_weeks)."""
    df = pd.DataFrame({"car": car, "wk": pd.to_datetime(dates).dt.to_period("W")})
    df = df[np.isfinite(df["car"])]
    wk = df.groupby("wk")["car"].mean().sort_index()
    lags = max(1, math.ceil(horizon / 5))
    mu, _, t = newey_west_mean(wk.values, lags)
    return mu, t, len(wk)
