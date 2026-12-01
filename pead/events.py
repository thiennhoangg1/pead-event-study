"""Event construction: announcement timing -> event day 0, decile assignment.

Look-ahead rules (see README "Look-ahead guards"):

* Day 0 is the first trading session whose CLOSE is after the announcement:
    - time >= 16:00 ET (after close)          -> next trading day after the date
    - 00:00 ET (time-of-day unknown)          -> next trading day after the date
      (conservative: treated as after-close)
    - otherwise (pre-market or intraday)      -> the date itself if it is a trading
                                                 day, else the next trading day
* The announcement-window signal uses relative days [-1, 0], which contains the
  price reaction under either timing assumption.
* The signal is fully known at the close of day 0; positions are entered at that
  close, so the first return earned is day +1.
* Decile breakpoints for an event dated d0 use ONLY events with day 0 strictly
  before d0 (trailing window), never the same day or the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def day0_index(ts_str: pd.Series, trading_days: pd.DatetimeIndex) -> np.ndarray:
    """Map 'YYYY-MM-DD HH:MM' (US/Eastern wall clock) to the row index of event day 0.

    Returns -1 when day 0 would fall beyond the last trading day.
    """
    ts = pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M")
    date = ts.dt.normalize()
    minutes = ts.dt.hour * 60 + ts.dt.minute
    after_close = (minutes >= 16 * 60) | (minutes == 0)
    td = trading_days.values
    # first trading day >= date  (side='left') or > date (side='right')
    left = np.searchsorted(td, date.values, side="left")
    right = np.searchsorted(td, date.values, side="right")
    idx = np.where(after_close.values, right, left)
    idx = np.where(idx >= len(td), -1, idx)
    return idx.astype(np.int64)


def trailing_deciles(day0: np.ndarray, value: np.ndarray, lookback: int = 252,
                     min_hist: int = 200, q: int = 10) -> np.ndarray:
    """Assign each event to a quantile using breakpoints from PRIOR events only.

    day0     : integer trading-day index of each event
    value    : signal (NaN allowed -> decile 0 = unassigned)
    lookback : breakpoints use events with day0 in [d - lookback, d - 1]
    min_hist : need at least this many prior events, else unassigned (0)

    Returns int array in {0 (unassigned), 1..q}.
    """
    day0 = np.asarray(day0)
    value = np.asarray(value, dtype=float)
    out = np.zeros(len(day0), dtype=np.int64)
    ok = np.isfinite(value)
    order = np.argsort(day0[ok], kind="stable")
    d_sorted = day0[ok][order]
    v_sorted = value[ok][order]
    probs = np.arange(1, q) / q
    for d in np.unique(day0[ok]):
        lo = np.searchsorted(d_sorted, d - lookback, side="left")
        hi = np.searchsorted(d_sorted, d, side="left")  # strictly before d
        if hi - lo < min_hist:
            continue
        bp = np.quantile(v_sorted[lo:hi], probs)
        sel = ok & (day0 == d)
        out[sel] = np.searchsorted(bp, value[sel], side="right") + 1
    return out


def dedupe_events(ev: pd.DataFrame, min_gap: int = 20) -> pd.DataFrame:
    """Yahoo occasionally lists the same quarter twice. Keep the first event per
    ticker and drop any later event within `min_gap` trading days of a kept one."""
    ev = ev.sort_values(["ticker", "d0"]).reset_index(drop=True)
    keep = np.ones(len(ev), dtype=bool)
    last_t, last_d = None, -10**9
    for i, (t, d) in enumerate(zip(ev["ticker"].values, ev["d0"].values)):
        if t == last_t and d - last_d < min_gap:
            keep[i] = False
            continue
        last_t, last_d = t, d
    return ev[keep].reset_index(drop=True)
