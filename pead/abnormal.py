"""Market-model abnormal returns around events.

For each event e on stock n with event day index d0 (row in the return matrix):

  estimation window  t in [d0+EST_START, d0+EST_END]   (default [-250, -30])
      r_{n,t} = alpha + beta * m_t + eps   (OLS, days where both r and m are finite)
  event window       t in [d0+WIN_START, d0+WIN_END]   (default [-1, +20])
      AR_{n,t} = r_{n,t} - alpha - beta * m_t

The estimation window ends 30 trading days before the event, so the parameters
use only information available long before the announcement.

Three interchangeable implementations with identical semantics:
  * ``market_model_loop``  - pure Python reference (slow, easy to audit)
  * ``market_model_numpy`` - vectorised NumPy over chunks of events
  * ``market_model_cpp``   - C++17 / pybind11 extension (``pead._fastar``)
"""
from __future__ import annotations

import math

import numpy as np

EST_START, EST_END = -250, -30
WIN_START, WIN_END = -1, 20
MIN_OBS = 120


def _check(R, M, sidx, d0):
    R = np.ascontiguousarray(R, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    sidx = np.ascontiguousarray(sidx, dtype=np.int64)
    d0 = np.ascontiguousarray(d0, dtype=np.int64)
    assert R.ndim == 2 and M.shape == (R.shape[0],) and sidx.shape == d0.shape
    return R, M, sidx, d0


def market_model_loop(R, M, sidx, d0, est=(EST_START, EST_END), win=(WIN_START, WIN_END),
                      min_obs=MIN_OBS):
    """Pure-Python reference implementation. Returns (alpha, beta, nobs, AR[E, W])."""
    R, M, sidx, d0 = _check(R, M, sidx, d0)
    T = R.shape[0]
    E = len(d0)
    W = win[1] - win[0] + 1
    Rl = R.T.tolist()  # per-stock python lists -> fair "pure python" baseline
    Ml = M.tolist()
    alpha = [math.nan] * E
    beta = [math.nan] * E
    nobs = [0] * E
    AR = [[math.nan] * W for _ in range(E)]
    for e in range(E):
        r = Rl[sidx[e]]
        t0 = int(d0[e])
        lo, hi = max(t0 + est[0], 0), min(t0 + est[1], T - 1)
        xs, ys = [], []
        for t in range(lo, hi + 1):
            x, y = Ml[t], r[t]
            if x == x and y == y:  # not NaN
                xs.append(x)
                ys.append(y)
        n = len(xs)
        nobs[e] = n
        if n < min_obs:
            continue
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sxy = 0.0
        for x, y in zip(xs, ys):
            dx = x - mx
            sxx += dx * dx
            sxy += dx * (y - my)
        if sxx <= 0:
            continue
        b = sxy / sxx
        a = my - b * mx
        alpha[e], beta[e] = a, b
        row = AR[e]
        for k in range(W):
            t = t0 + win[0] + k
            if 0 <= t < T:
                row[k] = r[t] - a - b * Ml[t]
    return (np.array(alpha), np.array(beta), np.array(nobs, dtype=np.int64), np.array(AR))


def market_model_numpy(R, M, sidx, d0, est=(EST_START, EST_END), win=(WIN_START, WIN_END),
                       min_obs=MIN_OBS, chunk=8192):
    """Vectorised NumPy implementation (gathers windows with fancy indexing)."""
    R, M, sidx, d0 = _check(R, M, sidx, d0)
    T = R.shape[0]
    E = len(d0)
    W = win[1] - win[0] + 1
    est_off = np.arange(est[0], est[1] + 1)
    win_off = np.arange(win[0], win[1] + 1)
    Mp = np.append(M, np.nan)          # index T -> NaN sentinel for out-of-range
    alpha = np.full(E, np.nan)
    beta = np.full(E, np.nan)
    nobs = np.zeros(E, dtype=np.int64)
    AR = np.full((E, W), np.nan)
    for s in range(0, E, chunk):
        sl = slice(s, min(s + chunk, E))
        st, dd = sidx[sl], d0[sl]
        ti = dd[:, None] + est_off[None, :]
        ti = np.where((ti >= 0) & (ti < T), ti, T)
        x = Mp[ti]
        y = np.where(ti < T, R[np.minimum(ti, T - 1), st[:, None]], np.nan)
        ok = np.isfinite(x) & np.isfinite(y)
        n = ok.sum(1)
        x = np.where(ok, x, 0.0)
        y = np.where(ok, y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx = x.sum(1) / n
            my = y.sum(1) / n
            dx = np.where(ok, x - mx[:, None], 0.0)
            dy = np.where(ok, y - my[:, None], 0.0)
            sxx = (dx * dx).sum(1)
            b = (dx * dy).sum(1) / sxx
            a = my - b * mx
        good = (n >= min_obs) & (sxx > 0)
        a = np.where(good, a, np.nan)
        b = np.where(good, b, np.nan)
        tw = dd[:, None] + win_off[None, :]
        twc = np.where((tw >= 0) & (tw < T), tw, T)
        rw = np.where(twc < T, R[np.minimum(twc, T - 1), st[:, None]], np.nan)
        AR[sl] = rw - a[:, None] - b[:, None] * Mp[twc]
        alpha[sl], beta[sl], nobs[sl] = a, b, n
    return alpha, beta, nobs, AR


def market_model_cpp(R, M, sidx, d0, est=(EST_START, EST_END), win=(WIN_START, WIN_END),
                     min_obs=MIN_OBS, threads=1):
    from pead import _fastar  # built by `pip install -e .` / CMake

    R, M, sidx, d0 = _check(R, M, sidx, d0)
    return _fastar.market_model(R, M, sidx, d0, est[0], est[1], win[0], win[1], min_obs, threads)


def car(AR, a, b, win_start=WIN_START):
    """Cumulative abnormal return over relative days [a, b] (inclusive). NaN if any AR missing."""
    i, j = a - win_start, b - win_start
    return AR[:, i : j + 1].sum(1)
