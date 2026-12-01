import numpy as np
import pandas as pd
import pytest

from pead import abnormal, backtest, events, stats


def synthetic(T=600, N=8, seed=0, nan_frac=0.02):
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0004, 0.01, T)
    alpha = rng.normal(0, 0.0005, N)
    beta = rng.uniform(0.5, 1.5, N)
    R = alpha + np.outer(M, beta) + rng.normal(0, 0.015, (T, N))
    R[rng.random((T, N)) < nan_frac] = np.nan
    return R, M, alpha, beta


# ---------------------------------------------------------------- abnormal returns
def test_market_model_recovers_known_parameters():
    rng = np.random.default_rng(1)
    T = 400
    M = rng.normal(0, 0.01, T)
    R = (0.001 + 1.3 * M)[:, None]  # noiseless -> exact recovery
    a, b, n, AR = abnormal.market_model_numpy(R, M, np.array([0]), np.array([300]))
    assert a[0] == pytest.approx(0.001, abs=1e-12)
    assert b[0] == pytest.approx(1.3, abs=1e-10)
    assert n[0] == 221
    assert np.allclose(AR[0], 0.0, atol=1e-12)


def test_abnormal_return_definition():
    R, M, *_ = synthetic()
    sidx, d0 = np.array([3]), np.array([400])
    a, b, _, AR = abnormal.market_model_numpy(R, M, sidx, d0)
    t = 400 + np.arange(-1, 21)
    expected = R[t, 3] - a[0] - b[0] * M[t]
    np.testing.assert_allclose(AR[0], expected, equal_nan=True)


def test_estimation_window_excludes_event_period():
    """Changing returns from day -29 onward must not change alpha/beta."""
    R, M, *_ = synthetic(nan_frac=0)
    a1, b1, *_ = abnormal.market_model_numpy(R, M, np.array([2]), np.array([400]))
    R2 = R.copy()
    R2[400 - 29 :, 2] += 0.5
    a2, b2, *_ = abnormal.market_model_numpy(R2, M, np.array([2]), np.array([400]))
    assert a1[0] == a2[0] and b1[0] == b2[0]


def test_min_obs_and_out_of_range():
    R, M, *_ = synthetic()
    # d0=50 -> only ~20 estimation days available -> NaN params
    a, b, n, AR = abnormal.market_model_numpy(R, M, np.array([0, 1]), np.array([50, 595]))
    assert np.isnan(a[0]) and np.all(np.isnan(AR[0]))
    # d0=595 -> window runs past T: last days NaN, early days finite
    assert np.isfinite(AR[1, 0]) and np.isnan(AR[1, -1])


def test_car():
    AR = np.arange(22, dtype=float)[None, :]  # day -1 -> 0, day 0 -> 1, day 1 -> 2 ...
    assert abnormal.car(AR, 1, 5)[0] == sum(range(2, 7))
    assert abnormal.car(AR, -1, 0)[0] == 1


@pytest.mark.parametrize("impl", ["loop", "cpp"])
def test_implementations_match_numpy(impl):
    R, M, *_ = synthetic(T=800, N=20, seed=3, nan_frac=0.05)
    rng = np.random.default_rng(4)
    E = 300
    sidx = rng.integers(0, 20, E)
    d0 = rng.integers(0, 800, E)
    ref = abnormal.market_model_numpy(R, M, sidx, d0)
    if impl == "cpp":
        pytest.importorskip("pead._fastar")
        out = abnormal.market_model_cpp(R, M, sidx, d0)
        out_mt = abnormal.market_model_cpp(R, M, sidx, d0, threads=4)
        for x, y in zip(out, out_mt):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    else:
        out = abnormal.market_model_loop(R, M, sidx, d0)
    for x, y in zip(ref, out):
        np.testing.assert_allclose(np.asarray(y), x, rtol=1e-9, atol=1e-13, equal_nan=True)


# ---------------------------------------------------------------- event timing
def test_day0_timing_rules():
    td = pd.DatetimeIndex(pd.to_datetime(
        ["2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12", "2024-01-16"]))
    ts = pd.Series([
        "2024-01-09 07:00",  # pre-market  -> same day (1)
        "2024-01-09 16:00",  # after close -> next day (2)
        "2024-01-09 00:00",  # unknown     -> next day (2), conservative
        "2024-01-09 12:30",  # intraday    -> same day (1)
        "2024-01-13 08:00",  # Saturday    -> next trading day (5)
        "2024-01-12 16:05",  # Fri after close, Mon holiday -> Tue (5)
        "2024-01-16 17:00",  # beyond data -> -1
    ])
    assert events.day0_index(ts, td).tolist() == [1, 2, 2, 1, 5, 5, -1]


def test_trailing_deciles_use_only_past():
    rng = np.random.default_rng(0)
    d0 = np.repeat(np.arange(100), 30)
    v = rng.normal(size=len(d0))
    dec = events.trailing_deciles(d0, v, lookback=50, min_hist=200)
    # first days have no history -> unassigned
    assert (dec[d0 < 7] == 0).all()
    assert set(np.unique(dec[d0 >= 10])) == set(range(1, 11))
    # perturbing today's / future values must not change today's assignment
    v2 = v.copy()
    v2[d0 >= 60] = v2[d0 >= 60] * 100 + 50
    dec2 = events.trailing_deciles(d0, v2, lookback=50, min_hist=200)
    assert (dec[d0 < 60] == dec2[d0 < 60]).all()


def test_decile_boundaries():
    d0 = np.array([0] * 1000 + [1, 1, 1])
    v = np.concatenate([np.arange(1000, dtype=float), [-1.0, 500.0, 5000.0]])
    dec = events.trailing_deciles(d0, v, lookback=10, min_hist=100)
    assert (dec[:1000] == 0).all()
    assert dec[1000:].tolist() == [1, 6, 10]


# ---------------------------------------------------------------- backtest look-ahead
def test_backtest_holding_window_starts_day_after_event():
    T, N = 30, 2
    w = backtest.book_weights(T, N, np.array([0]), np.array([10]), hold=5)
    held = np.nonzero(w[:, 0])[0].tolist()
    assert held == [11, 12, 13, 14, 15]


def test_backtest_cannot_earn_day0_return():
    """A huge return on day 0 (the announcement reaction) must not reach P&L."""
    T, N = 40, 2
    R = np.zeros((T, N))
    R[10, 0] = 0.50   # stock 0 jumps on its event day
    R[10, 1] = -0.50  # stock 1 crashes on its event day
    out = backtest.run(R, np.array([0, 1]), np.array([10, 10]), np.array([10, 1]), hold=5)
    assert out["gross"].sum() == 0.0
    R[11, 0] = 0.02   # day +1 drift is earned
    out = backtest.run(R, np.array([0, 1]), np.array([10, 10]), np.array([10, 1]), hold=5)
    assert out["gross"].sum() == pytest.approx(0.02)


def test_backtest_costs_and_turnover():
    T, N = 40, 2
    R = np.full((T, N), 0.001)
    out = backtest.run(R, np.array([0, 1]), np.array([10, 10]), np.array([10, 1]), hold=5)
    # enter both books (turnover 2) then exit both (turnover 2)
    assert out["turnover"].sum() == pytest.approx(4.0)
    p0 = backtest.perf(out["gross"], out["turnover"], out["active"], 0)
    p10 = backtest.perf(out["gross"], out["turnover"], out["active"], 10)
    assert p0["ann_return"] - p10["ann_return"] == pytest.approx(4 * 10 / 1e4 / T * 252)


# ---------------------------------------------------------------- stats
def test_newey_west_zero_lag_equals_iid():
    x = np.random.default_rng(0).normal(0.1, 1, 500)
    mu, se, t = stats.newey_west_mean(x, 0)
    assert se == pytest.approx(x.std(ddof=0) / np.sqrt(len(x)))


def test_newey_west_inflates_se_for_autocorrelated_series():
    rng = np.random.default_rng(0)
    e = rng.normal(size=2000)
    x = np.convolve(e, np.ones(5), mode="valid")  # MA(4) -> positive autocorrelation
    _, se0, _ = stats.newey_west_mean(x, 0)
    _, se4, _ = stats.newey_west_mean(x, 4)
    assert se4 > 1.5 * se0


def test_dedupe_keeps_first_event_per_quarter():
    ev = pd.DataFrame({"ticker": ["A", "A", "A", "B"], "d0": [100, 103, 170, 101]})
    out = events.dedupe_events(ev)
    assert list(zip(out["ticker"], out["d0"])) == [("A", 100), ("A", 170), ("B", 101)]
