# Post-Earnings-Announcement Drift: Event Study, Backtest, and a C++ Kernel

An event study and walk-forward long-short backtest of post-earnings-announcement drift (PEAD)
on 901 current S&P 500 + S&P 400 stocks, 2005-2026, using only free data (Yahoo Finance).
The market-model abnormal-return kernel is also written in C++17 (pybind11) and benchmarked
against NumPy and pure Python.

**Headline (all numbers come from `results/`, produced by the scripts below):**
in this universe there is **no tradable PEAD after costs**. Sorting on EPS surprise gives no
drift at all: the D10-D1 CAR[+1,+20] is -0.27% (t = -1.19). Sorting on the announcement-day abnormal return gives a
+0.50% CAR[+1,+20] spread. That spread is significant with naive t-stats (t = 3.03) but not once
cross-sectional correlation is handled (t = 1.10). A placebo test puts it at p = 0.035 against
randomly re-dated events. The daily-rebalanced long-short portfolio breaks even at about 6 bp of
one-way cost, and its Sharpe ratio goes from 0.37 gross to 0.07 at 5 bp and -0.23 at 10 bp. The
effect is concentrated in 2005-2015 and weaker from 2016 on, in line with the literature on PEAD
fading in large caps.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python setup.py build_ext --inplace     # builds pead/_fastar (C++17, pybind11)
.venv/bin/python -m pead.data                     # downloads + caches to data/ (gitignored)
.venv/bin/python scripts/run_study.py             # event study + backtests -> results/RESULTS.md
.venv/bin/python scripts/benchmark.py             # Python vs NumPy vs C++ -> results/benchmark.json
.venv/bin/python scripts/placebo.py --reps 200    # placebo test (C++ workload) -> results/placebo.json
.venv/bin/python -m pytest -q                     # 16 tests
```

## Data

| item | value |
|---|---|
| Universe | 903 current S&P 500 + S&P 400 tickers (Wikipedia), 901 with Yahoo prices, 897 with usable events |
| Prices | Yahoo daily split/dividend-adjusted closes, 2005-01-04 .. 2026-11-27, 5,510 trading days, 4,289,679 non-missing stock-days |
| Market | SPY |
| Earnings | Yahoo earnings calendar: announcement timestamp (ET), EPS estimate, reported EPS, surprise % |
| Events | 66,960 de-duplicated announcements, 64,238 with a valid market model (event dates 2005-08 .. 2026-11); 63,843 have an EPS surprise |
| Timing | 46.2% after the close (>=16:00 ET); 0.07% have unknown time (00:00) |

Data cleaning: daily returns above +200% are set to missing (2 stock-days, both Yahoo
adjustment artifacts, e.g. CHRD +25,633% on 2020-11-20). Yahoo sometimes lists the same
quarter twice, so for each ticker events within 20 trading days of a kept event are dropped.

## Methodology

**Event day 0.** Day 0 is the first session whose close comes after the announcement:
before the open or during the session means the same day; at or after 16:00 ET means the next
trading day; an unknown time (00:00) is treated as after the close, the conservative choice.
`results/RESULTS.md` checks the alignment: mean |AR| is 3.9% (pre-market announcers) and 4.9%
(after-close announcers) on day 0, against 1.2-1.4% on day -1 and 1.7-1.8% on day +1.

**Abnormal returns.** Market model `r_it = a_i + b_i * r_SPY,t`. It is estimated by OLS for each
event on days [-250, -30] (at least 120 valid days), so nothing from the month before the
announcement enters. AR = r - a - b * r_SPY. CAR[+1,+5] and CAR[+1,+20] are sums of ARs and need a
complete window.

**Surprise signals.**
1. **EPS surprise %** = (reported - consensus) / |consensus|, from Yahoo (available for 99% of events).
2. **Announcement abnormal return** AR[-1,0], the standard earnings-announcement-return signal
   (Brandt et al. 2008; Chan, Jegadeesh & Lakonishok 1996). The window [-1,0] contains the reaction
   under either timing assumption.

The EPS-surprise data are good enough to use. Mean AR[-1,0] rises monotonically from -2.65%
(decile 1) to +3.43% (decile 10).

**Deciles (walk-forward).** The breakpoints for an event on day d come from events with day 0 in
[d-252, d-1] only. Same-day and future events are never used, and at least 200 prior events are
required. Sorting on breakpoints from the full sample or the same quarter would leak the
future cross-section.

**Inference: why weekly aggregation plus Newey-West.** Earnings dates cluster: hundreds of firms
report in the same weeks, share market and industry shocks, and their ARs are correlated. Event
windows from neighbouring weeks also overlap. Treating 6,000 events per decile as independent
therefore overstates t-stats, and the naive and robust columns below show by how much. The
procedure is:
(1) average the CARs of all events in a decile within each calendar week, giving one observation
per week; (2) test the mean of that weekly series with Newey-West standard errors (Bartlett
kernel), using lags = ceil(horizon / 5), which is 1 for [+1,+5] and 4 for [+1,+20]. Step 1 absorbs
same-week cross-sectional correlation and step 2 absorbs serial correlation from overlapping
windows. For the event-study means, CARs are winsorised at 0.5% in each tail.

**Backtest.** In calendar time, the long book holds every top-decile event stock and the short book
every bottom-decile one, each from day +1 through day +20. A position is entered at the close of
day 0, the first moment the signal is fully known, so the day-0 reaction is never earned (a unit
test checks this). Each book is equal-weighted and rebalanced daily. The return is the long mean
minus the short mean, with one unit of capital per side, and the portfolio is flat on days when
either book is empty. Cost = daily turnover (sum of |Δw| over both books) × cost in bp. The only
fitted quantities are the trailing breakpoints and the pre-event betas, so the backtest is
walk-forward by construction. The 2005-2015 and 2016-2026 halves are reported separately.

### Look-ahead guards

| risk | guard | test |
|---|---|---|
| After-close announcement assigned to the same day | 16:00+ and unknown times move to the next session | `test_day0_timing_rules` |
| Earning the announcement reaction | positions held on days d0+1 .. d0+20 only | `test_backtest_holding_window_starts_day_after_event`, `test_backtest_cannot_earn_day0_return` |
| Decile breakpoints using future or same-day events | trailing window strictly before d0 | `test_trailing_deciles_use_only_past` |
| Market-model parameters contaminated by the event | estimation ends at day -30 | `test_estimation_window_excludes_event_period` |

## Results

### CAR by decile: EPS-surprise signal (n ≈ 6,300-6,400 per decile)

| decile | CAR[+1,+5] % | t naive | t NW-weekly | CAR[+1,+20] % | t naive | t NW-weekly |
|---|---:|---:|---:|---:|---:|---:|
| 1 (most negative) | -0.069 | -1.04 | -0.55 | 0.291 | 2.38 | 2.02 |
| 2 | 0.059 | 1.13 | -0.17 | 0.181 | 1.92 | 1.43 |
| 3 | 0.001 | 0.03 | -0.02 | -0.079 | -0.92 | -1.38 |
| 4 | -0.002 | -0.05 | -0.10 | -0.055 | -0.69 | -0.88 |
| 5 | 0.006 | 0.13 | 0.34 | -0.042 | -0.50 | 0.26 |
| 6 | -0.081 | -1.65 | 0.07 | -0.111 | -1.28 | -0.26 |
| 7 | -0.123 | -2.52 | -1.62 | -0.230 | -2.56 | -1.76 |
| 8 | 0.039 | 0.75 | 1.51 | -0.024 | -0.25 | -0.18 |
| 9 | -0.061 | -1.09 | 0.33 | -0.343 | -3.33 | -0.67 |
| 10 (most positive) | 0.065 | 0.96 | 0.02 | 0.017 | 0.14 | -0.69 |
| **D10-D1** | **0.133** | 1.42 | 0.65 | **-0.273** | -1.60 | -1.19 |

### CAR by decile: announcement-return signal AR[-1,0] (n ≈ 6,300-6,600 per decile)

| decile | CAR[+1,+5] % | t naive | t NW-weekly | CAR[+1,+20] % | t naive | t NW-weekly |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.027 | 0.41 | -1.00 | 0.024 | 0.20 | -1.25 |
| 2 | -0.144 | -2.63 | -1.23 | -0.365 | -3.70 | -1.44 |
| 3 | -0.103 | -2.06 | 0.12 | -0.246 | -2.71 | -1.17 |
| 4 | -0.135 | -2.75 | -1.19 | -0.291 | -3.24 | 0.14 |
| 5 | -0.015 | -0.31 | 0.99 | -0.142 | -1.67 | -0.41 |
| 6 | -0.061 | -1.31 | 0.68 | -0.189 | -2.24 | 0.52 |
| 7 | 0.033 | 0.68 | 0.84 | -0.095 | -1.08 | -1.00 |
| 8 | 0.044 | 0.90 | 0.70 | 0.240 | 2.67 | 1.36 |
| 9 | 0.044 | 0.84 | -0.71 | 0.132 | 1.40 | -0.93 |
| 10 | 0.128 | 2.02 | 0.64 | 0.529 | 4.60 | 1.09 |
| **D10-D1** | **0.101** | 1.09 | 0.34 | **0.505** | 3.03 | 1.10 |

Placebo test (`scripts/placebo.py`, 200 replications): each event keeps its stock and decile but
is moved to a random date within ±500 trading days, and the ARs are recomputed. For the
AR[-1,0] signal the placebo D10-D1 CAR[+1,+20] has mean 0.18% (sd 0.17%). The real 0.50% gives a
one-sided p = 0.035, so part of the raw spread is a composition effect. For the EPS-surprise
signal, p = 0.92.

### Long-short backtest (D10 minus D1, hold days +1..+20, daily rebalance)

Annual turnover is about 111× (AR signal) and 117× (EPS signal). Each book holds about 25 names on
average, and the portfolio is active on 95-99% of days.

| signal | period | cost (bp, one-way) | ann. return | ann. vol | Sharpe | max DD |
|---|---|---:|---:|---:|---:|---:|
| AR[-1,0] | 2005-10..2026-11 | 0 | 6.8% | 18.3% | 0.37 | -45.7% |
| | | 5 | 1.3% | 18.3% | 0.07 | -63.9% |
| | | 10 | -4.3% | 18.3% | -0.23 | -83.3% |
| | | 20 | -15.3% | 18.3% | -0.84 | -97.7% |
| AR[-1,0] | 2005-10..2015-12 | 0 / 5 / 10 / 20 | 11.6 / 6.2 / 0.7 / -10.1% | 19.0% | 0.61 / 0.33 / 0.04 / -0.53 | -41.3 / -43.4 / -45.5 / -71.6% |
| AR[-1,0] | 2016-01..2026-11 | 0 / 5 / 10 / 20 | 2.3 / -3.3 / -9.0 / -20.2% | 17.6% | 0.13 / -0.19 / -0.51 / -1.15 | -45.7 / -63.9 / -79.6 / -93.5% |
| EPS surprise | 2005-10..2026-11 | 0 | -2.0% | 22.0% | -0.09 | -90.1% |
| | | 5 | -7.9% | 22.0% | -0.36 | -94.5% |
| | | 10 | -13.8% | 22.0% | -0.63 | -98.2% |
| | | 20 | -25.5% | 22.0% | -1.16 | -99.8% |
| EPS surprise | 2005-10..2015-12 | 0 / 5 / 10 / 20 | 11.2 / 5.3 / -0.5 / -12.2% | 20.8% | 0.54 / 0.26 / -0.03 / -0.59 | -39.9 / -46.4 / -57.1 / -83.0% |
| EPS surprise | 2016-01..2026-11 | 0 / 5 / 10 / 20 | -14.4 / -20.2 / -26.1 / -37.8% | 23.0% | -0.63 / -0.88 / -1.13 / -1.64 | -90.1 / -94.2 / -96.7 / -98.9% |

Break-even one-way cost (mean gross return / mean turnover): AR signal 6.2 bp for the full
period, 10.7 bp for 2005-2015, and 2.1 bp for 2016-2026. The EPS signal is negative before costs
over the full period. In 2016-2026 the EPS sort reverses: unwinsorised CAR[+1,+20] is +0.61% for
decile 1 and -0.19% for decile 10. This is not a beta artefact, because decile 10 has the higher
average pre-event beta (1.17 vs 1.05). Complete tables are in `results/RESULTS.md` and `results/*.csv`.

## C++ kernel (Part 2)

`cpp/fastar.cpp` loops over events. For each one it gathers the estimation window from the
row-major (T × N) return matrix into a contiguous buffer, runs a two-pass OLS, and writes the
22-day AR path. It releases the GIL and can split events across `std::thread`s. It is built
with `setup.py` (`Pybind11Extension`, `-O3`, C++17). The tests check that the C++ and pure-Python
loops match the NumPy reference (rtol 1e-9, identical NaN pattern) and that the multithreaded
output is bit-identical to the single-threaded output.

**Where the time goes.** On a single study pass the kernel is not the bottleneck. NumPy computes
all ARs in about 0.13 s, and cProfile puts the trailing-decile loop (~1.0 s) and the backtest
(~0.5 s) ahead of it. The kernel dominates when it is rerun many times, as in the placebo test
(200 full passes).

Measured on an Apple M5 (10 cores), 66,960 events × (221 estimation + 22 event days), 5,510 × 901 matrix:

| implementation | median time (s) | runs |
|---|---:|---:|
| pure-Python loop | 1.264 | 3 |
| NumPy (vectorised, chunked) | 0.134 | 7 |
| C++ 1 thread | 0.0245 | 7 |
| C++ 10 threads | 0.0052 | 7 |

Speedups: C++ (1 thread) is **5.4×** faster than NumPy and 52× faster than pure Python. C++ with
10 threads is **26×** faster than NumPy and 244× faster than pure Python. The largest absolute
difference from NumPy is 7.5e-15. On the 200-replication placebo workload (12.8M event windows)
NumPy took 44.6 s and C++ with 10 threads took 1.8 s, a 24.8× speedup. An earlier identical run
measured 17.2×, so expect some run-to-run variance.

## Limitations

- **Survivorship bias.** The universe is today's S&P 500/400 membership applied back to 2005.
  Firms that were delisted, acquired, or dropped from the index are missing, and firms are
  included before they were large. This biases the levels of returns and can bias the drift in
  either direction. A clean test needs point-in-time constituents (CRSP/Compustat).
- **Mid and large caps only.** PEAD is known to be strongest in small, illiquid, low-coverage
  stocks, which are excluded here. The null result describes liquid stocks.
- **Yahoo data quality.** Consensus estimates are Yahoo's, not I/B/E/S, and are not guaranteed to
  be point in time; historical timestamps may have been revised. The timing diagnostic and the
  monotone reaction-by-surprise pattern suggest the data are broadly right, but this has not been
  audited event by event.
- **Simple execution model.** Trades happen at the close with linear costs, no borrow cost or
  short constraints, and no market impact. Turnover ignores intraday weight drift. The long-short
  is dollar-neutral but not beta- or sector-neutral, so its ~18-22% volatility includes residual
  factor exposure.
- **Market model vs SPY only.** There are no size, value, or momentum adjustments. The placebo
  test shows a +0.18% composition effect in the AR-signal spread.
- **Multiple comparisons.** Two signals, two horizons, and three periods were examined. Read the
  one p = 0.035 result accordingly.
