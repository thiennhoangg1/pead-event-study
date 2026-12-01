# Post-Earnings-Announcement Drift: Event Study, Backtest, and a C++ Kernel

This repo runs an event study and a walk-forward long-short backtest of post-earnings-announcement
drift (PEAD). The universe is 901 current S&P 500 and S&P 400 stocks, 2005-2026, using only free
data from Yahoo Finance. In this universe there is **no tradable PEAD after costs**. Sorting on
EPS surprise gives no drift: the D10-D1 CAR[+1,+20] is -0.27% (Newey-West weekly t = -1.19).
Sorting on the announcement-day abnormal return gives a +0.50% spread. That spread looks
significant with naive t-stats (t = 3.03) but not once cross-sectional correlation is handled
(t = 1.10). Against randomly re-dated placebo events, p = 0.035. The daily-rebalanced long-short
portfolio breaks even at about 6 bp of one-way cost. Its Sharpe ratio falls from 0.37 gross to
0.07 at 5 bp and -0.23 at 10 bp. The market-model abnormal-return kernel is also written in
C++17 (pybind11). It is 5.4x faster than vectorised NumPy on one thread and 26x faster on 10
threads.

Every number in this README is read from the files in [`results/`](results/), which the scripts
below produce.

## Key results

**CAR[+1,+20] by signal decile** (walk-forward breakpoints, CARs winsorised at 0.5% per tail):

![CAR by decile](figures/car_by_decile.png)

| signal | D10-D1 CAR[+1,+5] | t naive / NW-weekly | D10-D1 CAR[+1,+20] | t naive / NW-weekly | placebo p (one-sided, 200 reps) |
|---|---:|---:|---:|---:|---:|
| EPS surprise % | +0.133% | 1.41 / 0.65 | -0.273% | -1.60 / -1.19 | 0.92 |
| Announcement return AR[-1,0] | +0.101% | 1.09 / 0.34 | +0.505% | 3.03 / 1.10 | 0.035 |

**Long-short D10-D1, held days +1..+20, daily rebalance.** Each cell lists the values at 0 / 5 / 10 / 20 bp one-way cost.

![Long-short equity curves](figures/long_short_equity.png)

| signal | period | ann. return | ann. vol | Sharpe | max drawdown | break-even (bp) | turnover / yr |
|---|---|---:|---:|---:|---:|---:|---:|
| AR[-1,0] | 2005-10..2026-11 | 6.8 / 1.3 / -4.3 / -15.3% | 18.3% | 0.37 / 0.07 / -0.23 / -0.84 | -45.7 / -63.9 / -83.3 / -97.7% | 6.2 | 111x |
| AR[-1,0] | 2005-10..2015-12 | 11.6 / 6.2 / 0.7 / -10.1% | 19.0% | 0.61 / 0.33 / 0.04 / -0.53 | -41.3 / -43.4 / -45.5 / -71.6% | 10.7 | 109x |
| AR[-1,0] | 2016-01..2026-11 | 2.3 / -3.3 / -9.0 / -20.2% | 17.6% | 0.13 / -0.19 / -0.51 / -1.15 | -45.7 / -63.9 / -79.6 / -93.5% | 2.1 | 113x |
| EPS surprise | 2005-10..2026-11 | -2.0 / -7.9 / -13.8 / -25.5% | 22.0% | -0.09 / -0.36 / -0.63 / -1.16 | -90.1 / -94.5 / -98.2 / -99.8% | n/a (negative gross) | 117x |
| EPS surprise | 2005-10..2015-12 | 11.2 / 5.3 / -0.5 / -12.2% | 20.8% | 0.54 / 0.26 / -0.03 / -0.59 | -39.9 / -46.4 / -57.1 / -83.0% | 9.5 | 117x |
| EPS surprise | 2016-01..2026-11 | -14.4 / -20.2 / -26.1 / -37.8% | 23.0% | -0.62 / -0.88 / -1.13 / -1.64 | -90.1 / -94.2 / -96.7 / -98.9% | n/a (negative gross) | 117x |

The effect is concentrated in 2005-2015 and is weaker from 2016 on, in line with the literature
on PEAD fading in large caps. In 2016-2026 the EPS sort reverses: unwinsorised CAR[+1,+20] is
+0.61% for decile 1 and -0.19% for decile 10. This is not a beta artefact. Decile 10 has the
higher average pre-event beta (1.17 vs 1.05; `results/summary.json`). Each book holds about 25
names on average, and the full-period portfolio is active on 95-99% of days.

**C++ kernel.** 66,960 event windows (221 estimation days + 22 event days each) on a 5,510 x 901
return matrix. These are medians from `results/benchmark.json`, measured on an Apple M5 laptop
with 10 cores:

![Kernel benchmark](figures/benchmark.png)

| implementation | median time (s) | runs | speedup vs NumPy |
|---|---:|---:|---:|
| pure-Python loop | 1.264 | 3 | 0.11x |
| NumPy (vectorised, chunked) | 0.134 | 7 | 1x |
| C++ 1 thread | 0.0245 | 7 | 5.4x |
| C++ 10 threads | 0.0052 | 7 | 25.8x |

The largest absolute difference from NumPy is 7.5e-15. On the 200-replication placebo workload
(200 x 64,238 event windows), NumPy took 44.6 s and C++ with 10 threads took 1.8 s, a 24.8x
speedup (`results/placebo.json`). Timings vary from run to run.

Full tables, including both CAR-by-decile tables with t-stats, the timing diagnostic, and the
reaction-by-surprise diagnostic, are in [`results/RESULTS.md`](results/RESULTS.md) and
`results/*.csv`.

## Data

| item | value |
|---|---|
| Universe | 903 current S&P 500 + S&P 400 tickers (Wikipedia); 901 have Yahoo prices and 897 have usable events |
| Prices | Yahoo daily split/dividend-adjusted closes, 2005-01-04 .. 2026-11-27: 5,510 trading days and 4,289,679 non-missing stock-days |
| Market | SPY |
| Earnings | Yahoo earnings calendar: announcement timestamp (ET), EPS estimate, reported EPS, surprise % |
| Events | 66,960 de-duplicated announcements, of which 64,238 have a valid market model (event dates 2005-08 .. 2026-11) and 63,843 have an EPS surprise |
| Timing | 46.2% after the close (>= 16:00 ET) or unknown; 0.07% have unknown time (00:00) |

No data is committed. `make data` downloads everything into `data/`, which is gitignored, and
later runs read from that cache offline. Cleaning: daily returns above +200% are set to missing.
This affects 2 stock-days, both Yahoo adjustment artefacts. Yahoo sometimes lists the same quarter
twice, so for each ticker any event within 20 trading days of a kept event is dropped.

## Methodology

**Event day 0.** Day 0 is the first session whose close comes after the announcement. An
announcement before the open or during the session falls on the same day. One at or after 16:00
ET moves to the next trading day. An unknown time (00:00) is treated as after the close, which is
the conservative choice. `results/RESULTS.md` checks the alignment. Mean |AR| on day 0 is 3.9% for
pre-market announcers and 4.9% for after-close announcers, against 1.2-1.4% on day -1 and
1.7-1.8% on day +1.

**Abnormal returns.** The market model is `r_it = a_i + b_i * r_SPY,t`, estimated by OLS for each
event on days [-250, -30] with at least 120 valid days. Because estimation stops at day -30,
nothing from the month before the announcement enters. AR = r - a - b * r_SPY. CAR[+1,+5] and
CAR[+1,+20] are sums of ARs and require a complete window.

**Surprise signals.**
1. **EPS surprise %** = (reported - consensus) / |consensus|, from Yahoo.
2. **Announcement abnormal return** AR[-1,0], the standard earnings-announcement-return signal
   (Chan, Jegadeesh & Lakonishok 1996; Brandt et al. 2008). The [-1,0] window contains the
   reaction under either timing assumption.

As a check on the surprise data, mean AR[-1,0] rises monotonically from -2.65% in EPS-surprise
decile 1 to +3.43% in decile 10.

**Deciles (walk-forward).** Breakpoints for an event on day d come only from events with day 0 in
[d-252, d-1], and at least 200 prior events are required. Same-day and future events are never
used.

**Inference: weekly aggregation plus Newey-West.** Earnings dates cluster: hundreds of firms report
in the same weeks and share market and industry shocks, and neighbouring event windows overlap. So
6,000 events per decile are not independent. The test works in two steps. (1) Average the CARs of
all events in a decile within each calendar week, giving one observation per week. (2) Test the
mean of that weekly series with Newey-West standard errors (Bartlett kernel, lags =
ceil(horizon / 5)). Both naive and robust t-stats are reported so the gap is visible.

**Placebo test** (`scripts/placebo.py`). Each event keeps its stock and decile but is moved to a
random date within ±500 trading days, and the ARs are recomputed. This is repeated 200 times. For
the AR[-1,0] signal the placebo spread has mean 0.18% (sd 0.17%), so part of the raw 0.50% spread
is a composition effect.

**Backtest.** The backtest runs in calendar time. The long book holds every top-decile event stock
and the short book every bottom-decile one, each from day +1 through day +20. A position is
entered at the close of day 0, so the day-0 reaction is never earned. Each book is equal-weighted
and rebalanced daily. The return is the long mean minus the short mean, with one unit of capital
per side. Cost = daily turnover (sum of |Δw| over both books) × cost in bp. The only fitted
quantities are the trailing breakpoints and the pre-event betas, so the backtest is walk-forward
by construction.

| look-ahead risk | guard | test |
|---|---|---|
| After-close announcement assigned to the same day | 16:00+ and unknown times move to the next session | `test_day0_timing_rules` |
| Earning the announcement reaction | positions held on days d0+1 .. d0+20 only | `test_backtest_holding_window_starts_day_after_event`, `test_backtest_cannot_earn_day0_return` |
| Decile breakpoints using future or same-day events | trailing window strictly before d0 | `test_trailing_deciles_use_only_past` |
| Market-model parameters contaminated by the event | estimation ends at day -30 | `test_estimation_window_excludes_event_period` |

**C++ kernel** (`cpp/fastar.cpp`). The kernel loops over events. For each event it gathers the
estimation window from the row-major (T × N) return matrix into a contiguous buffer, runs a
two-pass OLS, and writes the 22-day AR path. It releases the GIL and can split events across
`std::thread`s. On a single study pass the kernel is not the bottleneck, because NumPy computes
all ARs in 0.13 s. It matters when the kernel is rerun many times, as in the placebo test.

## Reproduce

Requirements: Python 3.11, a C++17 compiler (Apple clang from the Xcode Command Line Tools, or
g++ >= 7 on Linux), and network access for the first data download.

```bash
git clone https://github.com/thiennhoangg1/pead-event-study.git && cd pead-event-study
make venv        # python3.11 -m venv .venv && pip install -r requirements.txt
make all         # build -> data -> study -> benchmark -> placebo -> figures -> test
```

The individual steps:

| step | command | output | time on Apple M5 laptop |
|---|---|---|---|
| Build C++ extension | `make build` (`python setup.py build_ext --inplace`) | `pead/_fastar*.so` | ~2 s |
| Download data | `make data` (`python -m pead.data`) | `data/*.parquet`, `data/universe.csv` | network-bound; dominated by ~900 Yahoo earnings-calendar requests (not benchmarked) |
| Event study + backtests | `make study` | `results/RESULTS.md`, `results/*.csv`, `results/summary.json` | ~2.5 s |
| Kernel benchmark | `make benchmark` | `results/benchmark.json` | ~10 s |
| Placebo test (200 reps) | `make placebo` | `results/placebo.json` | under 1 min (runs the NumPy and C++ kernels 200 times each) |
| Figures | `make figures` | `figures/*.png` | a few seconds |
| Tests | `make test` | | < 1 s |

Yahoo data are revised over time, so a fresh download will not reproduce `results/` exactly. The
committed results come from data downloaded on 2026-12-01 (prices through 2026-11-27).

### Building the C++ extension

`setup.py` builds `pead._fastar` with pybind11's `Pybind11Extension` (`-O3`, `cxx_std=17`):

```bash
.venv/bin/pip install "pybind11>=3.1,<4" setuptools   # already in requirements.txt
.venv/bin/python setup.py build_ext --inplace           # writes pead/_fastar.cpython-311-*.so
.venv/bin/python -c "import pead._fastar; print('ok')"
```

If the extension is missing, the C++ parity test is skipped and everything else runs on NumPy.
The C++ path is used only by `scripts/benchmark.py` and `scripts/placebo.py`.

## Repository layout

```
pead/
  data.py          download + cache (Wikipedia universe, Yahoo prices and earnings)
  events.py        day-0 timing rules, de-duplication, walk-forward deciles
  abnormal.py      market model: pure-Python, NumPy, and C++ wrappers; CAR helpers
  backtest.py      calendar-time long-short with turnover-based costs
  stats.py         naive t, Newey-West, weekly-aggregated NW t
cpp/fastar.cpp     C++17 / pybind11 kernel (multithreaded, GIL released)
scripts/
  run_study.py     event study + backtests -> results/
  benchmark.py     Python vs NumPy vs C++ timings -> results/benchmark.json
  placebo.py       pseudo-event test -> results/placebo.json
  make_figures.py  README figures from results/ -> figures/
tests/test_core.py
results/           committed outputs (small CSV / JSON / Markdown)
figures/           committed PNGs used in this README
Makefile, setup.py, requirements.txt
```

## Tests

```bash
make test        # or: .venv/bin/python -m pytest -q
```

There are 16 tests, all on synthetic data, so no download is needed. They cover:

- recovery of known market-model parameters, the AR definition, and the estimation window ending
  at day -30
- C++ and pure-Python loops matching NumPy (rtol 1e-9, identical NaN pattern), with multithreaded
  output bit-identical to single-threaded
- day-0 timing rules and walk-forward deciles that use only past events
- backtest holding windows and costs
- Newey-West standard errors
- de-duplication of events

GitHub Actions (`.github/workflows/tests.yml`) builds the extension and runs the suite on Ubuntu
with Python 3.11 on every push.

## Limitations

- **Survivorship bias.** The universe is today's S&P 500/400 membership applied back to 2005. Firms
  that were delisted, acquired, or dropped from the index are missing, and current members are
  included before they were large. This biases return levels and can bias the drift in either
  direction. A clean test needs point-in-time constituents (e.g. CRSP/Compustat).
- **Yahoo estimates are not point in time.** Consensus EPS is Yahoo's, not I/B/E/S, and may have
  been revised after the fact, and historical timestamps may have been corrected. The timing
  diagnostic and the monotone reaction-by-surprise pattern suggest the data are broadly right, but
  they have not been audited event by event.
- **Market model only.** Abnormal returns are measured against SPY. There are no size, value,
  momentum, or industry adjustments. The placebo test shows a +0.18% composition effect in the
  AR-signal spread that a richer benchmark might absorb.
- **Multiple comparisons.** Two signals, two horizons, three periods, and four cost levels were
  examined. The single p = 0.035 placebo result is not corrected for this and should be read
  accordingly.
- **Mid and large caps only.** PEAD is known to be strongest in small, illiquid, low-coverage
  stocks, which are excluded here.
- **Simple execution model.** Trades happen at the close with linear costs. There is no borrow
  cost, no short constraint, and no market impact. The long-short is dollar-neutral but not beta-
  or sector-neutral, so its 18-23% volatility includes residual factor exposure.

## License

MIT, see [LICENSE](LICENSE). The data come from Yahoo Finance and Wikipedia under their own terms.
They are downloaded by the scripts and not redistributed here.
