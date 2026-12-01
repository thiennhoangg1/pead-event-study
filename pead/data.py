"""Data download + caching.

Everything raw is cached under data/ (gitignored) so the analysis is reproducible
offline after the first run.

Sources (all free):
  * Universe: current S&P 500 + S&P 400 constituents scraped from Wikipedia
    (=> survivorship bias, see README).
  * Prices: Yahoo Finance daily adjusted closes via yfinance.
  * Earnings: Yahoo Finance earnings calendar via yfinance
    (announcement timestamp, EPS estimate, reported EPS, surprise %).
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

WIKI = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
}
START = "2005-01-01"
END = "2026-11-30"
MARKET = "SPY"


def universe(indices=("sp500", "sp400")) -> pd.DataFrame:
    path = DATA / "universe.csv"
    if path.exists():
        return pd.read_csv(path)
    frames = []
    for name in indices:
        html = requests.get(WIKI[name], headers={"User-Agent": "Mozilla/5.0 research"}, timeout=30).text
        t = pd.read_html(io.StringIO(html))[0]
        t = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
        t["index"] = name
        frames.append(t[["ticker", "name", "sector", "index"]])
    u = pd.concat(frames).drop_duplicates("ticker")
    u["ticker"] = u["ticker"].str.replace(".", "-", regex=False)
    u.to_csv(path, index=False)
    return u


def prices(tickers: list[str]) -> pd.DataFrame:
    """Wide frame of dividend/split-adjusted closes (dates x tickers)."""
    path = DATA / "prices.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import yfinance as yf

    allt = sorted(set(tickers) | {MARKET})
    chunks = []
    for i in range(0, len(allt), 100):
        df = yf.download(allt[i : i + 100], start=START, end=END, auto_adjust=True,
                         progress=False, threads=True)["Close"]
        chunks.append(df)
        time.sleep(1)
    px = pd.concat(chunks, axis=1)
    px = px.loc[:, ~px.columns.duplicated()].sort_index()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px.to_parquet(path)
    return px


def _earnings_one(tk: str) -> pd.DataFrame | None:
    import yfinance as yf

    for attempt in range(3):
        try:
            d = yf.Ticker(tk).get_earnings_dates(limit=100)
            if d is None or d.empty:
                return None
            d = d.reset_index()
            d.columns = ["ts", "eps_est", "eps_act", "surprise_pct"]
            d["ticker"] = tk
            return d
        except Exception:
            time.sleep(2 + 3 * attempt)
    return None


def earnings(tickers: list[str], workers: int = 4) -> pd.DataFrame:
    """Long frame of earnings announcements with timezone-aware timestamps."""
    path = DATA / "earnings.parquet"
    if path.exists():
        return pd.read_parquet(path)
    out, failed = [], []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_earnings_one, t): t for t in tickers}
        for n, f in enumerate(as_completed(futs)):
            r = f.result()
            (out.append(r) if r is not None else failed.append(futs[f]))
            if n % 100 == 0:
                print(f"earnings {n}/{len(tickers)}", flush=True)
    e = pd.concat(out, ignore_index=True)
    # keep wall-clock time in US/Eastern so before/after-market timing is unambiguous
    e["ts"] = pd.to_datetime(e["ts"], utc=True).dt.tz_convert("America/New_York")
    e["ts_str"] = e["ts"].dt.strftime("%Y-%m-%d %H:%M")
    e = e.drop(columns="ts")
    e.to_parquet(path)
    (DATA / "earnings_failed.txt").write_text("\n".join(failed))
    return e


if __name__ == "__main__":
    u = universe()
    print("universe", len(u))
    px = prices(u["ticker"].tolist())
    print("prices", px.shape)
    e = earnings(u["ticker"].tolist())
    print("earnings", e.shape)
