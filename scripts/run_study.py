"""End-to-end PEAD event study + backtest. Writes results/ (markdown + csv).

usage: python scripts/run_study.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pead import abnormal, backtest, data, events, stats  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
COSTS = [0, 5, 10, 20]
HOLD = 20


def load():
    u = data.universe()
    px = data.prices(u["ticker"].tolist())
    er = data.earnings(u["ticker"].tolist())
    px = px.dropna(how="all")
    rets = px.pct_change(fill_method=None).iloc[1:]
    M = rets.pop(data.MARKET)
    rets = rets.loc[:, rets.notna().sum() > 0]
    return u, rets, M, er


def build_events(rets: pd.DataFrame, er: pd.DataFrame) -> pd.DataFrame:
    col = {t: i for i, t in enumerate(rets.columns)}
    ev = er[er["ticker"].isin(col)].copy()
    ev = ev[ev["eps_act"].notna() | ev["surprise_pct"].notna()]  # realised announcements only
    ev["d0"] = events.day0_index(ev["ts_str"], rets.index)
    ev = ev[ev["d0"] >= 0]
    ev["has_sur"] = ev["surprise_pct"].notna()
    ev = ev.sort_values(["ticker", "d0", "has_sur"], ascending=[True, True, False])
    ev = events.dedupe_events(ev)
    ev["sidx"] = ev["ticker"].map(col).astype(np.int64)
    ev["date0"] = rets.index[ev["d0"].values]
    return ev.reset_index(drop=True)


def decile_table(ev: pd.DataFrame, dec_col: str) -> pd.DataFrame:
    rows = []
    for d in range(1, 11):
        g = ev[ev[dec_col] == d]
        row = {"decile": d, "n_events": len(g)}
        for a, b, h in [(1, 5, 5), (1, 20, 20)]:
            c = g[f"car_{a}_{b}"].values
            mu, t_nw, nwk = stats.weekly_nw_t(c, g["date0"], h)
            row[f"CAR[+{a},+{b}] %"] = 100 * np.nanmean(c)
            row[f"t_naive[{b}]"] = stats.naive_t(c)
            row[f"t_NW_weekly[{b}]"] = t_nw
        rows.append(row)
    # D10 - D1 spread: weekly mean difference, NW
    spread = {"decile": "D10-D1", "n_events": int(((ev[dec_col] == 10) | (ev[dec_col] == 1)).sum())}
    for a, b, h in [(1, 5, 5), (1, 20, 20)]:
        wk = ev.assign(wk=ev["date0"].dt.to_period("W"))
        m = wk[wk[dec_col].isin([1, 10])].groupby(["wk", dec_col])[f"car_{a}_{b}"].mean().unstack()
        diff = (m[10] - m[1]).dropna().sort_index()
        mu, _, t = stats.newey_west_mean(diff.values, max(1, int(np.ceil(h / 5))))
        top = ev.loc[ev[dec_col] == 10, f"car_{a}_{b}"]
        bot = ev.loc[ev[dec_col] == 1, f"car_{a}_{b}"]
        spread[f"CAR[+{a},+{b}] %"] = 100 * (np.nanmean(top) - np.nanmean(bot))
        se = np.sqrt(np.nanvar(top, ddof=1) / top.notna().sum() + np.nanvar(bot, ddof=1) / bot.notna().sum())
        spread[f"t_naive[{b}]"] = (np.nanmean(top) - np.nanmean(bot)) / se
        spread[f"t_NW_weekly[{b}]"] = t
    rows.append(spread)
    return pd.DataFrame(rows)


def backtest_table(rets, ev, dec_col, start=None, end=None):
    R = rets.values
    ok = ev[dec_col] > 0
    bt = backtest.run(R, ev.loc[ok, "sidx"].values, ev.loc[ok, "d0"].values,
                      ev.loc[ok, dec_col].values, hold=HOLD)
    idx = rets.index
    first = np.argmax(bt["active"])
    mask = np.arange(len(idx)) >= first
    if start:
        mask &= idx >= pd.Timestamp(start)
    if end:
        mask &= idx <= pd.Timestamp(end)
    rows = [backtest.perf(bt["gross"][mask], bt["turnover"][mask], bt["active"][mask], c) for c in COSTS]
    t = pd.DataFrame(rows)
    t.insert(0, "period", f"{idx[mask][0].date()}..{idx[mask][-1].date()}")
    t["avg_names_long"] = bt["n_long"][mask][bt["active"][mask]].mean()
    t["avg_names_short"] = bt["n_short"][mask][bt["active"][mask]].mean()
    # breakeven one-way cost (bp) at which mean net return is zero
    t["breakeven_bp"] = bt["gross"][mask].mean() / bt["turnover"][mask].mean() * 1e4
    return t, pd.Series(bt["gross"], index=idx), pd.Series(bt["turnover"], index=idx)


def fmt(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def main():
    u, rets, M, er = load()
    ev = build_events(rets, er)
    print(f"returns {rets.shape}, events {len(ev)}")

    a, b, n, AR = abnormal.market_model_numpy(rets.values, M.values, ev["sidx"].values, ev["d0"].values)
    ev["alpha"], ev["beta"], ev["est_nobs"] = a, b, n
    ev["ear"] = abnormal.car(AR, -1, 0)       # announcement abnormal return, days [-1, 0]
    ev["car_1_5"] = abnormal.car(AR, 1, 5)
    ev["car_1_20"] = abnormal.car(AR, 1, 20)
    ev = ev[np.isfinite(ev["beta"])].reset_index(drop=True)
    ev["sue_pct"] = ev["surprise_pct"]

    ev["dec_sur"] = events.trailing_deciles(ev["d0"].values, ev["sue_pct"].values)
    ev["dec_ear"] = events.trailing_deciles(ev["d0"].values, ev["ear"].values)

    summary = {
        "n_tickers_universe": int(len(u)),
        "n_tickers_with_prices": int(rets.shape[1]),
        "n_tickers_with_events": int(ev["ticker"].nunique()),
        "price_start": str(rets.index[0].date()),
        "price_end": str(rets.index[-1].date()),
        "n_trading_days": int(rets.shape[0]),
        "n_price_rows_nonmissing": int(rets.notna().sum().sum()),
        "n_events_with_market_model": int(len(ev)),
        "n_events_with_eps_surprise": int(ev["sue_pct"].notna().sum()),
        "n_events_with_eps_estimate": int(ev["eps_est"].notna().sum()),
        "event_date_range": f"{ev['date0'].min().date()}..{ev['date0'].max().date()}",
        "timing_after_close_or_unknown_share": float(
            (pd.to_datetime(ev["ts_str"]).dt.hour.isin([0]) | (pd.to_datetime(ev["ts_str"]).dt.hour >= 16)).mean()),
        "timing_unknown_midnight_share": float((pd.to_datetime(ev["ts_str"]).dt.strftime("%H:%M") == "00:00").mean()),
        "n_assigned_dec_sur": int((ev["dec_sur"] > 0).sum()),
        "n_assigned_dec_ear": int((ev["dec_ear"] > 0).sum()),
        "events_per_year": ev.groupby(ev["date0"].dt.year).size().to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

    md = ["# Results (generated by scripts/run_study.py)\n", "```json", json.dumps(summary, indent=2, default=str), "```\n"]
    for sig, name in [("dec_sur", "EPS surprise % (actual vs consensus)"),
                      ("dec_ear", "Announcement abnormal return AR[-1,0]")]:
        dt = decile_table(ev, sig)
        dt.to_csv(OUT / f"car_by_decile_{sig}.csv", index=False)
        md += [f"## CAR by decile — signal: {name}\n", fmt(dt), ""]
        for per in [(None, None), (None, "2015-12-31"), ("2016-01-01", None)]:
            bt, gross, to = backtest_table(rets, ev, sig, *per)
            label = bt["period"].iloc[0]
            bt.to_csv(OUT / f"backtest_{sig}_{label.replace('..', '_')}.csv", index=False)
            md += [f"### Long-short backtest D10-D1, hold +1..+{HOLD} — {name} — {label}\n", fmt(bt), ""]
            if per == (None, None):
                pd.DataFrame({"gross": gross, "turnover": to}).to_csv(OUT / f"daily_{sig}.csv")
        print("\n".join(md[-8:]))
    (OUT / "RESULTS.md").write_text("\n".join(md))
    ev.drop(columns=[]).to_parquet(ROOT / "data" / "events_processed.parquet")


if __name__ == "__main__":
    main()
