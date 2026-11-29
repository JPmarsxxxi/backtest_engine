# =================================================================================================
# x048 CELL 1 — DATA LOAD + EXISTENCE/QUALITY CHECK (EDA sub-claim C1)
#
# Hypothesis under test (arc #048): a change in BTC's price relative to its rolling VWAP predicts
# continuation in the same direction over the next few hours, because VWAP-tracking execution algos
# (TWAP/POV) create serially correlated order flow that takes hours-to-days to fully absorb.
#
# C1: the 5m perp panel has continuous, non-degenerate volume coverage adequate to build VWAPs up to
# a week long without artifacts. Decision rule pre-committed in chat: supported if missing-bar% < 1%
# and zero-volume-bar% < 0.5% in every era; inconclusive 1-5%; refuted if either > 5% in any era.
#
# WHAT THE PRICE COLUMN IS (PROTOCOL section 6 data-hygiene rule): Binance BTCUSDT PERPETUAL futures,
# 5-minute klines, `close` = last TRADE PRINT of the bar (not a quote/mid). Knowable at bar close.
# `volume` = base-asset volume traded in the bar (real trade volume, not quote-driven) -> VWAP built
# from trade prints x trade volume is a real transacted VWAP, not a quote artifact.
#
# DATA: data/binance_btcusdtperp_5m.parquet, 2020-01-01 -> 2023-03-19 (discovery sample; later data
# — ftmo_btcusd_1m_clockfixed.parquet, 2025-08 to 2026-08, real bid/ask — reserved untouched as a
# possible later-in-time holdout, NOT loaded here).

import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")

import pandas as pd
import numpy as np
from cellplot import cellplot, PAL, GRAY, setup
setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data\binance_btcusdtperp_5m.parquet"

df = pd.read_parquet(DATA)
df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
df = df.set_index("dt").sort_index()

print("shape:", df.shape)
print("range:", df.index.min(), "->", df.index.max())
print("columns:", list(df.columns))

# expected 5m grid over the observed range
full_grid = pd.date_range(df.index.min(), df.index.max(), freq="5min", tz="UTC")
missing_bars = full_grid.difference(df.index)
missing_pct_overall = 100 * len(missing_bars) / len(full_grid)

zero_vol = (df["volume"] <= 0)
nan_close = df["close"].isna()
nonpos_close = (df["close"] <= 0)

print(f"\nOVERALL: missing bars {len(missing_bars)}/{len(full_grid)} = {missing_pct_overall:.4f}%")
print(f"OVERALL: zero-volume bars {zero_vol.sum()}/{len(df)} = {100*zero_vol.mean():.4f}%")
print(f"OVERALL: NaN close {nan_close.sum()}, non-positive close {nonpos_close.sum()}")

# era split (never pool first)
era_bounds = [("2020", "2020-01-01", "2020-12-31"),
              ("2021", "2021-01-01", "2021-12-31"),
              ("2022", "2022-01-01", "2022-12-31"),
              ("2023-Q1", "2023-01-01", "2023-03-19")]

rows = []
for name, start, end in era_bounds:
    seg = df.loc[start:end]
    grid_seg = pd.date_range(seg.index.min(), seg.index.max(), freq="5min", tz="UTC") if len(seg) else pd.DatetimeIndex([])
    miss = grid_seg.difference(seg.index)
    miss_pct = 100 * len(miss) / len(grid_seg) if len(grid_seg) else np.nan
    zv_pct = 100 * (seg["volume"] <= 0).mean() if len(seg) else np.nan
    rows.append({"era": name, "n_bars": len(seg), "missing_pct": miss_pct, "zero_vol_pct": zv_pct})

era_df = pd.DataFrame(rows)
print("\nBY ERA:\n", era_df.to_string(index=False))

verdict = "supported"
for _, r in era_df.iterrows():
    if r["missing_pct"] > 5 or r["zero_vol_pct"] > 5:
        verdict = "refuted"
    elif (1 <= r["missing_pct"] <= 5 or 0.5 <= r["zero_vol_pct"] <= 5) and verdict != "refuted":
        verdict = "inconclusive"
print(f"\nC1 VERDICT: {verdict}")

# plot: daily bar-count coverage (should sit flat at 288 bars/day if clean) + daily zero-volume share
daily = df.resample("1D").agg(n_bars=("close", "size"), zero_vol_bars=("volume", lambda x: (x <= 0).sum()))
daily["zero_vol_pct"] = 100 * daily["zero_vol_bars"] / daily["n_bars"]

import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                     subplot_titles=("Bars per day (expected 288)", "Zero-volume bars per day, %"))
x_daily = daily.index.to_pydatetime()
fig.add_trace(go.Scatter(x=x_daily, y=daily["n_bars"], mode="lines", name="bars/day",
                          line=dict(color=PAL[0], width=1)), row=1, col=1)
fig.add_hline(y=288, line_dash="dash", line_color=GRAY, row=1, col=1)
fig.add_trace(go.Scatter(x=x_daily, y=daily["zero_vol_pct"], mode="lines", name="zero-vol %",
                          line=dict(color=PAL[7], width=1)), row=2, col=1)
fig.update_layout(title_text=f"x048 C1 — coverage check: BTCUSDT-perp 5m, {df.index.min().date()} to {df.index.max().date()}",
                   height=560, showlegend=False)
cellplot(fig, 1, "coverage_check")
