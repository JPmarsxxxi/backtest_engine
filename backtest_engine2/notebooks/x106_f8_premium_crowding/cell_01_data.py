# Cell 1 — Setup + data load (stage 1; skill skills/01-data.md)
# Decisions: D5 re-stamp to bar END | D6 P&L window 2022-01 -> TRAIN end | D7 rank AND trade the 7 FTMO coins
#            D8 new_source bars -> NaN, no forward-fill | TRAIN only (guard bound 2023-03-19)
import os, sys, hashlib, importlib
import numpy as np
import pandas as pd

ENG = r"C:\Users\User\backtest_engine\backtest_engine2"
EDA = r"C:\Users\User\eda-routine"
NB = ENG + r"\notebooks\x106_f8_premium_crowding"
D = EDA + r"\data\crypto_panel_validated_2026-10-05"
os.chdir(NB)                                   # cellplot writes ./plots
for p in (ENG, EDA):
    if p not in sys.path:
        sys.path.insert(0, p)
import eda_guard as G
from backtest.data import DataPanel, FieldSpec
from cellplot import cellplot, PAL, GRAY, DIV, setup; setup()

COINS = ["BTC", "ETH", "XRP", "LTC", "ADA", "DOGE", "DOT"]          # D7: the FTMO-mid coins
BAR = pd.Timedelta(hours=1)
PNL_START = pd.Timestamp("2022-01-01 01:00")                        # first bar END of 2022 (UTC, tz-naive)
PNL_END = pd.Timestamp("2023-03-20 00:00")                          # bar END of the last TRAIN bar (open 2023-03-19 23:00)

# ---- 0. the frozen spec: f004 must be byte-identical to what eda froze ----------------------------------------
SHA = {"features/f004.py": "cef9dc81ac9f27659a7eb532d1ac5236fd481a24a724d1374ce91df31097e41d",
       "features/_wide.py": "72d994062e76c3f1c23049245cc5d1f8e5a83e253733c2e1eb0ca2934e50e25c"}
for rel, want in SHA.items():
    got = hashlib.sha256(open(os.path.join(EDA, rel), "rb").read()).hexdigest()
    assert got == want, f"{rel} sha256 {got} != frozen {want}"
print("spec sha256: f004.py and _wide.py match the frozen F8 spec")


def decl(inst, venue, cols):
    return dict(instrument=inst, venue=venue, time_col="t", columns=cols)


def hourly(d):
    d = d.copy()
    d["t"] = pd.to_datetime(d["t"], utc=True).dt.tz_localize(None)   # UTC, tz-naive
    return d.set_index("t").sort_index()


# ---- 1. load through the guard (TRAIN bound), stamps are bar OPEN ---------------------------------------------
P, NS, QV, SRC, CL, PR = {}, {}, {}, {}, {}, {}
for c in COINS:
    d = hourly(G.load(f"{D}/primary/validated_{c}USD.parquet", NB, "cell_01",
        declare=decl(f"{c}USD validated hourly price", "Binance spot last-trade close (<=2021) + FTMO CFD hourly mid (2022+)",
                     {"price": "other",          # mixed kind by row: see `source`; P&L window uses ftmo_mid rows only
                      "source": "other", "new_source": "other", "binance_quote_vol": "volume", "ftmo_spread_bp": "other"}),
        use=["price", "source", "new_source", "binance_quote_vol"]))
    P[c], NS[c], QV[c], SRC[c] = d["price"], d["new_source"].astype(bool), d["binance_quote_vol"], d["source"]
    s = hourly(G.load(f"{D}/spot/binance_{c}USD.parquet", NB, "cell_01",
        declare=decl(f"{c}USDT Binance spot hourly", "Binance spot", {"close": "trade_print"}), use=["close"]))
    CL[c] = s["close"]
    q = hourly(G.load(f"{D}/perp/perp_premium_{c}USD.parquet", NB, "cell_01",
        declare=decl(f"{c} USDT perpetual premium index", "Binance USD-M futures", {"close": "indicative"}), use=["close"]))
    PR[c] = q["close"]

# ---- 2. f004 exactly as eda computes it: long frame (t = bar open, coin, close, prem_close), 7-coin cross-section
parts = [pd.DataFrame({"t": CL[c].index, "coin": c, "close": CL[c].values,
                       "prem_close": PR[c].reindex(CL[c].index).values}) for c in COINS]
L = pd.concat(parts, ignore_index=True).dropna(subset=["close"]).reset_index(drop=True)
f004 = importlib.import_module("features.f004")
X_open = f004.compute(L).unstack("coin")[COINS]           # indexed by bar OPEN; value knowable at bar END

# ---- 3. D5: re-stamp every series to bar END (open + 1h) ---------------------------------------------------------
grid = pd.date_range(PNL_START, PNL_END, freq="h")         # full hourly grid, bar-END stamps
def to_end(series_dict):
    return pd.DataFrame({c: s.set_axis(s.index + BAR) for c, s in series_dict.items()}).reindex(grid)[COINS]

prices = to_end(P)
newsrc = to_end(NS).fillna(False).astype(bool)
volume = to_end(QV)
source = to_end(SRC)
feat = X_open.set_axis(X_open.index + BAR).reindex(grid)[COINS]

# ---- 4. D8: no return across a source switch/gap -> price NaN on new_source bars (no forward-fill anywhere) ------
n_masked = int(newsrc.sum().sum())
prices = prices.mask(newsrc)

panel = DataPanel(prices=prices, volume=volume, features={"f004": feat},
                  specs={"prices": FieldSpec(missing="drop"), "volume": FieldSpec(missing="drop"),
                         "f004": FieldSpec(missing="drop")})

# ---- 5. what we built -----------------------------------------------------------------------------------------
print(f"\npanel: {prices.shape[0]:,} hourly bars x {prices.shape[1]} coins | {grid[0]} -> {grid[-1]} (bar-END, UTC)")
print(f"fields: {panel.available_fields()}")
print(f"new_source bars set to NaN (D8): {n_masked}")

tab = pd.DataFrame({
    "price ok": prices.notna().sum(),
    "price NaN": prices.isna().sum(),
    "ftmo_mid %": (source == "ftmo_mid").sum() / source.notna().sum() * 100,
    "f004 ok": feat.notna().sum(),
    "both ok": (prices.notna() & feat.notna()).sum(),
    "median $vol (Binance, k)": (volume.median() / 1e3).round(0),
})
print("\nper coin, in the P&L window:")
print(tab.round(1).to_string())

k = feat.notna().sum(axis=1)
print(f"\nhours by # coins with an f004 value: " + ", ".join(f"{n}: {int((k == n).sum()):,}" for n in range(8)))
print(f"hours tradable (>= 6 coins with price AND f004): {int(((prices.notna() & feat.notna()).sum(axis=1) >= 6).sum()):,} of {len(grid):,}")

# alignment proof (D5): one BTC row, open stamp vs end stamp
t_open = pd.Timestamp("2022-06-01 12:00")
print(f"\nalignment check, BTC: raw row stamped OPEN {t_open} has price {P['BTC'].loc[t_open]:.2f}; "
      f"panel row stamped END {t_open + BAR} has {prices.loc[t_open + BAR, 'BTC']:.2f} (must be equal)")
assert P["BTC"].loc[t_open] == prices.loc[t_open + BAR, "BTC"]
assert feat.index.equals(prices.index)

# ---- 6. plot: tradable coverage by coin x month ---------------------------------------------------------------
import plotly.graph_objects as go
ok = (prices.notna() & feat.notna()).astype(float)
cov = ok.groupby(ok.index.to_period("M")).mean().T * 100
fig = go.Figure(go.Heatmap(z=cov.values, x=[str(m) for m in cov.columns], y=cov.index,
                           colorscale=[[0, "#f0efec"], [1, PAL[0]]], zmin=0, zmax=100,
                           colorbar=dict(title="% hours")))
fig.update_layout(title=f"Tradable hours (price AND f004 present) by coin and month; "
                        f"{int(((prices.notna() & feat.notna()).sum(axis=1) >= 6).sum()):,} hours with >= 6 coins",
                  yaxis=dict(autorange="reversed"))
cellplot(fig, 1, "coverage")
