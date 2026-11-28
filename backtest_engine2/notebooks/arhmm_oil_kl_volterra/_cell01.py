# Cell 1 — Setup + 3-leg data load
# Stage 1 • skill: skills/01-data.md
# Spec: arhmm-oil-spread-ou-optimal-exit (merged a-1701-00875 x a-2309-00875)
# Independent re-implementation. Data reused from notebooks/arhmm_oil_faithful/ by user decision
# so that any divergence vs that run is attributable to strategy logic, not to the data.

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from backtest.data import DataPanel, FieldSpec          # noqa: E402
from cellplot import cellplot, PAL, GRAY, setup         # noqa: E402
from data_hygiene import roll_effective_spread          # noqa: E402

setup()

SPEC = json.loads(
    Path(r"C:\Users\User\paper-alphas-auto\merged\a-1701-00875__a-2309-00875\spec.json")
    .read_text(encoding="utf-8")
)
P = SPEC["parameters"]
T_B = pd.Timestamp("2022-07-01")          # spec.filters[2] train/test split
HALF_BPS = {"BZ=F": P["c_brent_bps"], "CL=F": P["c_wti_bps"],
            "SHANGHAI_CRUDE_FUTURES": P["c_shanghai_bps"]}

# ---------------------------------------------------------------- data
prices = pd.read_parquet("prices.parquet")
volume = pd.read_parquet("volume.parquet")
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)
prices = prices.sort_index()
volume = volume.reindex(index=prices.index, columns=prices.columns)

ASSETS = list(prices.columns)
assert ASSETS == SPEC["trading_universe"], (ASSETS, SPEC["trading_universe"])

# PRICE FLOOR. CL=F settled at -37.63 on 2020-04-20 (a REAL print: WTI is physically settled and
# Cushing storage filled up). The engine marks positions to market with price RATIOS
# (skills/05-engine-single-path.md 3), and -37.63/18.27 = -2.06 turns a long into a short, then
# 10.01/-37.63 flips it back — equity goes to -4.2M and every downstream number is nonsense.
# Flooring at a small POSITIVE value makes the arithmetic well-defined.
# What this costs us, stated plainly: a long WTI holder lost 55.90/bbl = 306% of the 18.27 at
# risk. The floor caps that leg's loss at 100%, so it FLATTERS the strategy on that bar.
# It also changes S_t on that bar (the +26 spike disappears), which moves the training fit.
PRICE_FLOOR = 0.01
_floored = (prices < PRICE_FLOOR)
N_FLOORED = int(_floored.sum().sum())
FLOORED_AT = {c: [str(d.date()) for d in prices.index[_floored[c]]] for c in ASSETS
              if _floored[c].any()}
prices = prices.clip(lower=PRICE_FLOOR)

# Volume is in FUTURES CONTRACTS; MarketImpact/LiquidityCap compute adv_notional = volume x price
# treating volume as SHARES (skills/04-costs.md 5.1). All three contracts are 1,000 bbl
# (NYMEX CL, ICE BZ, INE SC), so convert to barrels or ADV is understated 1000x and the
# liquidity cap throttles nearly every trade for no real reason.
CONTRACT_BBL = 1000.0
volume = volume * CONTRACT_BBL

# ---------------------------------------------------------------- panel
panel = DataPanel(
    prices,
    volume=volume,
    specs={"prices": FieldSpec(lag=0, missing="drop"),
           "volume": FieldSpec(lag=0, missing="drop")},
    check_outliers=True,
)

# ---------------------------------------------------------------- diagnostics
n_train = int((prices.index < T_B).sum())
n_oos = int((prices.index >= T_B).sum())
gaps = prices.index.to_series().diff().dt.days.dropna().astype(int)
delta_1_frac = float((gaps == 1).mean())

print(f"bars {len(panel.dates)}   assets {len(panel.assets_all)}   "
      f"{panel.dates[0].date()} -> {panel.dates[-1].date()}")
print(f"NaN frac  prices {prices.isna().mean().mean():.3%}   volume {volume.isna().mean().mean():.3%}")
_adv = (volume.median() * prices.median())
print("ADV notional (volume x price, as the engine computes it): "
      + "  ".join(f"{a} ${_adv[a] / 1e9:,.2f}B" for a in ASSETS))
print(f"train (< {T_B.date()}) {n_train} bars | OOS {n_oos} bars")
print(f"calendar-day step: Delta==1 on {delta_1_frac:.1%} of steps; "
      f"gap counts {dict(gaps.value_counts().sort_index())}")

# What each column IS, and when it was knowable (PROTOCOL 6 disclosure)
print("\ncolumn semantics (all TRADE PRINTS - settlement/close, not quotes; no bid/ask file exists):")
for a in ASSETS:
    when = {"BZ=F": "ICE Brent settle ~19:30 GMT",
            "CL=F": "NYMEX WTI settle ~19:30 GMT",
            "SHANGHAI_CRUDE_FUTURES": "INE SC close ~07:00 GMT (CNY, x CNY=X -> USD)"}[a]
    print(f"  {a:24s} {when}")

# Roll (1984) embedded half-spread vs the spec's assumed per-leg half-spread
print("\nRoll(1984) embedded half-spread vs spec assumption:")
roll_rows = []
for a in ASSETS:
    r = roll_effective_spread(prices[a])
    roll_rows.append({"asset": a, "roll_half_bp": r, "spec_half_bp": HALF_BPS[a]})
    shown = "nan (no bounce detectable)" if np.isnan(r) else f"{r:8.2f} bp"
    print(f"  {a:24s} roll {shown:28s} spec {HALF_BPS[a]:6.2f} bp")

# Negative-price / outlier disclosure
print(f"\nprice floor at {PRICE_FLOOR}: {N_FLOORED} bar(s) clipped {FLOORED_AT}")
print("  the true CL=F print was -37.63 (real settlement). Ratio mark-to-market is undefined")
print("  across a sign change, so the floor is required; it caps that leg's loss at -100%")
print("  where the true loss was -306%, i.e. it FLATTERS the strategy on that bar.")
neg = (prices <= 0).sum()
print(f"non-positive price bars after floor: {dict(neg[neg > 0]) if neg.sum() else 'none'}")
rets_raw = prices.pct_change()
print("ann vol (raw)      ", {a: round(float(rets_raw[a].std() * np.sqrt(252)), 3) for a in ASSETS})
mask_apr20 = ~rets_raw.index.to_period("M").isin([pd.Period("2020-04")])
print("ann vol (ex 2020-04)", {a: round(float(rets_raw[a][mask_apr20].std() * np.sqrt(252)), 3) for a in ASSETS})

out = panel.outlier_report(mad_threshold=10.0)   # source: backtest/data/panel.py:166
print(f"\noutlier_report rows above MAD 10: {len(out)}")
print(out.head(5).to_string(index=False) if len(out) else "  none")

# ---------------------------------------------------------------- metadata
meta = {
    "spec": SPEC["name"],
    "implementation": "independent re-implementation (blind to notebooks/arhmm_oil_faithful/faithful_strategy.py)",
    "universe_planned": SPEC["trading_universe"],
    "universe_loaded": ASSETS,
    "data_provenance": "copied from notebooks/arhmm_oil_faithful/{prices,volume}.parquet (user decision: "
                       "isolate logic differences from data differences)",
    "scope_deviation": [
        "BZ=F / CL=F: yfinance front-month continuous. Spec sanctions this mapping "
        "(trading_universe_note) but it is NOT Datastream LLCC.01 / NCLC.01 nearest-month roll.",
        "SHANGHAI_CRUDE_FUTURES: akshare SC0 (INE dominant-contract continuous, CNY) x CNY=X. "
        "Correct exchange/contract/currency; roll rule is DOMINANT-contract, spec's SICC.01 is "
        "NEAREST-MONTH. Spec names no substitute ticker, so this proxy is undeclared by the spec.",
        "Join rule: inner join SHFE n ICE n NYMEX, no ffill. Not stated in spec; inferred.",
    ],
    "open_issues_deferred": {
        "tz_offset": "INE closes ~12h before ICE/NYMEX settle. A signal on S_t cannot be executed "
                     "on the SC leg until t+1. Deferred to the engine cell (stage 4).",
        "delta_ne_1": f"Remark 2.1 map uses daily Delta=1, but only {delta_1_frac:.1%} of steps are "
                      f"1 calendar day; {int((gaps > 3).sum())} steps exceed 3 days "
                      f"(Chinese New Year / Golden Week). Spec says 'daily Delta'; using Delta=1 literally.",
        "negative_wti": f"RESOLVED by price floor {PRICE_FLOOR}. CL=F settled -37.63 on 2020-04-20 "
                        "(a real print). The engine marks to market with price RATIOS, which are "
                        "undefined across a sign change: unfloored, CPCV equity went to -4.2M USD. "
                        "The floor caps that leg's loss at -100% where the true loss was -306%, so "
                        "it FLATTERS the strategy on that bar; it also removes the +26 S_t spike "
                        "and therefore shifts the training fit. Both are accepted, not hidden.",
        "liquidity_units": f"RESOLVED: volume converted contracts -> barrels (x{CONTRACT_BBL:.0f}). "
                           "All three contracts are 1,000 bbl. Without this the engine's "
                           "adv_notional = volume x price understates ADV 1000x and LiquidityCap "
                           "throttles nearly every trade.",
    },
    "costs_half_bps": HALF_BPS,
    "t_B": str(T_B.date()),
    "n_obs": int(len(prices)),
    "n_train": n_train,
    "n_oos": n_oos,
    "start_date": str(prices.index[0].date()),
    "end_date": str(prices.index[-1].date()),
    "delta_1_frac": delta_1_frac,
    "price_floor": PRICE_FLOOR,
    "n_bars_floored": N_FLOORED, "floored_at": FLOORED_AT,
    "roll_vs_spec_half_spread": roll_rows,
    "panel_fields": panel.available_fields(),
}
Path("cell1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- plot
norm = prices / prices.iloc[0] * 100.0
fig = go.Figure()
for i, a in enumerate(ASSETS):
    fig.add_trace(go.Scatter(x=norm.index, y=norm[a], name=a, line=dict(color=PAL[i], width=1.4)))
fig.add_vline(x=str(T_B.date()), line=dict(color=GRAY, width=1.2, dash="dash"))
fig.add_annotation(x=str(T_B.date()), y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                   text=f"  t_B {T_B.date()}  train {n_train} / OOS {n_oos}",
                   font=dict(color=GRAY, size=11), xanchor="left")
fig.add_annotation(x="2020-04-20", y=float(norm["CL=F"].min()),
                   text=f"WTI settled -37.63 USD; floored to {PRICE_FLOOR}", showarrow=True,
                   arrowhead=2, ax=60, ay=-30,
                   font=dict(color=PAL[1], size=11), arrowcolor=PAL[1])
fig.update_layout(
    title="All three legs move together; WTI's 2020 negative settle is floored so the "
          "engine can mark it to market",
    yaxis_title=f"price, indexed to 100 at {prices.index[0].date()}", xaxis_title=None,
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
cellplot(fig, 1, "three_leg_prices")

prices.tail(3)
