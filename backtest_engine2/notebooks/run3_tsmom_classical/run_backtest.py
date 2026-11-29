"""Run classical TSMOM baseline for run3-tsmom (scope-labeled)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(r"C:\Users\User\backtest_engine\backtest_engine2")
NB = Path(__file__).resolve().parent
PAPER = Path(r"C:\Users\User\paper-alphas-auto")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(NB))

from backtest.data import DataPanel, FieldSpec
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine
from backtest.metrics import compute_metrics
from backtest.selection.dsr import dsr
from classical_tsmom import ClassicalTsmom12m

SCOPE = {
    "run_id": "run3-tsmom",
    "specs_passed_gateE": ["a-1904-04912", "a-2607-00475"],
    "merge": "skipped (pairing score 0)",
    "implemented": "Classical 12m-sign TSMOM baseline (Moskowitz-style / Pollok baseline)",
    "not_implemented": [
        "a-1904-04912 Sharpe-optimised LSTM Deep Momentum Network",
        "a-2607-00475 Portfolio Transformer / LSTM end-to-end Sharpe policy",
    ],
    "engine_gap": "(b) classical baseline only — neural primaries need training stack",
    "universe": [
        "ES=F", "NQ=F", "RTY=F", "ZT=F", "ZF=F", "ZN=F", "ZB=F",
        "6E=F", "6J=F", "CL=F", "NG=F", "GC=F", "HG=F", "SI=F", "ZC=F", "ZW=F",
    ],
    "price_source": "yfinance continuous futures (≠ paper Barchart volume/OI rolls)",
    "costs": "Spread half_bps=1 (~2bp round-trip proxy for Pollok λ=2bp) + LiquidityCap",
    "oos_start": "2011-01-01",
}

TICKERS = SCOPE["universe"]
print("SCOPE:", SCOPE["implemented"])
print("NOT:", SCOPE["not_implemented"])

raw = yf.download(
    TICKERS, start="2000-01-01", end="2025-01-01",
    auto_adjust=True, progress=False, group_by="ticker", threads=True,
)

closes, volumes = {}, {}
for tkr in TICKERS:
    if isinstance(raw.columns, pd.MultiIndex):
        if tkr in raw.columns.get_level_values(0):
            sub = raw[tkr]
        else:
            sub = raw.xs(tkr, axis=1, level=-1)
    else:
        sub = raw
    closes[tkr] = sub["Close"] if "Close" in sub.columns else sub["Adj Close"]
    volumes[tkr] = sub["Volume"] if "Volume" in sub.columns else pd.Series(index=sub.index, dtype=float)

prices = pd.DataFrame(closes).sort_index()
volume = pd.DataFrame(volumes).sort_index()
prices.index = pd.to_datetime(prices.index).tz_localize(None)
volume.index = pd.to_datetime(volume.index).tz_localize(None)

# Strict intersection: every leg present (no rotating book / silent ffill)
mask = prices.notna().all(axis=1) & volume.notna().all(axis=1)
keep = [c for c in prices.columns if prices[c].notna().mean() > 0.85]
prices = prices[keep]
volume = volume[keep]
mask = prices.notna().all(axis=1) & volume.notna().all(axis=1)
prices = prices.loc[mask]
volume = volume.loc[mask]
# Drop days with any leg |daily ret| > 30% (yfinance continuous: Apr-2020 oil, etc.)
# Announced data hygiene — not a paper filter.
rets1 = prices.pct_change(fill_method=None)
bad = rets1.abs().max(axis=1) > 0.30
SCOPE["dropped_extreme_ret_days"] = int(bad.sum())
SCOPE["dropped_extreme_ret_dates"] = [str(d.date()) for d in prices.index[bad]]
prices = prices.loc[~bad]
volume = volume.loc[~bad]
assert len(prices) > 500, f"too few aligned bars: {len(prices)}"
print("panel", len(prices), prices.index[0].date(), "→", prices.index[-1].date(),
      "assets", list(prices.columns), "dropped_extreme", SCOPE["dropped_extreme_ret_days"])
SCOPE["universe_loaded"] = list(prices.columns)
SCOPE["universe_dropped"] = [t for t in TICKERS if t not in prices.columns]

panel = DataPanel(
    prices,
    volume=volume,
    specs={
        "prices": FieldSpec(lag=0, missing="drop"),
        "volume": FieldSpec(lag=0, missing="drop"),
    },
    check_outliers=False,
)

strat = ClassicalTsmom12m(lookback_days=252)
# half_bps=1 → ~2bp round-trip per unit traded notional as Pollok λ≈2bp proxy
costs = CompositeCostModel([Spread(half_bps=1.0)])
liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)

oos = pd.Timestamp(SCOPE["oos_start"])
test_dates = panel.dates[panel.dates >= oos]
print(f"engine test bars={len(test_dates)} from {oos.date()}")
t0 = time.time()
eng = Engine(panel, strat, costs=costs, liquidity=liq, initial_capital=1_000_000.0)
result = eng.run(test_dates=test_dates)
elapsed = time.time() - t0

rets = result.returns.dropna()
m = compute_metrics(rets, equity=result.equity_curve, trades=result.trades, costs=result.costs)
dsr1 = float(dsr(rets, K=1))
metrics = {
    "total_return": float(m.total_return),
    "ann_return": float(m.ann_return),
    "ann_vol": float(m.ann_vol),
    "sharpe": float(m.sharpe),
    "psr": float(m.psr),
    "dsr_K1": dsr1,
    "max_drawdown": float(m.max_drawdown),
    "total_costs": float(m.total_costs) if m.total_costs == m.total_costs else None,
    "n_obs": int(m.n_obs),
    "elapsed_s": elapsed,
    "equity_end": float(result.equity_curve.iloc[-1]),
    "registry_action": (
        "KILL" if (dsr1 != dsr1 or dsr1 < 0.95 or m.sharpe <= 0) else "HOLD_FOR_CORR"
    ),
}
(NB / "cell1_meta.json").write_text(json.dumps(SCOPE, indent=2), encoding="utf-8")
(NB / "cell5_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
(PAPER / "runs/run3-tsmom/backtest_metrics.json").write_text(
    json.dumps({"scope": SCOPE, "metrics": metrics}, indent=2), encoding="utf-8"
)
print("METRICS", json.dumps(metrics, indent=2))
print("DONE")
