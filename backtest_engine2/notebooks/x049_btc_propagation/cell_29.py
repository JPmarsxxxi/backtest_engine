# =================================================================================================
# x049 CELL 29 — BTC TEST CROSSING (pre-registered in _SEALED_HOLDOUT.md before this run)
# ADA-only, frozen. Engine trades 2023-12-06 -> 2024-07-31 23:00. Nothing >= 2024-08-01 loaded.
# =================================================================================================
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from backtest.data import DataPanel, FieldSpec
from backtest.engine import Engine
from backtest.metrics import compute_metrics
import data_hygiene as dh

T_WARM_START = pd.Timestamp("2023-09-01", tz="UTC")   # threshold warmup ONLY, no P&L measured before RUN_START
T_RUN_START = pd.Timestamp("2023-12-06", tz="UTC")
T_END = pd.Timestamp("2024-07-31 23:00", tz="UTC")
SEAL = pd.Timestamp("2024-08-01", tz="UTC")
ANN_FACTOR_H = 24 * 365.25
FB_H, THRESH_H = 4, 90 * 24

pool_t = pd.read_parquet(f"{DATA}/binance_hourly_top50_pool.parquet")
pool_t = pool_t[pool_t["symbol"].isin(["ADAUSDT", "BTCUSDT"])]
pool_t = pool_t[(pool_t["open_time"] >= T_WARM_START) & (pool_t["open_time"] <= T_END)]
assert pool_t["open_time"].max() < SEAL, "sealed range touched"
close_t = pool_t.pivot(index="open_time", columns="symbol", values="close").sort_index()
qvol_t = pool_t.pivot(index="open_time", columns="symbol", values="quote_volume").sort_index()
print(f"loaded {close_t.index.min()} -> {close_t.index.max()}  ({len(close_t):,} bars)")

btc_c, btc_q = close_t["BTCUSDT"], qvol_t["BTCUSDT"]
vwap_t = (btc_c * btc_q).rolling(FB_H).sum() / btc_q.rolling(FB_H).sum()
dist_t = (btc_c - vwap_t) / btc_c
thresh_t = dist_t.rolling(THRESH_H, min_periods=THRESH_H // 2).quantile(0.01)

prices_t = close_t[["ADAUSDT"]].rename(columns={"ADAUSDT": "ADAUSD"})
panel_t = DataPanel(
    prices=prices_t,
    features={"dist": dist_t.to_frame("ADAUSD"), "thresh_lo": thresh_t.to_frame("ADAUSD")},
    specs={"prices": FieldSpec(lag=0), "dist": FieldSpec(lag=1), "thresh_lo": FieldSpec(lag=1)},
    check_outliers=False,
)
start_idx = int(panel_t.dates.searchsorted(T_RUN_START))
assert pd.notna(thresh_t.iloc[start_idx - 1]), "threshold not warmed up at run start"
print(f"engine start idx {start_idx} = {panel_t.dates[start_idx]}   run bars {len(panel_t.dates) - start_idx:,}")

res_t = Engine(panel_t, AdaPropagationStrategy(hold_hours=48), costs=costs_ada, liquidity=None,
               initial_capital=1_000_000.0).run(start=panel_t.dates[start_idx])

pos = res_t.positions["ADAUSD"]
on = pos.abs() > 1e-9
en_t = pos.index[on & ~on.shift(1).fillna(False)]
ex_t = pos.index[(~on) & on.shift(1).fillna(False)]
n_pairs = min(len(en_t), len(ex_t))
px = prices_t["ADAUSD"]
m_bp, t_stat, n_tw = dh.gross_tripwire(px.reindex(en_t[:n_pairs]).values, px.reindex(ex_t[:n_pairs]).values,
                                       np.ones(n_pairs), label="TEST ADA-only GROSS mid-to-mid (zero-cost)")
COST_BP = 38.04
if n_pairs >= 10 and m_bp >= COST_BP:
    outcome = "PASS"
elif n_pairs >= 10 and m_bp <= 0:
    outcome = "REFUTED"
else:
    outcome = "INCONCLUSIVE"
print(f"\nPRE-REGISTERED OUTCOME: {outcome}   (n_trades={n_pairs}, mean gross {m_bp:+.1f}bp vs cost {COST_BP}bp, "
      f"edge/cost {m_bp/COST_BP:+.2f}x, t={t_stat:+.2f})")

rep_t = compute_metrics(res_t.returns, res_t.equity_curve, costs=res_t.costs, trades=res_t.trades, ann_factor=ANN_FACTOR_H)
print(f"net return {rep_t.total_return:+.1%}  Sharpe {rep_t.sharpe:+.3f} (CI {rep_t.sharpe_ci_low:+.2f},{rep_t.sharpe_ci_high:+.2f})  "
      f"maxDD {rep_t.max_drawdown:.1%}  gross PnL ${res_t.gross_pnl.sum():,.0f}  costs ${res_t.costs.sum():,.0f}")

# ---- secondary: random-entry-timing null, same window/engine/costs, entries drawn on the RELATIVE run index ----
N_RUN = len(panel_t.dates) - start_idx

def _null_t(seed, panel_, cost_model, start_i, n_run, hold, n_entries):
    entries = random_entry_bars(n_entries, n_run, hold, 0, seed)
    rs = RandomTimingStrategy(entries, hold, ["ADAUSD"])
    r = Engine(panel_, rs, costs=cost_model, liquidity=None, initial_capital=1_000_000.0).run(start=panel_.dates[start_i])
    rr = r.returns.dropna().to_numpy()
    p = r.positions["ADAUSD"].abs() > 1e-9
    n_tr = int((p & ~p.shift(1).fillna(False)).sum())
    return (rr.mean() / rr.std() * np.sqrt(ANN_FACTOR_H) if rr.std() > 0 else 0.0), n_tr

out = Parallel(n_jobs=4)(delayed(_null_t)(7000 + i, panel_t, costs_ada, start_idx, N_RUN, 48, n_pairs) for i in range(100))
null_sh = np.array([o[0] for o in out]); null_n = np.array([o[1] for o in out])
p_null = (null_sh >= rep_t.sharpe).mean()
print(f"\nrandom-timing null (100 reps): trades/rep mean {null_n.mean():.1f} (real {n_pairs}); "
      f"Sharpe mean {null_sh.mean():+.3f} sd {null_sh.std():.3f}; real {rep_t.sharpe:+.3f}; p(null>=real)={p_null:.2f}")

import matplotlib.pyplot as plt
from cellplot import cellplot, PAL, GRAY
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].plot(res_t.equity_curve.index, res_t.equity_curve.values, color=PAL[1], lw=1.2)
ax[0].axhline(1_000_000, color=GRAY, lw=0.8)
ax[0].set_title(f"BTC TEST, ADA-only: {outcome}  ({n_pairs} trades, gross {m_bp:+.0f}bp, net {rep_t.total_return:+.1%})")
ax[1].hist(null_sh, bins=20, color=PAL[3], alpha=0.7)
ax[1].axvline(rep_t.sharpe, color="black", lw=2, label=f"real {rep_t.sharpe:.2f}")
ax[1].legend(fontsize=9); ax[1].set_title(f"random-timing null, p={p_null:.2f}")
fig.tight_layout()
cellplot(fig, 29, "btc_test_crossing")
