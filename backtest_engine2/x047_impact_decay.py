"""#047 - how much of the flow-driven price move STICKS? The impact/propagator curve.

x046 measured the wrong object: a rolling 5-bar price displacement, which mean-reverts MECHANICALLY
(shuffled random walk gave half-life 3.11 vs observed 2.96) and could not reproduce the measured
-1.46bp post-episode bar (predicted -0.025, 58x off).

This measures the thing directly: for a unit of signed flow at minute t, how much of the price move
it caused is still there at t+k? No rolling window, so no construction artifact.

  R(k) = E[ (log P_{t+k} - log P_{t-1}) * 1e4 | flow at t ]  per unit of standardised flow
  R(0) is the immediate push; R(k)/R(0) is the fraction that survives k minutes.

READ IT AS:
  R(k)/R(0) stays ~1  -> the move is PERMANENT (information). Following flow buys something real.
  R(k)/R(0) -> 0      -> the move was a SHOVE. Following flow buys something that comes back.

NULL: identical measurement with the flow SHUFFLED (same distribution, wrong times). Any curve that
survives the shuffle is a real response; anything the null reproduces is construction.
"""
import numpy as np, pandas as pd, glob, os
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup
setup()

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
rng = np.random.default_rng(5)

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask) / 2

bs = (sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      + sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet"))))
bn = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn[["buy_vol", "sell_vol"]].join(fm[["mid"]], how="inner").dropna()
n = len(J)
lp = np.log(J["mid"].values)
imb = ((J.buy_vol - J.sell_vol) / (J.buy_vol + J.sell_vol).replace(0, np.nan)).values
z = pd.Series(imb).fillna(0.0)
z = ((z - z.rolling(1440, min_periods=200).mean()) /
     z.rolling(1440, min_periods=200).std().replace(0, np.nan)).values   # standardised, PIT
print(f"BTCUSD {n:,} minutes  {J.index.min().date()} -> {J.index.max().date()}")

KS = [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 120, 240]

def curve(flow):
    out = []
    for k in KS:
        hi = n - k - 2
        m = np.isfinite(flow[1:hi]) & np.isfinite(lp[1:hi]) & np.isfinite(lp[1+k:hi+k])
        x = flow[1:hi][m]
        y = (lp[1+k:hi+k][m] - lp[0:hi-1][m]) * 1e4        # move from t-1 to t+k
        b = np.polyfit(x, y, 1)[0]                          # bp per 1 sd of flow
        out.append(b)
    return np.array(out)

obs = curve(z)
nul = curve(rng.permutation(z))

print(f"\n{'k (min)':>8}{'R(k) bp':>10}{'R(k)/R(0)':>12}{'null bp':>10}")
print("-"*42)
for i, k in enumerate(KS):
    print(f"{k:>8}{obs[i]:>10.3f}{obs[i]/obs[0]:>12.3f}{nul[i]:>10.3f}")

print(f"\n  immediate push R(0)      : {obs[0]:+.3f} bp per 1sd of flow")
print(f"  still there after  1 min : {obs[1]/obs[0]:.1%}")
print(f"  still there after  5 min : {obs[KS.index(5)]/obs[0]:.1%}")
print(f"  still there after 30 min : {obs[KS.index(30)]/obs[0]:.1%}")
print(f"  still there after 4 hrs  : {obs[-1]/obs[0]:.1%}")
print(f"  null curve max |R|       : {np.abs(nul).max():.3f} bp  (construction floor)")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax[0].plot(KS, obs, "o-", color=PAL[0], lw=2, ms=5, label="observed")
ax[0].plot(KS, nul, "s--", color=GRAY, lw=1.5, ms=4, label="shuffled flow (null)")
ax[0].axhline(0, color=PAL[7], lw=1)
ax[0].set_xscale("symlog"); ax[0].set_xlabel("minutes after the flow (log)")
ax[0].set_ylabel("price move, bp per 1sd of flow")
ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Impact and what happens to it", fontsize=10.5, loc="left")
ax[1].plot(KS, obs/obs[0], "o-", color=PAL[0], lw=2, ms=5)
ax[1].axhline(1, color=GRAY, ls=":", lw=1.2)
ax[1].axhline(0, color=PAL[7], lw=1)
ax[1].set_xscale("symlog"); ax[1].set_xlabel("minutes after the flow (log)")
ax[1].set_ylabel("fraction of the move still there")
ax[1].set_title(f"{obs[1]/obs[0]:.0%} survives 1 min, {obs[-1]/obs[0]:.0%} survives 4 hours",
                fontsize=10.5, loc="left")
fig.suptitle("#047 — does the flow-driven move stick, or come back?",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
import os as _os
_os.makedirs("plots", exist_ok=True)
cellplot(fig, 47, "impact_decay")
