"""#046 - OU parameters of the flow-driven price DISPLACEMENT. A MEASUREMENT, not a fit.

Output is: are theta / sigma / half-life stable enough for Leung-Li optimal double-stopping
(roadmap item 4) to mean anything? It can come back no.

STATE VARIABLE. Not price (not mean-reverting). The displacement:
    Y_t = 1e4 * (log P_t - log P_{t-W}),  W = 5 = the flow window
i.e. how far price has travelled during the current flow window. If flow pushes price and it comes
back, Y pulls toward zero at some rate; that rate is theta.

DISCRETISATION. OU -> AR(1): Y_{t+1} = a + b*Y_t + e.  theta = -ln(b), half-life = ln2/theta,
mu = a/(1-b), sigma from residuals. NOTE: Y is a W-bar overlapping difference, so it carries an
MA(W-1) structure BY CONSTRUCTION - an AR(1) on it will show mechanical negative autocorrelation
even in a random walk. That is exactly why step 0 below fits the same model to a SIMULATED random
walk with identical construction, and every number is read against THAT, not against zero.
"""
import numpy as np, pandas as pd, glob, os
from scipy import stats

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
W = 5
rng = np.random.default_rng(11)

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
lp = np.log(J["mid"].values)
Y = np.r_[[np.nan]*W, (lp[W:] - lp[:-W]) * 1e4]
print(f"BTCUSD {len(J):,} minutes  {J.index.min().date()} -> {J.index.max().date()}")


def ou(y):
    y = np.asarray(y, float)
    m = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    x0, x1 = y[:-1][m], y[1:][m]
    if len(x0) < 500:
        return dict(b=np.nan, theta=np.nan, hl=np.nan, mu=np.nan, sigma=np.nan, n=len(x0))
    b, a = np.polyfit(x0, x1, 1)
    res = x1 - (a + b*x0)
    th = -np.log(b) if 0 < b < 1 else np.nan
    return dict(b=b, theta=th, hl=(np.log(2)/th if np.isfinite(th) else np.nan),
                mu=(a/(1-b) if b != 1 else np.nan), sigma=res.std(), n=len(x0),
                kurt=stats.kurtosis(res), res=res)

# ---- step 0: the same construction on a RANDOM WALK, as the null -----------------------------
r = np.diff(lp); r = r[np.isfinite(r)]
sim_lp = np.r_[0.0, np.cumsum(rng.permutation(r))]          # same return distribution, no structure
Ysim = np.r_[[np.nan]*W, (sim_lp[W:] - sim_lp[:-W]) * 1e4]
o_sim, o_all = ou(Ysim), ou(Y)
print("\nSTEP 0 - the null: identical construction on a shuffled (random-walk) price")
print(f"  {'':<14}{'b':>9}{'theta':>9}{'half-life':>11}{'sigma':>9}")
print(f"  {'random walk':<14}{o_sim['b']:>9.4f}{o_sim['theta']:>9.4f}"
      f"{o_sim['hl']:>11.2f}{o_sim['sigma']:>9.3f}")
print(f"  {'observed':<14}{o_all['b']:>9.4f}{o_all['theta']:>9.4f}"
      f"{o_all['hl']:>11.2f}{o_all['sigma']:>9.3f}")
print(f"  -> a W-bar overlapping difference is MECHANICALLY reverting; read theta against"
      f" {o_sim['theta']:.4f}, not 0")

# ---- step 2 diagnostics -----------------------------------------------------------------------
print("\nSTEP 2 - is the fit real?")
from statsmodels.tsa.stattools import adfuller
yy = Y[np.isfinite(Y)]
ad = adfuller(yy[::7], maxlag=10, regression="c", autolag=None)
print(f"  ADF on observed  : stat {ad[0]:>8.1f}  p {ad[1]:.4f}")
ads = adfuller(Ysim[np.isfinite(Ysim)][::7], maxlag=10, regression="c", autolag=None)
print(f"  ADF on random walk: stat {ads[0]:>8.1f}  p {ads[1]:.4f}   (both reject - construction)")
print(f"  residual excess kurtosis: observed {o_all['kurt']:.1f}  vs random walk {o_sim['kurt']:.1f}")
print(f"    OU assumes well-behaved noise; this is the Leung-Li caveat, not a stopper")

# ---- step 3: conditional on flow --------------------------------------------------------------
sv = (J.buy_vol - J.sell_vol); tv = (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = (sv.rolling(W, min_periods=W).sum() / tv.rolling(W, min_periods=W).sum())
a_ = sig.abs().values
hi_q, lo_q = np.nanquantile(a_, .90), np.nanquantile(a_, .60)
inep = np.zeros(len(J), bool); i = 0; s_ = np.sign(sig.values); n = len(J)
ends = []
while i < n:
    if np.isfinite(a_[i]) and a_[i] >= hi_q:
        sg, k = s_[i], i
        while k+1 < n and np.isfinite(a_[k+1]) and a_[k+1] >= lo_q and s_[k+1] == sg:
            k += 1
        inep[i:k+1] = True; ends.append(k); i = k+1
    else:
        i += 1
post = np.zeros(n, bool)
for k in ends:
    post[k+1:min(k+11, n)] = True
print(f"\nSTEP 3 - conditional (episodes {len(ends):,})")
print(f"  {'state':<26}{'b':>9}{'theta':>9}{'half-life':>11}{'sigma':>9}{'n':>10}")
for lab, mask in (("all minutes", np.ones(n, bool)),
                  ("inside an episode", inep),
                  ("10 min AFTER an episode", post),
                  ("neither", ~inep & ~post)):
    o = ou(np.where(mask, Y, np.nan))
    print(f"  {lab:<26}{o['b']:>9.4f}{o['theta']:>9.4f}{o['hl']:>11.2f}"
          f"{o['sigma']:>9.3f}{o['n']:>10,}")

# ---- step 2d: does it reproduce the -1.46bp bar? ----------------------------------------------
print("\nSTEP 2d - does the fitted process reproduce the measured -1.46 bp post-episode bar?")
o_post = ou(np.where(post, Y, np.nan))
pred = -(1 - o_post["b"]) * np.nanmean(np.where(post, Y, np.nan))
print(f"  OU-implied next-bar pull, post-episode: {pred:+.3f} bp")
print(f"  directly measured earlier             : -1.461 bp")

# ---- step 4: stability -------------------------------------------------------------------------
print("\nSTEP 4 - stability (Leung-Li thresholds are only as meaningful as these)")
mon = pd.PeriodIndex(J.index, freq="M")
print(f"  {'month':<10}{'theta':>9}{'half-life':>11}{'sigma':>9}{'n':>9}")
for m in mon.unique():
    o = ou(np.where(mon == m, Y, np.nan))
    if np.isfinite(o["theta"]):
        print(f"  {str(m):<10}{o['theta']:>9.4f}{o['hl']:>11.2f}{o['sigma']:>9.3f}{o['n']:>9,}")
hrs = J.index.hour
hl_h = [ou(np.where(hrs == h, Y, np.nan))["hl"] for h in range(24)]
hl_h = np.array([x for x in hl_h if np.isfinite(x)])
print(f"  by hour: half-life min {hl_h.min():.2f}  max {hl_h.max():.2f}  "
      f"ratio {hl_h.max()/hl_h.min():.2f}x")
