"""#049 - does the RESIDUAL mean-revert? The object Leung-Li would act on.

#047 measured the response function: 1sd of flow moves price +2.543bp, ~90% permanent, immediately.
So the raw flow carries no remaining information - its move is done before you can act.

The residual is what is LEFT after removing that known relationship:
    residual_t = (actual move over the last m bars)  -  beta * (flow over the last m bars)
Price moved LESS than the flow implies -> something absorbed it.
Price moved MORE  -> thin book, overshoot.

WHY THIS AND NOT x046's VARIABLE. x046 used a rolling m-bar price difference, which mean-reverts
MECHANICALLY (shuffled random walk: half-life 3.11 vs observed 2.96) and failed its reproduction
check by 58x. The residual is built the same way, SO IT INHERITS THE SAME ARTIFACT - and that is
exactly why every number below is read against a null built by shuffling the FLOW while keeping
the price path intact. That null keeps the mechanical part and destroys only the relationship.

beta is estimated PIT on prior days only - never on the bar being scored.
"""
import numpy as np, pandas as pd, glob, os
import matplotlib.pyplot as plt, sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup
setup()

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
M = 5
rng = np.random.default_rng(17)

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
n = len(J); lp = np.log(J["mid"].values)
imb = ((J.buy_vol - J.sell_vol) / (J.buy_vol + J.sell_vol).replace(0, np.nan)).fillna(0.0)
zf = ((imb - imb.rolling(1440, min_periods=200).mean())
      / imb.rolling(1440, min_periods=200).std().replace(0, np.nan)).values
print(f"BTCUSD {n:,} minutes  {J.index.min().date()} -> {J.index.max().date()}")

move = np.r_[[np.nan]*M, (lp[M:] - lp[:-M]) * 1e4]          # actual m-bar move, bp
fsum = pd.Series(zf).rolling(M, min_periods=M).sum().values  # flow over the same window

def build_resid(flow_sum):
    """residual = move - beta*flow, beta estimated on PRIOR DAYS ONLY."""
    d = pd.factorize(pd.DatetimeIndex(J.index).floor("D"))[0]
    res = np.full(n, np.nan); betas = np.full(n, np.nan)
    for day in range(30, d.max() + 1):
        pm = d < day
        x, y = flow_sum[pm], move[pm]
        m_ = np.isfinite(x) & np.isfinite(y)
        if m_.sum() < 5000: continue
        b = np.polyfit(x[m_], y[m_], 1)[0]
        sel = d == day
        res[sel] = move[sel] - b * flow_sum[sel]
        betas[sel] = b
    return res, betas

res, betas = build_resid(fsum)
res_null, _ = build_resid(pd.Series(rng.permutation(zf)).rolling(M, min_periods=M).sum().values)
print(f"  PIT beta: median {np.nanmedian(betas):.3f} bp per 1sd of 5-bar flow "
      f"(range {np.nanmin(betas):.2f}-{np.nanmax(betas):.2f})")

def ou(y):
    y = np.asarray(y, float)
    m_ = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    x0, x1 = y[:-1][m_], y[1:][m_]
    if len(x0) < 500:                      # warm-up months carry no residual
        return dict(b=np.nan, theta=np.nan, hl=np.nan, sigma=np.nan, n=len(x0))
    b, a = np.polyfit(x0, x1, 1)
    r = x1 - (a + b*x0)
    th = -np.log(b) if 0 < b < 1 else np.nan
    return dict(b=b, theta=th, hl=(np.log(2)/th if np.isfinite(th) else np.nan),
                sigma=r.std(), n=len(x0))

print(f"\n1. DOES IT REVERT - and does it beat the null?")
print(f"   {'series':<34}{'b':>9}{'theta':>9}{'half-life':>11}{'sigma':>9}")
o_r, o_n, o_m = ou(res), ou(res_null), ou(move)
print(f"   {'residual (observed)':<34}{o_r['b']:>9.4f}{o_r['theta']:>9.4f}"
      f"{o_r['hl']:>11.2f}{o_r['sigma']:>9.3f}")
print(f"   {'residual w/ SHUFFLED flow (null)':<34}{o_n['b']:>9.4f}{o_n['theta']:>9.4f}"
      f"{o_n['hl']:>11.2f}{o_n['sigma']:>9.3f}")
print(f"   {'raw move (x046 variable)':<34}{o_m['b']:>9.4f}{o_m['theta']:>9.4f}"
      f"{o_m['hl']:>11.2f}{o_m['sigma']:>9.3f}")
print(f"   -> the question is whether OBSERVED differs from NULL, not from 0")

print(f"\n2. DOES THE RESIDUAL PREDICT THE NEXT MOVE? (what an exit level would trade)")
fwd = np.r_[(lp[1:] - lp[:-1]) * 1e4, np.nan]
print(f"   {'residual quintile':<20}{'median resid':>14}{'next-bar bp':>13}{'t':>7}{'n':>9}")
q = pd.qcut(pd.Series(res), 5, labels=False, duplicates="drop")
for qq in range(5):
    m_ = (q == qq).values & np.isfinite(fwd)
    v = fwd[m_]
    print(f"   q{qq:<19}{np.nanmedian(res[m_]):>14.2f}{v.mean():>13.4f}"
          f"{v.mean()/(v.std()/np.sqrt(len(v))):>7.1f}{len(v):>9,}")
mq = (q == 0).values & np.isfinite(fwd); pq = (q == 4).values & np.isfinite(fwd)
print(f"   q4 - q0 spread: {fwd[pq].mean()-fwd[mq].mean():+.4f} bp per bar")

print(f"\n3. STABILITY of the residual's half-life (Leung-Li needs this)")
mon = pd.PeriodIndex(J.index, freq="M")
hls = []
for m_ in mon.unique():
    o = ou(np.where(mon == m_, res, np.nan))
    if np.isfinite(o["hl"]): hls.append((str(m_), o["hl"], o["sigma"]))
for s_, h_, sg_ in hls:
    print(f"   {s_:<10}half-life {h_:>6.2f}   sigma {sg_:>7.3f}")
hh = np.array([h for _, h, _ in hls])
print(f"   range {hh.min():.2f}-{hh.max():.2f}  ({hh.max()/hh.min():.2f}x)")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax[0].hist(res[np.isfinite(res)], bins=140, color=PAL[0], alpha=.85, density=True,
           label="observed")
ax[0].hist(res_null[np.isfinite(res_null)], bins=140, color=GRAY, alpha=.5, density=True,
           label="shuffled-flow null")
ax[0].set_xlim(np.nanpercentile(res, .5), np.nanpercentile(res, 99.5))
ax[0].legend(fontsize=8, frameon=False); ax[0].set_xlabel("residual (bp)")
ax[0].set_title("Residual: actual move minus the move flow implies", fontsize=10.5, loc="left")
qs = [np.nanmedian(res[(q == i).values]) for i in range(5)]
ns = [fwd[(q == i).values & np.isfinite(fwd)].mean() for i in range(5)]
ax[1].plot(qs, ns, "o-", color=PAL[0], lw=2, ms=6)
ax[1].axhline(0, color=PAL[7], lw=1)
ax[1].set_xlabel("residual quintile (median, bp)"); ax[1].set_ylabel("next-bar move (bp)")
ax[1].set_title("Does an unexplained move predict the next one?", fontsize=10.5, loc="left")
fig.suptitle("#049 — the residual, and whether OU/Leung-Li has anything to act on",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
os.makedirs("plots", exist_ok=True)
cellplot(fig, 49, "residual_ou")
