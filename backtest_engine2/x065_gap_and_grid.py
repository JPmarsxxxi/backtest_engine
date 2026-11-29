"""#065 - two tests on the DISCOVERY period only. Seal respected: FTMO 2026-05-01 onward is NOT
touched (see _SEALED_HOLDOUT.md). Open range here: FTMO 2025-08-14 -> 2026-04-30.

TEST 1 - is the mechanism the BASIS?
  Hypothesis: our flow signal fires when FTMO's quote is behind spot, and 60 minutes is roughly how
  long the gap takes to close. If so, the gap should be OPEN in the trade's favour at entry and
  CLOSED by exit. Gap sd is 13.5bp against a ~1.3bp edge, so even a small systematic slice of it
  would dominate. If the gap is unrelated to entry, the mechanism is wrong.

TEST 2 - is the 60-minute cell REAL, or a spike?
  The venues agree to within 0.015bp at 1/5/15/30 minutes and diverge by 0.688 at 60. A real
  mechanism transitions smoothly; an artifact spikes at one horizon with normal neighbours - the
  same "one cell works, both neighbours do not" signature this log already treats as noise.
  Fine grid: 40,45,50,55,60,65,70,80,90.

  AND the specific artifact candidate: forward returns use shift(-h), which is h ROWS, not h
  MINUTES. The panel has gaps. So every horizon is also computed on a gap-free subset where
  row distance == wall-clock distance, and the two are compared.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SEAL = pd.Timestamp("2026-05-01", tz="UTC")

fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
fm = f.resample("1min").last().dropna(); fm["mid"] = (fm.bid + fm.ask)/2
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close", "buy_vol", "sell_vol"])
                for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
J = bn.join(fm[["mid"]], how="inner").dropna()
J = J[J.index < SEAL]                                    # SEAL
n = len(J)
print(f"discovery only: {n:,} minutes  {J.index.min().date()} -> {J.index.max().date()}")
print(f"(sealed from {SEAL.date()} - untouched)\n")

mid, close = J["mid"].values, J.close.values
gap = (mid/close - 1) * 1e4
gapd = gap - pd.Series(gap, index=J.index).rolling(1440, min_periods=200).mean().values
sv, tv = (J.buy_vol - J.sell_vol), (J.buy_vol + J.sell_vol).replace(0, np.nan)
sig = (sv.rolling(5, min_periods=5).sum()/tv.rolling(5, min_periods=5).sum()).values
a_, s_ = np.abs(sig), np.sign(sig)
dc = pd.factorize(pd.DatetimeIndex(J.index).floor("D"))[0]
hi = np.full(n, np.nan); lo = np.full(n, np.nan)
for d in range(30, dc.max()+1):
    pr = a_[dc < d]; pr = pr[np.isfinite(pr)]
    if len(pr) < 1000: continue
    m = dc == d; hi[m] = np.quantile(pr, .90); lo[m] = np.quantile(pr, .60)
E, i = [], 0
while i < n:
    if np.isfinite(a_[i]) and np.isfinite(hi[i]) and a_[i] >= hi[i]:
        sg0, k = s_[i], i
        while k+1 < n and np.isfinite(a_[k+1]) and np.isfinite(lo[k+1]) \
                and a_[k+1] >= lo[k+1] and s_[k+1] == sg0:
            k += 1
        E.append((i, sg0)); i = k+1
    else: i += 1
print(f"TEST 1 - the basis at entry and exit   ({len(E):,} triggers)")
ge, gx, pl = [], [], []
for i0, sg0 in E:
    e, x = i0+1, i0+1+60
    if x >= n or not np.isfinite(gapd[e]) or not np.isfinite(gapd[x]): continue
    ge.append(gapd[e]*sg0); gx.append(gapd[x]*sg0)
    pl.append((mid[x]/mid[e]-1)*1e4*sg0)
ge, gx, pl = np.array(ge), np.array(gx), np.array(pl)
print(f"  gap at ENTRY, signed with the trade : {ge.mean():+8.4f} bp   (0 = unrelated to entry)")
print(f"  gap at EXIT,  signed with the trade : {gx.mean():+8.4f} bp")
print(f"  gap CLOSED over the hold            : {ge.mean()-gx.mean():+8.4f} bp")
print(f"  trade P&L on FTMO mid               : {pl.mean():+8.4f} bp")
print(f"  share of P&L the gap move accounts for: "
      f"{(ge.mean()-gx.mean())/pl.mean():.1%}" if pl.mean() != 0 else "")
print(f"  corr(entry gap, trade P&L)          : {np.corrcoef(ge, pl)[0,1]:+.4f}")

print(f"\nTEST 2 - fine grid around 60 minutes (bp per 1sd of flow)")
z = pd.Series(sig).rolling(1)  # placeholder
zz = ((pd.Series(sig) - pd.Series(sig).rolling(1440, min_periods=200).mean())
      / pd.Series(sig).rolling(1440, min_periods=200).std().replace(0, np.nan)).values
tsv = J.index.values
print(f"  {'h':>5}{'-> Binance':>13}{'-> FTMO':>11}{'diff':>10}"
      f"{'gapfree FTMO':>15}{'gapfree n':>11}")
for h in (30, 40, 45, 50, 55, 60, 65, 70, 80, 90):
    fb = np.r_[close[h:]/close[:-h]-1, [np.nan]*h]*1e4
    ff = np.r_[mid[h:]/mid[:-h]-1, [np.nan]*h]*1e4
    ok = np.isfinite(zz) & np.isfinite(fb) & np.isfinite(ff)
    bb = np.polyfit(zz[ok], fb[ok], 1)[0]; fv = np.polyfit(zz[ok], ff[ok], 1)[0]
    # gap-free: rows where h rows really is h minutes
    dt = np.r_[(tsv[h:]-tsv[:-h]).astype('timedelta64[m]').astype(int), [999]*h]
    gf = ok & (dt == h)
    fg = np.polyfit(zz[gf], ff[gf], 1)[0] if gf.sum() > 1000 else np.nan
    print(f"  {h:>5}{bb:>13.4f}{fv:>11.4f}{fv-bb:>10.4f}{fg:>15.4f}{int(gf.sum()):>11,}")
