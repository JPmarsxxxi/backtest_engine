"""#069 - determine FTMO's server offset EMPIRICALLY per week, instead of assuming a DST calendar.

Three clock bugs so far:
  1. treated time_msc as UTC when it is server time                      (found via x043 alignment)
  2. assumed Europe/Athens DST                                            (found here)
  3. -> FTMO's server follows US DST, not EU. The calendars disagree for ~3 weeks in March and
       ~1 week in Oct/Nov, and those exact windows carry the entire "gap edge".

So stop assuming any calendar. For each WEEK, find the integer-minute shift that maximises the
correlation between FTMO mid returns and Binance close returns, and apply that week's own shift.
The offset is observable from the data; there is no need to guess which jurisdiction the broker
follows or when they switch.

Then re-measure the gap with the corrected clock, per month, and see what survives.
"""
import numpy as np, pandas as pd, glob, os

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]           # index is RAW server time labelled UTC
fm_raw = f.resample("1min").last().dropna()
fm_raw["mid"] = (fm_raw.bid + fm_raw.ask) / 2
bs = ([x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
       if os.path.getsize(x) > 2000]
      + [x for x in sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet")))
         if os.path.getsize(x) > 2000])
bn = pd.concat([pd.read_parquet(x, columns=["close"]) for x in bs]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
print(f"FTMO raw {len(fm_raw):,} min   Binance {len(bn):,} min")

rb_all = np.log(bn.close).diff()
weeks = pd.PeriodIndex(fm_raw.index, freq="W")
CANDS = [-240, -180, -120, -60, 0, 60, 120, 180, 240]
rows = []
for w in weeks.unique():
    sub = fm_raw[weeks == w]
    if len(sub) < 3000: continue
    best, bc = None, -9
    for sh in CANDS:
        idx = sub.index - pd.Timedelta(minutes=sh)     # shift FTMO labels back by sh
        s = pd.Series(np.log(sub["mid"].values), index=idx).diff()
        j = pd.concat([s.rename("f"), rb_all.rename("b")], axis=1).dropna()
        if len(j) < 1000: continue
        c = j.f.corr(j.b)
        if c > bc: best, bc = sh, c
    rows.append((str(w), best, bc, len(sub)))
off = pd.DataFrame(rows, columns=["week", "shift", "corr", "n"])
print(f"\nper-week shift that maximises corr with Binance ({len(off)} weeks):")
print(off.groupby("shift").agg(weeks=("week","size"), med_corr=("corr","median")).to_string())
print(f"\nweeks where the shift is NOT the modal value:")
modal = off["shift"].mode()[0]
odd = off[off["shift"] != modal]
for _, r in odd.iterrows():
    print(f"   {r.week}   shift {int(r['shift']):>5}  corr {r['corr']:.3f}")

# apply each week's own shift
parts = []
for _, r in off.iterrows():
    w = pd.Period(r.week, freq="W")
    sub = fm_raw[weeks == w].copy()
    sub.index = sub.index - pd.Timedelta(minutes=int(r["shift"]))
    parts.append(sub)
fx = pd.concat(parts).sort_index()
fx = fx[~fx.index.duplicated(keep="last")]
J = bn.join(fx[["bid","ask","mid"]], how="inner").dropna()
gap = (J["mid"]/J.close - 1)*1e4
gd = gap - gap.rolling(1440, min_periods=200).mean()
mon = pd.PeriodIndex(J.index, freq="M")
print(f"\nCORRECTED clock - gap by month ({len(J):,} joined minutes)")
print(f"  {'month':<9}{'gap sd':>9}{'|gd|>=4':>10}{'was (Athens)':>15}")
was = {"2025-08":1.13,"2025-09":0.73,"2025-10":19.62,"2025-11":3.34,"2025-12":0.93,
       "2026-01":0.82,"2026-02":0.97,"2026-03":41.77,"2026-04":0.82}
for m in mon.unique():
    s = mon == m
    print(f"  {str(m):<9}{gd[s].std():>9.2f}{(gd[s].abs()>=4).mean():>9.1%}"
          f"{was.get(str(m), float('nan')):>15.2f}")
print(f"\n  overall gap sd {gd.std():.2f} bp (was 16.08 under the Athens assumption)")
print(f"  |gd|>=4 on {(gd.abs()>=4).mean():.1%} of minutes (was 10.3%)")
fx.to_parquet(os.path.join(D, "ftmo_btcusd_1m_clockfixed.parquet"))
print(f"\nsaved corrected 1-min FTMO series -> data/ftmo_btcusd_1m_clockfixed.parquet")
