# === #046 Cell 1 — Dataset: features + triple-barrier labels + purged splits (Stage 1) ===
# Arc #046: the PURE-ML pass over #045's data. No hand-written trigger. The model learns when to be
# long, short or flat from the raw positioning series. #045's rule (F < -1.5 AND adv > 1.0) is NOT
# used to select samples; its `adv` term appears only as ONE FEATURE among many, so that feature
# importance can say whether the model rediscovers it.
#
# SEAL (_SEALED_HOLDOUT.md, read BEFORE pulling - the lesson #045 learned the hard way): Binance
# BTCUSDT is sealed from 2024-08-01. Everything below stops at 2024-07-31. ETH/SOL/XRP stay sealed
# and UNSPENT, and are the honest second test if this arc gets that far.
import sys, os, time
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np, pandas as pd
from cellplot import cellplot, PAL, GRAY, setup
import matplotlib.pyplot as plt
setup()

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
START, END = pd.Timestamp("2020-09-01"), pd.Timestamp("2024-08-01")
HOLD    = 144      # 12h deadline in 5-min bars. #045 swept 1h-48h; 12h won once commission was charged.
PT_SL   = 1.0      # barrier width in units of 12h realised vol. FIXED, not swept (user call).
VOLW    = 288      # 24h realised-vol window
ZW      = 8640     # 30d z-score window
EMBARGO = 288      # 1 day

d = pd.read_parquet(os.path.join(D, "btcusdt_metrics_5m.parquet"))
d["t"] = pd.to_datetime(d["t"])
d = d[(d.t >= START) & (d.t < END)].sort_values("t").drop_duplicates("t").reset_index(drop=True)
fu = pd.read_parquet(os.path.join(D, "btcusdt_funding_8h.parquet"))
fu["t"] = pd.to_datetime(fu["t"]).dt.floor("min")
d = pd.merge_asof(d, fu.rename(columns={"t": "ft"}), left_on="t", right_on="ft", direction="backward")
print("bars {:,}  {} -> {}   (sealed range 2024-08-01+ EXCLUDED)".format(len(d), d.t.iloc[0], d.t.iloc[-1]))

# ---- FEATURES. Every one is backward-looking only; nothing peeks past bar t --------------------
z = lambda s: (s - s.rolling(ZW, min_periods=ZW // 3).mean()) / s.rolling(ZW, min_periods=ZW // 3).std()
lc = np.log(d.c)
d["lr"] = lc.diff()
rv = d.lr.rolling(VOLW).std()
F = {}
# crowding
F["funding"]      = d.funding
F["funding_z"]    = z(d.funding)
F["oi_coin"]      = d.sum_open_interest
F["oi_coin_z"]    = z(d.sum_open_interest)
F["oi_usd_z"]     = z(d.sum_open_interest_value)                  # ARTIFACT 1 (+0.53 vs trailing ret)
F["d_oi_24h"]     = np.log(d.sum_open_interest).diff(288)
F["oi_turnover"]  = d.sum_open_interest / d.v.rolling(288).sum()  # ARTIFACT 2 (-0.87 vs trailing vol)
# who is positioned
F["retail_ls"]    = d.count_long_short_ratio
F["tt_pos_ls"]    = d.sum_toptrader_long_short_ratio
F["tt_acct_ls"]   = d.count_toptrader_long_short_ratio
F["taker_ls"]     = d.sum_taker_long_short_vol_ratio
F["retail_v_tt"]  = d.count_long_short_ratio - d.sum_toptrader_long_short_ratio
F["taker_buy_sh"] = d.tbv / d.v
# price / vol state
F["rv_24h"]       = rv
F["rv_ratio"]     = rv / rv.rolling(2016).mean()
F["ret_1h"]       = lc.diff(12)
F["ret_4h"]       = lc.diff(48)
F["ret_12h"]      = lc.diff(144)
F["ret_24h"]      = lc.diff(288)
F["adv"]          = -np.sign(z(d.funding)) * lc.diff(48) / (rv * np.sqrt(48))   # #045 own term
# clock
roll_h = np.array([22 if ((t.month, t.day) >= (12, 8) or (t.month, t.day) <= (3, 8)) else 21 for t in d.t])
mins = ((roll_h - d.t.dt.hour.values) % 24) * 60 - d.t.dt.minute.values
F["bars_to_roll"] = np.where(mins <= 0, mins + 1440, mins) // 5
F["hour"]         = d.t.dt.hour
F["dow"]          = d.t.dt.dayofweek
X = pd.DataFrame(F).replace([np.inf, -np.inf], np.nan)
print("features: {}".format(X.shape[1]))

# ---- TRIPLE-BARRIER LABEL (AFML ch3): symmetric +/-1.0 vol, 12h deadline, high/low touch --------
# Barriers are set in units of CURRENT realised vol, so they widen in March 2020 and tighten in
# calm 2023 rather than pretending one fixed percentage fits four years.
sig12 = (rv * np.sqrt(HOLD)).values
lcv, lhv, llv = lc.values, np.log(d.h).values, np.log(d.l).values
up, dn = lcv + PT_SL * sig12, lcv - PT_SL * sig12
n = len(d)
lab  = np.zeros(n, dtype=np.int8)
tend = np.arange(n) + HOLD
hit  = np.zeros(n, bool)
amb  = 0
padn = HOLD + 2
lhp = np.r_[lhv, np.full(padn, np.nan)]
llp = np.r_[llv, np.full(padn, np.nan)]
ar = np.arange(n)
t0 = time.time()
for k in range(1, HOLD + 1):
    j = ar + k
    live = ~hit & np.isfinite(up) & (j < n)
    if not live.any():
        continue
    u_hit = live & (lhp[j] >= up)
    dd_hit = live & (llp[j] <= dn)
    both = u_hit & dd_hit
    amb += int(both.sum())
    lab[u_hit & ~both] = 1
    lab[dd_hit & ~both] = -1          # `both` stays 0: we cannot order two touches inside one bar
    newly = u_hit | dd_hit
    tend[newly] = j[newly]
    hit |= newly
tend = np.minimum(tend, n - 1)
print("labels in {:.1f}s   ambiguous (both barriers inside one bar) {:,} = {:.2f}% -> assigned flat"
      .format(time.time() - t0, amb, amb / n * 100))

# ---- AFML ch4 UNIQUENESS: the honest sample size ------------------------------------------------
# Consecutive bars share up to 143 of their 144-bar label window, so 411k rows are nowhere near
# 411k observations. Concurrency c[t] = labels alive at t; uniqueness of a label = mean 1/c over
# its own life; N_eff = N x mean uniqueness.
valid = X.notna().all(axis=1).values & np.isfinite(up) & (ar + HOLD < n)
conc = np.zeros(n + 2)
vi = np.where(valid)[0]
np.add.at(conc, vi + 1, 1)
np.add.at(conc, tend[vi] + 1, -1)
conc = np.cumsum(conc)[:n]
inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1e-9), 0.0)
cs = np.r_[0.0, np.cumsum(inv)]
span = np.maximum(tend - ar, 1)
uniq = (cs[np.minimum(tend + 1, n)] - cs[ar + 1]) / span
avg_u = float(uniq[valid].mean())
print("\nvalid samples {:,}   mean concurrency {:.1f}   avg uniqueness {:.5f}   ->  N_eff = {:,.0f}"
      .format(valid.sum(), conc[valid].mean(), avg_u, valid.sum() * avg_u))

# ---- SPLITS: three disjoint periods, temporal order, purge + embargo ----------------------------
# GKX 2.1: train fits, validation tunes, test is touched once. AFML ch7: a label that starts before
# a boundary and finishes after it leaks across, so purge it; then embargo the next block start.
B1, B2 = pd.Timestamp("2023-03-01"), pd.Timestamp("2024-01-01")
tv = d.t.values
t_end = d.t.values[tend]
raw = np.select([tv < B1.to_datetime64(), tv < B2.to_datetime64()], [0, 1], default=2)
keep = valid.copy()
for b in (B1, B2):
    keep &= ~((tv < b.to_datetime64()) & (t_end >= b.to_datetime64()))
emb = np.zeros(n, bool)
for b in (B1, B2):
    s = int(np.searchsorted(tv, b.to_datetime64()))
    emb[s:s + EMBARGO] = True
keep &= ~emb
split = np.where(keep, raw, -1)

print("\n{:<8}{:<24}{:>10}{:>10}{:>9}{:>9}{:>9}".format(
    "split", "period", "samples", "N_eff", "long", "short", "flat"))
for s, nm, per in ((0, "train", "2020-09 -> 2023-02"), (1, "val", "2023-03 -> 2023-12"),
                   (2, "test", "2024-01 -> 2024-07")):
    m = split == s
    L = lab[m]
    print("{:<8}{:<24}{:>10,}{:>10,.0f}{:>8.1f}%{:>8.1f}%{:>8.1f}%".format(
        nm, per, m.sum(), m.sum() * uniq[m].mean(),
        (L == 1).mean() * 100, (L == -1).mean() * 100, (L == 0).mean() * 100))
print("{:<8}{:<24}{:>10,}".format("dropped", "purge+embargo+warmup", int((~keep).sum())))

# ---- CONTAMINATION SCREEN (the #045 method lesson) ---------------------------------------------
# Two features are KEPT despite being diagnosed as artifacts in #045 (user call: include everything
# that showed correlation, then measure what the model does with it). This table is how we stay
# honest about them rather than excluding them.
scr = pd.DataFrame({"vs_trailing_ret": X.corrwith(X.ret_24h), "vs_trailing_vol": X.corrwith(X.rv_24h)})
scr["max_abs"] = scr.abs().max(axis=1)
print("\nCONTAMINATION SCREEN - correlation with trailing RETURN and trailing VOL")
print(scr.drop(index=["ret_24h", "rv_24h"]).sort_values("max_abs", ascending=False).head(10)
      .to_string(float_format=lambda v: "{:+.3f}".format(v)))

np.savez_compressed("dataset.npz", lab=lab, tend=tend, split=split, uniq=uniq,
                    valid=valid, cols=np.array(X.columns, dtype=object))
X.to_parquet("features.parquet")
d[["t", "o", "h", "l", "c", "v"]].to_parquet("prices.parquet")
print("\nbanked: dataset.npz, features.parquet, prices.parquet")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
a = ax[0]
xs = np.arange(3)
for i, (v, nm, col) in enumerate([(1, "long", PAL[0]), (-1, "short", PAL[3]), (0, "flat", GRAY)]):
    a.bar(xs + i * .27, [(lab[split == s] == v).mean() * 100 for s in (0, 1, 2)], .27, label=nm, color=col)
a.set_xticks(xs + .27)
a.set_xticklabels(["train", "val", "test"])
a.set_ylabel("% of samples")
a.set_title("triple-barrier classes (+/-{} vol, {}h)".format(PT_SL, HOLD * 5 // 60))
a.legend(fontsize=8)
a = ax[1]
a.plot(d.t, d.c, color=GRAY, lw=.8)
a.axvline(B1, color=PAL[7], ls="--", lw=1.4)
a.axvline(B2, color=PAL[7], ls="--", lw=1.4)
a.set_yscale("log")
a.set_title("train | val | test  (temporal, purged + embargoed)")
a.set_ylabel("BTC (log)")
a = ax[2]
sv = scr.drop(index=["ret_24h", "rv_24h"]).sort_values("max_abs").tail(12)
yp = np.arange(len(sv))
a.barh(yp - .2, sv.vs_trailing_ret, .4, color=PAL[0], label="vs trailing return")
a.barh(yp + .2, sv.vs_trailing_vol, .4, color=PAL[3], label="vs trailing vol")
a.axvline(0, color=GRAY, lw=.8)
a.axvline(-.5, color="k", ls="--", lw=1.0)
a.axvline(.5, color="k", ls="--", lw=1.0)
a.set_yticks(yp)
a.set_yticklabels(sv.index, fontsize=7)
a.set_xlim(-1, 1)
a.set_title("contamination screen")
a.legend(fontsize=7)
cellplot(fig, 1, "dataset")
