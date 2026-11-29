# === Cell 4c — isolate the contradiction ======================================================
# 4b established: drift-rebalancing is NUMEROUS but NEGLIGIBLE ($20-100 trades on a $100k
# position, ~$0 cost), and the accounting reconciles (engine gross ~ sum(ret*w.shift(1)) ~
# offline entry/exit on the SAME path). So the disagreement is not accounting - the POSITION PATH
# ITSELF loses money in the engine while the offline study says it wins.
#
# Two candidates left:
#   (C) PRICE SERIES. The engine prices on the FTMO MID. Cell 1 flagged Roll embedding 0.69bp in
#       that mid vs 0.066bp quoted (10.5x) - i.e. heavy 1-min reversion. A CONTINUATION bet priced
#       on a strongly reverting series would lose, while the same bet on Binance closes wins.
#   (D) BAR SELECTION. The engine's weight path picks different bars than the offline episode set.
# Price the SAME engine weight path three ways, and compare the bar sets directly.
import numpy as np, pandas as pd

w = result.weights[SYM]
idx = w.index
ftmo_mid = prices[SYM].reindex(idx)
binance  = pd.Series(j["close"].values, index=j.index).reindex(idx)
bid_s    = pd.Series(j["bid"].values,  index=j.index).reindex(idx)
ask_s    = pd.Series(j["ask"].values,  index=j.index).reindex(idx)

side = np.sign(w.values)
chg  = np.r_[True, side[1:] != side[:-1]]
seg  = np.cumsum(chg) - 1
D = pd.DataFrame({"side": side, "seg": seg}, index=idx)
D = D[D.side != 0]

def price_path(px, label):
    q = D.join(px.rename("p"))
    g = q.groupby("seg")
    r = (g.p.last() / g.p.first() - 1) * 1e4 * g.side.first()
    print(f"  {label:<26}{r.mean():>9.3f}{r.sum():>12.0f}{len(r):>9,}"
          f"{np.mean(r>0):>8.1%}")
    return r

print("(C) SAME engine weight path, priced three ways")
print(f"  {'series':<26}{'bp/trade':>9}{'total bp':>12}{'trades':>9}{'win%':>8}")
r_ftmo = price_path(ftmo_mid, "FTMO mid (engine used)")
r_binc = price_path(binance,  "Binance close")
print(f"  correlation of per-trade P&L, FTMO vs Binance: {r_ftmo.corr(r_binc):+.4f}")

# (D) does the engine pick the same bars as the offline episode detector?
av = feat[SYM].abs().values; sg = np.sign(feat[SYM].values)
hiv = hi_f[SYM].values; lov = lo_f[SYM].values
n = len(av); E, i = [], 0
while i < n:
    if np.isfinite(av[i]) and np.isfinite(hiv[i]) and av[i] >= hiv[i]:
        s0, k = sg[i], i
        while k+1 < n and np.isfinite(av[k+1]) and np.isfinite(lov[k+1]) \
                and av[k+1] >= lov[k+1] and sg[k+1] == s0:
            k += 1
        E.append((i, k, s0)); i = k + 1
    else:
        i += 1
off_side = pd.Series(0.0, index=feat.index)
for i0, i1, s0 in E:
    off_side.iloc[i0+1:i1+2] = s0            # offline: enter one bar AFTER the trigger
off_side = off_side.reindex(idx).fillna(0.0)
eng_side = pd.Series(side, index=idx)
agree = (np.sign(off_side.values) == np.sign(eng_side.values))
print(f"\n(D) BAR SELECTION vs the offline detector")
print(f"  bars where the two paths agree on side: {agree.mean():.2%}")
print(f"  offline in-position bars {int((off_side!=0).sum()):,} | "
      f"engine {int((eng_side!=0).sum()):,}")
print(f"  offline LONG {int((off_side>0).sum()):,} SHORT {int((off_side<0).sum()):,}  |  "
      f"engine LONG {int((eng_side>0).sum()):,} SHORT {int((eng_side<0).sum()):,}")
mism = np.where(~agree)[0][:5]
if len(mism):
    print(f"  first disagreements:")
    for k_ in mism:
        print(f"    {idx[k_]}  offline {off_side.iloc[k_]:+.0f}  engine {eng_side.iloc[k_]:+.0f}"
              f"  raw_imb[t] {feat[SYM].reindex(idx).iloc[k_]:+.4f}"
              f"  lagged_seen {panel._features['imb'][SYM].reindex(idx).iloc[k_]:+.4f}")

# price the OFFLINE path on FTMO mid, for a like-for-like
o = pd.DataFrame({"side": off_side.values, "p": ftmo_mid.values}, index=idx)
o = o[o.side != 0]
oc = np.r_[True, o.side.values[1:] != o.side.values[:-1]]
o["seg"] = np.cumsum(oc) - 1
go = o.groupby("seg")
ro = (go.p.last() / go.p.first() - 1) * 1e4 * go.side.first()
print(f"\n  OFFLINE path priced on FTMO mid: {ro.mean():+.3f} bp/trade over {len(ro):,} trades")
