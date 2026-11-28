# === Cell 7b — audit the cost charge and the rollover dodge ===================================
# 1. cost per round trip is 0.265 bp, but a clean in-and-out should be half-spread x2 + commission
#    x2 = 0.0662*2 + 0.025*2 = 0.183 bp. Where does the extra come from?
# 2. THE DODGE IS CHECKED IN MINUTES BUT THE HOLD IS COUNTED IN BARS. The panel has 431 gaps over
#    5 minutes, so a 60-BAR hold can span more than 60 wall-clock minutes and cross Athens midnight
#    despite the entry check. If any trade crosses, swap is owed and the engine charges none.
import numpy as np, pandas as pd

w = res2.weights[SYM]; tr = res2.trades[SYM]; c = res2.costs
side = np.sign(w.values); chg = np.r_[True, side[1:] != side[:-1]]
seg = np.cumsum(chg) - 1
Dm = pd.DataFrame({"side": side, "seg": seg}, index=w.index)
Dm = Dm[Dm.side != 0]
n_rt = Dm.seg.nunique()

print("1. COST COMPOSITION")
traded = tr.abs().sum()
print(f"   total cost ${c.sum():,.2f} over {n_rt:,} round trips = "
      f"{c.sum()/n_rt/CAP*1e4:.3f} bp each")
print(f"   implied cost as a fraction of value traded: {c.sum()/traded*1e4:.4f} bp")
print(f"   measured half-spread median {half[SYM].median():.4f} bp -> a clean entry+exit is "
      f"{half[SYM].median()*2:.4f} bp spread + {comm_bps_per_side*2:.4f} commission "
      f"= {half[SYM].median()*2 + comm_bps_per_side*2:.4f} bp")
wchg = (w.diff().abs() > 1e-9); trnz = (tr.abs() > 1e-9); held = w.abs() > 1e-9
drift = trnz & held & ~wchg
print(f"   cost on DRIFT legs ${c[drift].sum():,.2f} ({c[drift].sum()/c.sum():.1%} of all cost)")
print(f"   cost on real entries/exits ${c[~drift].sum():,.2f} = "
      f"{c[~drift].sum()/n_rt/CAP*1e4:.3f} bp per round trip")

print("\n2. DID ANY TRADE CROSS THE ROLLOVER? (dodge is minute-based, hold is bar-based)")
ath = w.index.tz_convert("Europe/Athens")
day_id = np.asarray(ath.normalize().view("int64"))
g = Dm.groupby("seg")
first_i = g.apply(lambda s: w.index.get_loc(s.index[0]))
last_i = g.apply(lambda s: w.index.get_loc(s.index[-1]))
crossed, spans = 0, []
for a_, b_ in zip(first_i.values, last_i.values):
    spans.append((w.index[b_] - w.index[a_]).total_seconds() / 60)
    if day_id[a_] != day_id[b_]:
        crossed += 1
spans = np.array(spans)
print(f"   round trips crossing Athens midnight: {crossed:,} of {n_rt:,} ({crossed/n_rt:.2%})")
print(f"   wall-clock span of a 60-bar hold: median {np.median(spans):.0f} min, "
      f"p99 {np.percentile(spans,99):.0f}, max {spans.max():.0f}")
if crossed:
    owed = crossed * 8.2 / n_rt
    print(f"   UNCHARGED SWAP: {crossed} x 8.2 bp = {owed:.3f} bp per round trip")
    print(f"   net would go {res2.pnl.sum()/n_rt/CAP*1e4:+.3f} -> "
          f"{res2.pnl.sum()/n_rt/CAP*1e4 - owed:+.3f} bp")
else:
    print("   dodge held: no swap owed")
