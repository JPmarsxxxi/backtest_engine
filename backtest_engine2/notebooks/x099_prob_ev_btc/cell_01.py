# Cell 1 — EDA C1+C2: BTC daily base rates at three thresholds, and their era stability.
# Sub-claims:
#   C1 "P(up/down/stall) is estimable on BTC daily, and the cost band is wide enough to matter."
#   C2 "The base rate is STABLE across eras (decay-first shape: flat / monotone / alternating)."
# Decision rule (pre-committed, cell_01 announcement):
#   C1 supported if >=2000 clean days AND stall band < 50% of days; refuted if stall > 50%;
#      inconclusive if coverage gaps > 2% of days.
#   C2 read as shape only (no pass/fail): flat | monotone-decay | alternating.
import os, sys, glob
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup  # noqa: E402
setup()

import matplotlib.pyplot as plt  # noqa: E402

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
SRC = os.path.join(DATA, "binance_btcusdt_1m")
OPEN_FROM, OPEN_TO = "2017-08-17", "2024-07-31"      # _SEALED_HOLDOUT.md: sealed from 2024-08-01
COST_BP = 0.129135 + 6.50 + 8.22                     # spread(x098) + commission + swap/rollover
COST = COST_BP / 1e4

# ---- load 1m -> daily UTC close-to-close, open range only -------------------------------------
files = sorted(glob.glob(os.path.join(SRC, "*.parquet")))
files = [f for f in files if OPEN_FROM <= os.path.basename(f)[:10] <= OPEN_TO]
rows = []
for f in files:
    d = pd.read_parquet(f, columns=["close"])
    if len(d) == 0:
        continue
    rows.append((pd.Timestamp(os.path.basename(f)[:10]), d["close"].iloc[-1], len(d)))
px = pd.DataFrame(rows, columns=["date", "close", "n_bars"]).set_index("date").sort_index()

# ---- coverage / gap audit ---------------------------------------------------------------------
cal = pd.date_range(px.index.min(), px.index.max(), freq="D")
missing_days = len(cal) - len(px)
short_days = int((px["n_bars"] < 1440).sum())
gap_pct = 100.0 * (missing_days + short_days) / len(cal)

# ---- cross-validate against the independently-banked hourly series ----------------------------
h = pd.read_parquet(os.path.join(DATA, "binance_hourly.parquet"))
h = h[h["symbol"] == "BTCUSDT"].copy()
h["t"] = pd.to_datetime(h["open_time"], utc=True)
hd = h.set_index("t")["close"].resample("1D").last()
hd.index = hd.index.tz_localize(None)
ov = px["close"].reindex(hd.index).dropna()
ov2 = hd.reindex(ov.index)
both = pd.concat([ov, ov2], axis=1).dropna()
xval_maxdiff_bp = float((np.abs(both.iloc[:, 0] / both.iloc[:, 1] - 1) * 1e4).max()) if len(both) else np.nan

# ---- returns and the three states -------------------------------------------------------------
r = px["close"].pct_change().dropna()
up_naive = (r > 0)
up_net = (r > COST)
dn_net = (r < -COST)
stall = ~up_net & ~dn_net


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h_ = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (100 * (c - h_), 100 * (c + h_))


n = len(r)
print(f"BTCUSDT daily, UTC close-to-close  |  {r.index.min().date()} -> {r.index.max().date()}  |  n = {n}")
print(f"coverage: {len(px)} day-files, {missing_days} calendar days missing, {short_days} short (<1440 bars) -> gaps {gap_pct:.3f}%")
print(f"cross-check vs banked binance_hourly on {len(both)} overlapping days: max |diff| = {xval_maxdiff_bp:.3f} bp")
print(f"cost band = +/-{COST_BP:.2f} bp  (spread 0.129 + commission 6.50 + swap 8.22 per rollover)\n")

tbl = []
for name, mask in [("UP  r>0", up_naive), ("DOWN r<=0", ~up_naive), ("---", None),
                   ("UP-NET  r>+cost", up_net), ("STALL  |r|<=cost", stall), ("DOWN-NET r<-cost", dn_net)]:
    if mask is None:
        tbl.append(("", "", "", ""))
        continue
    k = int(mask.sum())
    lo, hi = wilson(k, n)
    tbl.append((name, f"{k}", f"{100*k/n:6.2f}%", f"[{lo:.2f}, {hi:.2f}]"))
print(f"{'state':<20}{'n':>7}{'share':>10}   95% Wilson CI")
for a, b, c, d_ in tbl:
    print(f"{a:<20}{b:>7}{c:>10}   {d_}")

# ---- C2: era stability, year by year ----------------------------------------------------------
yr = pd.DataFrame({"r": r, "y": r.index.year})
era = yr.groupby("y").apply(lambda g: pd.Series({
    "n": len(g),
    "P_up": 100 * (g.r > 0).mean(),
    "P_upnet": 100 * (g.r > COST).mean(),
    "P_stall": 100 * ((g.r.abs() <= COST)).mean(),
    "P_dnnet": 100 * (g.r < -COST).mean(),
    "mean_bp": 1e4 * g.r.mean(),
}), include_groups=False)
print("\nERA TABLE (decay-first shape read)")
print(era.round(2).to_string())

base_upnet = 100 * up_net.mean()
dev = era["P_upnet"] - base_upnet
print(f"\nP(up-net) base = {base_upnet:.2f}%   per-year deviation: min {dev.min():+.2f}pp  max {dev.max():+.2f}pp  sd {dev.std():.2f}pp")
sgn = np.sign(dev.values)
flips = int((sgn[1:] != sgn[:-1]).sum())
print(f"sign flips of the deviation across {len(dev)} years: {flips}")

# ---- verdict against the pre-committed rule ---------------------------------------------------
stall_pct = 100 * stall.mean()
print("\n--- pre-committed decision rule ---")
print(f"  n >= 2000 clean days ......... {n} -> {'PASS' if n >= 2000 else 'FAIL'}")
print(f"  stall band < 50% ............. {stall_pct:.2f}% -> {'PASS' if stall_pct < 50 else 'FAIL'}")
print(f"  gaps <= 2% ................... {gap_pct:.3f}% -> {'PASS' if gap_pct <= 2 else 'INCONCLUSIVE'}")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))

rb = (r * 100).clip(-15, 15)
ax[0].hist(rb, bins=140, color=PAL[0], alpha=0.85, edgecolor="none")
ax[0].axvspan(-COST_BP / 100, COST_BP / 100, color=GRAY, alpha=0.45, zorder=3)
ax[0].axvline(0, color=GRAY, lw=1.0, ls="--")
ax[0].set_xlabel("daily return, % (clipped +/-15)")
ax[0].set_ylabel("days")
ax[0].set_title(f"The cost band swallows {stall_pct:.0f}% of days\n"
                f"up-net {100*up_net.mean():.1f}% / stall {stall_pct:.1f}% / down-net {100*dn_net.mean():.1f}%")
ax[0].annotate(f"+/-{COST_BP:.1f} bp\ncost band", xy=(0, ax[0].get_ylim()[1] * 0.72),
               ha="center", fontsize=9, color="#52514e")

ax[1].plot(era.index, era["P_upnet"], marker="o", color=PAL[0], label="P(up-net)")
ax[1].plot(era.index, era["P_dnnet"], marker="o", color=PAL[5], label="P(down-net)")
ax[1].axhline(base_upnet, color=GRAY, ls="--", lw=1.2, label=f"pooled up-net {base_upnet:.1f}%")
ax[1].set_xlabel("year")
ax[1].set_ylabel("share of days, %")
ax[1].set_title(f"Era shape: {flips} sign flips of the deviation over {len(dev)} years")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x099_prob_ev_btc")
cellplot(fig, 1, "base_rates_and_eras")
