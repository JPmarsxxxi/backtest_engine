# Cell 1b — EDA C1+C2 on TRAIN ONLY. Fixes two defects found in cell_01:
#   (1) the 1m archive has an 883-day hole (2023-03-20 -> 2025-08-18) that silently truncated the
#       sample. TRAIN is now declared to END at that boundary (SPLITS.md), so TRAIN is fully covered
#       by the 1m archive; VAL/TEST will come from the cross-validated hourly source when opened.
#   (2) the gap metric was wrong: "<1440 bars" flagged 6.96% when the question for a close-to-close
#       series is "does the day have a valid close at the boundary". Correct metric implemented here.
# Sub-claims (pre-committed in the cell_01 announcement, unchanged):
#   C1 supported if >=2000 clean days AND stall band < 50%; refuted if stall > 50%;
#      inconclusive if coverage gaps > 2%.
#   C2 read as SHAPE only: flat | monotone-decay | alternating.
import os, sys, glob
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup  # noqa: E402
setup()
import matplotlib.pyplot as plt  # noqa: E402

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
COST_BP = 0.129135 + 6.50 + 8.22          # x098 spread + commission + swap per rollover
COST = COST_BP / 1e4
CLOSE_TOL_MIN = 60                        # a day is valid if its last bar is within this of 23:59

SPLITS = {                                # SPLITS.md — declared before any estimator existed
    "train": ("2017-08-18", "2023-03-19"),
    "val":   ("2023-03-25", "2023-11-30"),
    "test":  ("2023-12-06", "2024-07-31"),
}


def load_daily(split="train", i_know_what_im_doing=False):
    """Daily UTC close-to-close for one declared split. REFUSES val/test unless explicitly
    overridden — SPLITS.md rule 5, a code-level guard rather than a remembered one."""
    if split != "train" and not i_know_what_im_doing:
        raise RuntimeError(
            f"split={split!r} is CLOSED (SPLITS.md). Opening it is a decision, not a default. "
            f"Pass i_know_what_im_doing=True only after that decision is made and recorded."
        )
    lo, hi = SPLITS[split]
    src = os.path.join(DATA, "binance_btcusdt_1m")
    files = [f for f in sorted(glob.glob(os.path.join(src, "*.parquet")))
             if lo <= os.path.basename(f)[:10] <= hi]
    rows = []
    for f in files:
        d = pd.read_parquet(f, columns=["close"])
        if len(d) == 0:
            continue
        last = d.index[-1]
        early_min = (1439 - (last.hour * 60 + last.minute))
        rows.append((pd.Timestamp(os.path.basename(f)[:10]), d["close"].iloc[-1], len(d), early_min))
    return pd.DataFrame(rows, columns=["date", "close", "n_bars", "close_early_min"]).set_index("date").sort_index()


raw = load_daily("train")

# ---- correct coverage metric: a valid day has a close at the boundary --------------------------
bad = raw["close_early_min"] > CLOSE_TOL_MIN
cal = pd.date_range(*SPLITS["train"], freq="D")
missing = len(cal) - len(raw)
gap_pct = 100.0 * (missing + int(bad.sum())) / len(cal)
print(f"TRAIN {SPLITS['train'][0]} -> {SPLITS['train'][1]}  ({len(cal)} calendar days)")
print(f"  day-files present ......... {len(raw)}   missing calendar days: {missing}")
print(f"  days short of 1440 bars ... {int((raw.n_bars < 1440).sum())}  (NOT a defect on its own)")
print(f"  days with NO valid close .. {int(bad.sum())}  {list(raw.index[bad].strftime('%Y-%m-%d'))}")
print(f"  -> coverage gaps .......... {gap_pct:.3f}%")
px = raw[~bad].copy()

r = px["close"].pct_change().dropna()
up_naive, up_net = (r > 0), (r > COST)
dn_net = (r < -COST)
stall = ~up_net & ~dn_net


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h_ = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return 100 * (c - h_), 100 * (c + h_)


n = len(r)
print(f"\nn = {n} daily returns  |  cost band +/-{COST_BP:.2f} bp\n")
print(f"{'state':<22}{'n':>7}{'share':>10}   95% Wilson CI")
for name, m in [("UP  r>0", up_naive), ("DOWN  r<=0", ~up_naive), ("", None),
                ("UP-NET  r>+cost", up_net), ("STALL  |r|<=cost", stall), ("DOWN-NET  r<-cost", dn_net)]:
    if m is None:
        print()
        continue
    k = int(m.sum()); lo_, hi_ = wilson(k, n)
    print(f"{name:<22}{k:>7}{100*k/n:>9.2f}%   [{lo_:.2f}, {hi_:.2f}]")

mean_bp = 1e4 * r.mean()
med_abs_bp = 1e4 * r.abs().median()
print(f"\nmean daily return {mean_bp:+.2f} bp   median |move| {med_abs_bp:.0f} bp"
      f"   cost/median|move| = {COST_BP/med_abs_bp:.1%}")

# ---- C2 era shape -----------------------------------------------------------------------------
yr = pd.DataFrame({"r": r, "y": r.index.year})
era = yr.groupby("y").apply(lambda g: pd.Series({
    "n": len(g), "P_up": 100*(g.r > 0).mean(), "P_upnet": 100*(g.r > COST).mean(),
    "P_stall": 100*(g.r.abs() <= COST).mean(), "P_dnnet": 100*(g.r < -COST).mean(),
    "mean_bp": 1e4*g.r.mean()}), include_groups=False)
print("\nERA TABLE (TRAIN only; 2017 and 2023 are partial years)")
print(era.round(2).to_string())

base = 100 * up_net.mean()
dev = era["P_upnet"] - base
sgn = np.sign(dev.values)
flips = int((sgn[1:] != sgn[:-1]).sum())
print(f"\nP(up-net) pooled {base:.2f}%  |  per-year deviation min {dev.min():+.2f}pp max {dev.max():+.2f}pp sd {dev.std():.2f}pp"
      f"  |  sign flips {flips}/{len(dev)-1}")
shape = "ALTERNATING (noise)" if flips >= 3 else ("flat" if dev.abs().max() < 3 else "monotone/trending")
print(f"decay-first shape read: {shape}")

print("\n--- pre-committed decision rule ---")
print(f"  n >= 2000 clean days ... {n}  -> {'PASS' if n >= 2000 else 'FAIL'}")
print(f"  stall band < 50% ....... {100*stall.mean():.2f}%  -> {'PASS' if stall.mean() < .5 else 'FAIL'}")
print(f"  gaps <= 2% ............. {gap_pct:.3f}%  -> {'PASS' if gap_pct <= 2 else 'INCONCLUSIVE'}")

# ---- plot -------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
ax[0].hist((r*100).clip(-15, 15), bins=140, color=PAL[0], alpha=.85, edgecolor="none")
ax[0].axvspan(-COST_BP/100, COST_BP/100, color=GRAY, alpha=.55, zorder=3)
ax[0].axvline(0, color=GRAY, lw=1, ls="--")
ax[0].set_xlabel("daily return, % (clipped +/-15)"); ax[0].set_ylabel("days")
ax[0].set_title(f"Cost is {COST_BP/med_abs_bp:.0%} of a median day - the toll is not the constraint\n"
                f"up-net {100*up_net.mean():.1f}% / stall {100*stall.mean():.1f}% / down-net {100*dn_net.mean():.1f}%")
ax[0].annotate(f"+/-{COST_BP:.1f} bp", xy=(0, ax[0].get_ylim()[1]*.78), ha="center", fontsize=9, color="#52514e")

ax[1].plot(era.index, era["P_upnet"], marker="o", color=PAL[0], label="P(up-net)")
ax[1].plot(era.index, era["P_dnnet"], marker="o", color=PAL[5], label="P(down-net)")
ax[1].axhline(base, color=GRAY, ls="--", lw=1.2, label=f"pooled up-net {base:.1f}%")
ax[1].set_xlabel("year"); ax[1].set_ylabel("share of days, %")
ax[1].set_title(f"Era shape: {shape} - {flips} sign flips over {len(dev)} years")
ax[1].legend(frameon=False, fontsize=9)
fig.tight_layout()
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x099_prob_ev_btc")
cellplot(fig, 1, "base_rates_train")

# guard demo — proves the seal is enforced in code, not memory
try:
    load_daily("test")
except RuntimeError as e:
    print(f"\n[guard] load_daily('test') -> {e}")
