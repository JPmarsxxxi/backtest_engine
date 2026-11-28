# Cell 3 — WALK-FORWARD probability forecast, then check it against what actually happened.
#
# This is the user's spec, literally:
#   "at day 1 calculate the probability of btc going up down sideways (3 probs) on day 2 with all
#    info and data WITHOUT LOOKING AT DAY 2, then after that check day 2 did actually move with
#    what the prob said"
#
# Difference from cells 1-2: those counted frequencies over the WHOLE training period at once
# (hindsight). This makes a fresh forecast every single day using only the past, then scores it.
#
# Sub-claim: "A probability forecast built only from past outcomes predicts the next day better
#             than the best possible CONSTANT forecast."
#
# Decision rule, PRE-COMMITTED before running:
#   SUPPORTED    if >=1 estimator has Brier skill > 0 vs the hindsight constant
#                AND the forecast->outcome slope CI excludes 0.
#   REFUTED      if every skill score <= 0 AND the forecasts barely move (sd of P(up) < 1.0pp)
#                -> there is nothing to calibrate, which is a real and boring answer.
#   INCONCLUSIVE otherwise.
#
# NOTHING here touches VAL, TEST or the sealed range. TRAIN only.

import os
import sys
import glob

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from cellplot import cellplot, PAL, GRAY, setup  # noqa: E402
setup()
import matplotlib.pyplot as plt  # noqa: E402

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
TRAIN = ("2017-08-18", "2023-03-19")          # SPLITS.md
COST_BP = 0.129135 + 6.50 + 8.22              # x098: spread + commission + one daily rollover
COST = COST_BP / 1e4
WARMUP = 365                                  # score only after every estimator has a full window
WINDOWS = [("expanding", None), ("365d", 365), ("90d", 90), ("30d", 30)]

# =================================================================================================
# 1. Daily closes, TRAIN only  (same construction as cell_01b: last 1m close of each UTC day)
# =================================================================================================
files = [f for f in sorted(glob.glob(os.path.join(DATA, "binance_btcusdt_1m", "*.parquet")))
         if TRAIN[0] <= os.path.basename(f)[:10] <= TRAIN[1]]
rows = []
for f in files:
    d = pd.read_parquet(f, columns=["close"])
    if len(d) == 0:
        continue
    last = d.index[-1]
    if (1439 - (last.hour * 60 + last.minute)) > 60:      # no valid close at the boundary
        continue                                          # (drops 2018-02-08 only)
    rows.append((pd.Timestamp(os.path.basename(f)[:10]), d["close"].iloc[-1]))

px = pd.DataFrame(rows, columns=["date", "close"]).set_index("date").sort_index()["close"]
r = px.pct_change().dropna()

# outcome classes, net of cost: 0 = up, 1 = side, 2 = down
y = np.where(r.values > COST, 0, np.where(r.values < -COST, 2, 1))
dates = r.index
n_days = len(y)
print(f"TRAIN daily returns: {n_days}  {dates[0].date()} -> {dates[-1].date()}")
print(f"realised class mix:  up {100*(y==0).mean():.2f}%  side {100*(y==1).mean():.2f}%  down {100*(y==2).mean():.2f}%")

# =================================================================================================
# 2. The forecast.  For each day t, use ONLY outcomes[0..t] to predict day t+1.
#
#    P(class k) = (count of k in the window + 1) / (window length + 3)
#
#    The +1 / +3 is a flat Dirichlet(1,1,1) prior — Bayesian updating in its simplest form.
#    Day 1 says 33/33/33 because we know nothing; the data washes the prior out as evidence
#    accumulates.  A rolling window additionally lets the estimate ADAPT if the market changes.
#
#    Look-ahead check: forecast at index t is built from y[:t+1] and scored against y[t+1].
#    Day t+1 is never inside the window that produced its own forecast.
# =================================================================================================
fc = {}
for name, w in WINDOWS:
    P = np.full((n_days, 3), np.nan)
    for t in range(n_days - 1):
        lo = 0 if w is None else max(0, t + 1 - w)
        win = y[lo:t + 1]
        counts = np.bincount(win, minlength=3)
        P[t + 1] = (counts + 1) / (len(win) + 3)           # stored at the day it PREDICTS
    fc[name] = P

score_idx = np.arange(WARMUP, n_days)                      # common evaluation sample
y_eval = y[score_idx]
Y = np.zeros((len(score_idx), 3))                          # one-hot truth
Y[np.arange(len(score_idx)), y_eval] = 1

# =================================================================================================
# 3. Benchmark: the best CONSTANT forecast, computed WITH hindsight over the whole eval sample.
#    This is deliberately the hardest fair benchmark — if a walk-forward forecast cannot beat a
#    constant that was allowed to peek, the probability does not usefully move.
# =================================================================================================
const = Y.mean(axis=0)
brier_const = float(np.mean(np.sum((np.tile(const, (len(score_idx), 1)) - Y) ** 2, axis=1)))
print(f"\nhindsight-constant benchmark: up {100*const[0]:.2f}% side {100*const[1]:.2f}% down {100*const[2]:.2f}%"
      f"   Brier {brier_const:.5f}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return 100 * (c - h), 100 * (c + h)


# =================================================================================================
# 4. Score each estimator: Brier, skill vs the constant, how much the forecast MOVES, and the
#    slope of realised-vs-predicted (the calibration slope; 1.0 = perfectly calibrated).
# =================================================================================================
summary = []
for name, _ in WINDOWS:
    P = fc[name][score_idx]
    brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
    skill = 1 - brier / brier_const
    pup = P[:, 0]
    up_actual = (y_eval == 0).astype(float)
    # OLS slope of the 0/1 outcome on the forecast, with its standard error
    X = np.c_[np.ones(len(pup)), pup]
    beta, *_ = np.linalg.lstsq(X, up_actual, rcond=None)
    resid = up_actual - X @ beta
    s2 = resid @ resid / (len(pup) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    summary.append({"estimator": name, "Brier": brier, "skill_vs_const": skill,
                    "P(up) mean %": 100 * pup.mean(), "P(up) sd pp": 100 * pup.std(),
                    "P(up) min %": 100 * pup.min(), "P(up) max %": 100 * pup.max(),
                    "cal_slope": beta[1], "slope_se": se, "slope_t": beta[1] / se})

s = pd.DataFrame(summary).set_index("estimator")
print(f"\nWALK-FORWARD SCORES  (evaluated on {len(score_idx)} days, {dates[WARMUP].date()} -> {dates[-1].date()})")
print(s.round(4).to_string())
print("\n  skill_vs_const > 0  => beats a constant that was allowed to peek at the answer")
print("  cal_slope = 1.0     => when it says 55%, it happens 55% of the time")
print("  P(up) sd            => how much the forecast actually MOVES. Near zero = nothing to calibrate.")

# =================================================================================================
# 5. The direct answer to "did day 2 actually move like the prob said": group days by what was
#    forecast, then look at what fraction really went up in each group.
# =================================================================================================
print("\nRELIABILITY — group the days by forecast, check what actually happened")
rel = {}
for name, _ in WINDOWS:
    pup = fc[name][score_idx][:, 0]
    up_actual = (y_eval == 0)
    try:
        bins = pd.qcut(pup, 5, labels=False, duplicates="drop")
    except ValueError:
        bins = np.zeros(len(pup), dtype=int)
    tb = []
    for b in np.unique(bins):
        m = bins == b
        k, nn = int(up_actual[m].sum()), int(m.sum())
        lo, hi = wilson(k, nn)
        tb.append((100 * pup[m].mean(), 100 * k / nn, lo, hi, nn))
    rel[name] = tb
    print(f"\n  {name}:")
    print(f"    {'forecast %':>11}{'actual %':>10}{'95% CI':>18}{'n':>7}")
    for f_, a_, lo, hi, nn in tb:
        hit = "ok" if lo <= f_ <= hi else "MISS"
        print(f"    {f_:>11.2f}{a_:>10.2f}   [{lo:5.1f},{hi:5.1f}]{nn:>7}   {hit}")

# =================================================================================================
# 6. Verdict against the pre-committed rule
# =================================================================================================
any_skill = (s["skill_vs_const"] > 0).any()
slope_ok = ((s["cal_slope"] - 1.96 * s["slope_se"] > 0) | (s["cal_slope"] + 1.96 * s["slope_se"] < 0)).any()
flat = (s["P(up) sd pp"] < 1.0).all()
verdict = ("SUPPORTED" if (any_skill and slope_ok)
           else ("REFUTED" if ((not any_skill) and flat) else "INCONCLUSIVE"))
print("\n--- pre-committed decision rule ---")
print(f"  any estimator with skill > 0 vs hindsight constant .... {bool(any_skill)}")
print(f"  any calibration slope with CI excluding 0 ............. {bool(slope_ok)}")
print(f"  all forecasts effectively flat (sd < 1.0pp) .......... {bool(flat)}")
print(f"  VERDICT: {verdict}")

# =================================================================================================
# 7. Plot
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

lim = [min(min(t[0] for t in rel[n]) for n, _ in WINDOWS) - 2,
       max(max(t[0] for t in rel[n]) for n, _ in WINDOWS) + 2]
ax[0].plot(lim, lim, color=GRAY, ls="--", lw=1.2, label="perfect calibration")
for i, (name, _) in enumerate(WINDOWS):
    tb = rel[name]
    ax[0].errorbar([t[0] for t in tb], [t[1] for t in tb],
                   yerr=[[t[1] - t[2] for t in tb], [t[3] - t[1] for t in tb]],
                   marker="o", capsize=3, lw=1.4, color=PAL[i], label=name)
ax[0].set_xlabel("forecast P(up), %")
ax[0].set_ylabel("what actually happened, %")
ax[0].set_title("Did day 2 move the way the probability said?\npoints on the dashed line = the forecast was right")
ax[0].legend(frameon=False, fontsize=9)

for i, (name, _) in enumerate(WINDOWS):
    ax[1].plot(dates[score_idx], 100 * fc[name][score_idx][:, 0], color=PAL[i], lw=1.1, label=name)
ax[1].axhline(100 * const[0], color=GRAY, ls="--", lw=1.2, label="hindsight constant")
ax[1].set_xlabel("date")
ax[1].set_ylabel("forecast P(up), %")
ax[1].set_title("Does the forecast move at all?\na flat line means there is nothing to calibrate")
ax[1].legend(frameon=False, fontsize=9, ncol=2)

fig.tight_layout()
os.chdir(r"C:\Users\User\backtest_engine\backtest_engine2\notebooks\x099_prob_ev_btc")
cellplot(fig, 3, "walkforward_calibration")
