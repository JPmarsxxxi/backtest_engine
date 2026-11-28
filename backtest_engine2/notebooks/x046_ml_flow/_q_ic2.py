# IC as a TIME SERIES, not one pooled number. The pooled IC says how strong the signal is on
# average; it says nothing about whether it is CONSISTENT. Given this arc's history of era-
# alternating effects (#045 C2: +36/-19/+79/-49/+14), consistency is the more informative half.
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier

print("{:<6}{:>10}{:>10}{:>9}{:>11}{:>12}{:>11}".format(
    "coin", "mean IC", "sd IC", "IC/sd", "% months +", "months", "pooled IC"))
MONTHLY = {}
for tag in ("BTC", "ETH", "SOL"):
    o = OUT[tag]
    tr, va = o["sp"] == 0, o["sp"] == 1
    act = tr & (o["y"] != 0)
    w = o["uq"][act] / o["uq"][act].mean()
    rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                                max_samples=min(float(o["uq"][act].mean()) * 3, .99),
                                random_state=7, n_jobs=-1)
    rf.fit(o["F"].values[act], (o["y"][act] == 1).astype(int), sample_weight=w)
    sig = rf.predict_proba(o["F"].values[va])[:, 1] - 0.5
    net = o["g"][va] - o["cost"][va]
    mo = pd.PeriodIndex(o["idx"][va], freq="M")
    df = pd.DataFrame({"sig": sig, "net": net, "mo": mo}).dropna()
    ics = df.groupby("mo").apply(
        lambda x: np.corrcoef(x.sig, x.net)[0, 1] if len(x) > 200 and x.sig.std() > 0 else np.nan,
        include_groups=False).dropna()
    MONTHLY[tag] = ics
    pooled = np.corrcoef(df.sig, df.net)[0, 1]
    print("{:<6}{:>+10.4f}{:>10.4f}{:>9.2f}{:>10.0f}%{:>12}{:>+11.4f}".format(
        tag, ics.mean(), ics.std(), ics.mean() / ics.std() if ics.std() else np.nan,
        (ics > 0).mean() * 100, len(ics), pooled))

print("\nmonth-by-month IC (the consistency picture the pooled number hides):")
allm = sorted(set().union(*[set(v.index) for v in MONTHLY.values()]))
print("{:<10}".format("month") + "".join("{:>9}".format(c) for c in ("BTC", "ETH", "SOL")))
for m in allm:
    print("{:<10}".format(str(m)) + "".join(
        "{:>+9.3f}".format(MONTHLY[c][m]) if m in MONTHLY[c].index else "{:>9}".format("-")
        for c in ("BTC", "ETH", "SOL")))

print("\nSIGN-STABILITY CHECK - the gate #045 and #035 both died at:")
for tag in ("BTC", "ETH", "SOL"):
    ics = MONTHLY[tag]
    yr = ics.groupby(ics.index.year).mean()
    print("   {:<5} by year: ".format(tag) + "  ".join("{} {:+.3f}".format(y, v) for y, v in yr.items())
          + "   -> {}".format("sign-STABLE" if (yr > 0).all() or (yr < 0).all() else "sign-FLIPS"))
print("\n   a real signal holds its sign across eras; the log killed #035 and the fire-triangle")
print("   interaction for exactly this - looking strong pooled while alternating underneath.")
