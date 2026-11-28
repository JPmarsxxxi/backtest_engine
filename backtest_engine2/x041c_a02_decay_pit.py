"""A02 cheap book: (1) the decay check, (2) PIT cheapest-N selection instead of hardcoded names.

(1) DECAY-FIRST. 42-year sample spanning eras whose stale-open rate runs 74% (1970s) to 1.7% (2020s).
    Does the edge survive post-2015?

(2) PIT SELECTION. Hardcoding CHEAP5 uses a 2026 spread snapshot to pick names for 1982 - look-ahead.
    Instead: at each date rank names by TRAILING Roll (1984) effective spread (past data only) and
    trade the cheapest N. Ranking is point-in-time; the cost LEVEL charged is still the measured 2026
    per-symbol spread, because no historical spread series exists on disk. Stated, not hidden.
"""
import os
import numpy as np
import pandas as pd

pd.set_option("future.no_silent_downcasting", True)
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
CUTOFF = pd.Timestamp("2024-12-31")
ROLL_WIN = 252          # trailing window for the Roll spread estimate

eq = pd.read_parquet(os.path.join(DATA, "ftmo_equities.parquet"))
eq.index = pd.to_datetime(eq.index)
names = sorted({c[0] for c in eq.columns})

# ---- per-name daily frame -----------------------------------------------------------------------
frames = {}
for n in names:
    try:
        o, h, l, c = eq[(n, "open")], eq[(n, "high")], eq[(n, "low")], eq[(n, "close")]
    except KeyError:
        continue
    d = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna()
    d = d[d.index <= CUTOFF]
    if len(d) < 500:
        continue
    pc = d["c"].shift(1)
    d["stale_next"] = (d["o"] == pc).shift(-1).fillna(True).astype(bool)
    d["ivol"] = (d["h"] - d["l"]) / d["c"] * 1e4
    d["on"] = (d["o"].shift(-1) / d["c"] - 1.0) * 1e4
    # trailing Roll half-spread, past data only (shifted so date t uses <= t-1)
    dp = d["c"].diff()
    cov = dp.rolling(ROLL_WIN).apply(
        lambda x: pd.Series(x).autocorr(1) * pd.Series(x).var() if len(x.dropna()) > 10 else np.nan,
        raw=False)
    roll = np.sqrt(np.where(cov < 0, -cov, np.nan)) / d["c"] * 1e4
    d["roll_half"] = pd.Series(roll, index=d.index).shift(1)
    frames[n] = d

# ---- measured cost level (2026 snapshot) ---------------------------------------------------------
sp = pd.read_parquet(os.path.join(DATA, "ftmo_equity_spread_profile.parquet"))
rt = (sp[sp.ny_hour.between(15, 16)].groupby("symbol").median_half_bp.median()
      + sp[sp.ny_hour.between(9, 10)].groupby("symbol").median_half_bp.median()).dropna()

# ---- pooled panel with per-name ivol quintile ----------------------------------------------------
p = pd.concat([f.assign(name=n) for n, f in frames.items()])
p = p[~p.stale_next].copy()
p["q"] = p.groupby("name")["ivol"].transform(lambda s: pd.qcut(s, 5, labels=False,
                                                               duplicates="drop"))
top = p[p.q == 4].copy()
top["rt_bp"] = top.name.map(rt)
top = top.dropna(subset=["rt_bp"])
top["net"] = top.on - top.rt_bp


def book(df, label):
    """Equal-weight across whatever fired that night."""
    if not len(df):
        print(f"  {label:<22} (no trades)"); return
    per_night = df.groupby(df.index)["net"].mean()
    yrs = (df.index.max() - df.index.min()).days / 365.25
    if yrs <= 0 or len(per_night) < 20:
        print(f"  {label:<22} (too short)"); return
    n_yr = len(per_night) / yrs
    mu, sd = per_night.mean(), per_night.std()
    sh = mu / sd * np.sqrt(n_yr)
    t = mu / (sd / np.sqrt(len(per_night)))
    g = df.on.mean(); c = df.rt_bp.mean()
    print(f"  {label:<22}{len(per_night):>6} nights{yrs:>6.1f}y{g:>9.2f}{c:>8.2f}"
          f"{mu:>9.2f}{g/c:>8.2f}x{mu*n_yr/100:>9.2f}%{sh:>8.2f}{t:>8.2f}")


HDR = (f"  {'':<22}{'nights':>6}{'':>7}{'yrs':>5}{'gross':>9}{'cost':>8}"
       f"{'net':>9}{'e/c':>9}{'ret/yr':>10}{'Sharpe':>8}{'t':>8}")

# ============================ 1. DECAY CHECK, fixed cheapest-5 ====================================
CHEAP5 = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
c5 = top[top.name.isin(CHEAP5)]
print("=" * 100)
print("1. DECAY CHECK - fixed cheapest-5 (the selected subset)")
print("=" * 100)
print(HDR)
book(c5, "full sample")
for lo, hi, lab in [(1900, 2000, "pre-2000"), (2000, 2010, "2000-2009"),
                    (2010, 2015, "2010-2014"), (2015, 2020, "2015-2019"),
                    (2020, 2025, "2020-2024")]:
    book(c5[(c5.index.year >= lo) & (c5.index.year < hi)], lab)
print()
book(c5[c5.index.year >= 2015], ">= 2015 (decay cut)")

# ============================ 2. PIT cheapest-N ===================================================
print()
print("=" * 100)
print("2. PIT SELECTION - cheapest N by TRAILING Roll spread, decided each day on past data only")
print("=" * 100)
top["rank"] = top.groupby(top.index)["roll_half"].rank(method="first")
avail = top.groupby(top.index)["roll_half"].transform("count")
for N in (3, 5, 10):
    pit = top[(top["rank"] <= N) & top.roll_half.notna()]
    print(f"\n  N={N}   (nights where at least one name had a Roll estimate)")
    print(HDR)
    book(pit, f"PIT cheapest-{N} full")
    book(pit[pit.index.year >= 2015], f"PIT cheapest-{N} >=2015")

print("\nbar is 5x on e/c; FTMO lever bar ~1.3 Sharpe")
print("NOTE: ranking is point-in-time (trailing Roll); the cost LEVEL charged is the 2026 measured")
print("      per-symbol spread, as no historical per-symbol spread series exists on disk.")
