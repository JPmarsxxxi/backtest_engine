"""Poker lens: the same test, run slow.

Everything so far lived inside a single day, where the toll dominates and quote noise
swamps the signal. The arithmetic only improves with horizon: the rake is paid once per
trade whatever the holding period, while the move available grows with sqrt(time).

Structure : variance ratio at 2,3,5,10,20,60 days, against a null that shuffles daily
            returns WITHIN each calendar year - preserving each era's own volatility and
            destroying only the ordering. Same instrument that worked intraday.
Cost      : required capture = 5 * rake / sigma(horizon), using the MEASURED FTMO
            half-spread plus the computed commission. Only the 28 FX pairs have a
            measured FTMO rake; indices/commodities/metals get structure only, and are
            marked as such rather than guessed at.

45 symbols, 2000-2026, ~7,900 trading days each.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KS = [2, 3, 5, 10, 20, 60]
NPERM = 200
COMM_PER_LOT_RT = 5.0
rng = np.random.default_rng(41)

d = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff())
d = d.dropna(subset=["r"])
d["year"] = d.date.dt.year

# ---- rake, where it is measured -------------------------------------------------
specs = pd.read_parquet("data/ftmo_specs.parquet")
px = dict(zip(specs.symbol, specs.price))
last = d.groupby("symbol").close.last()
for k, v in list(px.items()):
    if (not np.isfinite(v)) or v == 0:
        px[k] = float(last.get(k, np.nan))


def usd_rate(b):
    if b == "USD":
        return 1.0
    if f"{b}USD" in px:
        return px[f"{b}USD"]
    if f"USD{b}" in px:
        return 1.0 / px[f"USD{b}"]
    return np.nan


prof = pd.read_parquet("data/ftmo_spread_profile.parquet")
sess = prof[prof.hour.between(7, 16)].groupby("pair").med_half_bp.median()
rake = {}
for p, half in sess.items():
    comm = COMM_PER_LOT_RT / (100000.0 * usd_rate(p[:3])) * 1e4
    if np.isfinite(comm):
        rake[p] = 2 * float(half) + comm


def vr_z(r, years, k):
    """variance ratio on non-overlapping k-day blocks, z against within-year shuffles"""
    n = len(r) // k * k
    x = r[:n]

    def vr(a):
        b = a.reshape(-1, k).sum(1)
        return b.var() / (k * a.var())

    obs = vr(x)
    yr = years[:n]
    null = np.empty(NPERM)
    idx = [np.flatnonzero(yr == y) for y in np.unique(yr)]
    for i in range(NPERM):
        a = x.copy()
        for ii in idx:
            a[ii] = rng.permutation(a[ii])
        null[i] = vr(a)
    return obs, (obs - null.mean()) / null.std(ddof=1)


rows = []
for sym, g in d.groupby("symbol"):
    r = g.r.to_numpy()
    yrs = g.year.to_numpy()
    sig1 = r.std() * 1e4
    for k in KS:
        obs, z = vr_z(r, yrs, k)
        req = (5 * rake[sym] / (sig1 * np.sqrt(k))) if sym in rake else np.nan
        rows.append(dict(symbol=sym, k=k, ndays=len(r), vr=obs, z=z,
                         sig1_bp=sig1, sig_k_bp=sig1 * np.sqrt(k),
                         rake_bp=rake.get(sym, np.nan), required=req))
T = pd.DataFrame(rows)
T.to_csv("lens_poker/q10_daily_vr.csv", index=False)

print("=== structure: z vs within-year shuffled null (negative = reverts, positive = trends) ===")
piv = T.pivot(index="symbol", columns="k", values="z")
print(piv.round(1).to_string())

print("\n=== how many of 45 symbols show real structure at each horizon? ===")
for k in KS:
    s = T[T.k == k]
    print(f"  k={k:2d} days:  |z|>2 in {int((s.z.abs() > 2).sum()):2d}/45   "
          f"z<-2 {int((s.z < -2).sum()):2d}   z>+2 {int((s.z > 2).sum()):2d}   "
          f"mean VR {s.vr.mean():.3f}")

print("\n=== the cost bar, FX only (required capture as a fraction of the horizon's move) ===")
fx = T[T.required.notna()]
print(fx.pivot(index="symbol", columns="k", values="required").mul(100).round(1).to_string())

print("\n=== strongest structure anywhere ===")
print(T.reindex(T.z.abs().sort_values(ascending=False).index)
       .head(15)[["symbol", "k", "vr", "z", "required"]].round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
im = axes[0].imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4)
axes[0].set_yticks(range(len(piv.index)))
axes[0].set_yticklabels(piv.index, fontsize=7)
axes[0].set_xticks(range(len(KS)))
axes[0].set_xticklabels(KS)
axes[0].set_xlabel("horizon (trading days)")
axes[0].set_title("structure at longer horizons\n(blue reverts, red trends)")
plt.colorbar(im, ax=axes[0], label="z vs shuffled")

for sym, g in fx.groupby("symbol"):
    axes[1].plot(g.k, g.required * 100, lw=1, alpha=.6)
axes[1].axhline(100, c="r", ls="--", lw=1.2, label="100% of the move - impossible")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("horizon (trading days)")
axes[1].set_ylabel("% of the horizon's move needed to clear 5x")
axes[1].set_title("the cost bar falls with horizon (28 FX pairs)")
axes[1].grid(alpha=.25, which="both")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("lens_poker/q10_daily.png", dpi=115)
