"""Poker lens: the two sleeves on one axis at last.

q10 found the strongest daily mean reversion in the equity indices; q12 measured their
spreads for the first time. Now the comparison that has never been possible: structure
against FULL cost (spread + commission + accumulated swap) by holding period, for 28 FX
pairs and 17 index/commodity tables together.

Cost honesty:
  FX      spread MEASURED (10d ticks), commission MEASURED ($5/lot rt, formula validated
          on 5 pairs), swap from the account spec
  indices spread MEASURED (10d ticks, q12), commission verified $0 on US500 only - the
          rest are computed at $0 and flagged as FLOORS, swap from the account spec
  neither models the Wednesday triple swap, so long horizons are optimistic
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KS = np.array([1, 2, 3, 5, 10, 20, 40, 60])
COMM_PER_LOT_RT = 5.0

specs = pd.read_parquet("data/ftmo_specs.parquet").set_index("symbol")
d = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff())
sig1 = (d.groupby("symbol").r.std() * 1e4).rename("sig1_bp")
last = d.groupby("symbol").close.last()

px = dict(zip(specs.index, specs.price))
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


# ---- half-spreads from both measurements ---------------------------------------
fx = pd.read_parquet("data/ftmo_spread_profile.parquet")
half_fx = fx[fx.hour.between(7, 16)].groupby("pair").med_half_bp.median()
ix = pd.read_parquet("lens_poker/q12_index_spreads.parquet")
half_ix = ix.groupby(["panel", "symbol"]).med_half_bp.median()

rows = []
for p, h in half_fx.items():
    if p not in specs.index or p not in sig1.index:
        continue
    comm = COMM_PER_LOT_RT / (float(specs.loc[p, "contract_size"]) * usd_rate(p[:3])) * 1e4
    rows.append(dict(panel=p, ftmo=p, sleeve="FX", half_bp=float(h), comm_bp=comm,
                     comm_known=True))
for (panel, sym), h in half_ix.items():
    if panel not in sig1.index or sym not in specs.index:
        continue
    rows.append(dict(panel=panel, ftmo=sym, sleeve="Index/Cmdty", half_bp=float(h),
                     comm_bp=0.0, comm_known=(sym == "US500.cash")))
U = pd.DataFrame(rows)

# ---- swap in bp per night, both sides ------------------------------------------
def swap_bp(sym):
    point = float(specs.loc[sym, "point"])
    price = px.get(sym, np.nan)
    if not np.isfinite(price) or price <= 0:
        return np.nan
    sl = float(specs.loc[sym, "swap_long"]) * point / price * 1e4
    ss = float(specs.loc[sym, "swap_short"]) * point / price * 1e4
    return (sl + ss) / 2


U["swap_night_bp"] = U.ftmo.map(swap_bp)
U["sig1_bp"] = U.panel.map(sig1)
U = U.dropna(subset=["swap_night_bp", "sig1_bp"])
U = U[U.half_bp < 20]                                  # NATGAS is not a market

out = []
for _, r in U.iterrows():
    once = 2 * r.half_bp + r.comm_bp
    for k in KS:
        total = once - k * r.swap_night_bp
        out.append(dict(panel=r.panel, sleeve=r.sleeve, k=int(k), once_bp=once,
                        total_bp=total, comm_known=r.comm_known,
                        required=5 * total / (r.sig1_bp * np.sqrt(k))))
C = pd.DataFrame(out)
C.to_csv("lens_poker/q13_required.csv", index=False)

best = C.loc[C.groupby("panel").required.idxmin()].set_index("panel")

V = pd.read_csv("lens_poker/q10_daily_vr.csv")
V = V.rename(columns={"symbol": "panel"})
strongest = V.loc[V.groupby("panel").z.idxmin()].set_index("panel")   # most reverting cell

R = pd.DataFrame({
    "sleeve": best.sleeve, "best_k": best.k, "required_pct": best.required * 100,
    "swap_night_bp": U.set_index("panel").swap_night_bp,
    "comm_known": best.comm_known,
    "best_vr": strongest.vr, "best_vr_k": strongest.k, "best_z": strongest.z,
}).dropna(subset=["best_z"]).sort_values("required_pct")

print("=== cheapest achievable cost bar, and the structure that pair actually has ===")
print(R.round(3).to_string())

print("\n=== by sleeve ===")
print(R.groupby("sleeve").agg(n=("required_pct", "size"),
                              med_required=("required_pct", "median"),
                              med_bestk=("best_k", "median"),
                              med_z=("best_z", "median")).round(2).to_string())

print("\n=== the cells where structure and cheapness might actually coincide ===")
cand = R[(R.required_pct < 10) & (R.best_z < -2)]
print(cand.round(3).to_string() if len(cand) else "  none")

fig, ax = plt.subplots(figsize=(11, 7.5))
for sl, c, m in [("FX", "#3b6ea5", "o"), ("Index/Cmdty", "#c0504d", "s")]:
    s = R[R.sleeve == sl]
    ax.scatter(s.required_pct, -s.best_z, c=c, marker=m, s=55, label=sl, alpha=.85)
    for i, r in s.iterrows():
        ax.annotate(i, (r.required_pct, -r.best_z), fontsize=6.5,
                    xytext=(3, 2), textcoords="offset points")
ax.axhline(2, ls="--", c="k", lw=1)
ax.axvline(10, ls="--", c="k", lw=1)
ax.set_xscale("log")
ax.set_xlabel("cost bar at its cheapest holding period (% of the move needed)")
ax.set_ylabel("strength of mean reversion  (-z vs shuffled null)")
ax.set_title("Structure against rake, both sleeves, full cost including swap\n"
             "top-left = cheap AND structured (the only quadrant worth anything)")
ax.legend(fontsize=9)
ax.grid(alpha=.25)
plt.tight_layout()
plt.savefig("lens_poker/q13_combined.png", dpi=115)
