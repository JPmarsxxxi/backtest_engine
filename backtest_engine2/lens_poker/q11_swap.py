"""Poker lens: the rake has TWO parts, and they pull in opposite directions.

q10's cost bar counted only spread + commission - charged once per trade, so it falls
with horizon. FTMO also charges SWAP every night held, which GROWS with horizon. Swap is
the cost class that killed #024, #026 and #036, so a long-horizon result that ignores it
is not a result.

    total rake(k) = spread_rt + commission_rt + k * swap_per_night

Swap comes from ftmo_specs (points per night, per side) converted to bp. The per-side
asymmetry matters: a mean-reversion book is long some names and short others, so both
sides are reported and the SIGN of the position decides which one it pays.

Output: the horizon that minimises required capture per pair, and whether the structure
found in q10 sits anywhere near it.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMM_PER_LOT_RT = 5.0
KS = np.array([1, 2, 3, 5, 10, 20, 40, 60, 90, 120])

specs = pd.read_parquet("data/ftmo_specs.parquet")
d = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
last = d.groupby("symbol").close.last()
px = dict(zip(specs.symbol, specs.price))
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
half = prof[prof.hour.between(7, 16)].groupby("pair").med_half_bp.median()

d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff())
sig1 = d.groupby("symbol").r.std() * 1e4

sp = specs.set_index("symbol")
rows = []
for p, h in half.items():
    if p not in sp.index or p not in sig1.index:
        continue
    price = px.get(p, np.nan)
    if not np.isfinite(price) or price <= 0:
        continue
    point = float(sp.loc[p, "point"])
    csize = float(sp.loc[p, "contract_size"])
    # swap is quoted in POINTS per night per lot; convert to bp of notional
    sl = float(sp.loc[p, "swap_long"]) * point / price * 1e4
    ss = float(sp.loc[p, "swap_short"]) * point / price * 1e4
    comm = COMM_PER_LOT_RT / (csize * usd_rate(p[:3])) * 1e4
    once = 2 * float(h) + comm
    for k in KS:
        # a dollar-neutral reversion book pays the WORSE side on average; report both
        # plus the average of the two, which is what a long/short pair actually pays
        for side, sw in [("long", sl), ("short", ss), ("avg_both_legs", (sl + ss) / 2)]:
            total = once - k * sw          # swap is negative when charged
            rows.append(dict(pair=p, k=int(k), side=side, once_bp=once,
                             swap_night_bp=sw, total_bp=total,
                             sig_k=float(sig1[p]) * np.sqrt(k),
                             required=5 * total / (float(sig1[p]) * np.sqrt(k))))
T = pd.DataFrame(rows)
T.to_csv("lens_poker/q11_swap.csv", index=False)

print("=== swap per night, bp of notional (negative = you are charged) ===")
s = T[T.k == 1].pivot(index="pair", columns="side", values="swap_night_bp")
print(s.round(4).to_string())

avg = T[T.side == "avg_both_legs"]
print("\n=== required capture (% of the horizon's move) INCLUDING swap ===")
piv = avg.pivot(index="pair", columns="k", values="required").mul(100)
print(piv.round(1).to_string())

print("\n=== where is the cheapest horizon for each pair? ===")
best = avg.loc[avg.groupby("pair").required.idxmin()].set_index("pair")
noswap = T[(T.side == "avg_both_legs")].copy()
noswap["req_nosw"] = 5 * noswap.once_bp / noswap.sig_k
bn = noswap.loc[noswap.groupby("pair").req_nosw.idxmin()].set_index("pair")
out = pd.DataFrame({"best_k": best.k, "required_pct": best.required * 100,
                    "swap_night_bp": best.swap_night_bp,
                    "req_at_60d_pct": avg[avg.k == 60].set_index("pair").required * 100})
print(out.sort_values("required_pct").round(2).to_string())

print("\n(without swap the bar would keep falling to the longest horizon tested - "
      "the minimum only exists because swap accumulates)")

fig, ax = plt.subplots(figsize=(11, 7))
for p, g in avg.groupby("pair"):
    g = g.sort_values("k")
    ax.plot(g.k, g.required * 100, lw=1, alpha=.55)
for p in ["EURUSD", "GBPUSD", "USDJPY", "AUDCAD", "GBPCHF", "CADCHF"]:
    g = avg[avg.pair == p].sort_values("k")
    ax.plot(g.k, g.required * 100, lw=2.4, label=p)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("holding period (trading days)")
ax.set_ylabel("% of the horizon's move needed to clear 5x")
ax.set_title("The rake has two parts: spread+commission falls with horizon, swap accumulates\n"
             "so the cheapest holding period is interior, not infinite")
ax.legend(fontsize=9)
ax.grid(alpha=.25, which="both")
plt.tight_layout()
plt.savefig("lens_poker/q11_swap.png", dpi=115)
