"""Poker lens, F1: SCOUT THE TABLES.

The log has never ranked its reachable instruments by what it costs to sit down versus
what is on the table. It has only ever measured cost inside an arc, for the one
instrument that arc had already chosen. This is the search instruction version.

rake        = round-trip cost in bp = 2*median half-spread (MEASURED) + commission (COMPUTED
              from $/lot, which reproduces the 5 live-measured FX numbers)
opportunity = daily close-to-close sigma in bp, recent era only (the game as it is now)
capture     = 5*rake/opportunity = the fraction of a typical DAY's move a signal must
              capture just to clear the programme's 5x cost bar
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMM_PER_LOT_RT = 5.0   # USD, measured on demo 1514206624 ($0.25/deal, 0.10 lot)
ERA = "2022-01-01"

specs = pd.read_parquet("data/ftmo_specs.parquet")
specs["sleeve"] = specs.path.str.split("\\").str[0]

# ---------- USD conversion for notional ----------
px = dict(zip(specs.symbol, specs.price))
# the spec snapshot ran with the market shut: price==0 for the NZD block. Fall back to
# the last daily close rather than dropping four tables from the scouting report.
_d = pd.read_parquet("data/ftmo_daily.parquet").sort_values("date")
_last = _d.groupby("symbol").close.last()
for k, v in list(px.items()):
    if (not np.isfinite(v)) or v == 0:
        px[k] = float(_last.get(k, np.nan))
def usd_rate(base):
    if base == "USD": return 1.0
    if f"{base}USD" in px: return px[f"{base}USD"]
    if f"USD{base}" in px: return 1.0 / px[f"USD{base}"]
    return np.nan

# ---------- FX sleeve ----------
fxp = pd.read_parquet("data/ftmo_spread_profile.parquet")
# seat choice matters: report the liquid-session median AND the best hour available
sess = fxp[fxp.hour.between(7, 16)]
fx = sess.groupby("pair").med_half_bp.median().rename("half_session").to_frame()
fx["half_best"] = fxp.groupby("pair").med_half_bp.min()
fx = fx.join(specs.set_index("symbol")[["contract_size", "swap_long", "swap_short", "point"]])
fx["price"] = [px.get(i, np.nan) for i in fx.index]
fx["base"] = [p[:3] for p in fx.index]
fx["notional_usd"] = fx.contract_size * [usd_rate(b) for b in fx.base]
fx["comm_bp"] = COMM_PER_LOT_RT / fx.notional_usd * 1e4
fx["sleeve"] = "Forex"

daily = pd.read_parquet("data/ftmo_daily.parquet")
daily = daily[daily.date >= ERA]
vol = daily.assign(r=daily.groupby("symbol").close.pct_change(fill_method=None)).groupby("symbol").r.std() * 1e4
fx["day_sig_bp"] = vol.reindex(fx.index)

# ---------- Equity sleeve ----------
eqp = pd.read_parquet("data/ftmo_equity_spread_profile.parquet")
eqs = eqp[eqp.ny_hour.between(10, 15)]
eq = eqs.groupby("symbol").median_half_bp.median().rename("half_session").to_frame()
eq["half_best"] = eqp.groupby("symbol").median_half_bp.min()
eq["comm_bp"] = np.nan          # NOT measured for the equity groups - flagged, not guessed
eq["sleeve"] = "Equity CFD"
eqx = pd.read_parquet("data/ftmo_equities.parquet")
cl = eqx.xs("close", level=1, axis=1)
cl = cl[cl.index >= ERA]
eq["day_sig_bp"] = (cl.pct_change(fill_method=None).std() * 1e4).reindex(eq.index)

# ---------- combine ----------
t = pd.concat([fx.reset_index().rename(columns={"pair": "sym"})[
                  ["sym", "sleeve", "half_session", "half_best", "comm_bp", "day_sig_bp",
                   "swap_long", "swap_short"]],
               eq.reset_index().rename(columns={"symbol": "sym"})[
                  ["sym", "sleeve", "half_session", "half_best", "comm_bp", "day_sig_bp"]]],
              ignore_index=True)
t["spread_rt_bp"] = 2 * t.half_session
t["rake_bp"] = t.spread_rt_bp + t.comm_bp.fillna(0.0)
t["capture_pct"] = 5 * t.rake_bp / t.day_sig_bp * 100
t["comm_share"] = t.comm_bp / t.rake_bp
t = t.dropna(subset=["day_sig_bp"]).sort_values("capture_pct")
t.to_csv("lens_poker/p05_scouting_report.csv", index=False)

pd.set_option("display.width", 200)
print("=== CHEAPEST 20 TABLES (capture = % of a day's move needed to clear 5x) ===")
print(t.head(20)[["sym", "sleeve", "spread_rt_bp", "comm_bp", "rake_bp", "day_sig_bp",
                  "capture_pct", "comm_share"]].round(3).to_string(index=False))
print("\n=== MOST EXPENSIVE 12 ===")
print(t.tail(12)[["sym", "sleeve", "spread_rt_bp", "comm_bp", "rake_bp", "day_sig_bp",
                  "capture_pct"]].round(3).to_string(index=False))
print("\n=== by sleeve ===")
print(t.groupby("sleeve")[["rake_bp", "day_sig_bp", "capture_pct"]].median().round(2).to_string())

fig, ax = plt.subplots(figsize=(11, 7.5))
for sl, m, c in [("Forex", "o", "#3b6ea5"), ("Equity CFD", "s", "#c0504d")]:
    s = t[t.sleeve == sl]
    ax.scatter(s.day_sig_bp, s.rake_bp, marker=m, c=c, s=45, label=sl, alpha=.85)
    for _, r in s.iterrows():
        ax.annotate(r.sym, (r.day_sig_bp, r.rake_bp), fontsize=6.5,
                    xytext=(3, 2), textcoords="offset points")
x = np.linspace(t.day_sig_bp.min() * .8, t.day_sig_bp.max() * 1.2, 50)
for frac, ls in [(0.05, ":"), (0.10, "--"), (0.25, "-.")]:
    ax.plot(x, frac * x / 5, ls, c="k", lw=1,
            label=f"needs {frac*100:.0f}% of a day's move")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("opportunity - daily sigma (bp), 2022+")
ax.set_ylabel("rake - round-trip spread + commission (bp)")
ax.set_title("Scouting the tables: what each seat costs vs what is on it\n"
             "(down-right = soft seat; equity commission NOT yet measured, so those are floors)")
ax.legend(fontsize=8); ax.grid(alpha=.25, which="both")
plt.tight_layout(); plt.savefig("lens_poker/p05_scout.png", dpi=115)
