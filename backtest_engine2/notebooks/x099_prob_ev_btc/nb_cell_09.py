# =================================================================================================
# x099 CELL 9 — DO WE HAVE A CARD WORTH LOOKING AT?
#
# Cells 2-6 searched for a predictor using PRICE ONLY and everything came back undifferentiated.
# The data directory holds five non-price sources this notebook has never opened. This cell asks the
# only question that matters before any of them can be used as an entry rule:
#
#     does the feature, known at time t, rank what happens AFTER t?
#
# TWO TARGETS, deliberately separated - this is the arc's whole thesis:
#     DIR   signed forward return          "which way"     (memory says dead everywhere)
#     DIST  |forward return|               "how far"       (memory says this is the one that lives)
# A bracket is a DIST bet, so DIST is what a bracket entry rule would threshold on.
#
# WINDOWS, as asked: each raw feature is also read as a z-score over 7d / 30d / 90d / 365d and as a
# 1d / 7d change. A level can be uninformative while its deviation-from-normal is not.
#
# HONEST t-STATS: overlapping forward windows inflate t enormously. Every IC here is computed on
# NON-OVERLAPPING samples (step = the horizon), so n is small but t is real.
#
# SELECTION CARDINALITY IS HUGE - 10 features x 7 windows x 6 horizons x 2 targets = 840 cells.
# At |t|>2 you expect ~38 hits from noise alone. So the PRIMARY decision rule is not "did anything
# pass" but "is the whole matrix hotter than chance", plus a pre-committed strict per-cell bar.
#
# PRE-COMMITTED DECISION RULE
#   SIGNAL EXISTS   observed count of |t|>3 exceeds 3x the count expected under the null
#   NOTHING NEW     count is at or below the null expectation
#   and separately: does ANY non-price feature beat the free price-derived baseline rv_24h on DIST?
#
# TRAIN ONLY. Feature at t, target from t forward, no exceptions.
# Reuses cell 1: DATA, SPLITS, os, np, pd, plt, cellplot, PAL, GRAY.
# =================================================================================================
from scipy.stats import spearmanr

TR0, TR1 = pd.Timestamp(SPLITS["train"][0], tz="UTC"), pd.Timestamp(SPLITS["train"][1], tz="UTC")
P = os.path.join

# --- price spine: hourly close, best TRAIN coverage available (btc_30m starts 2017-08-17) ---------
s = pd.read_parquet(P(DATA, "btc_30m.parquet"))
s = s[s.symbol == "BTCUSDT"].set_index("open_time").sort_index()
spine = s["close"].resample("1h").last().dropna()
vol_q = s["quote_volume"].resample("1h").sum()
spine = spine[(spine.index >= TR0) & (spine.index <= TR1)]
grid = spine.index

F = pd.DataFrame(index=grid)
F["price"] = spine

# --- non-price features ---------------------------------------------------------------------------
d = pd.read_parquet(P(DATA, "btc_dvol_hourly.parquet"))
F["dvol"] = d["close"].reindex(grid)

h = pd.read_parquet(P(DATA, "btc_hist_halfspread_hourly.parquet"))
F["halfspread"] = h["half_bp"].reindex(grid)

f = pd.read_parquet(P(DATA, "btcusdt_funding_8h.parquet"))
f = f.set_index(pd.to_datetime(f["t"], utc=True))["funding"].sort_index()
F["funding"] = f.reindex(grid, method="ffill")

m = pd.read_parquet(P(DATA, "btcusdt_metrics_5m.parquet"))
m = m.set_index(pd.to_datetime(m["create_time"], utc=True)).sort_index()
for src, name in [("sum_open_interest", "open_interest"),
                  ("sum_toptrader_long_short_ratio", "toptrader_ls"),
                  ("count_long_short_ratio", "retail_ls"),
                  ("sum_taker_long_short_vol_ratio", "taker_ls")]:
    F[name] = m[src].resample("1h").last().reindex(grid)

# --- price-derived BASELINES (the thing any real feature must beat) --------------------------------
lr = np.log(F["price"]).diff()
F["rv_24h"] = lr.rolling(24).std() * 1e4          # trailing realised vol — the free DIST baseline
F["ret_24h"] = (F["price"] / F["price"].shift(24) - 1) * 1e4
F["volume"] = vol_q.reindex(grid)

RAW = ["dvol", "halfspread", "funding", "open_interest", "toptrader_ls", "retail_ls",
       "taker_ls", "rv_24h", "ret_24h", "volume"]
BASE = "rv_24h"

print("=" * 112)
print("COVERAGE ON TRAIN  (%s -> %s, %d hourly bars)" % (TR0.date(), TR1.date(), len(grid)))
print("=" * 112)
print(f"{'feature':>16}{'non-null bars':>16}{'% of TRAIN':>13}{'first':>14}{'last':>14}")
for c in RAW:
    v = F[c].dropna()
    print(f"{c:>16}{len(v):>16,}{100*len(v)/len(grid):>12.1f}%"
          f"{str(v.index.min())[:10] if len(v) else '-':>14}{str(v.index.max())[:10] if len(v) else '-':>14}")

# --- windows ----------------------------------------------------------------------------------------
def variants(x):
    out = {"lvl": x}
    for days in (7, 30, 90, 365):
        w = days * 24
        out[f"z{days}"] = (x - x.rolling(w, min_periods=w // 2).mean()) / x.rolling(w, min_periods=w // 2).std()
    out["d1"] = x - x.shift(24)
    out["d7"] = x - x.shift(24 * 7)
    return out

WIN = ["lvl", "z7", "z30", "z90", "z365", "d1", "d7"]
HZH = [1, 6, 12, 24, 48, 168]
lp = np.log(F["price"])

rows = []
for c in RAW:
    vs = variants(F[c])
    for w in WIN:
        xv = vs[w].values
        for H in HZH:
            fwd = (lp.shift(-H) - lp).values * 1e4
            ok = np.isfinite(xv) & np.isfinite(fwd)
            idx = np.where(ok)[0]
            idx = idx[::H]                                   # NON-OVERLAPPING
            if len(idx) < 60:
                continue
            a, b = xv[idx], fwd[idx]
            for tgt, y in [("DIR", b), ("DIST", np.abs(b))]:
                ic = spearmanr(a, y).statistic
                if not np.isfinite(ic):
                    continue
                t = ic * np.sqrt(len(idx) - 2) / np.sqrt(max(1 - ic ** 2, 1e-12))
                rows.append({"feature": c, "window": w, "H_h": H, "target": tgt,
                             "n": len(idx), "IC": ic, "t": t})

S = pd.DataFrame(rows)
print(f"\ncells computed: {len(S)}   (10 features x 7 windows x 6 horizons x 2 targets, minus thin coverage)")

# --- global test: is the matrix hotter than chance? ---------------------------------------------------
print("\n" + "=" * 112)
print("GLOBAL TEST — is there MORE signal here than noise would produce?")
print("=" * 112)
print(f"{'target':>8}{'cells':>9}{'|t|>2 obs':>12}{'exp':>8}{'|t|>3 obs':>12}{'exp':>8}{'|t|>4 obs':>12}{'exp':>8}{'ratio@3':>10}")
glob = {}
for tgt in ["DIR", "DIST"]:
    z = S[S.target == tgt]
    n = len(z)
    e2, e3, e4 = 0.0455 * n, 0.0027 * n, 0.0000633 * n
    o2, o3, o4 = (z.t.abs() > 2).sum(), (z.t.abs() > 3).sum(), (z.t.abs() > 4).sum()
    glob[tgt] = (o3, e3)
    print(f"{tgt:>8}{n:>9}{o2:>12}{e2:>8.1f}{o3:>12}{e3:>8.1f}{o4:>12}{e4:>8.1f}"
          f"{(o3/e3 if e3 else np.nan):>10.1f}x")

# --- what actually ranks -------------------------------------------------------------------------------
for tgt in ["DIR", "DIST"]:
    zz = S[S.target == tgt]
    zz = zz.reindex(zz.t.abs().sort_values(ascending=False).index)
    print("\n" + "=" * 112)
    print(f"TOP 12 — {tgt}   ({'which way it goes' if tgt=='DIR' else 'how far it travels'})")
    print("=" * 112)
    print(zz.head(12).round(4).to_string(index=False))

# --- does anything beat the FREE baseline on DIST? -------------------------------------------------------
print("\n" + "=" * 112)
print(f"DIST — best |IC| per feature vs the free price-derived baseline ({BASE})")
print("=" * 112)
dd = S[S.target == "DIST"]
best = dd.loc[dd.groupby("feature").apply(lambda g: g.t.abs().idxmax()).values]
bl = best[best.feature == BASE]
bl_ic = bl.IC.abs().iloc[0] if len(bl) else np.nan
print(f"{'feature':>16}{'best window':>14}{'H(h)':>7}{'n':>8}{'IC':>9}{'t':>9}{'vs baseline':>14}")
for _, r in best.sort_values("t", key=lambda c: c.abs(), ascending=False).iterrows():
    flag = "BASELINE" if r.feature == BASE else ("beats" if abs(r.IC) > bl_ic else "")
    print(f"{r.feature:>16}{r.window:>14}{r.H_h:>7}{r.n:>8}{r.IC:>9.4f}{r.t:>9.2f}{flag:>14}")
beat = best[(best.feature != BASE) & (best.IC.abs() > bl_ic) & (best.t.abs() > 3)]

# --- verdict ---------------------------------------------------------------------------------------------
o3d, e3d = glob["DIST"]
o3r, e3r = glob["DIR"]
verdict_dist = "SIGNAL EXISTS" if o3d > 3 * e3d else "NOTHING NEW"
verdict_dir = "SIGNAL EXISTS" if o3r > 3 * e3r else "NOTHING NEW"
print("\n" + "=" * 112)
print("--- pre-committed decision rule ---")
print(f"  DIST  |t|>3 observed {o3d} vs {e3d:.1f} expected  ->  {verdict_dist}")
print(f"  DIR   |t|>3 observed {o3r} vs {e3r:.1f} expected  ->  {verdict_dir}")
print(f"  non-price features beating the free {BASE} baseline on DIST with |t|>3: "
      f"{len(beat)} ({', '.join(beat.feature) if len(beat) else 'none'})")
print("=" * 112)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))

pv = S[(S.target == "DIST") & (S.window == "z30")].pivot(index="feature", columns="H_h", values="t")
pv = pv.reindex([c for c in RAW if c in pv.index])
lim = np.nanmax(np.abs(pv.values)) if np.isfinite(pv.values).any() else 1
im = ax[0].imshow(pv.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax[0].set_xticks(range(len(pv.columns)))
ax[0].set_xticklabels(pv.columns)
ax[0].set_yticks(range(len(pv.index)))
ax[0].set_yticklabels(pv.index, fontsize=8)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        if np.isfinite(pv.values[i, j]):
            ax[0].text(j, i, f"{pv.values[i,j]:.1f}", ha="center", va="center", fontsize=7.5)
ax[0].set_xlabel("horizon, hours")
ax[0].set_title("DIST — t-stat, 30d z-score window\nhow far it travels")
fig.colorbar(im, ax=ax[0])

for tgt, col in [("DIR", GRAY), ("DIST", PAL[0])]:
    ax[1].hist(S[S.target == tgt].t.abs(), bins=np.arange(0, 12, .4), alpha=.6, color=col, label=tgt)
ax[1].axvline(2, color=PAL[5], ls=":", lw=1.4)
ax[1].axvline(3, color=PAL[5], ls="--", lw=1.4)
ax[1].set_xlabel("|t|  (non-overlapping samples)")
ax[1].set_ylabel("cells")
ax[1].set_title(f"Hotter than chance?\nDIST |t|>3: {o3d} vs {e3d:.0f} expected   DIR: {o3r} vs {e3r:.0f}")
ax[1].legend(frameon=False, fontsize=9)

fig.tight_layout()
cellplot(fig, 9, "feature_scan")
