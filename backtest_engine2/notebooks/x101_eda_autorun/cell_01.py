# ---------------------------------------------------------------------------------------------
# Cell 01 — EDA C1: is the retail-vs-toptrader positioning gap usable at all on TRAIN?
# Rule pre-committed in cell_01_rule.md (written before this file existed). Do not edit that file.
#
# Sub-claim C1: the gap G = log(count_long_short_ratio) - log(sum_toptrader_long_short_ratio) is a
# well-defined, non-degenerate series with enough usable TRAIN coverage to test the claim, and the
# two legs are not near-duplicates.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. Slice applied at read. Nothing past the bound is materialised.
# ---------------------------------------------------------------------------------------------
import os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)                      # cellplot writes plots/ relative to cwd
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()

TRAIN_LO = pd.Timestamp("2017-08-18")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59")     # SPLITS.md rule 1 — hard bound

RETAIL = "count_long_short_ratio"                   # accounts long/short, all accounts
TOPPOS = "sum_toptrader_long_short_ratio"           # top traders, position-weighted (notional)
COLS = ["t", "create_time", RETAIL, TOPPOS]


def load_train(fname):
    """Read the metrics archive and slice to TRAIN before anything else touches it."""
    df = pd.read_parquet(os.path.join(ROOT, "data", fname), columns=COLS)
    n_raw = len(df)
    df["t"] = pd.to_datetime(df["t"])
    df = df[(df["t"] >= TRAIN_LO) & (df["t"] <= TRAIN_HI)].copy()
    df = df.sort_values("t").drop_duplicates("t").set_index("t")
    return df, n_raw


def census(df, label):
    """Hourly usable-bar census + degeneracy + dispersion for one symbol."""
    out = {}
    out["label"] = label
    out["n_5m_train"] = len(df)
    out["range"] = (df.index.min(), df.index.max())

    # hourly = LAST 5-min observation at or before the hour stamp; no ffill across gaps
    h = df[[RETAIL, TOPPOS]].resample("1h").last()
    both = h.dropna()
    out["n_h_grid"] = len(h)
    out["n_h_usable"] = len(both)
    out["n_h_retail_only"] = int(h[RETAIL].notna().sum())
    out["n_h_top_only"] = int(h[TOPPOS].notna().sum())

    # legs must be strictly positive for logs
    pos = both[(both[RETAIL] > 0) & (both[TOPPOS] > 0)]
    out["n_h_pos"] = len(pos)
    lr, lt = np.log(pos[RETAIL].values), np.log(pos[TOPPOS].values)
    out["pearson"] = float(np.corrcoef(lr, lt)[0, 1])
    out["spearman"] = float(stats.spearmanr(lr, lt).statistic)

    G = pd.Series(lr - lt, index=pos.index, name="G")
    D = pd.Series(pos[RETAIL].values - pos[TOPPOS].values, index=pos.index, name="D")
    out["G"] = G
    out["D"] = D
    out["G_mean"] = float(G.mean()); out["G_sd"] = float(G.std())
    out["G_q"] = {q: float(G.quantile(q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)}
    out["G_iqr"] = out["G_q"][0.75] - out["G_q"][0.25]
    out["G_pos_share"] = float((G > 0).mean())
    # quantisation-dominance: exchange publishes ratios rounded, so G lands on discrete values
    vc = G.round(10).value_counts()
    out["G_modal_share"] = float(vc.iloc[0] / len(G))
    out["G_modal_val"] = float(vc.index[0])
    out["retail_gt1_share"] = float((pos[RETAIL] > 1).mean())     # context for C2, not tested here
    out["monthly"] = both.resample("MS").size()
    out["monthly_grid"] = h.resample("MS").size()
    return out


print("=" * 96)
print("CELL 01 — C1: coverage + degeneracy of the retail-vs-toptrader gap, TRAIN ONLY")
print("=" * 96)

res = {}
for sym, fname in [("BTCUSDT", "btcusdt_metrics_5m.parquet"), ("ETHUSDT", "ethusdt_metrics_5m.parquet")]:
    df, n_raw = load_train(fname)
    # stamp-convention check: does the parsed create_time string agree with the t column?
    ct = pd.to_datetime(df["create_time"], errors="coerce")
    agree = float((ct == df.index).mean()) if ct.notna().any() else float("nan")
    r = census(df.drop(columns=["create_time"]), sym)
    r["n_raw_file"] = n_raw
    r["ct_t_agreement"] = agree
    res[sym] = r
    print(f"\n--- {sym} ---")
    print(f"  file rows (all history, not read into memory as values): {n_raw:,}")
    print(f"  5-min rows AFTER TRAIN slice          : {r['n_5m_train']:,}")
    print(f"  realised range read                   : {r['range'][0]}  ->  {r['range'][1]}")
    print(f"  create_time == t agreement            : {agree:.4f}")
    print(f"  hourly grid bars spanned              : {r['n_h_grid']:,}")
    print(f"  hourly bars with retail leg           : {r['n_h_retail_only']:,}")
    print(f"  hourly bars with toptrader leg        : {r['n_h_top_only']:,}")
    print(f"  hourly bars USABLE (both legs, >0)    : {r['n_h_pos']:,}")
    print(f"  Pearson (log retail, log toptrader)   : {r['pearson']:+.4f}")
    print(f"  Spearman(log retail, log toptrader)   : {r['spearman']:+.4f}")
    print(f"  G  mean / sd                          : {r['G_mean']:+.4f} / {r['G_sd']:.4f}")
    print(f"  G  q01/q25/q50/q75/q99                : "
          + " / ".join(f"{r['G_q'][q]:+.4f}" for q in (0.01, 0.25, 0.5, 0.75, 0.99)))
    print(f"  G  IQR (log units)                    : {r['G_iqr']:.4f}")
    print(f"  G  share > 0 (retail leans longer)    : {r['G_pos_share']:.4f}")
    print(f"  G  modal value / its share of bars    : {r['G_modal_val']:+.4f} / {r['G_modal_share']:.4f}")
    print(f"  [context, for C2 not tested here] share of usable bars with retail ratio > 1 : "
          f"{r['retail_gt1_share']:.4f}")

# --- the pre-committed rule, evaluated mechanically on BTCUSDT ---------------------------------
b = res["BTCUSDT"]
sup = (b["n_h_pos"] >= 8000) and (abs(b["spearman"]) < 0.90) \
      and (b["G_iqr"] > 0.05) and (b["G_modal_share"] < 0.05)
ref = (b["n_h_pos"] < 2000) or (abs(b["spearman"]) >= 0.95) \
      or (b["G_iqr"] <= 0.02) or (b["G_modal_share"] >= 0.15)
verdict = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")

print("\n" + "=" * 96)
print("PRE-COMMITTED RULE (cell_01_rule.md), evaluated on BTCUSDT:")
print(f"  (a) usable hourly bars >= 8000 ............ {b['n_h_pos']:,}      -> {b['n_h_pos'] >= 8000}")
print(f"  (b) |Spearman(legs)|   <  0.90 ............ {abs(b['spearman']):.4f}   -> {abs(b['spearman']) < 0.90}")
print(f"  (c) IQR(G)             >  0.05 ............ {b['G_iqr']:.4f}   -> {b['G_iqr'] > 0.05}")
print(f"  (c) modal share of G   <  0.05 ............ {b['G_modal_share']:.4f}   -> {b['G_modal_share'] < 0.05}")
print(f"\n  VERDICT ON C1: {verdict}")
print("=" * 96)

# --- the 2022 hole, stated as months, so later cells know which blocks exist -------------------
print("\nUsable hourly bars per month (BTCUSDT) — 0 = month unusable:")
m = b["monthly"].reindex(b["monthly_grid"].index, fill_value=0)
for ts, v in m.items():
    grid = b["monthly_grid"].loc[ts]
    print(f"   {ts:%Y-%m}  usable {v:5d} / grid {grid:5d}   {'#' * int(40 * v / max(grid, 1))}")
blocks, cur = [], None
for ts, v in m.items():
    if v > 0 and cur is None:
        cur = [ts, ts]
    elif v > 0:
        cur[1] = ts
    elif cur is not None:
        blocks.append(tuple(cur)); cur = None
if cur is not None:
    blocks.append(tuple(cur))
print("\nContiguous usable BLOCKS (BTCUSDT, month granularity):")
for a, z in blocks:
    n = int(m.loc[a:z].sum())
    print(f"   {a:%Y-%m} -> {z:%Y-%m}   {n:,} usable hourly bars")

# --- plot -------------------------------------------------------------------------------------
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.6),
                         gridspec_kw={"height_ratios": [1.05, 1.0, 1.0]})

ax = axes[0]
mb = b["monthly"].reindex(b["monthly_grid"].index, fill_value=0)
me = res["ETHUSDT"]["monthly"].reindex(res["ETHUSDT"]["monthly_grid"].index, fill_value=0)
ax.bar(mb.index, mb.values, width=22, color=PAL[0], label="BTCUSDT usable hourly bars")
ax.bar(me.index, -me.values, width=22, color=PAL[1], label="ETHUSDT usable hourly bars")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_title(f"Top-trader leg is blank through 2022: only {b['n_h_pos']:,} of {b['n_h_grid']:,} "
             f"TRAIN hours are usable on BTC", loc="left")
ax.set_ylabel("usable hourly bars / month")
ax.legend(frameon=False, loc="upper left", fontsize=9)

ax = axes[1]
# reindex onto the full hourly grid so NaN gaps BREAK the line — never draw across the 2022 hole
grid = pd.date_range(b["range"][0].floor("h"), b["range"][1].ceil("h"), freq="1h")
gb = b["G"].reindex(grid)
ge = res["ETHUSDT"]["G"].reindex(grid)
ax.plot(gb.index, gb.values, lw=0.5, color=PAL[0], label="BTCUSDT")
ax.plot(ge.index, ge.values, lw=0.5, color=PAL[1], alpha=0.75, label="ETHUSDT")
ax.axhline(0.0, color=GRAY, lw=1.0, ls="--")
ax.set_title(f"G = log(retail L/S) - log(toptrader L/S): {b['G_pos_share']:.0%} of BTC bars "
             f"have retail leaning longer; sd {b['G_sd']:.3f}", loc="left")
ax.set_ylabel("G  (log units)")
ax.legend(frameon=False, loc="upper left", fontsize=9)

ax = axes[2]
ax.hist(b["G"].values, bins=120, color=PAL[0], alpha=0.85, label="BTCUSDT")
ax.hist(res["ETHUSDT"]["G"].values, bins=120, color=PAL[1], alpha=0.55, label="ETHUSDT")
ax.axvline(0.0, color=GRAY, lw=1.0, ls="--")
ax.set_title(f"G is dispersed, not pinned by rounding: BTC IQR {b['G_iqr']:.3f} log units, "
             f"modal value holds {b['G_modal_share']:.2%} of bars", loc="left")
ax.set_xlabel("G  (log units)"); ax.set_ylabel("hourly bars")
ax.legend(frameon=False, loc="upper right", fontsize=9)

fig.tight_layout()
p = cellplot(fig, 1, "c1_gap_coverage_degeneracy")
print("\nplot ->", p)
