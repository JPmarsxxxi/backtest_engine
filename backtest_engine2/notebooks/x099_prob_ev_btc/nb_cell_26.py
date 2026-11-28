# =================================================================================================
# x099 CELL 26 — THE WIDER NULL.  Replay the FEATURE choice too, not just the rule settings.
#
# Cell 25 rotated ONE feature and replayed 24 rule settings: p = 0.032, 0 of 30. Honest as far as it
# went, and explicitly flagged as optimistic — because the arc's selection started long before the
# rule settings:
#     cell 9   10 features x 7 windows x 6 horizons x 2 targets   -> retail_ls, z7, DIR
#     cell 10  5 features x 3 windows x 3 horizons                -> retail_ls z7 12h
#     cell 20  lambda x q                                          -> the filter
#     cell 22  lambda x q_out x MAXH                               -> the exit
# Cell 25's null only replayed the last stage. Picking retail_ls out of five candidates was itself a
# selection, and a null that hands the search the winning feature for free is doing half the work.
#
# THIS NULL replays the pipeline from the feature choice down:
#     1. rotate ALL FIVE opponent features by the same offset
#     2. score every (feature x window x horizon) by IC t, exactly as cell 9/10 did
#     3. take the winner — whatever it happens to be under noise
#     4. run the full 24-setting rule search on it
#     5. keep the best
# So each null draw gets the same number of chances we gave ourselves, at both stages.
#
# ONE OFFSET FOR ALL FIVE, not independent rotations. retail_ls and toptrader_count_ls are 0.97
# correlated in reality (cell 11); rotating them independently would make five genuinely independent
# candidates and OVERSTATE the breadth of our search. A common offset preserves the real redundancy,
# so the null gets the search we actually had — not a wider one.
#
# STILL NOT REPLAYED, stated plainly: the 7 windows and 6 horizons of cell 9's 840-cell scan, the
# cost-model and gate variants, and the cadence test. This is a wider lower bound, not the whole
# search. There is no version of this that is exact.
#
# NO NEW STRATEGY TRIALS — nulls are not trials. Total stays 1,138.
# Reuses cell 20 (bayes_filter), cell 22 (leg_cost), cell 25 (walk, QIN_N, HFN, LAM_N, QOUT_N,
# MAXH_N), cell 12 (shrink, tau), cell 10 (VAR), cell 1. TRAIN only.
# =================================================================================================
from scipy.stats import spearmanr

N_NULL26 = 30
FEATS26 = ["retail_ls", "taker_ls", "funding", "toptrader_ls", "toptrader_count_ls"]
WINS26 = ["lvl", "z7", "d1"]
HRS26 = [6, 12]
RNG26 = np.random.default_rng(4242)

# --- rebuild all five features on the SHIFT-1 spec ---------------------------------------------------
_M26 = pd.read_parquet(os.path.join(DATA, "btcusdt_metrics_5m.parquet"))
_M26 = _M26.set_index(pd.to_datetime(_M26["create_time"], utc=True)).sort_index()
_SRC = {"retail_ls": "count_long_short_ratio",
        "toptrader_count_ls": "count_toptrader_long_short_ratio",
        "toptrader_ls": "sum_toptrader_long_short_ratio",
        "taker_ls": "sum_taker_long_short_vol_ratio"}
BASE26 = {}
for f, c in _SRC.items():
    BASE26[f] = _M26[c].shift(1).resample("1h").last().reindex(grid)
_fd = pd.read_parquet(os.path.join(DATA, "btcusdt_funding_8h.parquet"))
_fd = _fd.set_index(pd.to_datetime(_fd["t"], utc=True))["funding"].sort_index()
BASE26["funding"] = _fd.reindex(grid, method="ffill")

print("=" * 120)
print("THE FIVE CANDIDATES, shift-1 spec — the same set cell 10 chose from")
print("=" * 120)
for f in FEATS26:
    v = BASE26[f]
    print(f"  {f:>20}  non-null {v.notna().sum():>7,}  ({100*v.notna().mean():4.1f}% of TRAIN bars)")


def wins_of(series):
    out = {"lvl": series}
    w = 7 * 24
    out["z7"] = (series - series.rolling(w, min_periods=w // 2).mean()) / \
        series.rolling(w, min_periods=w // 2).std()
    out["d1"] = series - series.shift(24)
    return out


def ic_t(x, H):
    """Cell 9's criterion: Spearman IC on NON-OVERLAPPING samples, DIR target."""
    xv = pd.Series(x, index=grid).shift(1).values
    fwd = (lp.shift(-H) - lp).values * 1e4
    ok = np.isfinite(xv) & np.isfinite(fwd)
    idx = np.where(ok)[0][::H]
    if len(idx) < 60:
        return np.nan
    ic = spearmanr(xv[idx], fwd[idx]).statistic
    if not np.isfinite(ic):
        return np.nan
    return ic * np.sqrt(len(idx) - 2) / np.sqrt(max(1 - ic ** 2, 1e-12))


def full_pipeline(offset, tag):
    """Rotate all five, pick the best (feature,window,horizon) by |IC t|, then search the rules."""
    best_sel, best_abs = None, -1.0
    built = {}
    for f in FEATS26:
        s = BASE26[f]
        sv = np.roll(s.values, offset) if offset else s.values
        built[f] = wins_of(pd.Series(sv, index=grid))
        for w in WINS26:
            for H in HRS26:
                t = ic_t(built[f][w].values, H)
                if np.isfinite(t) and abs(t) > best_abs:
                    best_abs, best_sel = abs(t), (f, w, H)
    f, w, H = best_sel
    z = built[f][w].values
    fwd = (lp.shift(-H) - lp).values * 1e4
    out = []
    for lam in LAM_N:
        y, v, nb = bayes_filter(pd.Series(z, index=grid).shift(1).values, fwd, H, lam)
        for q_out in QOUT_N:
            for mh in MAXH_N:
                r = walk(y, v, nb, q_out, mh)
                if r:
                    out.append({**r, "lam": lam, "q_out": q_out, "maxh": mh})
    if not out:
        return None, best_sel, best_abs
    D = pd.DataFrame(out)
    return D.loc[D.shrunk.idxmax()].to_dict(), best_sel, best_abs


print("\n" + "=" * 120)
print("REAL — the pipeline run on the true series, choosing the feature by the same criterion")
print("=" * 120)
real26, sel26, t26 = full_pipeline(0, "real")
print(f"  stage 1 picked : {sel26[0]}  window {sel26[1]}  horizon {sel26[2]}h   (|IC t| {t26:.2f})")
print(f"  stage 2 picked : lambda {real26['lam']}  q_out {real26['q_out']}  MAXH {real26['maxh']}h")
print(f"  RESULT         : shrunk {real26['shrunk']:+.2f} bp   net {real26['net']:+.2f}   "
      f"t {real26['t']:+.2f}   n {real26['n']:.0f}")
if sel26[0] != "retail_ls":
    print(f"  NOTE: stage 1 did NOT pick retail_ls — the IC criterion and the arc's actual choice differ.")

print("\n" + "=" * 120)
print(f"NULL — {N_NULL26} draws, each replaying BOTH stages")
print("=" * 120)
print(f"{'draw':>5}{'offset':>9}{'stage-1 pick':>34}{'|IC t|':>8}{'best shrunk':>13}"
      f"{'net':>9}{'t':>8}{'n':>7}")
rows26 = []
for d in range(N_NULL26):
    off = int(RNG26.integers(24 * 30, len(grid) - 24 * 30))
    b, sel, tt = full_pipeline(off, f"n{d}")
    if b is None:
        print(f"{d:>5}{off:>9}{sel[0]+' '+sel[1]+' '+str(sel[2])+'h':>34}{tt:>8.2f}{'no trades':>13}")
        continue
    rows26.append({"draw": d, "feat": sel[0], "win": sel[1], "H": sel[2], "ict": tt, **b})
    print(f"{d:>5}{off:>9}{sel[0]+' '+sel[1]+' '+str(sel[2])+'h':>34}{tt:>8.2f}"
          f"{b['shrunk']:>13.2f}{b['net']:>9.2f}{b['t']:>8.2f}{b['n']:>7.0f}")
NL26 = pd.DataFrame(rows26)

print("\n" + "=" * 120)
print("VERDICT — our best against a null that also had to FIND the feature")
print("=" * 120)
if len(NL26):
    beat = int((NL26.shrunk >= real26["shrunk"]).sum())
    p26 = (beat + 1) / (len(NL26) + 1)
    print(f"  null best-of-pipeline : mean {NL26.shrunk.mean():+.2f}  sd {NL26.shrunk.std(ddof=1):.2f}"
          f"  max {NL26.shrunk.max():+.2f}   (n={len(NL26)})")
    print(f"  our real              : {real26['shrunk']:+.2f} bp")
    print(f"  nulls beating ours .... {beat} of {len(NL26)}")
    print(f"  WIDE-NULL p ........... {p26:.3f}   (cell 25's narrow null: 0.032)")
    print(f"\n  which feature did noise pick? "
          + ", ".join(f"{k} {v}" for k, v in NL26.feat.value_counts().items()))
    print(f"  how often did noise land on retail_ls? "
          f"{100*(NL26.feat=='retail_ls').mean():.0f}%  "
          f"(1 in 5 = {20}% if the criterion is uninformative)")
    verdict = ("SURVIVES THE WIDE NULL" if p26 <= 0.05 else
               "MARGINAL" if p26 <= 0.20 else "INDISTINGUISHABLE FROM SEARCH LUCK")
else:
    verdict = "NULL PRODUCED NO TRADES"
print(f"\n  VERDICT: {verdict}")
print("  Still not replayed: cell 9's 7 windows x 6 horizons x 2 targets, the cost/gate variants,")
print("  and the cadence test. A wider lower bound, not the whole search.")
print("=" * 120)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))
if len(NL26):
    ax[0].hist(NL26.shrunk, bins=12, color=GRAY, alpha=.75, label=f"wide null (n={len(NL26)})")
    if "NL" in dir() and len(NL):
        ax[0].hist(NL.shrunk, bins=12, color=PAL[2], alpha=.45, label="narrow null (cell 25)")
    ax[0].axvline(real26["shrunk"], color=PAL[5], lw=2.4, label=f"our best {real26['shrunk']:+.2f}")
    ax[0].axvline(0, color="#0b0b0b", lw=1.0)
    ax[0].set_xlabel("best shrunk edge the pipeline finds, bp")
    ax[0].set_ylabel("draws")
    ax[0].set_title("Widening the null moves the noise distribution right\nours has to clear the wider one")
    ax[0].legend(frameon=False, fontsize=8)

    vc = NL26.feat.value_counts().reindex(FEATS26).fillna(0)
    ax[1].bar(range(len(vc)), vc.values, color=[PAL[0] if f == "retail_ls" else GRAY for f in vc.index])
    ax[1].axhline(len(NL26) / len(FEATS26), color=PAL[5], ls="--", lw=1.6,
                  label="uniform (criterion uninformative)")
    ax[1].set_xticks(range(len(vc)))
    ax[1].set_xticklabels(vc.index, fontsize=7, rotation=20, ha="right")
    ax[1].set_ylabel("times chosen by noise")
    ax[1].set_title("Which feature does the IC criterion pick from noise?")
    ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 26, "wide_null")
