# =================================================================================================
# x099 CELL 25 — WHAT DOES THIS SEARCH PRODUCE FROM NOTHING?
#
# tau = 12.20 bp was estimated in cell 12 from 45 combos. We are now ~1,138 trials deep, with
# best-of selection at nearly every stage: feature, window, horizon, rule, lambda, q, MAXH, spread
# gate, cadence. Every p(>0) since cell 12 is priced against a prior calibrated for a much smaller
# search than the one we actually ran. So p 98.4% is overstated and I do not know by how much.
#
# TUNING TAU HARDER IS NOT THE FIX. A better spread estimate still does not tell us how big the
# BEST of a long search gets by luck. The direct measurement does:
#
#     destroy the signal, keep everything else, re-run the WHOLE search, and see what the best
#     result looks like when there is nothing there.
#
# THE NULL. Circular rotation of the feature by a random offset. This preserves the feature's own
# distribution, autocorrelation and z-score dynamics exactly, and destroys only its alignment with
# returns. Strictly better than an iid shuffle, which would also destroy the persistence that makes
# the entry/exit machinery behave the way it does.
#
# WHAT WE MEASURE. For each null draw we run the full cell-22 grid (2 lambda x 4 q_out x 3 MAXH =
# 24 settings) and keep only the BEST — because that is what we did with the real data. Repeating
# that gives the distribution of "best of a 24-setting search under no signal". Our real best is
# then read against that distribution instead of against a single-hypothesis prior.
#
#     honest p = fraction of null searches whose BEST beats our real BEST
#
# THIS STILL UNDERSTATES OUR SEARCH. The null replicates cell 22's 24 settings, not all ~1,138
# trials across the arc. So the null maxima are smaller than the true selection, and the p-value
# below is OPTIMISTIC. Stated because it matters: a pass here is necessary, not sufficient.
#
# Also re-estimates tau on the pooled population of every tradeable strategy run so far, rather
# than cell 10's 45.
#
# NO NEW STRATEGY TRIALS — nulls are not trials. Total stays 1,138.
# Reuses cell 20 (bayes_filter), cell 22 (leg_cost), cell 12 (shrink), cell 1. TRAIN only.
# =================================================================================================
from scipy.stats import norm

N_NULL = 30      # 15 draws floors p at 1/16=0.0625; 30 allows p down to 0.032
LAM_N = [1.0, 0.995]
QOUT_N = [0.50, 0.65, 0.75, 0.90]
MAXH_N = [12, 24, 48]
QIN_N = 0.90
HFN = 12
RNG25 = np.random.default_rng(20260906)

# --- the spec feature: shift 1 --------------------------------------------------------------------
_M25 = pd.read_parquet(os.path.join(DATA, "btcusdt_metrics_5m.parquet"),
                       columns=["create_time", "count_long_short_ratio"])
_M25 = _M25.set_index(pd.to_datetime(_M25["create_time"], utc=True)).sort_index()
_S1 = _M25["count_long_short_ratio"].shift(1).resample("1h").last().reindex(grid)
W7 = 7 * 24
Z_REAL = ((_S1 - _S1.rolling(W7, min_periods=W7 // 2).mean())
          / _S1.rolling(W7, min_periods=W7 // 2).std()).values
FWD = (lp.shift(-HFN) - lp).values * 1e4

print("=" * 118)
print("PART A — re-estimate tau on every tradeable strategy run so far, not cell 10's 45")
print("=" * 118)
pool = []
for nm, df, gcol, tcol, ccol in [
        ("cell10 gates", G3 if "G3" in dir() else None, "gross", "gross_t", "cost"),
        ("cell19 costs", R19 if "R19" in dir() else None, "gross", None, "cost"),
        ("cell20 bayes", B20 if "B20" in dir() else None, "gross", None, "cost"),
        ("cell22 street", R22 if "R22" in dir() else None, "gross", None, "cost"),
        ("cell24 cadence", G24 if "G24" in dir() else None, "gross", None, "cost")]:
    if df is None or not len(df):
        continue
    g = df[gcol].values.astype(float)
    if tcol and tcol in df:
        se = np.abs(g / df[tcol].values.astype(float))
    else:
        se = np.abs((df["net"].values.astype(float)) / df["net_t"].values.astype(float))
    ok = np.isfinite(g) & np.isfinite(se) & (se > 0)
    pool.append(pd.DataFrame({"src": nm, "gross": g[ok], "se": se[ok]}))
    print(f"  {nm:>16}  n={ok.sum():>4}   gross mean {g[ok].mean():+7.2f}  sd {g[ok].std(ddof=1):6.2f}"
          f"   mean se {se[ok].mean():6.2f}")
POOL = pd.concat(pool, ignore_index=True) if pool else pd.DataFrame()
tau_pool = np.sqrt(max(POOL.gross.var(ddof=1) - (POOL.se ** 2).mean(), 0.0)) if len(POOL) else np.nan
print(f"\n  pooled n = {len(POOL)}   var(gross) {POOL.gross.var(ddof=1):.1f}"
      f"   mean se^2 {(POOL.se**2).mean():.1f}")
print(f"  tau (cell 12, 45 combos) ... {tau:.2f} bp")
print(f"  tau (pooled)  ............. {tau_pool:.2f} bp")
print("  These strategies overlap heavily, so the pooled spread is noisy — not a precise number.")

# =================================================================================================
# PART B — the null search
# =================================================================================================
_NC = {}


def filt(zv, lam, key):
    if key not in _NC:
        _NC[key] = bayes_filter(pd.Series(zv, index=grid).shift(1).values, FWD, HFN, lam)
    return _NC[key]


def walk(yhat, vv, nobs, q_out, maxb):
    zin, zout = norm.ppf(QIN_N), norm.ppf(q_out)
    n = len(grid)
    P = px.values
    tr, pos, t = [], None, 0
    while t < n:
        ready = np.isfinite(yhat[t]) and nobs[t] >= 200
        if pos is None:
            if ready:
                c = leg_cost(t, min(t + HFN, n - 1))
                sv = np.sqrt(vv[t])
                if (yhat[t] - c) / sv > zin:
                    pos = (t, 1.0)
                elif (-yhat[t] - c) / sv > zin:
                    pos = (t, -1.0)
        else:
            t0, s = pos
            held = t - t0
            stop = held >= maxb
            if not stop and ready and held >= 1:
                sv = np.sqrt(vv[t])
                c = leg_cost(t, min(t + HFN, n - 1))
                good = ((yhat[t] - c) / sv > zout) if s > 0 else ((-yhat[t] - c) / sv > zout)
                stop = not good
            if stop or t == n - 1:
                r = s * (np.log(P[t]) - np.log(P[t0])) * 1e4
                cc = leg_cost(t0, t)
                tr.append((r, cc, r - cc))
                pos = None
        t += 1
    if len(tr) < 40:
        return None
    T = np.array(tr)
    net, gr, cs = T[:, 2], T[:, 0], T[:, 1]
    se = gr.std(ddof=1) / np.sqrt(len(gr))
    mu, _s, p = shrink(np.array([net.mean()]), np.array([se]), np.array([cs.mean()]), tau)
    return {"n": len(T), "net": net.mean(),
            "t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "shrunk": float(mu[0]), "p": float(p[0])}


def best_of_search(zv, tag):
    out = []
    for lam in LAM_N:
        y, v, nb = filt(zv, lam, (tag, lam))
        for q_out in QOUT_N:
            for mh in MAXH_N:
                r = walk(y, v, nb, q_out, mh)
                if r:
                    out.append({**r, "lam": lam, "q_out": q_out, "maxh": mh})
    if not out:
        return None
    D = pd.DataFrame(out)
    return D.loc[D.shrunk.idxmax()].to_dict(), D


print("\n" + "=" * 118)
print(f"PART B — run the SAME 24-setting search on {N_NULL} rotated (signal-free) copies")
print("=" * 118)
real, D_real = best_of_search(Z_REAL, "real")
print(f"  REAL best of search : shrunk {real['shrunk']:+.2f} bp   net {real['net']:+.2f}   "
      f"t {real['t']:+.2f}   n {real['n']:.0f}   nominal p(>0) {100*real['p']:.1f}%")
print(f"  WINNING SETTING     : lambda={real['lam']}  q_in={QIN_N}  q_out={real['q_out']}  "
      f"MAXH={real['maxh']}h  (horizon {HFN}h, hourly grid, stamp shift 1)")
print("\n  the full real search, ranked:")
_rank = D_real.sort_values("shrunk", ascending=False)[
    ["lam", "q_out", "maxh", "n", "net", "t", "shrunk", "p"]].round(3)
print("  " + _rank.to_string(index=False).replace("\n", "\n  "))
print(f"\n{'draw':>6}{'offset (h)':>12}{'best shrunk':>14}{'best net':>11}{'best t':>9}{'n':>7}")
nulls = []
valid = np.isfinite(Z_REAL)
for d in range(N_NULL):
    off = int(RNG25.integers(24 * 30, len(grid) - 24 * 30))
    zr = np.roll(Z_REAL, off)
    b, _ = best_of_search(zr, f"null{d}")
    if b is None:
        print(f"{d:>6}{off:>12}{'no trades':>25}")
        continue
    nulls.append(b)
    print(f"{d:>6}{off:>12}{b['shrunk']:>14.2f}{b['net']:>11.2f}{b['t']:>9.2f}{b['n']:>7.0f}")
NL = pd.DataFrame(nulls)

# =================================================================================================
# PART C — the honest p-value
# =================================================================================================
print("\n" + "=" * 118)
print("PART C — our best, read against what the SAME search produces from noise")
print("=" * 118)
if len(NL):
    beat = int((NL.shrunk >= real["shrunk"]).sum())
    p_hon = (beat + 1) / (len(NL) + 1)
    print(f"  null best-of-search shrunk edge : mean {NL.shrunk.mean():+.2f}  sd {NL.shrunk.std(ddof=1):.2f}"
          f"  max {NL.shrunk.max():+.2f}  (n={len(NL)} draws)")
    print(f"  null best-of-search |t|         : mean {NL.t.abs().mean():.2f}  max {NL.t.abs().max():.2f}")
    print(f"  our real best                   : {real['shrunk']:+.2f} bp, t {real['t']:+.2f}")
    print(f"\n  null searches beating ours ..... {beat} of {len(NL)}")
    print(f"  HONEST p ....................... {p_hon:.3f}   (nominal was {1-real['p']:.3f})")
    print(f"  inflation factor ............... {p_hon/max(1-real['p'],1e-9):.1f}x")
    print(f"\n  A search of 24 settings on PURE NOISE typically returns a best shrunk edge of "
          f"{NL.shrunk.mean():+.2f} bp.")
    print(f"  That number is the price of searching. It is not zero, and cell 12's prior never saw it.")
    print(f"  AND IT UNDERSTATES US: the null replays 24 settings; the arc ran ~1,138 trials.")
    verdict = ("SURVIVES THE HONEST NULL" if p_hon <= 0.05 else
               "MARGINAL" if p_hon <= 0.20 else "INDISTINGUISHABLE FROM SEARCH LUCK")
else:
    verdict = "NULL FAILED TO PRODUCE TRADES"
print(f"\n  VERDICT: {verdict}")
print("=" * 118)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))
if len(NL):
    ax[0].hist(NL.shrunk, bins=10, color=GRAY, alpha=.75, label=f"best of search on noise (n={len(NL)})")
    ax[0].axvline(real["shrunk"], color=PAL[5], lw=2.4, label=f"our best {real['shrunk']:+.2f}")
    ax[0].axvline(NL.shrunk.mean(), color=PAL[0], ls="--", lw=1.6,
                  label=f"noise mean {NL.shrunk.mean():+.2f}")
    ax[0].axvline(0, color="#0b0b0b", lw=1.0)
    ax[0].set_xlabel("best shrunk edge found by a 24-setting search, bp")
    ax[0].set_ylabel("null draws")
    ax[0].set_title("What the search finds when nothing is there\ndistance from the dashed line is the real claim")
    ax[0].legend(frameon=False, fontsize=8)

ax[1].hist(D_real.shrunk, bins=12, color=PAL[0], alpha=.7, label="real: all 24 settings")
if len(NL):
    ax[1].axvline(NL.shrunk.mean(), color=GRAY, ls="--", lw=1.8, label="noise best-of-search mean")
ax[1].axvline(0, color="#0b0b0b", lw=1.0)
ax[1].set_xlabel("shrunk edge, bp")
ax[1].set_ylabel("settings")
ax[1].set_title("Our whole search, not just its winner\nhow much of the spread clears the noise line")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 25, "null_calibration")
