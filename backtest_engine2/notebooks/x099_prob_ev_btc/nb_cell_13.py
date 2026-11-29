# =================================================================================================
# x099 CELL 13 — IS THE CROWD SIGNAL JUST MEAN REVERSION IN A COSTUME?
#
# Cell 12 left one thread: gross averaged +17.40 bp across ALL 45 combos, not 0. Something lifts
# every variant at once. The obvious suspect: if retail positioning simply FOLLOWS recent price,
# then "fade the crowd" is "fade the last move" — ordinary reversion, and the poker mapping is
# decoration on a plain price effect.
#
# Three tests, cheapest first, and part B is the one that decides it.
#
#   A  CORRELATION      retail_ls variants vs trailing returns. High |rho| = it IS a price proxy.
#
#   B  THE CHEAP THING  run the IDENTICAL quintile rule on trailing return alone. Same trade(),
#                       same costs, same spacing — only the feature changes. This is the
#                       selectivity-must-pay test: the new thing has to beat the free thing, not
#                       just beat zero.
#                       KILL: if plain reversion earns >= the crowd signal's shrunk edge.
#
#   C  DISAGREEMENT     restrict retail's trades to bars where retail and reversion point OPPOSITE
#                       ways. If retail still pays there, it carries information price does not.
#                       No fitted betas, no full-sample residualisation, so no look-ahead.
#
# Deliberately NOT residualising with an OLS beta: fitting beta on the full sample would leak.
# The disagreement subset answers the same question without estimating anything.
#
# SELECTION CARDINALITY: part B adds 3 features x 3 horizons = 9 genuinely new combos. Part C is a
# subset of trades already counted in cell 10, so it adds 0. Running total after this cell: 996.
#
# Reuses cell 10 (trade, VAR, grid, lp, px, WINS, HRS), cell 12 (shrink, tau), cell 1 (spread_bp,
# COMM_BP, SWAP_BP, cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import spearmanr

# trailing returns — strictly past-looking, available at t
REV = {}
for lb, nm in [(6, "ret_6h"), (24, "ret_24h"), (24 * 7, "ret_7d")]:
    REV[nm] = (lp - lp.shift(lb)) * 1e4

# =================================================================================================
# A — is it a price proxy?
# =================================================================================================
print("=" * 112)
print("A — CORRELATION.  Does retail positioning just follow recent price?")
print("=" * 112)
print(f"{'retail_ls window':>20}" + "".join(f"{k:>12}" for k in REV) + f"{'max |rho|':>12}{'reading':>18}")
carr = []
for w in WINS:
    xa = VAR["retail_ls"][w].values
    rr = []
    for k, v in REV.items():
        ok = np.isfinite(xa) & np.isfinite(v.values)
        rr.append(spearmanr(xa[ok], v.values[ok]).statistic if ok.sum() > 200 else np.nan)
    mx = np.nanmax(np.abs(rr))
    read = ("IS a price proxy" if mx > 0.70 else "partly price" if mx > 0.40 else "mostly its own")
    carr.append({"window": w, **dict(zip(REV, rr)), "max_abs": mx, "read": read})
    print(f"{w:>20}" + "".join(f"{v:>12.3f}" for v in rr) + f"{mx:>12.3f}{read:>18}")
CR = pd.DataFrame(carr)

# =================================================================================================
# B — the cheap thing, run through the identical machinery
# =================================================================================================
print("\n" + "=" * 112)
print("B — THE CHEAP THING.  Same rule, same costs, feature = trailing return instead of the crowd.")
print("=" * 112)
print(f"{'feature':>14}{'H':>5}{'n':>7}{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
brows = []
for nm, v in REV.items():
    for H in HRS:
        r = trade(v.values, H)
        if r is None:
            continue
        r.pop("series", None)
        se = abs(r["gross"] / r["gross_t"]) if r["gross_t"] else np.nan
        mu, sd, p = shrink(np.array([r["net"]]), np.array([se]), np.array([r["cost"]]), tau)
        brows.append({"feature": nm, "H": H, "se": se, "shrunk": mu[0], "p_pos": p[0], **r})
        print(f"{nm:>14}{H:>5}{r['n']:>7}{r['gross']:>9.2f}{r['cost']:>8.2f}{r['net']:>9.2f}"
              f"{r['net_t']:>7.2f}{mu[0]:>9.2f}{100*p[0]:>8.1f}%")
B = pd.DataFrame(brows)
best_rev = B.loc[B.shrunk.idxmax()] if len(B) else None

# the crowd survivors from cell 12, for the head-to-head
CROWD = A[(A.feature == "retail_ls") & (A.p_pos > 0.90)].copy()
if not len(CROWD):
    CROWD = A[A.feature == "retail_ls"].nlargest(2, "p_pos").copy()
print(f"\n  best REVERSION cell ....... {best_rev.feature} {best_rev.H}h   "
      f"net {best_rev.net:+.2f}  shrunk {best_rev.shrunk:+.2f}  p(>0) {100*best_rev.p_pos:.1f}%")
print(f"  best CROWD cell ........... retail_ls {CROWD.iloc[0].window} {CROWD.iloc[0].H}h   "
      f"net {CROWD.iloc[0].net:+.2f}  shrunk {CROWD.iloc[0].shrunk:+.2f}  p(>0) {100*CROWD.iloc[0].p_pos:.1f}%")
beats = CROWD.shrunk.max() > best_rev.shrunk
print(f"  does the crowd beat the free thing? {'YES' if beats else 'NO — the cheap thing is as good'}")

# =================================================================================================
# C — where they disagree, who is right?
# =================================================================================================
print("\n" + "=" * 112)
print("C — DISAGREEMENT.  Crowd rule restricted to bars where it points AGAINST the reversion rule.")
print("=" * 112)


def sides_of(x, H, lag=1, q=0.20):
    s = pd.Series(x, index=grid).shift(lag)
    w = 90 * 24
    hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(1 - q)
    lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(q)
    return np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))


def trade_on(side, H, restrict=None):
    """Cell 10's trade(), but taking an explicit side vector and an optional entry restriction."""
    fwd = (lp.shift(-H) - lp).values * 1e4
    ok = np.isfinite(fwd) & (side != 0)
    if restrict is not None:
        ok &= restrict
    idx = np.where(ok)[0][::H]
    if len(idx) < 40:
        return None
    pe, xe = px.values[idx], np.minimum(idx + H, len(px) - 1)
    nd = np.asarray((grid[xe].normalize() - grid[idx].normalize()).days)
    cst = spread_bp(pe) + spread_bp(px.values[xe]) + COMM_BP + SWAP_BP * ((nd > 0) + np.maximum(nd - 1, 0))
    net = side[idx] * fwd[idx] - cst
    gr = side[idx] * fwd[idx]
    return {"n": len(idx), "gross": gr.mean(), "cost": cst.mean(), "net": net.mean(),
            "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
            "gross_t": gr.mean() / (gr.std(ddof=1) / np.sqrt(len(gr)))}


print(f"{'crowd cell':>22}{'vs':>10}{'agree%':>9}{'subset':>10}{'n':>7}"
      f"{'gross':>9}{'cost':>8}{'net':>9}{'t':>7}{'shrunk':>9}{'p(>0)':>9}")
crows = []
for _, cr in CROWD.iterrows():
    s_crowd = sides_of(VAR["retail_ls"][cr.window].values, cr.H)
    for nm in REV:
        s_rev = sides_of(REV[nm].values, cr.H)
        both = (s_crowd != 0) & (s_rev != 0)
        agree = (s_crowd[both] == s_rev[both]).mean() if both.sum() else np.nan
        dis = both & (s_crowd != s_rev)
        r = trade_on(s_crowd, cr.H, restrict=dis)
        if r is None:
            print(f"{'retail '+cr.window+' '+str(cr.H)+'h':>22}{nm:>10}{100*agree:>8.1f}%"
                  f"{'disagree':>10}{'too few':>7}")
            continue
        se = abs(r["gross"] / r["gross_t"])
        mu, sd, p = shrink(np.array([r["net"]]), np.array([se]), np.array([r["cost"]]), tau)
        crows.append({"window": cr.window, "H": cr.H, "vs": nm, "agree": agree,
                      "shrunk": mu[0], "p_pos": p[0], **r})
        print(f"{'retail '+cr.window+' '+str(cr.H)+'h':>22}{nm:>10}{100*agree:>8.1f}%"
              f"{'disagree':>10}{r['n']:>7}{r['gross']:>9.2f}{r['cost']:>8.2f}{r['net']:>9.2f}"
              f"{r['net_t']:>7.2f}{mu[0]:>9.2f}{100*p[0]:>8.1f}%")
D = pd.DataFrame(crows)

# =================================================================================================
# VERDICT
# =================================================================================================
proxy = CR.max_abs.max() > 0.70
dis_ok = bool(len(D) and (D.net > 0).all() and (D.net_t > 2).any())
print("\n" + "=" * 112)
print("--- pre-committed decision rule ---")
print(f"  A  max |rho| crowd vs trailing return .... {CR.max_abs.max():.3f}  "
      f"({'IS a price proxy' if proxy else 'not a simple price proxy'})")
print(f"  B  best reversion shrunk edge ........... {best_rev.shrunk:+.2f} bp  (p {100*best_rev.p_pos:.1f}%)")
print(f"     best crowd shrunk edge ............... {CROWD.shrunk.max():+.2f} bp  "
      f"(p {100*CROWD.p_pos.max():.1f}%)")
print(f"     crowd beats the free thing? .......... {'YES' if beats else 'NO'}")
if len(D):
    print(f"  C  disagreement trades: {len(D)} tested, net>0 in {(D.net>0).sum()}, "
          f"t>2 in {(D.net_t>2).sum()}, best p(>0) {100*D.p_pos.max():.1f}%")
verdict = ("INDEPENDENT OF REVERSION" if (beats and dis_ok) else
           "PARTLY REVERSION" if (beats or dis_ok) else
           "KILLED — it was mean reversion")
print(f"  VERDICT: {verdict}")
print("=" * 112)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))

lab, val, col = [], [], []
for _, r in B.iterrows():
    lab.append(f"{r.feature}\n{r.H}h"); val.append(r.shrunk); col.append(GRAY)
for _, r in CROWD.iterrows():
    lab.append(f"crowd {r.window}\n{r.H}h"); val.append(r.shrunk); col.append(PAL[0])
ax[0].bar(range(len(val)), val, color=col)
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(range(len(lab)))
ax[0].set_xticklabels(lab, fontsize=6.5)
ax[0].set_ylabel("shrunk edge, bp/trade")
ax[0].set_title("B — the crowd (blue) vs plain reversion (grey)\nafter shrinkage, same costs, same rule")

if len(D):
    xx = np.arange(len(D))
    ax[1].bar(xx - .2, D.gross, width=.4, color=PAL[0], label="gross")
    ax[1].bar(xx + .2, D.net, width=.4, color=[PAL[0] if v > 0 else PAL[5] for v in D.net], label="net")
    ax[1].plot(xx, D.cost, "_", ms=16, color=PAL[5], label="cost")
    ax[1].axhline(0, color="#0b0b0b", lw=1.0)
    ax[1].set_xticks(xx)
    ax[1].set_xticklabels([f"{r.window} {r.H}h\nvs {r.vs}" for _, r in D.iterrows()], fontsize=6.5)
    ax[1].set_ylabel("bp per trade")
    ax[1].set_title("C — only where the crowd disagrees with price\npositive = it knows something price doesn't")
    ax[1].legend(frameon=False, fontsize=8)
else:
    ax[1].text(.5, .5, "no disagreement subset large enough", ha="center", va="center", color=GRAY)

fig.tight_layout()
cellplot(fig, 13, "reversion_proxy")
