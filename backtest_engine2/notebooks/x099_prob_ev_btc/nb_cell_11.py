# =================================================================================================
# x099 CELL 11 — TWO CHEAP KILLS on cell 10's survivors.
#
# Cell 10 passed 3 signal combos and 4 CONTROL combos through all three gates. Before any of that
# counts, two things could end it, and both are arithmetic on what we already have.
#
#   KILL 1  IS IT JUST BETA?  The rule goes long when the crowd is short. Over 2020-09 -> 2023-03
#           BTC went from ~$11k to ~$28k. If the rule sits mostly long, we measured the bull market.
#           EXACT decomposition, no modelling:
#               mean(side * fwd) = mean(side) * mean(fwd)  +  cov(side, fwd)
#                                  \___ BETA ___/            \___ SIGNAL ___/
#           A real signal lives in the covariance. PASS: signal term > 0 and still beats cost.
#
#   KILL 2  IS IT ONE SIGNAL OR TWO?  retail (count_long_short_ratio) and the "control"
#           (count_toptrader_long_short_ratio) BOTH cleared gate 3. Top traders are a SUBSET of all
#           traders, so these series may be near-duplicates. If they are, cell 10 found one effect
#           and my retail-vs-sharp reading was wrong twice over.
#           Correlate them directly, on the exact transforms cell 10 traded.
#
# No new strategies, no new parameters. Reuses cell 10 (G3, VAR, trade, grid, lp, px, ROLE) and
# cell 1 (spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================
from scipy.stats import spearmanr

W = G3[G3.gate3].copy() if len(G3) and G3.gate3.any() else G3.copy()
print("=" * 112)
print(f"KILL 1 — BETA vs SIGNAL.  Rows: the {len(W)} combos that cleared all three gates.")
print("=" * 112)


def decompose(x, H, lag=1, q=0.20):
    """Rebuild cell 10's trade EXACTLY, then split the gross into beta and signal."""
    s = pd.Series(x, index=grid).shift(lag)
    w = 90 * 24
    hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(1 - q)
    lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(q)
    side = np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))
    fwd = (lp.shift(-H) - lp).values * 1e4
    ok = np.isfinite(s.values) & np.isfinite(hi.values) & np.isfinite(lo.values) & np.isfinite(fwd)
    idx = np.where(ok)[0][::H]
    idx = idx[side[idx] != 0]
    sd, fw = side[idx], fwd[idx]

    pe, xe = px.values[idx], np.minimum(idx + H, len(px) - 1)
    d_in, d_out = grid[idx].normalize(), grid[xe].normalize()
    nd = np.asarray((d_out - d_in).days)
    cst = spread_bp(pe) + spread_bp(px.values[xe]) + COMM_BP + SWAP_BP * ((nd > 0) + np.maximum(nd - 1, 0))

    beta = sd.mean() * fw.mean()
    sig = np.cov(sd, fw, ddof=1)[0, 1]                  # == mean(sd*fw) - mean(sd)*mean(fw)
    # t-stat on the SIGNAL term only: de-mean side so the directional tilt cannot contribute
    sig_series = (sd - sd.mean()) * fw
    sig_t = sig_series.mean() / (sig_series.std(ddof=1) / np.sqrt(len(sig_series)))
    return {"n": len(idx), "pct_long": 100 * (sd > 0).mean(), "mean_side": sd.mean(),
            "mean_fwd": fw.mean(), "gross": (sd * fw).mean(), "beta_bp": beta, "signal_bp": sig,
            "signal_t": sig_t, "cost": cst.mean(), "net_signal_only": sig - cst.mean()}


print(f"{'feature':>20}{'role':>9}{'win':>5}{'H':>4}{'n':>6}{'%long':>7}{'mean fwd':>10}"
      f"{'gross':>9}{'BETA':>9}{'SIGNAL':>9}{'sig_t':>8}{'cost':>7}{'sig-cost':>10}{'verdict':>10}")
rows = []
for _, r in W.iterrows():
    d = decompose(VAR[r.feature][r.window].values, r.H)
    ok = d["net_signal_only"] > 0 and d["signal_t"] > 2
    rows.append({"feature": r.feature, "role": ROLE[r.feature], "window": r.window, "H": r.H, **d,
                 "kill1_pass": ok})
    print(f"{r.feature:>20}{ROLE[r.feature]:>9}{r.window:>5}{r.H:>4}{d['n']:>6}{d['pct_long']:>7.1f}"
          f"{d['mean_fwd']:>10.2f}{d['gross']:>9.2f}{d['beta_bp']:>9.2f}{d['signal_bp']:>9.2f}"
          f"{d['signal_t']:>8.2f}{d['cost']:>7.2f}{d['net_signal_only']:>10.2f}"
          f"{'SURVIVES' if ok else 'BETA':>10}")
K = pd.DataFrame(rows)

print(f"\n  BETA   = mean(side) x mean(forward return).  Pure market exposure — free from an index fund.")
print(f"  SIGNAL = cov(side, forward return).  The part that needed the feature.")
print(f"  sig_t is computed on a DE-MEANED side, so the directional tilt cannot inflate it.")
print(f"\n  survivors of KILL 1: {int(K.kill1_pass.sum())} of {len(K)}"
      f"   (signals {int(K[(K.role=='signal')].kill1_pass.sum())}, "
      f"controls {int(K[(K.role=='CONTROL')].kill1_pass.sum())})")

# =================================================================================================
# KILL 2 — are the two count-ratios the same series?
# =================================================================================================
print("\n" + "=" * 112)
print("KILL 2 — ONE SIGNAL OR TWO?  retail vs top-trader COUNT ratio, on the transforms cell 10 traded")
print("=" * 112)
PAIRS = [("retail_ls", "toptrader_count_ls"), ("retail_ls", "toptrader_ls"),
         ("toptrader_count_ls", "toptrader_ls")]
print(f"{'pair':>44}{'window':>9}{'n both':>9}{'spearman':>11}{'reading':>26}")
cor = []
for a, b in PAIRS:
    for w in ["lvl", "z7", "d1"]:
        xa, xb = VAR[a][w].values, VAR[b][w].values
        ok = np.isfinite(xa) & np.isfinite(xb)
        if ok.sum() < 200:
            continue
        rho = spearmanr(xa[ok], xb[ok]).statistic
        read = ("SAME SERIES" if abs(rho) > 0.85 else
                "near-duplicate" if abs(rho) > 0.65 else
                "related" if abs(rho) > 0.35 else "independent")
        cor.append({"a": a, "b": b, "window": w, "rho": rho, "read": read})
        print(f"{a+' vs '+b:>44}{w:>9}{ok.sum():>9,}{rho:>11.3f}{read:>26}")
C = pd.DataFrame(cor)

# do the two count-ratio strategies actually trade together?
print("\n  Do the two count-ratio rules take the SAME positions?")
print(f"{'window':>9}{'H':>4}{'bars both act':>15}{'same side':>12}{'agreement':>12}")


def sides(x, H, lag=1, q=0.20):
    s = pd.Series(x, index=grid).shift(lag)
    w = 90 * 24
    hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(1 - q)
    lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(q)
    return np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))


for w in ["z7", "d1"]:
    for H in [6, 12, 24]:
        sa = sides(VAR["retail_ls"][w].values, H)
        sb = sides(VAR["toptrader_count_ls"][w].values, H)
        both = (sa != 0) & (sb != 0)
        if both.sum() < 50:
            continue
        agr = (sa[both] == sb[both]).mean()
        print(f"{w:>9}{H:>4}{both.sum():>15,}{int((sa[both]==sb[both]).sum()):>12,}{agr:>11.1%}")

# =================================================================================================
# VERDICT
# =================================================================================================
sig_alive = K[(K.role == "signal") & K.kill1_pass]
rho_main = C[(C.a == "retail_ls") & (C.b == "toptrader_count_ls")].rho.abs().max()
print("\n" + "=" * 112)
print("--- verdict ---")
print(f"  KILL 1  combos where the SIGNAL term alone still beats cost: {int(K.kill1_pass.sum())} of {len(K)}")
if len(sig_alive):
    print(sig_alive[["feature", "window", "H", "n", "pct_long", "beta_bp", "signal_bp",
                     "signal_t", "cost", "net_signal_only"]].round(2).to_string(index=False))
print(f"  KILL 2  max |rho| retail vs toptrader-count: {rho_main:.3f}  -> "
      f"{'ONE SIGNAL, not two' if rho_main > 0.65 else 'genuinely separate series'}")
verdict = "STILL STANDING" if len(sig_alive) else "KILLED — it was market exposure"
print(f"  VERDICT: {verdict}")
print("  Reminder: anything still standing owes cell 8's shrinkage before it is a finding.")
print("=" * 112)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))

lab = [f"{r.feature[:14]}\n{r.window} {r.H}h" for _, r in K.iterrows()]
xx = np.arange(len(K))
ax[0].bar(xx - .2, K.beta_bp, width=.4, color=GRAY, label="BETA (market exposure)")
ax[0].bar(xx + .2, K.signal_bp, width=.4, color=PAL[0], label="SIGNAL (needed the feature)")
ax[0].plot(xx, K.cost, "_", ms=18, color=PAL[5], label="cost")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx)
ax[0].set_xticklabels(lab, fontsize=6.5)
ax[0].set_ylabel("bp per trade")
ax[0].set_title("KILL 1 — where does the money come from?\nbelow the cost dash = does not pay")
ax[0].legend(frameon=False, fontsize=8)

C["pair"] = C.a.str.slice(0, 12) + " vs " + C.b.str.slice(0, 12)
pv = C.pivot(index="pair", columns="window", values="rho")
im = ax[1].imshow(pv.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax[1].set_xticks(range(len(pv.columns)))
ax[1].set_xticklabels(pv.columns)
ax[1].set_yticks(range(len(pv.index)))
ax[1].set_yticklabels(pv.index, fontsize=7)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        if np.isfinite(pv.values[i, j]):
            ax[1].text(j, i, f"{pv.values[i,j]:.2f}", ha="center", va="center", fontsize=9)
ax[1].set_title("KILL 2 — are these the same series?\n|rho| > 0.65 = one signal wearing two names")
fig.colorbar(im, ax=ax[1])

fig.tight_layout()
cellplot(fig, 11, "beta_and_duplication")
