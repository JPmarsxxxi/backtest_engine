# === Cell 10 — Stage 9: DEFLATED SHARPE (skills/09-selection.md, AFML ch14) ===
# The only stage that prices "you picked the best of K". Cell 9's Monte Carlo asked whether the trade
# TIMING beat chance (it did, p 0.008-0.012); it said nothing about having selected this config from
# a family. That is this cell.
#
# TRIAL FAMILY = Cell 7's 36-combo grid (3 z x 3 adv x 4 hold). It is the enumerable, reproducible
# part of the ~45 configs the log claims. Our shipped config (z=-1.5, adv=1.0, hold=144) IS one of
# the 36, so the selected Sharpe and the trial Sharpes come from ONE construction - like for like.
#
# HONEST LIMIT (log method-lesson 10): DSR prices SELECTION, not EDA. Two fuel measures were
# discarded, the target changed once and the horizon moved 8h->1h AFTER seeing results. No K
# corrects that. K=45 is reported below as a sensitivity, not as a fix.
from backtest.selection import dsr, effective_k, expected_max_sr

BPY = 288 * 365
SEL = (-1.5, 1.0, 144)
assert SEL in COMBOS, "the shipped config is not in the grid"

# ---- per-bar net return series for every combo, one construction, two cost bases ---------------
lr = np.diff(lc_all, prepend=lc_all[0])                    # log return at bar t = log p[t]-log p[t-1]
def bars(c, with_swap):
    w = W_TAB[c].BTCUSD.values
    pos = np.r_[0.0, w[:-1]]                               # held during bar t if entered at t-1
    cbp = np.zeros(len(dates))
    for a, b in TRD[c]:
        cbp[a] += 2 * COMM_BPS_SIDE + 2 * halfv[a]         # round trip lumped at entry
        if with_swap:
            m = (rolls_a > dates[a]) & (rolls_a <= dates[b])
            cbp[a] += SWAP_BP_NIGHT * ((m & ~fri_a).sum() + FRI_MULT * (m & fri_a).sum())
    return pos * lr - cbp / 1e4

for label, with_swap in (("post-swap (tradable)", True), ("pre-swap (Cell-9 basis)", False)):
    T = pd.DataFrame({f"{z}|{a}|{h}": bars((z, a, h), with_swap) for (z, a, h) in COMBOS}, index=dates)
    sr_pb = T.mean() / T.std()                             # PER-BAR Sharpes, what dsr() expects
    sel_col = f"{SEL[0]}|{SEL[1]}|{SEL[2]}"
    k_eff = effective_k(T, threshold=0.5)
    var_sr = float(sr_pb.var(ddof=1))
    sel_ret = T[sel_col]

    print("=" * 100)
    print(f"{label}   trials={len(COMBOS)}   effective_k={k_eff}   (corr threshold 0.5)")
    print("=" * 100)
    print(f"  selected {sel_col:<14} ann Sharpe {sr_pb[sel_col]*np.sqrt(BPY):+.3f}   "
          f"rank {int((sr_pb > sr_pb[sel_col]).sum())+1} of {len(COMBOS)}")
    print(f"  family   ann Sharpe  min {sr_pb.min()*np.sqrt(BPY):+.3f}  median {sr_pb.median()*np.sqrt(BPY):+.3f}"
          f"  max {sr_pb.max()*np.sqrt(BPY):+.3f}   sd(trial SR) {np.sqrt(var_sr)*np.sqrt(BPY):.3f}")
    print(f"  {'K':>5}{'luck-max SR (ann)':>20}{'DSR':>10}")
    for K in sorted({1, k_eff, 10, len(COMBOS), 45}):
        lm = expected_max_sr(K, var_sr) * np.sqrt(BPY)
        print(f"  {K:>5}{lm:>20.3f}{dsr(sel_ret, K=K, sr_variance=var_sr):>10.4f}"
              f"{'   <- effective_k' if K == k_eff else ''}")
    if with_swap:
        T_post, sr_post, keff_post, var_post, sel_post = T, sr_pb, k_eff, var_sr, sel_col
    else:
        T_pre, sr_pre, keff_pre, var_pre = T, sr_pb, k_eff, var_sr
    print()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
a = ax[0]
sr_ann = sr_post * np.sqrt(BPY)
a.hist(sr_ann, bins=18, color=PAL[0], alpha=.85)
a.axvline(sr_ann[sel_post], color=PAL[7], lw=2, label=f"selected {sr_ann[sel_post]:.2f}")
a.axvline(expected_max_sr(keff_post, var_post) * np.sqrt(BPY), color="k", ls="--", lw=1.4,
          label=f"luck-max @K={keff_post}")
a.axvline(0, color=GRAY, lw=.8)
a.set_xlabel("annualised Sharpe"); a.set_title(f"the {len(COMBOS)}-combo family (post-swap)")
a.legend(fontsize=8)

a = ax[1]
Ks = np.arange(1, 51)
for lab, v, sr_, col in (("post-swap", var_post, sr_post, PAL[0]), ("pre-swap", var_pre, sr_pre, PAL[3])):
    a.plot(Ks, [dsr(T_post[sel_post] if lab == "post-swap" else T_pre[sel_post], K=int(k), sr_variance=v)
                for k in Ks], color=col, lw=1.8, label=lab)
a.axhline(0.95, color="k", ls="--", lw=1.2, label="0.95")
a.axvline(keff_post, color=GRAY, lw=1.0, ls=":")
a.set_xlabel("K (trials)"); a.set_ylabel("DSR"); a.set_title("DSR vs trial count"); a.legend(fontsize=8)

a = ax[2]
im = a.imshow(T_post.corr().to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
a.set_title(f"trial correlation (effective_k = {keff_post} of {len(COMBOS)})")
a.set_xticks([]); a.set_yticks([]); fig.colorbar(im, ax=a, fraction=.046)
cellplot(fig, 10, "deflated_sharpe")
