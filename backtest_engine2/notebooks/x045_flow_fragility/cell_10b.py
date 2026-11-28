# === Cell 10b — is effective_k really 1? Linkage/threshold sensitivity ===
# Cell 10 returned effective_k = 1 of 36 at (single linkage, corr 0.5), which would mean NO deflation
# and DSR 0.969. Single linkage is the loosest choice available: it merges two clusters when ANY pair
# is close ("chaining"), so it systematically UNDER-counts K. A number this favourable, produced by
# the most permissive setting, gets checked before it is quoted.
from backtest.selection import effective_k, dsr, expected_max_sr
BPY = 288 * 365
sel = f"{SEL[0]}|{SEL[1]}|{SEL[2]}"
C = T_post.corr().to_numpy()
iu = np.triu_indices_from(C, k=1)
print(f"pairwise trial correlation over the 36 combos: min {C[iu].min():.3f}  "
      f"median {np.median(C[iu]):.3f}  mean {C[iu].mean():.3f}  max {C[iu].max():.3f}")
print(f"share of pairs with corr > 0.5: {(C[iu] > 0.5).mean()*100:.1f}%   > 0.3: {(C[iu] > 0.3).mean()*100:.1f}%\n")

print(f"{'method':<10}" + "".join(f"{f'thr {t}':>10}" for t in (0.3, 0.5, 0.7, 0.9)))
grid = {}
for m in ("single", "average", "complete", "ward"):
    row = []
    for t in (0.3, 0.5, 0.7, 0.9):
        k = effective_k(T_post, threshold=t, method=m)
        grid[(m, t)] = k; row.append(k)
    print(f"{m:<10}" + "".join(f"{k:>10}" for k in row))

ks = sorted(set(grid.values()) | {36})
print(f"\n{'K':>5}{'luck-max SR (ann)':>20}{'DSR post-swap':>16}{'DSR pre-swap':>15}")
for K in ks:
    print(f"{K:>5}{expected_max_sr(K, var_post)*np.sqrt(BPY):>20.3f}"
          f"{dsr(T_post[sel], K=K, sr_variance=var_post):>16.4f}"
          f"{dsr(T_pre[sel], K=K, sr_variance=var_pre):>15.4f}")

sr_ann = (T_post.mean() / T_post.std() * np.sqrt(BPY)).sort_values(ascending=False)
print(f"\nselected {sel} ranks {list(sr_ann.index).index(sel)+1} of 36 "
      f"(best {sr_ann.iloc[0]:+.3f} = {sr_ann.index[0]}, selected {sr_ann[sel]:+.3f})")
print("NOT the family maximum -> the classic 'selected maximum' bias is weaker here than K alone implies.")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
a = ax[0]
a.hist(C[iu], bins=40, color=PAL[0], alpha=.85)
a.axvline(0.5, color="k", ls="--", lw=1.3, label="0.5 cut")
a.set_xlabel("pairwise trial correlation"); a.set_title("how redundant are the 36 combos?")
a.legend(fontsize=8)
a = ax[1]
Ks = np.arange(1, 46)
a.plot(Ks, [dsr(T_post[sel], K=int(k), sr_variance=var_post) for k in Ks], color=PAL[0], lw=1.8, label="post-swap")
a.plot(Ks, [dsr(T_pre[sel], K=int(k), sr_variance=var_pre) for k in Ks], color=PAL[3], lw=1.8, label="pre-swap")
a.axhline(0.95, color="k", ls="--", lw=1.2, label="0.95 bar")
for m, t in (("single", 0.5), ("average", 0.5), ("ward", 0.5)):
    a.axvline(grid[(m, t)], color=GRAY, lw=.9, ls=":")
a.set_xlabel("K"); a.set_ylabel("DSR"); a.set_title("DSR vs K, with the candidate K's marked")
a.legend(fontsize=8)
cellplot(fig, 11, "effective_k_sensitivity")
