# The top-trader series has a CONTIGUOUS hole. Locate every gap, then price the trade-off.
print("gap map (months with >20% NaN):")
for c in ["tt_pos_ls", "tt_acct_ls", "taker_ls", "retail_ls"]:
    m = X[c].isna().groupby(d.t.dt.to_period("M")).mean()
    bad = m[m > 0.2]
    if len(bad):
        print("  {:<12} {} -> {}   ({} months, {:.1f}% of all rows)".format(
            c, bad.index[0], bad.index[-1], len(bad), X[c].isna().mean() * 100))

TT = ["tt_pos_ls", "tt_acct_ls", "retail_v_tt"]
core = [c for c in X.columns if c not in TT]
v_full = X.notna().all(axis=1).values & np.isfinite(up) & (ar + HOLD < n)
v_core = X[core].notna().all(axis=1).values & np.isfinite(up) & (ar + HOLD < n)


def neff(mask):
    cc = np.zeros(n + 2)
    ii = np.where(mask)[0]
    np.add.at(cc, ii + 1, 1)
    np.add.at(cc, tend[ii] + 1, -1)
    cc = np.cumsum(cc)[:n]
    iv = np.where(cc > 0, 1.0 / np.maximum(cc, 1e-9), 0.0)
    csx = np.r_[0.0, np.cumsum(iv)]
    u = (csx[np.minimum(tend + 1, n)] - csx[ar + 1]) / np.maximum(tend - ar, 1)
    return mask.sum() * u[mask].mean(), u


print("\n{:<26}{:>10}{:>10}{:>9}{:>28}".format("feature set", "samples", "N_eff", "feats", "2022 coverage"))
for nm, mask, k in (("FULL (23 feats)", v_full, X.shape[1]), ("CORE (drop 3 top-trader)", v_core, len(core))):
    ne, _ = neff(mask)
    y22 = mask[(d.t.dt.year == 2022).values].mean() * 100
    print("{:<26}{:>10,}{:>10,.0f}{:>9}{:>27.1f}%".format(nm, int(mask.sum()), ne, k, y22))

for nm, mask in (("FULL", v_full), ("CORE", v_core)):
    tr = mask & (d.t.values < np.datetime64("2023-03-01"))
    ne, u = neff(mask)
    print("  {:<6} TRAIN split: {:>8,} samples, N_eff {:>7,.0f}   | 2022 rows kept {:>8,}".format(
        nm, int(tr.sum()), tr.sum() * u[tr].mean(), int((mask & (d.t.dt.year == 2022).values).sum())))
