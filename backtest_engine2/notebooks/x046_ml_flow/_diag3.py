# third option: also drop taker_ls (its own Jan-May 2022 hole). How much of the bear comes back?
SETS = {
    "A FULL (23)": [c for c in X.columns],
    "B drop 3 top-trader (20)": [c for c in X.columns if c not in ["tt_pos_ls", "tt_acct_ls", "retail_v_tt"]],
    "C also drop taker_ls (19)": [c for c in X.columns if c not in ["tt_pos_ls", "tt_acct_ls", "retail_v_tt", "taker_ls"]],
}
is22 = (d.t.dt.year == 2022).values
print("{:<28}{:>9}{:>10}{:>9}{:>13}{:>12}".format("feature set", "feats", "N_eff", "2022 %", "train N_eff", "test N_eff"))
for nm, cols in SETS.items():
    m = X[cols].notna().all(axis=1).values & np.isfinite(up) & (ar + HOLD < n)
    cc = np.zeros(n + 2)
    ii = np.where(m)[0]
    np.add.at(cc, ii + 1, 1)
    np.add.at(cc, tend[ii] + 1, -1)
    cc = np.cumsum(cc)[:n]
    iv = np.where(cc > 0, 1.0 / np.maximum(cc, 1e-9), 0.0)
    csx = np.r_[0.0, np.cumsum(iv)]
    u = (csx[np.minimum(tend + 1, n)] - csx[ar + 1]) / np.maximum(tend - ar, 1)
    tr = m & (d.t.values < np.datetime64("2023-03-01"))
    te = m & (d.t.values >= np.datetime64("2024-01-01"))
    print("{:<28}{:>9}{:>10,.0f}{:>8.1f}%{:>13,.0f}{:>12,.0f}".format(
        nm, len(cols), m.sum() * u[m].mean(), m[is22].mean() * 100,
        tr.sum() * u[tr].mean(), te.sum() * u[te].mean()))

print("\nwhat 2022 was: BTC {:,.0f} -> {:,.0f}  ({:+.0f}%) - the only sustained bear in the window".format(
    d.c[d.t.dt.year == 2022].iloc[0], d.c[d.t.dt.year == 2022].iloc[-1],
    (d.c[d.t.dt.year == 2022].iloc[-1] / d.c[d.t.dt.year == 2022].iloc[0] - 1) * 100))
m22 = (split >= 0) & is22
print("short-label rate in 2022 (kept rows, FULL): {:.1f}%   vs whole sample {:.1f}%".format(
    (lab[m22] == -1).mean() * 100, (lab[split >= 0] == -1).mean() * 100))
