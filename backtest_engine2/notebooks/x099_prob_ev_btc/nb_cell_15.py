# =================================================================================================
# x099 CELL 15 — BETA RE-CHECK on the DERIVED rules, plus the per-year net I owed.
#
# Cell 11 split gross into beta and signal and cleared the crowd rule — but that was the QUINTILE
# rule at 40% selectivity. Cell 14's derived rules trade 59-80% of chances. At 12h spacing and 80%
# selectivity the book is in the market almost continuously, so a directional tilt that was
# harmless at 40% can carry the whole result now. Cell 11's clearance does not transfer.
#
#   mean(side * fwd) = mean(side) * mean(fwd)  +  cov(side, fwd)
#                      \___ BETA ___/            \___ SIGNAL ___/
#
# BETA is free from an index fund. Only the covariance needed the feature.
#   PASS: signal term alone still beats cost, and its t (on a DE-MEANED side, so the tilt cannot
#         contribute) exceeds 2.
#
# AND THE SECOND DEBT: cell 14 reported per-year SELECTIVITY but not per-year NET. 2022 is the year
# cell 10 found the sign flipping, and the derived rule still trades 56% of it.
#   PASS: net > 0 in >= 3 of the 4 years with n >= 40.
#
# EXPOSURE is reported too — time in market and net long share — because at 80% selectivity those
# are the numbers that decide whether this is a strategy or a leveraged BTC position.
#
# NO NEW TRIALS. Same 12 combos as cell 14, re-scored. Running total stays 1,014.
#
# Reuses cell 14 (walkforward_fit, cost_at, MIN_FIT), cell 10 (VAR, grid, lp, px),
# cell 12 (shrink, tau), cell 1 (spread_bp, COMM_BP, SWAP_BP, cellplot, PAL, GRAY). TRAIN only.
# =================================================================================================


def sides_and_idx(window, H, rule):
    """Rebuild cell 14's rule EXACTLY, returning the entry indices and the side taken."""
    x = VAR["retail_ls"][window].values
    xl = pd.Series(x, index=grid).shift(1).values
    fwd = (lp.shift(-H) - lp).values * 1e4
    valid = np.isfinite(xl) & np.isfinite(fwd)

    if rule == "A":
        s = pd.Series(xl, index=grid)
        w = 90 * 24
        hi = s.shift(1).rolling(w, min_periods=w // 3).quantile(0.8)
        lo = s.shift(1).rolling(w, min_periods=w // 3).quantile(0.2)
        side_all = np.where(s > hi, -1.0, np.where(s < lo, +1.0, 0.0))
        ready = np.isfinite(hi.values) & np.isfinite(lo.values)
        exp_r = None
    else:
        if rule == "B":
            a, b, used = walkforward_fit(xl, fwd, H, valid)
            exp_r = a + b * xl
        else:
            rv = (pd.Series(lp, index=grid).diff().rolling(24).std() * 1e4 * np.sqrt(H)).values
            yv = np.where(np.isfinite(rv) & (rv > 0), fwd / rv, np.nan)
            a, b, used = walkforward_fit(xl, yv, H, valid & np.isfinite(yv))
            exp_r = (a + b * xl) * rv
        ready = np.isfinite(exp_r) & (used >= MIN_FIT)
        side_all = None

    idx_all = np.where(valid & ready)[0]
    idx_all = idx_all[idx_all % H == 0]
    cst_all, _ = cost_at(idx_all, H)
    if rule == "A":
        take = side_all[idx_all] != 0
        sd = side_all[idx_all]
    else:
        take = np.abs(exp_r[idx_all]) > cst_all
        sd = np.sign(exp_r[idx_all])
    return idx_all[take], sd[take], fwd, len(idx_all)


def charge(idx, H):
    cst, xe = cost_at(idx, H)
    return cst


# =================================================================================================
# 1 — BETA vs SIGNAL
# =================================================================================================
print("=" * 122)
print("BETA vs SIGNAL on the derived rules.  Cell 11 cleared the 40%-selectivity quintile; these")
print("trade 59-80% of chances, so that clearance does not carry over.")
print("=" * 122)
print(f"{'win':>5}{'H':>4}{'rule':>6}{'n':>7}{'in mkt%':>9}{'%long':>7}{'mean fwd':>10}"
      f"{'gross':>9}{'BETA':>9}{'SIGNAL':>9}{'sig_t':>8}{'cost':>7}{'sig-cost':>10}{'verdict':>10}")
rows, store = [], {}
for window in ["z7", "d1"]:
    for H in [6, 12]:
        for rule in ["A", "B", "C"]:
            idx, sd, fwd, n_chances = sides_and_idx(window, H, rule)
            if len(idx) < 40:
                continue
            fw = fwd[idx]
            cst = charge(idx, H)
            beta = sd.mean() * fw.mean()
            sig = np.cov(sd, fw, ddof=1)[0, 1]
            ss = (sd - sd.mean()) * fw
            sig_t = ss.mean() / (ss.std(ddof=1) / np.sqrt(len(ss)))
            # time in market: each trade holds H hours, chances are spaced H hours apart
            in_mkt = 100 * len(idx) / n_chances
            ok = bool(sig - cst.mean() > 0 and sig_t > 2)
            store[(window, H, rule)] = (idx, sd, fw, cst)
            rows.append({"window": window, "H": H, "rule": rule, "n": len(idx), "in_mkt": in_mkt,
                         "pct_long": 100 * (sd > 0).mean(), "gross": (sd * fw).mean(),
                         "beta": beta, "signal": sig, "sig_t": sig_t, "cost": cst.mean(),
                         "sig_net": sig - cst.mean(), "beta_pass": ok})
            print(f"{window:>5}{H:>4}{rule:>6}{len(idx):>7}{in_mkt:>8.1f}%{100*(sd>0).mean():>7.1f}"
                  f"{fw.mean():>10.2f}{(sd*fw).mean():>9.2f}{beta:>9.2f}{sig:>9.2f}{sig_t:>8.2f}"
                  f"{cst.mean():>7.2f}{sig-cst.mean():>10.2f}{'SURVIVES' if ok else 'BETA':>10}")
BB = pd.DataFrame(rows)
print(f"\n  BETA = mean(side) x mean(forward return) — free from an index fund.")
print(f"  survivors: {int(BB.beta_pass.sum())} of {len(BB)}   "
      f"(derived rules only: {int(BB[BB.rule!='A'].beta_pass.sum())} of {len(BB[BB.rule!='A'])})")

# =================================================================================================
# 2 — PER-YEAR NET (the debt from cell 14)
# =================================================================================================
print("\n" + "=" * 122)
print("PER-YEAR NET.  2022 is the year cell 10 found the sign flipping. PASS: net>0 in >=3 of 4 years.")
print("=" * 122)
yrs = [2020, 2021, 2022, 2023]
print(f"{'win':>5}{'H':>4}{'rule':>6}" + "".join(f"{str(y)+' net':>13}" for y in yrs)
      + f"{'yrs>0':>8}{'year gate':>11}")
yrows = []
for k, (idx, sd, fw, cst) in store.items():
    window, H, rule = k
    net = sd * fw - cst
    yy = grid[idx].year
    cells, pos, tot = [], 0, 0
    for y in yrs:
        m = np.asarray(yy == y)
        if m.sum() < 40:
            cells.append(None)
            continue
        v = net[m].mean()
        t = v / (net[m].std(ddof=1) / np.sqrt(m.sum()))
        cells.append((v, t, int(m.sum())))
        tot += 1
        pos += int(v > 0)
    ok = bool(tot >= 3 and pos >= 3)
    yrows.append({"window": window, "H": H, "rule": rule, "yrs_pos": pos, "yrs_n": tot,
                  "year_pass": ok, **{f"y{y}": (c[0] if c else np.nan) for y, c in zip(yrs, cells)}})
    print(f"{window:>5}{H:>4}{rule:>6}"
          + "".join((f"{c[0]:>8.1f}(t{c[1]:>4.1f})" if c else f"{'-':>13}") for c in cells)
          + f"{pos}/{tot:<6}" + f"{'PASS' if ok else 'fail':>11}")
YY = pd.DataFrame(yrows)

# =================================================================================================
# 3 — WHAT ACTUALLY SURVIVES BOTH
# =================================================================================================
M = BB.merge(YY[["window", "H", "rule", "yrs_pos", "yrs_n", "year_pass",
                 "y2020", "y2021", "y2022", "y2023"]], on=["window", "H", "rule"])
M["both"] = M.beta_pass & M.year_pass
alive = M[M.both]
print("\n" + "=" * 122)
print("--- pre-committed decision rule ---")
print(f"  beta gate  survivors ......... {int(M.beta_pass.sum())} of {len(M)}")
print(f"  year gate  survivors ......... {int(M.year_pass.sum())} of {len(M)}")
print(f"  BOTH ......................... {len(alive)} of {len(M)}")
if len(alive):
    print(alive[["window", "H", "rule", "n", "in_mkt", "pct_long", "beta", "signal", "sig_t",
                 "cost", "sig_net", "yrs_pos", "yrs_n"]].round(2).to_string(index=False))
    b = alive.loc[alive.sig_net.idxmax()]
    print(f"\n  best: {b.window} {b.H}h rule {b.rule} — beta {b.beta:+.2f} bp, signal {b.signal:+.2f} bp, "
          f"signal net of cost {b.sig_net:+.2f} bp, positive in {int(b.yrs_pos)}/{int(b.yrs_n)} years")
verdict = "STILL STANDING" if len(alive) else "KILLED"
print(f"  VERDICT: {verdict}")
print("=" * 122)

# =================================================================================================
# PLOT
# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))

lab = [f"{r.window} {r.H}h\n{r.rule}" for _, r in BB.iterrows()]
xx = np.arange(len(BB))
ax[0].bar(xx - .2, BB.beta, width=.4, color=GRAY, label="BETA (market exposure)")
ax[0].bar(xx + .2, BB.signal, width=.4, color=PAL[0], label="SIGNAL (needed the feature)")
ax[0].plot(xx, BB.cost, "_", ms=14, color=PAL[5], label="cost")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].set_xticks(xx)
ax[0].set_xticklabels(lab, fontsize=6.5)
ax[0].set_ylabel("bp per trade")
ax[0].set_title("Where the money comes from, at 59-80% selectivity\nbelow the cost dash = does not pay")
ax[0].legend(frameon=False, fontsize=8)

wdt = 0.2
for i, y in enumerate(yrs):
    ax[1].bar(xx + (i - 1.5) * wdt, YY[f"y{y}"].values, width=wdt,
              color=PAL[i % len(PAL)], label=str(y))
ax[1].axhline(0, color="#0b0b0b", lw=1.2)
ax[1].set_xticks(xx)
ax[1].set_xticklabels(lab, fontsize=6.5)
ax[1].set_ylabel("net bp/trade")
ax[1].set_title("Per-year net — does 2022 break it?")
ax[1].legend(frameon=False, fontsize=8, ncol=4)

fig.tight_layout()
cellplot(fig, 15, "beta_and_years")
