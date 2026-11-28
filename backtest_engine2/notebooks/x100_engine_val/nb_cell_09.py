# =================================================================================================
# x100 CELL 9 — ONE WITNESS OR MANY?  Residual correlation between BTC and ETH.
#
# THE QUESTION. Detection of a sign flip needs ~129 observations (cell: IC ~0.09, shift ~0.176,
# se(IC) ~ 1/sqrt(n)). At one asset and 12h bars that is ~65 days of being wrong after every turn.
# The floor is in OBSERVATIONS, not days — so more assets could cut it, IF each asset is a genuinely
# separate account of the same event.
#
#   all coins wrong TOGETHER  -> one witness told 50 times. Breadth buys nothing.
#   coins wrong INDEPENDENTLY -> 50 accounts. 65 days becomes ~10-20.
#
# WHY RAW PRICE CORRELATION IS THE WRONG MEASURE. Crypto prices move together, which would make this
# look hopeless. But we do not care whether the COINS move together — we care whether OUR SIGNAL IS
# WRONG about them together. The crowd is positioned differently per coin (it can be long BTC and
# short ETH at the same moment), so the signal makes different calls and can be right on one and
# wrong on the other even while prices move as one. Both are computed below; the gap between them
# IS the finding.
#
# WHAT A RESIDUAL IS HERE. Fit the same univariate belief per coin, then take
#     resid = realised 12h return  -  what the belief expected
# That miss is what we correlate. It is the evidence a regime change would show up in.
#
# EFFECTIVE BREADTH. With N assets at average residual correlation rho:
#     N_eff = N / (1 + (N-1)*rho)          detection speedup ~ sqrt(N_eff)... reported as N_eff
# rho=0 -> N_eff=N (full benefit).  rho=1 -> N_eff=1 (none).
#
# DATA ALREADY ON DISK — nothing pulled. And nothing CAN be: the Binance endpoint serves only ~30
# days of history (measured 2026-09-06), so 50-coin positioning does not exist to download. Breadth
# is a "start recording now and wait" decision, which is exactly why this cheap two-coin number is
# worth having first.
#
# TRAIN-EQUIVALENT WINDOW ONLY. ETH metrics start 2021-12; _SEALED_HOLDOUT.md seals ETHUSDT from
# 2024-08-01 and this cell stays well inside that. BTC side restricted to <= TRAIN_END so no VAL
# information enters. Nothing here is a strategy test.
# =================================================================================================
from scipy.stats import spearmanr, pearsonr

ETH_END = min(TRAIN_END, pd.Timestamp("2024-07-31", tz="UTC"))

# --- ETH panel, built exactly like BTC's in cell 1 ---------------------------------------------------
_eh = pd.read_parquet(os.path.join(DATA, "binance_hourly.parquet"))
_eh = _eh[_eh.symbol == "ETHUSDT"].set_index("open_time").sort_index()
_eh = _eh[~_eh.index.duplicated(keep="last")]
_em = pd.read_parquet(os.path.join(DATA, "ethusdt_metrics_5m.parquet"),
                      columns=["create_time", "count_long_short_ratio"])
_em = _em.set_index(pd.to_datetime(_em["create_time"], utc=True)).sort_index()

_start = max(_em.index.min(), _eh.index.min(), prices.index.min())
_grid = prices.index[(prices.index >= _start) & (prices.index <= ETH_END)]

eth_px = _eh["close"].reindex(_grid).astype(float)
eth_r5 = _em["count_long_short_ratio"].shift(1)                  # same +5min stamp fix as BTC
eth_rh = eth_r5.resample("1h").last().reindex(_grid)
eth_z = ((eth_rh - eth_rh.rolling(W7, min_periods=W7 // 2).mean())
         / eth_rh.rolling(W7, min_periods=W7 // 2).std())

btc_px = prices[ASSET].reindex(_grid)
btc_z = feat_z[ASSET].reindex(_grid)

print("=" * 112)
print("THE TWO PANELS — same construction, same window")
print("=" * 112)
print(f"  window ......... {_grid.min()} -> {_grid.max()}   ({len(_grid):,} hourly bars)")
print(f"  BTC  price NaN {int(btc_px.isna().sum()):>5}   z NaN {int(btc_z.isna().sum()):>5}")
print(f"  ETH  price NaN {int(eth_px.isna().sum()):>5}   z NaN {int(eth_z.isna().sum()):>5}")
print(f"  (ETH sealed from 2024-08-01 per _SEALED_HOLDOUT.md; this window ends {ETH_END.date()})")


def resid_series(px_, z_, hf=HF6):
    """Same belief as the strategy, one asset. Returns the PIT one-step-ahead residual per bar."""
    lg = np.log(px_.values)
    x = pd.Series(z_.values, index=z_.index).shift(1).values
    n = len(lg)
    m = np.zeros(2); P = np.eye(2) * 1e6; s2 = np.nan; nobs = 0
    res = np.full(n, np.nan); fwd_out = np.full(n, np.nan); yh_out = np.full(n, np.nan)
    for i in range(n):
        j = i - hf
        if j >= 0 and np.isfinite(x[j]) and np.isfinite(lg[i]) and np.isfinite(lg[j]):
            r = (lg[i] - lg[j]) * 1e4
            z = np.array([1.0, x[j]])
            if not np.isfinite(s2):
                s2 = r ** 2 + 1.0
            e = r - float(z @ m)                       # PIT: predicted BEFORE this update
            res[i] = e                                  # <-- the miss
            fwd_out[i] = r
            yh_out[i] = float(z @ m)
            Pm = P
            S = float(z @ Pm @ z) + s2
            K = (Pm @ z) / S
            m = m + K * e
            P = (np.eye(2) - np.outer(K, z)) @ Pm
            s2 = (s2 * nobs + e ** 2) / (nobs + 1)
            nobs += 1
    return pd.Series(res, index=px_.index), pd.Series(fwd_out, index=px_.index), \
        pd.Series(yh_out, index=px_.index)


rb, fb, yb = resid_series(btc_px, btc_z)
re_, fe, ye = resid_series(eth_px, eth_z)

step = HF6                                                  # non-overlapping observations only
ok = rb.notna() & re_.notna() & fb.notna() & fe.notna()
idx = np.where(ok.values)[0][::step]
RB_, RE_ = rb.values[idx], re_.values[idx]
FB_, FE_ = fb.values[idx], fe.values[idx]
ZB_, ZE_ = btc_z.values[idx], eth_z.values[idx]

print("\n" + "=" * 112)
print("THE MEASUREMENT — non-overlapping 12h observations")
print("=" * 112)
print(f"  paired observations .............. {len(idx):,}")
r_ret = pearsonr(FB_, FE_)[0]
r_res = pearsonr(RB_, RE_)[0]
r_res_s = spearmanr(RB_, RE_).statistic
r_z = pearsonr(ZB_[np.isfinite(ZB_) & np.isfinite(ZE_)], ZE_[np.isfinite(ZB_) & np.isfinite(ZE_)])[0]
print(f"\n  correlation of 12h RETURNS  (BTC vs ETH) ......... {r_ret:+.4f}")
print(f"  correlation of the CROWD SIGNAL itself ........... {r_z:+.4f}")
print(f"  correlation of the RESIDUALS — what we care about  {r_res:+.4f}   (spearman {r_res_s:+.4f})")
print(f"\n  the gap between the first and the third is the whole point:")
print(f"    prices move together at {r_ret:+.3f}, but the signal's MISSES correlate at {r_res:+.3f}")


def n_eff(N, rho):
    rho = max(min(rho, 0.999), 0.0)
    return N / (1.0 + (N - 1) * rho)


print("\n" + "=" * 112)
print("WHAT THAT BUYS — effective independent observations, and detection time")
print("=" * 112)
OBS_NEEDED = 129
print(f"{'coins':>7}{'N_eff (returns)':>18}{'N_eff (residuals)':>20}"
      f"{'days to detect':>17}{'vs 1 coin':>12}")
for N in [1, 2, 5, 10, 25, 50]:
    ne_ret = n_eff(N, r_ret)
    ne_res = n_eff(N, r_res)
    days = OBS_NEEDED / max(ne_res, 1e-9) * HF6 / 24.0
    print(f"{N:>7}{ne_ret:>18.2f}{ne_res:>20.2f}{days:>17.1f}{65.0/max(days,1e-9):>11.1f}x")

verdict9 = ("BREADTH HELPS — the misses are largely independent" if r_res < 0.35 else
            "PARTIAL — some independence, but discounted hard" if r_res < 0.65 else
            "BREADTH IS DEAD — one witness told many times")
print(f"\n  VERDICT: {verdict9}")
print(f"  (had we used the RETURN correlation {r_ret:+.3f} instead, 50 coins would look like "
      f"{n_eff(50, r_ret):.1f} — the wrong answer.)")
print("\n  Scope: TRAIN-equivalent window, BTC <= TRAIN_END, ETH well inside its seal.")
print("  This is a property of the two series, not a strategy test. No holdout touched.")
print("=" * 112)

# =================================================================================================
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0))
sub = slice(None, None, max(1, len(RB_) // 3000))
ax[0].scatter(FB_[sub], FE_[sub], s=7, alpha=.30, color=GRAY, label=f"returns  r={r_ret:+.2f}")
ax[0].scatter(RB_[sub], RE_[sub], s=7, alpha=.30, color=PAL[0], label=f"residuals  r={r_res:+.2f}")
ax[0].axhline(0, color="#0b0b0b", lw=.8); ax[0].axvline(0, color="#0b0b0b", lw=.8)
ax[0].set_xlabel("BTC, bp")
ax[0].set_ylabel("ETH, bp")
ax[0].set_title("Prices move as one. Do the MISSES?\nblue looser than grey = extra witnesses")
ax[0].legend(frameon=False, fontsize=9)

Ns = [1, 2, 5, 10, 25, 50]
ax[1].plot(Ns, [OBS_NEEDED / n_eff(N, r_res) * HF6 / 24 for N in Ns], marker="o", ms=6, lw=2,
           color=PAL[0], label=f"using residual corr {r_res:+.2f}")
ax[1].plot(Ns, [OBS_NEEDED / n_eff(N, r_ret) * HF6 / 24 for N in Ns], marker="s", ms=5, lw=1.6,
           ls="--", color=GRAY, label=f"if we had used return corr {r_ret:+.2f}")
ax[1].axhline(65, color=PAL[5], ls=":", lw=1.6, label="today: 65 days, 1 coin")
ax[1].set_xscale("log"); ax[1].set_xticks(Ns); ax[1].set_xticklabels(Ns)
ax[1].set_xlabel("coins")
ax[1].set_ylabel("days to detect a sign flip")
ax[1].set_title("How fast could we notice a regime turn?\nthe floor is observations, not calendar time")
ax[1].legend(frameon=False, fontsize=8)

fig.tight_layout()
cellplot(fig, 9, "residual_correlation")
