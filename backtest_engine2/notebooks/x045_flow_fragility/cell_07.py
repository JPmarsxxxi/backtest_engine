# === Cell 7 — Walk-forward with a strategy that ACTUALLY FITS (Stage 6 redone) ===
# Cell 6 measured nothing: SqueezeAlpha had no fit(), so all 5 CPCV paths ran identical precomputed
# weights (Sharpe std 0.005 = the same thing five times). Cell 6 is retained as a DRAWDOWN check only.
# CPCV cannot be used with fitting here: _run_one_split calls fit(data.as_of(train[-1])), i.e.
# everything up to the last TRAIN bar - and under CPCV a test group can precede a train group, so
# that view would contain test data. Walk-forward keeps train strictly before test, so fit is clean.
from itertools import product

Z_GRID = [-1.0, -1.5, -2.0]
A_GRID = [0.5, 1.0, 1.5]
H_GRID = [24, 72, 144, 288]                      # 2h, 6h, 12h, 24h
COMBOS = list(product(Z_GRID, A_GRID, H_GRID))
print(f"grid: {len(Z_GRID)}z x {len(A_GRID)}adv x {len(H_GRID)}hold = {len(COMBOS)} combinations")

# ---- precompute the trade list for every combination (signal inputs F/adv are shared) -----------
Fv, ADv = sig.F.reindex(dates).values, sig.adv.reindex(dates).values
lc_all = np.log(prices.BTCUSD.values)
halfv = half_A.BTCUSD.values
rolls_a = rolls; fri_a = is_fri


def trades_for(zt, at, hold):
    fire = (Fv < zt) & (ADv > at)
    idx = np.where(np.nan_to_num(fire, nan=0).astype(bool))[0]
    out, busy = [], -1
    for i in idx:
        e = i + 1
        if e <= busy or e + hold >= len(dates):
            continue
        out.append((e, e + hold))
        busy = e + hold
    return out


def net_bp(tr):
    if not tr:
        return np.array([]), np.array([])
    e = np.array([a for a, _ in tr]); x = np.array([b for _, b in tr])
    g = (lc_all[x] - lc_all[e]) * 1e4
    sw = np.array([SWAP_BP_NIGHT * (((rolls_a > dates[a]) & (rolls_a <= dates[b]) & ~fri_a).sum()
                                    + FRI_MULT * ((rolls_a > dates[a]) & (rolls_a <= dates[b]) & fri_a).sum())
                   for a, b in tr])
    return g - 2 * COMM_BPS_SIDE - 2 * halfv[e] - sw, e


t0 = time.time()
TRD = {c: trades_for(*c) for c in COMBOS}
NET = {c: net_bp(TRD[c]) for c in COMBOS}
print(f"precomputed {len(COMBOS)} combos in {time.time()-t0:.0f}s   "
      f"trades range {min(len(v) for v in TRD.values())}-{max(len(v) for v in TRD.values())}")

W_TAB, RB_TAB = {}, {}
for c in COMBOS:
    w = np.zeros(len(dates))
    for a, b in TRD[c]:
        w[a:b] = 1.0
    W_TAB[c] = pd.DataFrame({"BTCUSD": w}, index=dates)
    RB_TAB[c] = dates[np.r_[True, w[1:] != w[:-1]]]
RB_UNION = dates[np.r_[True, np.any([np.r_[True, W_TAB[c].BTCUSD.values[1:] != W_TAB[c].BTCUSD.values[:-1]][1:]
                                     for c in COMBOS], axis=0)]]
print(f"union rebalance dates {len(RB_UNION):,}  ({len(dates)/len(RB_UNION):.0f}x fewer than all bars)")


class FittedSqueeze(Strategy):
    """Selects (z_thresh, adv_thresh, hold) on the TRAINING window by net Sharpe after full costs,
    then applies that choice out of sample. This is the piece Cell 6 was missing."""
    rebalance_frequency = "daily"

    def __init__(self):
        self.params = (-1.5, 1.0, 144)          # prior; overwritten by fit()
        self.rebalance_frequency = lambda d: RB_UNION.intersection(d)
        self.fit_log = []

    def fit(self, data):
        t_end = data.t
        best, best_sh = None, -np.inf
        for c in COMBOS:
            nb, e = NET[c]
            if len(nb) == 0:
                continue
            m = dates[e] <= t_end
            if m.sum() < 20:
                continue
            s = nb[m]
            sh = (s.mean() / s.std()) * np.sqrt(m.sum() / max((t_end - dates[0]).days / 365.25, .5))
            if sh > best_sh:
                best_sh, best = sh, c
        if best is not None:
            self.params = best
        self.fit_log.append((t_end, self.params, best_sh))
        self._w = W_TAB[self.params]
        self.rebalance_frequency = lambda d, _rb=RB_TAB[self.params]: _rb.intersection(d)

    def generate_weights(self, data, t):
        w = getattr(self, "_w", W_TAB[self.params])
        if t not in w.index:
            return pd.Series(0.0, index=data.assets)
        return w.loc[t].reindex(data.assets).fillna(0.0)

    def __repr__(self):
        return f"FittedSqueeze(params={self.params})"


# ---- rolling walk-forward: 18-month warm-up, then 8 sequential OOS blocks -----------------------
WARM = dates[0] + pd.DateOffset(months=18)
tail = dates[dates >= WARM]
blocks = np.array_split(tail, 8)
EMB = 288                                        # 1 day embargo between train end and test start
oos, picks = [], []
print(f"\nwalk-forward: warm-up to {WARM:%Y-%m}, then 8 blocks of ~{len(blocks[0])*5/60/24:.0f} days")
print(f"{'block':<7}{'test window':<26}{'fitted (z, adv, hold)':<26}{'OOS trades':>11}{'OOS net bp':>12}")
for bi, blk in enumerate(blocks):
    tr_dates = dates[dates < blk[0]][:-EMB]
    st = FittedSqueeze()
    st.fit(panel.as_of(tr_dates[-1]))
    picks.append(st.params)
    r = Engine(panel, st, costs=costs["A_ftmo"], liquidity=liquidity,
               initial_capital=CAP).run(test_dates=pd.DatetimeIndex(blk))
    oos.append(r.returns)
    nb, e = NET[st.params]
    m = (dates[e] >= blk[0]) & (dates[e] <= blk[-1])
    zt, at, ht = st.params
    print(f"{bi:<7}{blk[0]:%Y-%m-%d} to {blk[-1]:%Y-%m-%d}  "
          f"z={zt:<5} adv={at:<4} hold={ht*5//60:>2}h      {int(m.sum()):>11}"
          f"{(nb[m].mean() if m.sum() else np.nan):>12.2f}")

OOS = pd.concat(oos).sort_index()
BPY = 288 * 365
sh_oos = OOS.mean() / OOS.std() * np.sqrt(BPY)
eq_oos = (1 + OOS).cumprod()
dd_oos = (eq_oos / eq_oos.cummax() - 1).min()
print("\n" + "=" * 92)
print("OUT-OF-SAMPLE (walk-forward, params chosen on train only, costs + swap included)")
print("=" * 92)
print(f"  OOS Sharpe                {sh_oos:+.3f}")
print(f"  OOS total return          {(eq_oos.iloc[-1]-1)*100:+.1f}%")
print(f"  OOS max drawdown          {dd_oos*100:.1f}%")
print(f"  distinct params chosen    {len(set(picks))} of {len(COMBOS)}  -> {sorted(set(picks))}")
print(f"  times the fit picked 12h  {sum(1 for p in picks if p[2]==144)} of 8")
print(f"  IN-SAMPLE reference       +1.28 (Cell 6, no fitting, whole window)")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(eq_oos.index, (eq_oos - 1) * 100, color=PAL[0], lw=1.3)
ax[0].axhline(0, color=GRAY, lw=.8)
ax[0].set_ylabel("OOS return, %"); ax[0].set_title(f"walk-forward OOS equity (Sharpe {sh_oos:.2f})")
hs = [p[2] * 5 // 60 for p in picks]
ax[1].step(range(len(picks)), hs, where="mid", color=PAL[3], lw=1.6, marker="o")
ax[1].axhline(12, color=GRAY, ls=":", label="the 12h we hand-picked")
ax[1].set_xlabel("block"); ax[1].set_ylabel("fitted hold, h")
ax[1].set_title("what the fit chose per block"); ax[1].legend(fontsize=8)
zs = [p[0] for p in picks]
ax[2].step(range(len(picks)), zs, where="mid", color=PAL[1], lw=1.6, marker="o")
ax[2].axhline(-1.5, color=GRAY, ls=":", label="the -1.5 we hand-picked")
ax[2].set_xlabel("block"); ax[2].set_ylabel("fitted z threshold")
ax[2].set_title("fitted z per block"); ax[2].legend(fontsize=8)
cellplot(fig, 7, "walkforward")
