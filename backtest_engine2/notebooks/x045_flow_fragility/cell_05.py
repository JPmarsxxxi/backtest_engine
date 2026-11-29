# === Cell 5 — Full-span engine run: the recent period priced with real costs ===
# The 2024-08+ window was spent for EDA. User's call: the EDA measured raw bp effects; this measures
# cost-laden executable P&L under the 12h spec, which is a different question. Reported SPLIT, never
# pooled - the clean window is still the only part with any statistical claim behind it.
END_FULL = pd.Timestamp("2026-08-01")     # funding archive ends 2026-07-31; do not run past it

full = pd.read_parquet(os.path.join(D, "btcusdt_metrics_5m.parquet"))[["t", "c", "v"]]
full["t"] = pd.to_datetime(full["t"])
full = full[(full.t >= START) & (full.t < END_FULL)].sort_values("t").drop_duplicates("t").reset_index(drop=True)
pr_f = full.set_index("t")[["c"]].rename(columns={"c": "BTCUSD"})
vo_f = full.set_index("t")[["v"]].rename(columns={"v": "BTCUSD"})
panel_f = DataPanel(pr_f, volume=vo_f,
                    specs={"prices": FieldSpec(lag=0), "volume": FieldSpec(lag=0)},
                    check_outliers=False)
print(f"full span: {panel_f.dates[0]} -> {panel_f.dates[-1]}  ({len(panel_f.dates):,} bars, "
      f"{(panel_f.dates[-1]-panel_f.dates[0]).days/365.25:.2f} yr)")

sg = pd.merge_asof(full.sort_values("t"), fund.rename(columns={"t": "ft"}),
                   left_on="t", right_on="ft", direction="backward")
sg["ret"] = np.log(sg.c).diff()
sg["rv"] = sg.ret.rolling(288).std()
sg["F"] = z(sg.funding)
sg["tr"] = np.log(sg.c) - np.log(sg.c).shift(48)
sg["adv"] = -np.sign(sg.F) * sg.tr / (sg.rv * np.sqrt(48))
sg["fire"] = (sg.F < -1.5) & (sg.adv > 1.0)
sg = sg.set_index("t")

dts = pd.DatetimeIndex(panel_f.dates)
pos_f = {t: i for i, t in enumerate(dts)}
w_f = pd.Series(0.0, index=dts)
fires = [pos_f[t] for t in sg.index[sg.fire.fillna(False)] if t in pos_f]
tr_f, busy = [], -1
for i in fires:
    e = i + 1
    if e <= busy or e + HOLD >= len(dts):
        continue
    w_f.iloc[e:e + HOLD] = 1.0
    tr_f.append((dts[e], dts[e + HOLD]))
    busy = e + HOLD
w_f = w_f.to_frame("BTCUSD")
chg_f = dts[np.r_[True, (w_f.BTCUSD.values[1:] != w_f.BTCUSD.values[:-1])]]
st_f = SqueezeAlpha(w_f, chg_f, "full_span")
print(f"trades {len(tr_f)}  (clean window had {len(trades['full'])})")

half_f = (FTMO_SPREAD_USD / 2.0) / pr_f * 1e4
cost_f = CompositeCostModel([RealizedSpread(half_bps=half_f), Commission(bps=COMM_BPS_SIDE),
                             MarketImpact(k=0.1, kind="sqrt")])
t0 = time.time()
r_f = Engine(panel_f, st_f, costs=cost_f, liquidity=liquidity, initial_capital=CAP).run()
print(f"engine {time.time()-t0:.0f}s   equity end ${r_f.equity_curve.iloc[-1]:,.0f}")

# per-trade net, split by era
days_f = pd.date_range(dts[0].normalize(), dts[-1].normalize(), freq="D")
rolls_f = pd.DatetimeIndex([dd + pd.Timedelta(hours=(22 if ((dd.month, dd.day) >= (12, 8) or (dd.month, dd.day) <= (3, 8)) else 21)) for dd in days_f])
fri_f = np.array([r.dayofweek == 4 for r in rolls_f])
rec = []
for t0_, t1_ in tr_f:
    m = (rolls_f > t0_) & (rolls_f <= t1_)
    sw = SWAP_BP_NIGHT * ((m & ~fri_f).sum() + FRI_MULT * (m & fri_f).sum())
    g = (np.log(pr_f.BTCUSD.loc[t1_]) - np.log(pr_f.BTCUSD.loc[t0_])) * 1e4
    rec.append(dict(t=t0_, gross=g, cost=2 * COMM_BPS_SIDE + 2 * half_f.BTCUSD.loc[t0_] + sw,
                    net=g - 2 * COMM_BPS_SIDE - 2 * half_f.BTCUSD.loc[t0_] - sw))
TR = pd.DataFrame(rec)
TR["era"] = np.where(TR.t < END, "CLEAN 2020-09..2024-07", "SPENT 2024-08..2026-07")

print("\n" + "=" * 96)
print("SPLIT — the clean window is the only part with a statistical claim behind it")
print("=" * 96)
print(f"{'era':<26}{'trades':>8}{'gross bp':>10}{'cost bp':>9}{'NET bp':>9}{'t':>7}"
      f"{'Sharpe':>8}{'total %':>9}")
for era, sub in TR.groupby("era"):
    yrs = (sub.t.max() - sub.t.min()).days / 365.25
    sh = (sub.net.mean() / sub.net.std()) * np.sqrt(len(sub) / yrs)
    tt = sub.net.mean() / (sub.net.std() / np.sqrt(len(sub)))
    print(f"{era:<26}{len(sub):>8}{sub.gross.mean():>10.2f}{sub.cost.mean():>9.2f}"
          f"{sub.net.mean():>9.2f}{tt:>7.2f}{sh:>8.2f}{sub.net.sum()/100:>9.1f}")

print("\nby year (net bp per trade, after ALL costs):")
for y, sub in TR.groupby(TR.t.dt.year):
    print(f"  {y}: n={len(sub):>3}  gross {sub.gross.mean():>+7.2f}  net {sub.net.mean():>+7.2f}"
          f"  total {sub.net.sum()/100:>+6.2f}%   {'SPENT' if y >= 2024 and sub.t.min() >= END else ''}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
e = r_f.equity_curve
ax[0].plot(e.index, (e / CAP - 1) * 100, color=PAL[0], lw=1.2)
ax[0].axvline(END, color=PAL[7], ls="--", lw=1.4)
ax[0].text(END, 2, "  holdout / spent", color=PAL[7], fontsize=9)
ax[0].axhline(0, color=GRAY, lw=.8); ax[0].set_ylabel("engine-net, %")
ax[0].set_title("full span, engine-net (before swap)")
c = np.where(TR.t < END, PAL[0], PAL[7])
ax[1].scatter(TR.t, TR.net, s=12, c=c, alpha=.75)
ax[1].axhline(0, color=GRAY, lw=.8); ax[1].axvline(END, color=PAL[7], ls="--")
ax[1].set_ylabel("net bp per trade"); ax[1].set_title("per-trade net, all costs")
ax[2].plot(TR.t, np.cumsum(TR.net) / 100, color=PAL[0], lw=1.4)
ax[2].axvline(END, color=PAL[7], ls="--"); ax[2].axhline(0, color=GRAY, lw=.8)
ax[2].set_ylabel("cumulative net, %"); ax[2].set_title("cumulative net incl. swap")
cellplot(fig, 5, "full_span")
