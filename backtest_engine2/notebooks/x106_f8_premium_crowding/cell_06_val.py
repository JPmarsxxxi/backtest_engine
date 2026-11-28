# Cell 6 — VAL check of the frozen spec (D38), one shot. Pass rule D40, phase D41.
# Part A builds VAL data with the TRAIN rules and audits prices (no strategy returns). Part B runs only if the
# pre-declared stop conditions are not hit.
VAL_LO, VAL_HI = pd.Timestamp("2023-03-25"), pd.Timestamp("2023-11-30 23:59:59")
LOAD_LO = pd.Timestamp("2022-12-01")                     # f004 warm-up (720h premium mean), as eda's VAL build
gv = pd.date_range(VAL_LO + BAR, VAL_HI.ceil("h"), freq="h")   # bar-END stamps, 2023-03-25 01:00 -> 2023-12-01 00:00

# ---- A1. load through the guard with the bound widened to VAL_END (logged as a VAL load) --------------------------
Pv, NSv, QVv, CLv, PRv = {}, {}, {}, {}, {}
for c in COINS:
    d = hourly(G.load(f"{D}/primary/validated_{c}USD.parquet", NB, "cell_06_VAL",
        declare=decl(f"{c}USD validated hourly price", "FTMO CFD hourly mid", {"price": "other", "source": "other",
                     "new_source": "other", "binance_quote_vol": "volume", "ftmo_spread_bp": "other"}),
        use=["price", "source", "new_source", "binance_quote_vol", "ftmo_spread_bp"], train_lo=LOAD_LO, train_hi=VAL_HI))
    assert (d.loc[VAL_LO:, "source"] == "ftmo_mid").all(), f"{c}: non-FTMO rows in VAL"
    Pv[c], NSv[c], QVv[c] = d["price"], d["new_source"].astype(bool), d["binance_quote_vol"]
    s = hourly(G.load(f"{D}/spot/binance_{c}USD.parquet", NB, "cell_06_VAL",
        declare=decl(f"{c}USDT Binance spot hourly", "Binance spot", {"close": "trade_print"}), use=["close"],
        train_lo=LOAD_LO, train_hi=VAL_HI))
    CLv[c] = s["close"]
    q = hourly(G.load(f"{D}/perp/perp_premium_{c}USD.parquet", NB, "cell_06_VAL",
        declare=decl(f"{c} USDT perpetual premium index", "Binance USD-M futures", {"close": "indicative"}),
        use=["close"], train_lo=LOAD_LO, train_hi=VAL_HI))
    PRv[c] = q["close"]

assert hashlib.sha256(open(os.path.join(EDA, "features/f004.py"), "rb").read()).hexdigest() == SHA["features/f004.py"]
Lv = pd.concat([pd.DataFrame({"t": CLv[c].index, "coin": c, "close": CLv[c].values,
                              "prem_close": PRv[c].reindex(CLv[c].index).values}) for c in COINS],
               ignore_index=True).dropna(subset=["close"]).reset_index(drop=True)
Xv = f004.compute(Lv).unstack("coin")[COINS]
featv = Xv.set_axis(Xv.index + BAR).reindex(gv)[COINS]

def to_end_v(dct):
    return pd.DataFrame({c: s.set_axis(s.index + BAR) for c, s in dct.items()}).reindex(gv)[COINS]

pricesv = to_end_v(Pv)
nsv = to_end_v(NSv).fillna(False).astype(bool)
volv = to_end_v(QVv)
binv = to_end_v(CLv)

# ---- A2. bar-close bid/ask from MT5 ticks (D15/D19), VAL only -----------------------------------------------------
SPREAD_FILE_V = NB + r"\data\ftmo_close_spread_VAL.parquet"
if not os.path.exists(SPREAD_FILE_V):
    srv = utc_to_server(gv)
    assert mt5.initialize(), mt5.last_error()
    rows, nbad = [], {}
    for c in COINS:
        sym = f"{c}USD"; mt5.symbol_select(sym, True); nb_, nr_ = 0, 0
        for day in pd.date_range(srv.min().normalize(), srv.max().normalize(), freq="D"):
            a, b = day - pd.Timedelta(hours=2), day + pd.Timedelta(days=1)
            tk = mt5.copy_ticks_range(sym, a.tz_localize("UTC").to_pydatetime(), b.tz_localize("UTC").to_pydatetime(),
                                      mt5.COPY_TICKS_INFO)
            if tk is None or len(tk) == 0:
                continue
            tk = pd.DataFrame(tk)[["time_msc", "bid", "ask"]]; nr_ += len(tk)
            bad = ~((tk.ask > tk.bid) & (tk.bid > 0)); nb_ += int(bad.sum()); tk = tk[~bad]
            tk["ts"] = pd.to_datetime(tk.time_msc, unit="ms")
            sel = (srv >= day) & (srv < day + pd.Timedelta(days=1))
            if not sel.any():
                continue
            want = pd.DataFrame({"srv": srv[sel], "utc": gv[sel]})
            m = pd.merge_asof(want.sort_values("srv"), tk.sort_values("ts"), left_on="srv", right_on="ts",
                              direction="backward")
            m["coin"] = c; rows.append(m[["utc", "coin", "srv", "ts", "bid", "ask"]])
        nbad[c] = (nb_, nr_)
        print(f"  {sym}: {nr_:,} ticks, {nb_:,} crossed/zero dropped")
    mt5.shutdown()
    pd.concat(rows, ignore_index=True).to_parquet(SPREAD_FILE_V)
    with open(NB + r"\ACCESS_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"| {pd.Timestamp.now():%Y-%m-%d %H:%M} | cell_06 VAL | MT5 FTMO-Demo ticks {COINS} | bar closes "
                f"{gv[0]} -> {gv[-1]} UTC (VAL) | -> {SPREAD_FILE_V} |\n")
Qv = pd.read_parquet(SPREAD_FILE_V)
Qv["mid"] = (Qv.bid + Qv.ask) / 2; Qv["spread_bp"] = (Qv.ask - Qv.bid) / Qv.mid * 1e4
Qv["age_s"] = (Qv.srv - Qv.ts).dt.total_seconds()
spv = Qv.pivot(index="utc", columns="coin", values="spread_bp").reindex(index=gv, columns=COINS)
agev = Qv.pivot(index="utc", columns="coin", values="age_s").reindex(index=gv, columns=COINS)
tmidv = Qv.pivot(index="utc", columns="coin", values="mid").reindex(index=gv, columns=COINS)

# ---- A3. price audit, same verdict logic as cell 3b (prices only) -----------------------------------------------------
pricesv = pricesv.mask(nsv)                                  # gap / source-switch bars -> NaN (handled as closed, D25)
livev = pricesv.notna()
gapv = ((tmidv / pricesv - 1) * 1e4).where(livev)
bigv = gapv.abs() > 10
Av = pd.DataFrame([dict(t=t, coin=c, panel=pricesv.loc[t, c], tick=tmidv.loc[t, c], binance=binv.loc[t, c],
                        spread=spv.loc[t, c]) for (t, c) in bigv[bigv].stack().index])
if len(Av):
    Av["panel_vs_bin"] = bp(Av.panel, Av.binance).abs(); Av["tick_vs_bin"] = bp(Av.tick, Av.binance).abs()
    Av["verdict"] = Av.apply(verdict, axis=1)
counts = Av.verdict.value_counts().to_dict() if len(Av) else {}
n_pw, n_tw = counts.get("PANEL wrong", 0), counts.get("TICK wrong/stale", 0)
print(f"\nVAL window {gv[0]} -> {gv[-1]}: {len(gv):,} bars | live coin-bars {int(livev.sum().sum()):,}")
print(f"VAL price audit (|tick mid - panel| > 10 bp: {len(Av)} bars): {counts}")
print(f"bar-close spread median (bp): " + ", ".join(f"{c} {spv[c][livev[c]].median():.1f}" for c in COINS)
      + f" | live bars with no quote: {int((spv.isna() & livev).sum().sum())}")
nq_v = int((spv.isna() & livev).sum().sum())
STOP = n_pw > 50 or n_tw > 100 or nq_v > 0
print(f"STOP conditions (D41): panel wrong {n_pw} > 50? tick wrong {n_tw} > 100? no-quote {nq_v} > 0? -> "
      f"{'STOP before P&L' if STOP else 'proceed'}")

# ---- B. the one VAL run --------------------------------------------------------------------------------------------
if not STOP:
    for _, r in Av[Av.verdict == "PANEL wrong"].iterrows():  # D21 rule, same as TRAIN
        pricesv.loc[r.t, r.coin] = np.nan
    stalev = (agev > STALE_S) & pricesv.notna()
    closedv = pricesv.isna()
    half_v = spv / 2
    swap_v = FTMORolloverSwap(-SWAP_PCT, -SWAP_PCT, gv)
    costs_v = CompositeCostModel([Commission(bps=COMM_BPS), RealizedSpread(half_bps=half_v), swap_v])
    panel_v = DataPanel(prices=pricesv, volume=volv / pricesv,
                        features={"f004": featv, "stale": stalev.astype(float), "closed": closedv.astype(float),
                                  "cost1w": half_v * 0},
                        specs={"prices": FieldSpec(missing="ffill"), "volume": FieldSpec(missing="drop"),
                               "f004": FieldSpec(missing="drop"), "stale": FieldSpec(missing="drop"),
                               "closed": FieldSpec(missing="drop"), "cost1w": FieldSpec(missing="drop")},
                        check_outliers=False)
    frozen = F8StrategyTC(every=168, label="FROZEN every 168h (VAL)")
    frozen.rebalance_frequency = lambda dates: dates[(dates.weekday == 4) & (dates.hour == 1)]   # D41 phase
    reb = frozen.rebalance_frequency(gv)
    print(f"\nfrozen spec: {repr(frozen)} | weekly rebalances in VAL: {len(reb)} (first {reb[0]}, last {reb[-1]})")
    # same phase as TRAIN?
    assert (g2[::168].weekday == 4).all() and (g2[::168].hour == 1).all()
    rv = Engine(panel_v, frozen, costs=costs_v, liquidity=None, initial_capital=CAPITAL).run(start=gv[0])

    pxv = panel_v._prices
    assert int((rv.trades.abs().where(closedv | stalev) > 1e-6).sum().sum()) == 0
    assert (rv.gross_pnl - (rv.positions.shift(1) * (pxv / pxv.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max() < 1e-4
    eq0 = rv.equity_curve.shift(1)
    g_ret, n_ret = (rv.gross_pnl / eq0).iloc[1:], rv.returns.iloc[1:]
    mktv = (pxv / pxv.shift(1) - 1).mean(axis=1)
    VAL = {"gross bp/h": g_ret.mean() * 1e4,
           "of which market": ((rv.positions.shift(1).sum(axis=1) / eq0) * mktv).iloc[1:].mean() * 1e4,
           "cost bp/h": (rv.costs / eq0).iloc[1:].mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
           "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
           "net t": n_ret.mean() / n_ret.std() * np.sqrt(len(n_ret)),
           "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
           "turnover x/day": (rv.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
           "final equity $": rv.equity_curve.iloc[-1]}
    print("\nVAL 2023-03-25 -> 2023-11-30, frozen spec, $100k, costs on (TRAIN in brackets):")
    for k, v in VAL.items():
        tr = {"gross bp/h": 0.332, "cost bp/h": 0.462, "net bp/h": -0.130, "gross t": 1.357, "net Sharpe": -0.536,
              "turnover x/day": 0.182}.get(k)
        print(f"  {k:16s} {v:+12.3f}" + (f"   [{tr:+.3f}]" if tr is not None else ""))
    if VAL["net bp/h"] > 0 and VAL["gross t"] >= 1.96:
        VERDICT = "SUPPORTED"
    elif VAL["net bp/h"] < 0 and VAL["net t"] <= -1.65:
        VERDICT = "REFUTED"
    else:
        VERDICT = "INCONCLUSIVE"
    print(f"\nVAL VERDICT (D40): {VERDICT}  | K_val for x106: 1 (VAL now spent for this spec)")

    import plotly.graph_objects as go
    g_eq = CAPITAL * (1 + g_ret).cumprod()
    fig = go.Figure([go.Scatter(x=g_eq.index, y=g_eq, name="gross", line=dict(color=PAL[0], width=1.6)),
                     go.Scatter(x=rv.equity_curve.index, y=rv.equity_curve, name="net",
                                line=dict(color=PAL[0], width=1.6, dash="dot"))])
    for t in reb:
        fig.add_vline(x=t.isoformat(), line=dict(color="#e6e5e0", width=1))
    fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
    fig.update_layout(title=f"VAL (one shot): frozen weekly F8 book, net {VAL['net bp/h']:+.2f} bp/h, gross t "
                            f"{VAL['gross t']:.2f} -> {VERDICT}", yaxis_title="equity, $",
                      legend=dict(orientation="h", y=1.1))
    cellplot(fig, 6, "val_equity")
