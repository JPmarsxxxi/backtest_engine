# Cell 9 — TEST, one shot for both frozen specs (D52, D53). Same data rules / stop conditions / pass rule as VAL.
import io, zipfile, urllib.request

RAW = r"D:\trading_data\eda-routine_data\crypto_test_raw_2023-11_2024-07"
MONTHS = pd.period_range("2023-11", "2024-07", freq="M")
TEST_LO, TEST_HI = pd.Timestamp("2023-12-06"), pd.Timestamp("2024-07-31 23:59:59")
SEAL = pd.Timestamp("2024-08-01")
gt = pd.date_range(TEST_LO + BAR, TEST_HI.ceil("h"), freq="h")        # bar-END stamps 2023-12-06 01:00 -> 2024-08-01 00:00
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
         "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
URLS = {"spot": "https://data.binance.vision/data/spot/monthly/klines/{s}/1h/{s}-1h-{m}.zip",
        "premium": "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{s}/1h/{s}-1h-{m}.zip"}


def fetch(kind, coin, month):
    s = f"{coin}USDT"; dst = os.path.join(RAW, kind, f"{s}-1h-{month}.zip")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with urllib.request.urlopen(URLS[kind].format(s=s, m=month), timeout=60) as r:
            open(dst, "wb").write(r.read())
    with zipfile.ZipFile(dst) as z:
        raw = z.read(z.namelist()[0]).decode()
    df = pd.read_csv(io.StringIO(raw), header=None, names=KCOLS)
    df = df[pd.to_numeric(df.open_time, errors="coerce").notna()]          # drop a header row if present
    ot = df.open_time.astype("int64")
    unit = "us" if ot.max() > 1e14 else "ms"
    df["t"] = pd.to_datetime(ot, unit=unit)                                 # bar OPEN, UTC, tz-naive
    return df.set_index("t")[["close", "quote_volume"]].astype(float)


SPOT, PREM = {}, {}
for c in COINS:
    SPOT[c] = pd.concat([fetch("spot", c, str(m)) for m in MONTHS]).sort_index()
    PREM[c] = pd.concat([fetch("premium", c, str(m)) for m in MONTHS]).sort_index()
    assert SPOT[c].index.max() < SEAL and PREM[c].index.max() < SEAL, "seal breached"
with open(NB + r"\ACCESS_LOG.md", "a", encoding="utf-8") as f:
    f.write(f"| {pd.Timestamp.now():%Y-%m-%d %H:%M} | cell_09 TEST | data.binance.vision spot klines 1h + "
            f"premiumIndexKlines 1h {COINS} {MONTHS[0]}..{MONTHS[-1]} | -> {RAW} (raw, never edited) |\n")
print(f"downloaded: spot + premium 1h, {len(COINS)} coins, {MONTHS[0]} -> {MONTHS[-1]}; last bar "
      f"{max(s.index.max() for s in SPOT.values())} (seal {SEAL})")

# ---- seam check (D53-3): November 2023 must equal the eda copy exactly ---------------------------------------------
nov = slice("2023-11-01", "2023-11-30 23:00")
seam = {}
for c in COINS:
    a1, b1 = SPOT[c]["close"].loc[nov], CLv[c].loc[nov]
    a2, b2 = PREM[c]["close"].loc[nov], PRv[c].loc[nov]
    seam[c] = (len(a1.index.symmetric_difference(b1.index)), float((a1 - b1.reindex(a1.index)).abs().max()),
               len(a2.index.symmetric_difference(b2.index)), float((a2 - b2.reindex(a2.index)).abs().max()))
print("seam Nov 2023 (spot: stamp diffs, max |close diff| | premium: stamp diffs, max |diff|):", seam)
assert all(v[0] == 0 and v[1] == 0 and v[2] == 0 and v[3] < 1e-12 for v in seam.values()), "SEAM CHECK FAILED - stop"

# ---- FTMO H1-bar price (panel recipe), MT5 ---------------------------------------------------------------------------
assert mt5.initialize(), mt5.last_error()
FT = {}
for c in COINS:
    sym = f"{c}USD"; mt5.symbol_select(sym, True); pt = mt5.symbol_info(sym).point
    rr = pd.DataFrame(mt5.copy_rates_range(sym, mt5.TIMEFRAME_H1,
                      utc_to_server(pd.DatetimeIndex([pd.Timestamp("2023-11-01")]))[0].tz_localize("UTC").to_pydatetime(),
                      utc_to_server(pd.DatetimeIndex([SEAL]))[0].tz_localize("UTC").to_pydatetime()))
    srv_end = pd.to_datetime(rr.time, unit="s") + BAR
    ny = (srv_end - pd.Timedelta(hours=7)).dt.tz_localize(NY, ambiguous="NaT", nonexistent="NaT")
    rr["utc_end"] = ny.dt.tz_convert("UTC").dt.tz_localize(None)
    rr["px"] = rr.close + rr.spread * pt / 2
    FT[c] = rr.dropna(subset=["utc_end"]).set_index("utc_end")["px"]
mt5.shutdown()
# recipe check on the overlap: FTMO H1 recipe vs the validated panel price in Nov 2023 (VAL copy)
nov_end = pd.date_range("2023-11-01 01:00", "2023-12-01 00:00", freq="h")
pv_nov = pd.DataFrame({c: Pv[c].set_axis(Pv[c].index + BAR) for c in COINS}).reindex(nov_end)
ft_nov = pd.DataFrame(FT).reindex(nov_end)
eq_share = ((ft_nov / pv_nov - 1).abs() < 1e-9).astype(float).where(pv_nov.notna()).mean()
print("FTMO H1 recipe == validated panel price, Nov 2023 (share of bars):", eq_share.round(3).to_dict())

pricest = pd.DataFrame(FT).reindex(gt)[COINS]
gap_after = pd.DataFrame(FT).reindex(pd.date_range(gt[0] - BAR, gt[-1], freq="h")).isna().shift(1).reindex(gt).fillna(False)
nst = pricest.notna() & gap_after.astype(bool)             # first bar after an FTMO gap = new_source (D8 / D25)
pricest = pricest.mask(nst)
volt = pd.DataFrame({c: SPOT[c]["quote_volume"].set_axis(SPOT[c].index + BAR) for c in COINS}).reindex(gt)
bint = pd.DataFrame({c: SPOT[c]["close"].set_axis(SPOT[c].index + BAR) for c in COINS}).reindex(gt)

# ---- f004 unchanged, warm-up from the eda copy (to 2023-11-30) + downloads (from 2023-12-01) -------------------------
assert hashlib.sha256(open(os.path.join(EDA, "features/f004.py"), "rb").read()).hexdigest() == SHA["features/f004.py"]
cl_all = {c: pd.concat([CLv[c].loc[:"2023-11-30 23:00"], SPOT[c]["close"].loc["2023-12-01":]]) for c in COINS}
pr_all = {c: pd.concat([PRv[c].loc[:"2023-11-30 23:00"], PREM[c]["close"].loc["2023-12-01":]]) for c in COINS}
Lt = pd.concat([pd.DataFrame({"t": cl_all[c].index, "coin": c, "close": cl_all[c].values,
                              "prem_close": pr_all[c].reindex(cl_all[c].index).values}) for c in COINS],
               ignore_index=True).dropna(subset=["close"]).reset_index(drop=True)
Xt = f004.compute(Lt).unstack("coin")[COINS]
featt = Xt.set_axis(Xt.index + BAR).reindex(gt)[COINS]

# ---- bar-close spread from MT5 ticks -----------------------------------------------------------------------------------
SPREAD_FILE_T = NB + r"\data\ftmo_close_spread_TEST.parquet"
if not os.path.exists(SPREAD_FILE_T):
    srv = utc_to_server(gt)
    assert mt5.initialize(), mt5.last_error()
    rows = []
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
            want = pd.DataFrame({"srv": srv[sel], "utc": gt[sel]})
            m = pd.merge_asof(want.sort_values("srv"), tk.sort_values("ts"), left_on="srv", right_on="ts", direction="backward")
            m["coin"] = c; rows.append(m[["utc", "coin", "srv", "ts", "bid", "ask"]])
        print(f"  {sym}: {nr_:,} ticks, {nb_:,} crossed/zero dropped")
    mt5.shutdown()
    pd.concat(rows, ignore_index=True).to_parquet(SPREAD_FILE_T)
Qt = pd.read_parquet(SPREAD_FILE_T)
Qt["mid"] = (Qt.bid + Qt.ask) / 2; Qt["spread_bp"] = (Qt.ask - Qt.bid) / Qt.mid * 1e4
Qt["age_s"] = (Qt.srv - Qt.ts).dt.total_seconds()
spt = Qt.pivot(index="utc", columns="coin", values="spread_bp").reindex(index=gt, columns=COINS)
aget = Qt.pivot(index="utc", columns="coin", values="age_s").reindex(index=gt, columns=COINS)
tmidt = Qt.pivot(index="utc", columns="coin", values="mid").reindex(index=gt, columns=COINS)

# ---- price audit + stop conditions (before any P&L) ----------------------------------------------------------------------
livet = pricest.notna()
gapt = ((tmidt / pricest - 1) * 1e4).where(livet)
bigt = gapt.abs() > 10
At = pd.DataFrame([dict(t=t, coin=c, panel=pricest.loc[t, c], tick=tmidt.loc[t, c], binance=bint.loc[t, c],
                        spread=spt.loc[t, c]) for (t, c) in bigt[bigt].stack().index])
if len(At):
    At["panel_vs_bin"] = bp(At.panel, At.binance).abs(); At["tick_vs_bin"] = bp(At.tick, At.binance).abs()
    At["verdict"] = At.apply(verdict, axis=1)
cnt = At.verdict.value_counts().to_dict() if len(At) else {}
n_pw, n_tw = cnt.get("PANEL wrong", 0), cnt.get("TICK wrong/stale", 0)
nq_t = int((spt.isna() & livet).sum().sum())
print(f"\nTEST window {gt[0]} -> {gt[-1]}: {len(gt):,} bars | live coin-bars {int(livet.sum().sum()):,} | "
      f"first-bar-after-gap set NaN: {int(nst.sum().sum())}")
print(f"TEST price audit (|tick mid - FTMO H1 price| > 10 bp: {len(At)} bars): {cnt}")
print("bar-close spread median (bp): " + ", ".join(f"{c} {spt[c][livet[c]].median():.1f}" for c in COINS)
      + f" | live bars with no quote: {nq_t}")
STOP_T = n_pw > 50 or n_tw > 100 or nq_t > 0
print(f"STOP conditions: panel wrong {n_pw} > 50? tick wrong {n_tw} > 100? no-quote {nq_t} > 0? -> "
      f"{'STOP before P&L' if STOP_T else 'proceed'}")

# ---- the two TEST runs --------------------------------------------------------------------------------------------------
if not STOP_T:
    for _, r in At[At.verdict == "PANEL wrong"].iterrows():
        pricest.loc[r.t, r.coin] = np.nan
    stalet = (aget > STALE_S) & pricest.notna()
    closedt = pricest.isna()
    half_t = spt / 2
    costs_t = CompositeCostModel([Commission(bps=COMM_BPS), RealizedSpread(half_bps=half_t),
                                  FTMORolloverSwap(-SWAP_PCT, -SWAP_PCT, gt)])
    panel_t = DataPanel(prices=pricest, volume=volt / pricest,
                        features={"f004": featt, "stale": stalet.astype(float), "closed": closedt.astype(float),
                                  "cost1w": half_t * 0},
                        specs={"prices": FieldSpec(missing="ffill"),
                               **{k: FieldSpec(missing="drop") for k in ("volume", "f004", "stale", "closed", "cost1w")}},
                        check_outliers=False)
    pxt = panel_t._prices
    mktt = (pxt / pxt.shift(1) - 1).mean(axis=1)
    weekly = F8StrategyTC(every=168, label="FROZEN every 168h (TEST)")
    weekly.rebalance_frequency = lambda dates: dates[(dates.weekday == 4) & (dates.hour == 1)]
    RT9 = {"weekly (D38)": weekly, "hourly OG (D47)": F8StrategyV3("rank")}
    RES9, VER9 = {}, {}
    for name, strat in RT9.items():
        rt_ = Engine(panel_t, strat, costs=costs_t, liquidity=None, initial_capital=CAPITAL).run(start=gt[0])
        assert int((rt_.trades.abs().where(closedt | stalet) > 1e-6).sum().sum()) == 0
        assert (rt_.gross_pnl - (rt_.positions.shift(1) * (pxt / pxt.shift(1) - 1)).sum(axis=1)).iloc[1:].abs().max() < 1e-4
        eq0 = rt_.equity_curve.shift(1)
        g_ret, n_ret = (rt_.gross_pnl / eq0).iloc[1:], rt_.returns.iloc[1:]
        res = {"gross bp/h": g_ret.mean() * 1e4,
               "of which market": ((rt_.positions.shift(1).sum(axis=1) / eq0) * mktt).iloc[1:].mean() * 1e4,
               "cost bp/h": (rt_.costs / eq0).iloc[1:].mean() * 1e4, "net bp/h": n_ret.mean() * 1e4,
               "gross t": g_ret.mean() / g_ret.std() * np.sqrt(len(g_ret)),
               "net t": n_ret.mean() / n_ret.std() * np.sqrt(len(n_ret)),
               "gross Sharpe": g_ret.mean() / g_ret.std() * np.sqrt(HPY),
               "net Sharpe": n_ret.mean() / n_ret.std() * np.sqrt(HPY),
               "turnover x/day": (rt_.trades.abs().sum(axis=1) / eq0).iloc[1:].mean() * 24,
               "final equity $": rt_.equity_curve.iloc[-1]}
        v = ("SUPPORTED" if res["net bp/h"] > 0 and res["gross t"] >= 1.96 else
             "REFUTED" if res["net bp/h"] < 0 and res["net t"] <= -1.65 else "INCONCLUSIVE")
        RES9[name], VER9[name] = rt_, v
        res["verdict"] = v
        RT9[name] = res
    T9 = pd.DataFrame(RT9)
    print("\nTEST 2023-12-06 -> 2024-07-31, frozen specs, $100k, costs on, no cap:")
    print(T9.to_string())
    print(f"\nTEST VERDICTS (D40): {VER9} | K_test (x106) = 2")
    print("for reference — gross bp/h (t): weekly TRAIN +0.33 (1.36), VAL +0.02 (0.08) | hourly TRAIN +0.71 (2.89), "
          "VAL +0.74 (2.91)")

    import plotly.graph_objects as go
    fig = go.Figure()
    for i, (name, r_) in enumerate(RES9.items()):
        eq0 = r_.equity_curve.shift(1)
        g_eq = CAPITAL * (1 + (r_.gross_pnl / eq0).fillna(0)).cumprod()
        fig.add_trace(go.Scatter(x=g_eq.index, y=g_eq, name=f"{name} gross", line=dict(color=PAL[i], width=1.6)))
        fig.add_trace(go.Scatter(x=r_.equity_curve.index, y=r_.equity_curve, name=f"{name} net",
                                 line=dict(color=PAL[i], width=1.6, dash="dot")))
    fig.add_hline(y=CAPITAL, line=dict(color=GRAY, width=1))
    fig.update_layout(title=f"TEST (one shot): weekly {VER9['weekly (D38)']}, hourly {VER9['hourly OG (D47)']}; "
                            f"hourly gross {T9.loc['gross bp/h', 'hourly OG (D47)']:+.2f} bp/h "
                            f"(t {T9.loc['gross t', 'hourly OG (D47)']:.1f})",
                      yaxis_title="equity, $ (log)", yaxis_type="log", legend=dict(orientation="h", y=1.12))
    cellplot(fig, 9, "test_equity")
