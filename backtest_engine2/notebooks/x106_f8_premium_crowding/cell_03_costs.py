# Cell 3 — Costs + liquidity (stage 3; skill skills/04-costs.md)
# Decisions: D15 spread = TRUE point-in-time: last valid FTMO bid/ask tick at/before each bar close (MT5 tick history)
#            D19 crossed / non-positive ticks dropped | D16 swap 30%/yr both sides at FTMO rollover (17:00 New York),
#            x3 Friday, 0 Sat/Sun | commission 3.25 bp/side | D17 volume $ -> coins | D18 no impact, LiquidityCap 1%, $100k
import time
import MetaTrader5 as mt5
from backtest.costs import Commission, RealizedSpread, CompositeCostModel, LiquidityCap, Swap

SPREAD_FILE = NB + r"\data\ftmo_close_spread_TRAIN.parquet"
COMM_BPS, SWAP_PCT = 3.25, 30.0
NY = "America/New_York"


def utc_to_server(idx_utc):
    """FTMO server clock = New York + 7h (GMT+2 / GMT+3, switching on US DST dates; D16)."""
    return idx_utc.tz_localize("UTC").tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)


# ---- 1. build the bar-close spread file once (TRAIN bound enforced here: grid ends 2023-03-20 00:00 UTC) -------
if not os.path.exists(SPREAD_FILE):
    os.makedirs(os.path.dirname(SPREAD_FILE), exist_ok=True)
    assert grid[-1] <= pd.Timestamp("2023-03-20 00:00"), "TRAIN bound"
    srv = utc_to_server(grid)                                   # bar close, server clock
    assert mt5.initialize(), mt5.last_error()
    rows, t0 = [], time.time()
    for c in COINS:
        sym = f"{c}USD"; mt5.symbol_select(sym, True)
        n_raw = n_bad = 0
        for day in pd.date_range(srv.min().normalize(), srv.max().normalize(), freq="D"):
            a, b = day - pd.Timedelta(hours=2), day + pd.Timedelta(days=1)
            tk = mt5.copy_ticks_range(sym, a.tz_localize("UTC").to_pydatetime(), b.tz_localize("UTC").to_pydatetime(),
                                      mt5.COPY_TICKS_INFO)   # MT5 reads these as server-clock values
            if tk is None or len(tk) == 0:
                continue
            tk = pd.DataFrame(tk)[["time_msc", "bid", "ask"]]
            n_raw += len(tk)
            bad = ~((tk.ask > tk.bid) & (tk.bid > 0))           # D19: crossed / zero / negative -> drop
            n_bad += int(bad.sum()); tk = tk[~bad]
            tk["ts"] = pd.to_datetime(tk.time_msc, unit="ms")
            want = pd.DataFrame({"srv": srv[(srv >= day) & (srv < day + pd.Timedelta(days=1))]})
            want["utc"] = grid[(srv >= day) & (srv < day + pd.Timedelta(days=1))]
            if want.empty:
                continue
            m = pd.merge_asof(want.sort_values("srv"), tk.sort_values("ts"), left_on="srv", right_on="ts",
                              direction="backward", allow_exact_matches=True)
            m["coin"] = c
            rows.append(m[["utc", "coin", "srv", "ts", "bid", "ask"]])
        print(f"  {sym}: {n_raw:,} ticks read, {n_bad:,} crossed/zero dropped ({n_bad / max(n_raw, 1):.4%}) "
              f"[{time.time() - t0:.0f}s]")
        rows.append(pd.DataFrame({"utc": [pd.NaT], "coin": [c + "__bad"], "srv": [pd.NaT], "ts": [pd.NaT],
                                  "bid": [float(n_bad)], "ask": [float(n_raw)]}))
    mt5.shutdown()
    pd.concat(rows, ignore_index=True).to_parquet(SPREAD_FILE)
    with open(NB + r"\ACCESS_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"| {pd.Timestamp.now():%Y-%m-%d %H:%M} | cell_03 | MT5 FTMO-Demo ticks (COPY_TICKS_INFO) {COINS} | "
                f"bar closes {grid[0]} -> {grid[-1]} UTC (TRAIN) | -> {SPREAD_FILE} |\n")

Q = pd.read_parquet(SPREAD_FILE)
BADCNT = Q[Q.coin.str.endswith("__bad")].set_index("coin")
Q = Q[~Q.coin.str.endswith("__bad")].copy()
Q["mid"] = (Q.bid + Q.ask) / 2
Q["spread_bp"] = (Q.ask - Q.bid) / Q.mid * 1e4
Q["age_s"] = (Q.srv - Q.ts).dt.total_seconds()
spread_bp = Q.pivot(index="utc", columns="coin", values="spread_bp").reindex(index=grid, columns=COINS)
age = Q.pivot(index="utc", columns="coin", values="age_s").reindex(index=grid, columns=COINS)
tmid = Q.pivot(index="utc", columns="coin", values="mid").reindex(index=grid, columns=COINS)

# ---- 2. validate the spread file -------------------------------------------------------------------------------
live = prices.notna()                                            # bars where the engine can trade
gap_bp = (tmid / prices - 1) * 1e4
print("\nbar-close spread validation (bars with a panel price):")
val = pd.DataFrame({
    "crossed dropped": [int(BADCNT.loc[c + "__bad", "bid"]) for c in COINS],
    "spread med bp": spread_bp[live].median(), "p90": spread_bp[live].quantile(.9), "max": spread_bp[live].max(),
    "no quote": (spread_bp.isna() & live).sum(),
    "age>60s": ((age > 60) & live).sum(), "age med s": age[live].median(),
    "|mid-panel| med bp": gap_bp[live].abs().median(), "|mid-panel|>10bp": ((gap_bp.abs() > 10) & live).sum(),
}, index=COINS)
print(val.round(2).to_string())
assert int(((spread_bp <= 0) & live).sum().sum()) == 0, "non-positive spread survived"   # NaN off-live bars are not failures
nq = int((spread_bp.isna() & live).sum().sum())
print(f"\nbars with a price but NO quote: {nq} (RealizedSpread would charge 0 there -> must be 0)")
assert nq == 0

# clock check (D16): |tick mid - panel| around US-vs-EU DST mismatch weeks must look like any other week
dst_weeks = [("2022-03-13", "2022-03-27"), ("2022-10-30", "2022-11-06"), ("2023-03-12", "2023-03-20")]
for a, b in dst_weeks:
    w = gap_bp.loc[a:b][live.loc[a:b]].abs()
    print(f"clock check {a}..{b}: median |tick mid - panel| {w.stack().median():.2f} bp (rest of window "
          f"{gap_bp[live].abs().stack().median():.2f} bp)")

# ---- 3. the cost model -------------------------------------------------------------------------------------------
half_bp = spread_bp / 2                                          # charged on |every $ traded| at that bar


class FTMORolloverSwap(Swap):
    """Engine Swap (per-side annual %) charged ONLY on the bar that crosses FTMO rollover = 17:00 New York (D16).
    Multiplier by New York weekday of the rollover: Mon-Thu x1, Fri x3, Sat/Sun x0 (7 charges/week = 30%/yr)."""

    def __init__(self, swap_long, swap_short, index):
        super().__init__(swap_long, swap_short, trading_days=365)
        ny = index.tz_localize("UTC").tz_convert(NY)
        at_roll = (ny.hour == 17) & (ny.minute == 0)
        mult = np.select([ny.weekday == 4, ny.weekday >= 5], [3.0, 0.0], 1.0)
        self.mult = pd.Series(np.where(at_roll, mult, 0.0), index=index)

    def holding_cost(self, positions, view):
        m = self.mult.get(view.t, 0.0)
        return 0.0 if m == 0 else m * super().holding_cost(positions, view)


swap = FTMORolloverSwap(-SWAP_PCT, -SWAP_PCT, grid)
costs = CompositeCostModel([Commission(bps=COMM_BPS), RealizedSpread(half_bps=half_bp), swap])
nroll = swap.mult.gt(0).sum()
print(f"\nrollover bars in window: {nroll} | by multiplier: {swap.mult[swap.mult > 0].value_counts().to_dict()} | "
      f"charges per week: {swap.mult.sum() / (len(grid) / 168):.2f} (target 7.00)")

# ---- 4. D17: volume $ -> coins, panel rebuilt with it (prices / f004 unchanged) ---------------------------------
vol_coins = volume / prices
panel = DataPanel(prices=prices, volume=vol_coins, features={"f004": feat},
                  specs={k: FieldSpec(missing="drop") for k in ("prices", "volume", "f004")}, check_outliers=False)
liq = LiquidityCap(cap_pct=0.01, adv_lookback=20)
CAPITAL = 100_000.0

# ---- 5. engine cost model vs hand arithmetic on one bar (must agree) ---------------------------------------------
t = pd.Timestamp("2022-09-07 03:00"); tp = t - BAR
trades = (W["rank"].loc[t] - W["rank"].loc[tp]) * CAPITAL
eng = costs.trade_cost(trades, panel.as_of(t))
hand = (trades.abs() * (COMM_BPS + half_bp.loc[t]) / 1e4).sum()
print(f"\none-bar check {t}: engine trade_cost ${eng:,.2f} vs hand ${hand:,.2f}")
assert abs(eng - hand) < 1e-6
t_roll = swap.mult[swap.mult == 3].index[0]
pos = W["rank"].loc[t_roll] * CAPITAL
print(f"Friday rollover {t_roll} UTC: swap ${swap.holding_cost(pos, panel.as_of(t_roll)):,.2f} on "
      f"${pos.abs().sum():,.0f} gross (= 3 x 8.22 bp = ${pos.abs().sum() * 3 * 30 / 365 / 100:,.2f})")

# ---- 6. price both Cell 2 books (target weights, no drift, no engine): cost per hour / day / year ----------------
print("\ncost of the books, $ per $1 of equity (bp), TRAIN 2022-01 -> 2023-03:")
summ = {}
for name, w in W.items():
    dw = w.diff().abs()
    sp = (dw * half_bp).sum(axis=1)
    cm = dw.sum(axis=1) * COMM_BPS
    sw = w.abs().sum(axis=1) * swap.mult * SWAP_PCT / 365 * 100
    hours = len(w)
    summ[name] = pd.Series({"spread bp/h": sp.sum() / hours, "commission bp/h": cm.sum() / hours,
                            "swap bp/h": sw.sum() / hours, "TOTAL bp/h": (sp + cm + sw).sum() / hours})
S = pd.DataFrame(summ)
S.loc["TOTAL bp/day"] = S.loc["TOTAL bp/h"] * 24
S.loc["TOTAL %/yr"] = S.loc["TOTAL bp/h"] * 24 * 365 / 100
print(S.round(2).to_string())
print("\nfor scale: eda's gross top-3 minus bottom-3 edge was +2.12 bp per 1h hold (TRAIN 2019-23, Binance prints)")

# ---- 7. plot: bar-close spread by coin over time (daily median) --------------------------------------------------
import plotly.graph_objects as go
dm = spread_bp.where(live).resample("D").median()
fig = go.Figure()
for i, c in enumerate(["XRP", "DOT", "ETH", "BTC"]):
    fig.add_trace(go.Scatter(x=dm.index, y=dm[c], name=c, line=dict(color=PAL[i], width=1.4)))
ratio = spread_bp["XRP"][live["XRP"]].median() / spread_bp["BTC"][live["BTC"]].median()
fig.update_layout(title=f"FTMO spread at the bar close (daily median, bp): XRP pays {ratio:.0f}x BTC on every dollar traded",
                  yaxis_title="spread, bp (full bid-ask)", legend=dict(orientation="h", y=1.08))
cellplot(fig, 3, "close_spread")
