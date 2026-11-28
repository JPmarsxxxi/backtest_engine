# === Cell 3 — Costs (Stage 3, skills/04-costs.md). Mandatory before any engine run. ===
# DECISIONS TAKEN (user, this session):
#   spread source = BOTH scenarios (option C of the mandatory fork)
#       A  FTMO measured: spread is a FIXED $1.00 (2.54M raw 1-second quotes, x090), NOT a fixed bp.
#          -> half_bp(t) = 0.50 / price(t) * 1e4, so it correctly costs MORE when BTC was cheap.
#       B  Binance ESTIMATED (abdi_ranaldo on OHLC) as a deliberate upper bound (~15x FTMO).
#   swap        = option (c): NOT in the composite. Broker swap is a discrete once-a-day EVENT;
#                 backtest.costs.Swap models a continuous rate and would charge the dodge variants
#                 for a crossing they never make. Charged per trade below from real crossings.
#   impact      = MarketImpact(k=0.1, sqrt);  liquidity = LiquidityCap(cap_pct=0.01)
from backtest.costs import (CompositeCostModel, Commission, RealizedSpread, Spread,
                            MarketImpact, LiquidityCap, spread_source as ss)

COMM_BPS_SIDE = 3.25       # FTMO crypto: 0.0325% per side of notional
FTMO_SPREAD_USD = 1.00     # measured, flat across all 24h and across 104 squeeze events (x094)
SWAP_ANNUAL = 30.0         # %/yr charged BOTH sides on BTCUSD
SWAP_BP_NIGHT = SWAP_ANNUAL / 365.0 * 100.0        # bp per rollover crossed
FRI_MULT = 3.0

# ---- A: FTMO measured, fixed-dollar -> per-bar bps ---------------------------------------------
half_A = (FTMO_SPREAD_USD / 2.0) / prices * 1e4          # DataFrame date x asset, in bps
print("A  FTMO fixed $1.00 as a half-spread in bps:")
print(f"   median {half_A.BTCUSD.median():.4f}  min {half_A.BTCUSD.min():.4f} (at ${prices.BTCUSD.max():,.0f})"
      f"  max {half_A.BTCUSD.max():.4f} (at ${prices.BTCUSD.min():,.0f})  -> {half_A.BTCUSD.max()/half_A.BTCUSD.min():.1f}x range")

# ---- B: Binance estimated, upper bound ----------------------------------------------------------
ohlc = pd.read_parquet(os.path.join(D, "btcusdt_metrics_5m.parquet"))[["t", "o", "h", "l", "c"]]
ohlc["t"] = pd.to_datetime(ohlc["t"])
ohlc = ohlc[(ohlc.t >= START) & (ohlc.t < END)].set_index("t").reindex(prices.index)
half_B = ss.estimate(ohlc[["h"]].rename(columns={"h": "BTCUSD"}),
                     ohlc[["l"]].rename(columns={"l": "BTCUSD"}),
                     ohlc[["c"]].rename(columns={"c": "BTCUSD"}),
                     ohlc[["o"]].rename(columns={"o": "BTCUSD"}),
                     method="abdi_ranaldo", window=288).reindex(prices.index).ffill().fillna(0.0)
print(f"B  Binance abdi_ranaldo half-spread: median {half_B.BTCUSD.median():.4f} bp"
      f"  -> {half_B.BTCUSD.median()/half_A.BTCUSD.median():.1f}x the FTMO figure")

costs = {
    "A_ftmo": CompositeCostModel([RealizedSpread(half_bps=half_A),
                                  Commission(bps=COMM_BPS_SIDE),
                                  MarketImpact(k=0.1, kind="sqrt")]),
    "B_upper": CompositeCostModel([RealizedSpread(half_bps=half_B),
                                   Commission(bps=COMM_BPS_SIDE),
                                   MarketImpact(k=0.1, kind="sqrt")]),
}
liquidity = LiquidityCap(cap_pct=0.01)
print(f"\ncost models built: {list(costs)}   liquidity: LiquidityCap(cap_pct=0.01)")

# ---- swap, charged per trade from REAL rollover crossings (option c) -----------------------------
days_all = pd.date_range(dates[0].normalize(), dates[-1].normalize(), freq="D")
rolls = pd.DatetimeIndex([dd + pd.Timedelta(hours=(22 if ((dd.month, dd.day) >= (12, 8) or (dd.month, dd.day) <= (3, 8)) else 21))
                          for dd in days_all])
is_fri = np.array([r.dayofweek == 4 for r in rolls])


def swap_bp_per_trade(tr):
    out = []
    for t0, t1, *_ in tr:
        m = (rolls > t0) & (rolls <= t1)
        out.append(SWAP_BP_NIGHT * ((m & ~is_fri).sum() + FRI_MULT * (m & is_fri).sum()))
    return np.array(out)


print(f"\nswap charged OUTSIDE the composite ({SWAP_BP_NIGHT:.2f} bp per crossing, {FRI_MULT:.0f}x Friday):")
print(f"{'variant':<9}{'trades':>8}{'% crossing':>12}{'swap mean':>11}{'swap max':>10}"
      f"{'comm':>7}{'spread~':>9}{'TOTAL':>8}")
swaps = {}
for k in wts:
    s = swap_bp_per_trade(trades[k])
    swaps[k] = s
    spr = 2 * half_A.BTCUSD.reindex([t[0] for t in trades[k]]).mean()
    tot = 2 * COMM_BPS_SIDE + spr + s.mean()
    print(f"{k:<9}{len(s):>8}{(s>0).mean():>11.0%}{s.mean():>11.2f}{s.max():>10.1f}"
          f"{2*COMM_BPS_SIDE:>7.2f}{spr:>9.3f}{tot:>8.2f}")

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4))
ax[0].plot(half_A.index, half_A.BTCUSD * 2, color=PAL[0], lw=1.0, label="A  FTMO $1.00 fixed")
ax[0].plot(half_B.index, half_B.BTCUSD * 2, color=GRAY, lw=0.8, label="B  Binance estimated")
ax[0].set_yscale("log"); ax[0].set_ylabel("round-trip spread, bp")
ax[0].set_title("the two spread scenarios"); ax[0].legend(fontsize=8)
ks = list(wts)
w = 0.6
bot = np.zeros(len(ks))
for lab, vals, c in [("commission", [2 * COMM_BPS_SIDE] * len(ks), PAL[7]),
                     ("spread", [2 * half_A.BTCUSD.reindex([t[0] for t in trades[k]]).mean() for k in ks], PAL[0]),
                     ("swap", [swaps[k].mean() for k in ks], PAL[3])]:
    ax[1].bar(ks, vals, w, bottom=bot, label=lab, color=c)
    bot = bot + np.array(vals)
ax[1].set_ylabel("cost, bp per round trip"); ax[1].set_title("cost stack by variant"); ax[1].legend(fontsize=8)
for i, k in enumerate(ks):
    ax[1].text(i, bot[i] + 0.3, f"{bot[i]:.1f}", ha="center", fontsize=8)
ax[2].hist(swaps["full"], bins=30, color=PAL[3], alpha=.8, label="full")
ax[2].axvline(swaps["full"].mean(), color=PAL[7], ls="--", label=f"mean {swaps['full'].mean():.2f} bp")
ax[2].set_title("swap paid per trade (full variant)"); ax[2].set_xlabel("bp"); ax[2].legend(fontsize=8)
cellplot(fig, 3, "costs")
print(f"\nMANDATORY: no zero-cost run. Composite = RealizedSpread + Commission + MarketImpact;"
      f" swap added per trade; LiquidityCap passed separately to Engine(liquidity=...).")
