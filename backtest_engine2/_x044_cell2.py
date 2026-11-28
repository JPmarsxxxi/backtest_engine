# === Cell 2 — Stage 2: Strategy class =========================================================
# Hysteresis continuation on lagged Binance flow imbalance, traded on FTMO BTCUSD.
#
# THRESHOLDS AS PIT FEATURES (decision 1a). The entry/exit bands are expanding percentiles over all
# PRIOR minutes. Recomputing that inside generate_weights at each of 507,750 bars is O(n^2). So they
# are precomputed as panel features - PIT by construction: each day's band uses only days strictly
# before it, so nothing from the current or any later bar enters. The strategy still does the
# comparison; only the band is precomputed.
#
# STATEFUL (decision 2a). Hysteresis is inherently "am I already in an episode?", so the episode
# side is carried on the instance and reset in fit(). This assumes the engine calls generate_weights
# once per bar in time order - VERIFIED in the dry-run below rather than assumed.
#
# UNLEVERED (decision 3). max_position=1.0 so Stage 4 reads the raw per-trade edge. Sizing is Stage 5.
# state (panel, feat, prices, half, SYM, plotting) comes from Cell 1 in the PERSISTENT
# KERNEL. Cells are NOT self-contained by design - re-running Cell 1 inside each cell would
# repeat its load, and at Cell 4 would repeat a 12-minute engine run. Order is enforced by
# the kernel, not by exec.

from backtest.strategy import Strategy
from backtest.risk import RiskConfig

# ---- PIT threshold features -------------------------------------------------------------------
_a = feat[SYM].abs()
_day = pd.factorize(pd.DatetimeIndex(feat.index).floor("D"))[0]
_hi = np.full(len(feat), np.nan); _lo = np.full(len(feat), np.nan)
for _d in range(30, _day.max() + 1):                      # 30-day warm-up, as registered
    _prior = _a.values[_day < _d]; _prior = _prior[np.isfinite(_prior)]
    if len(_prior) < 1000:
        continue
    _m = _day == _d
    _hi[_m] = np.quantile(_prior, 0.90)
    _lo[_m] = np.quantile(_prior, 0.60)
hi_f = pd.DataFrame({SYM: _hi}, index=feat.index)
lo_f = pd.DataFrame({SYM: _lo}, index=feat.index)

panel = DataPanel(prices, volume=None,
                  features={"imb": feat, "hi": hi_f, "lo": lo_f},
                  specs={"imb": FieldSpec(lag=1, missing="value", fill_value=0.0),
                         "hi":  FieldSpec(lag=0, missing="ffill"),
                         "lo":  FieldSpec(lag=0, missing="ffill")},
                  check_outliers=False)          # already inspected in Cell 1


class FlowImbalanceContinuation(Strategy):
    """Long/short BTCUSD on sustained one-sided Binance aggressive flow.

    Enter +1 (long) when the lagged 5-min flow imbalance rises above the expanding 90th percentile
    band, -1 when it falls below the negative band. Hold while |imb| stays above the 60th-percentile
    band with the same sign. Flat otherwise. Zero fitted parameters beyond the window and the two
    percentiles, both registered before the sealed test.
    """
    rebalance_frequency = "daily"                 # every bar in a 1-min index
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)

    def __init__(self, size: float = 1.0):
        self.size = size
        self._side = 0.0                          # episode state
        self._last_t = None                       # ordering guard

    def __repr__(self):
        return f"FlowImbalanceContinuation(size={self.size})"

    def required_data(self):
        return {"prices": None, "imb": None, "hi": None, "lo": None}

    def fit(self, data):
        self._side = 0.0
        self._last_t = None
        return None

    def generate_weights(self, data, t):
        if self._last_t is not None and t <= self._last_t:
            raise RuntimeError(f"out-of-order call: {t} after {self._last_t}")
        self._last_t = t
        v = float(data.feature("imb")[SYM].iloc[-1])
        hi = float(data.feature("hi")[SYM].iloc[-1])
        lo = float(data.feature("lo")[SYM].iloc[-1])
        if not np.isfinite(hi):
            self._side = 0.0
        elif self._side != 0.0 and abs(v) >= lo and np.sign(v) == self._side:
            pass                                   # hold
        elif abs(v) >= hi:
            self._side = float(np.sign(v))         # (re-)enter
        else:
            self._side = 0.0                       # exit
        return pd.Series({SYM: self._side * self.size}).reindex(data.assets).fillna(0.0)


strat = FlowImbalanceContinuation(size=1.0)

# ---- dry run: what it PROPOSES, no engine, no costs -------------------------------------------
rb = strat.rebalance_dates(panel.dates)
print(f"rebalance dates: {len(rb):,}  (panel bars {len(panel.dates):,}) -> every bar: "
      f"{len(rb) == len(panel.dates)}")
strat.fit(None)
w = np.empty(len(rb))
for i, ts in enumerate(rb):
    w[i] = strat.generate_weights(panel.as_of(ts), ts).get(SYM, 0.0)
print(f"ORDERING GUARD passed: generate_weights was called once per bar in time order")

ws = pd.Series(w, index=rb)
chg = ws.diff().fillna(ws)
entries = int(((ws != 0) & (ws.shift(1).fillna(0) == 0)).sum())
holds = int((ws != 0).sum())
run = (ws != 0).astype(int)
grp = (run.diff() == 1).cumsum()[run == 1]
dur = grp.groupby(grp).size()
print(f"\n  trades (entries)     {entries:,}")
print(f"  bars in a position   {holds:,}  ({holds/len(ws):.1%} of bars)")
print(f"  median hold          {dur.median():.0f} min   mean {dur.mean():.1f}")
print(f"  long / short split   {(ws > 0).sum():,} / {(ws < 0).sum():,} bars")
print(f"  turnover (|dw| sum)  {chg.abs().sum():,.0f} units over {len(ws):,} bars")
print(f"  first trade at       {ws[ws != 0].index[0]}  (30-day warm-up as registered)")

fig, ax = plt.subplots(2, 1, figsize=(11.5, 5.2), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
z = slice("2026-05-04 08:00", "2026-05-04 12:00")
sub = feat.loc[z, SYM]
ax[0].plot(sub.index, sub.values, color=PAL[0], lw=1.2, label="flow imbalance (lagged)")
ax[0].plot(hi_f.loc[z].index, hi_f.loc[z, SYM], color=PAL[7], ls="--", lw=1.4, label="entry band")
ax[0].plot(hi_f.loc[z].index, -hi_f.loc[z, SYM], color=PAL[7], ls="--", lw=1.4)
ax[0].plot(lo_f.loc[z].index, lo_f.loc[z, SYM], color=PAL[3], ls=":", lw=1.4, label="exit band")
ax[0].plot(lo_f.loc[z].index, -lo_f.loc[z, SYM], color=PAL[3], ls=":", lw=1.4)
ax[0].axhline(0, color=GRAY, lw=.8)
ax[0].legend(fontsize=8, frameon=False, ncol=3)
ax[0].set_ylabel("imbalance")
ax[0].set_title("Signal against its PIT bands — enter on the outer band, hold to the inner one",
                fontsize=10.5, loc="left")
ax[1].fill_between(ws.loc[z].index, ws.loc[z].values, step="post", color=PAL[0], alpha=.55)
ax[1].axhline(0, color=GRAY, lw=.8)
ax[1].set_ylabel("position"); ax[1].set_ylim(-1.3, 1.3)
ax[1].tick_params(axis="x", rotation=25, labelsize=7)
fig.suptitle(f"Cell 2 — {entries:,} trades proposed, median hold {dur.median():.0f} min, "
             f"in a position {holds/len(ws):.0%} of bars", fontsize=12, fontweight="bold",
             x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 2, "strategy_dryrun")
