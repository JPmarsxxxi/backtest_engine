# === Cell 2b — Stage 2 REVISED: fixed-hold strategy (a NEW trial) =============================
# The Cell 2 strategy exited on a CONDITION - hold while the 5-bar signal stays above the 60th-pct
# band. Cell 4 priced that and the engine disagreed sharply with the offline work. The diagnosis
# (cells 4b-4e) was an exit that could only be identified in hindsight, plus an exit bar that is
# adverse BY CONSTRUCTION: the rule fires when flow reverses, and reversing flow moves price against
# the position contemporaneously at +0.42.
#
# THIS strategy removes the flow from the exit entirely:
#   ENTRY  unchanged - lagged 5-bar imbalance crosses the PIT 90th band, enter the next bar
#   EXIT   a fixed 60-BAR timer. Nothing observed, nothing to react to, no hindsight bar.
#   SKIP   any trigger whose 60-bar hold would span Athens midnight, so swap is never paid
#          (BTCUSD is -30%/yr BOTH sides, ~8.2bp per rollover = 62x the round-trip spread).
#
# NEW TRIAL: different exit, different __repr__, so it registers separately from Cell 2's.
#
# BARS vs MINUTES: the timer counts BARS, and the panel has 431 gaps over 5 minutes, so 60 bars is
# not always 60 wall-clock minutes. The rollover check uses WALL CLOCK, which is what the broker
# charges on. Both are stated rather than assumed equivalent.
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from backtest.strategy import Strategy
from backtest.risk import RiskConfig

HOLD = 60


class FlowFixedHold(Strategy):
    """Enter on a flow-imbalance trigger, exit on a fixed bar timer, never hold across rollover."""
    rebalance_frequency = "daily"                 # every bar on a 1-min index
    risk = RiskConfig(max_position=1.0, max_gross=1.0, max_net=1.0,
                      max_leverage=None, target_vol=None)

    def __init__(self, hold: int = HOLD, size: float = 1.0):
        self.hold = hold
        self.size = size
        self._side = 0.0
        self._age = 0
        self._last_t = None

    def __repr__(self):
        return f"FlowFixedHold(hold={self.hold}, size={self.size})"

    def required_data(self):
        return {"prices": None, "imb": None, "hi": None}

    def fit(self, data):
        self._side, self._age, self._last_t = 0.0, 0, None
        return None

    def generate_weights(self, data, t):
        if self._last_t is not None and t <= self._last_t:
            raise RuntimeError(f"out-of-order call: {t} after {self._last_t}")
        self._last_t = t

        if self._side != 0.0:
            self._age += 1
            if self._age >= self.hold:            # timer expired
                self._side, self._age = 0.0, 0
        else:
            v = float(data.feature("imb")[SYM].iloc[-1])
            h = float(data.feature("hi")[SYM].iloc[-1])
            if np.isfinite(h) and abs(v) >= h:
                # would this hold span Athens midnight? decided at ENTRY, from the clock alone
                a0 = t.tz_convert("Europe/Athens")
                a1 = (t + pd.Timedelta(minutes=self.hold)).tz_convert("Europe/Athens")
                if a0.date() == a1.date():
                    self._side, self._age = float(np.sign(v)), 0
        return pd.Series({SYM: self._side * self.size}).reindex(data.assets).fillna(0.0)


strat2 = FlowFixedHold()
print(f"strategy: {strat2!r}")

# ---- dry run ---------------------------------------------------------------------------------
rb = strat2.rebalance_dates(panel.dates)
strat2.fit(None)
w2 = np.empty(len(rb))
for i, ts in enumerate(rb):
    w2[i] = strat2.generate_weights(panel.as_of(ts), ts).get(SYM, 0.0)
print("ordering guard passed")

ws2 = pd.Series(w2, index=rb)
ent = int(((ws2 != 0) & (ws2.shift(1).fillna(0) == 0)).sum())
run = (ws2 != 0).astype(int)
grp = (run.diff() == 1).cumsum()[run == 1]
dur = grp.groupby(grp).size()
print(f"\n  trades           {ent:,}   (old condition-exit strategy: 15,305)")
print(f"  bars in position {int((ws2 != 0).sum()):,}  ({(ws2 != 0).mean():.1%} of bars)")
print(f"  hold  p25 {dur.quantile(.25):.0f} / med {dur.median():.0f} / p75 {dur.quantile(.75):.0f}"
      f"   (target {HOLD}; shorter ones are panel gaps at the end of the sample)")
print(f"  long / short     {int((ws2 > 0).sum()):,} / {int((ws2 < 0).sum()):,} bars")
print(f"  first trade      {ws2[ws2 != 0].index[0]}")
skipped = 0
for ts in rb:
    a0 = ts.tz_convert("Europe/Athens")
    if a0.date() != (ts + pd.Timedelta(minutes=HOLD)).tz_convert("Europe/Athens").date():
        skipped += 1
print(f"  bars inside the rollover window (entries suppressed there): {skipped:,}"
      f"  ({skipped/len(rb):.1%})")

fig, ax = plt.subplots(2, 1, figsize=(11.5, 5.2), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
z = slice("2026-05-04 06:00", "2026-05-04 14:00")
sub = feat.loc[z, SYM]
ax[0].plot(sub.index, sub.values, color=PAL[0], lw=1.1, label="flow imbalance (lagged)")
ax[0].plot(hi_f.loc[z].index, hi_f.loc[z, SYM], color=PAL[7], ls="--", lw=1.3, label="entry band")
ax[0].plot(hi_f.loc[z].index, -hi_f.loc[z, SYM], color=PAL[7], ls="--", lw=1.3)
ax[0].axhline(0, color=GRAY, lw=.8); ax[0].legend(fontsize=8, frameon=False, ncol=2)
ax[0].set_ylabel("imbalance")
ax[0].set_title("Entry unchanged; the exit is now a timer, so no band is watched to leave",
                fontsize=10.5, loc="left")
ax[1].fill_between(ws2.loc[z].index, ws2.loc[z].values, step="post", color=PAL[0], alpha=.55)
ax[1].axhline(0, color=GRAY, lw=.8); ax[1].set_ylabel("position"); ax[1].set_ylim(-1.3, 1.3)
ax[1].tick_params(axis="x", rotation=25, labelsize=7)
fig.suptitle(f"Cell 2b — {ent:,} trades, fixed {HOLD}-bar hold, rollover-crossers skipped",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 2, "strategy_fixedhold")
