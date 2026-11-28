# =================================================================================================
# x100 CELL 2 — STRATEGY CLASS.  The frozen x099 spec as a backtest.strategy.Strategy subclass.
#
# CONTRACT (source: backtest/strategy/base.py:17-44)
#   rebalance_frequency   REQUIRED class attr. Callable form: staticmethod(lambda dates: dates)
#                         -> every bar, exactly, with no grid-snapping across the 119-bar embargo
#                         gap. (source: backtest/strategy/base.py:73-78 shows the alias path builds
#                         pd.date_range and snaps on-or-after; identical result here, one less step.)
#   generate_weights      REQUIRED. Receives a DataView and t. Returns pd.Series indexed by asset.
#                         Engine reindexes to all assets, fills NaN with 0, coerces to float.
#   required_data         Declares the feature so Engine.__init__ validates it against the panel.
#   state on self         Persists across calls within one Engine.run (skills/02-strategy.md:356).
#
# WHY WE TRACK OUR OWN POSITION. generate_weights is NOT given the account state — no equity, no
# drawdown, no current position (skills/02-strategy.md:200). Our rules need to know whether we are
# already in a trade ("one at a time", "hold while confident"), so the strategy remembers what it
# asked for. That note is our INTENT, not necessarily what executed: the engine can throttle a
# trade via LiquidityCap or zero it on an ineligible bar, and we would drift out of sync. It cannot
# happen here — one always-eligible asset, no liquidity cap (cell 1 decision 3(a)) — but if anyone
# later adds a cap to this notebook, this silently becomes a bug. Asserted at the end of cell 4.
#
# >>> MISMATCH FOUND WHILE WRITING — SURFACED, NOT PAPERED OVER <<<
# The entry rule compares E[r] against COST, so the STRATEGY needs a cost estimate at decision time.
# The engine applies costs AFTER the decision, outside the strategy (invariant 3.4). There is no API
# that hands a CostModel to generate_weights. Every cost-aware entry rule has this problem.
# What I did NOT do: re-implement the engine's cost model (PROTOCOL §7 forbids inventing).
# What I DID: the cost estimate is an injected callable `cost_bp`, defined once here from the spec's
# published constants, and CELL 3 MUST VERIFY NUMERICALLY that the engine's CompositeCostModel
# charges the same thing. If they disagree the strategy is deciding against one bill and paying
# another. That check is the first thing cell 3 does.
#
# PARAMETERS — frozen in x099_prob_ev_btc/SPEC.md before any VAL bar was read. Nothing tuned here.
# =================================================================================================
import numpy as np
import pandas as pd
from scipy.stats import norm

from backtest.strategy import Strategy

HF = 12                 # belief forecasts the 12h-forward return
Q_IN = 0.90             # enter when P(edge > cost) exceeds this
Q_OUT = 0.50            # keep holding while it exceeds this
MAXH = 48               # hard cap, hours
LAMBDA = 1.0            # no forgetting — the signal-driven exit does that job
MIN_OBS = 200           # closed observations required before the first trade
SIZE = 1.0              # +-1 notional. The pass condition is in bp/TRADE, so size-invariant.

COMM_BP = 6.50          # round trip, fixed by contract
SWAP_BP = 8.22          # per rollover crossed


def cost_bp(half_bp_now, hours, entry_ts):
    """Round-trip cost estimate in bp for a `hours`-long hold entered at entry_ts.

    RESTRUCTURED (user, 2026-09-06): the half-spread is now READ FROM THE PANEL FEATURE the engine
    charges against, not recomputed from price. Previously this assumed plain $1.00/price while the
    engine charged $1.00/price x widening — up to 0.83 bp of disagreement in the widening tail, i.e.
    the strategy deciding against one bill and paying another. Now there is ONE source."""
    spread = 2.0 * half_bp_now
    nights = int((entry_ts + pd.Timedelta(hours=hours)).normalize().date()
                 != entry_ts.normalize().date())
    fri = 1 if (nights and (entry_ts + pd.Timedelta(days=1)).dayofweek == 5) else 0
    return spread + COMM_BP + SWAP_BP * (nights + 2 * fri)


class CrowdFadeStrategy(Strategy):
    """Fade crowded retail positioning on BTCUSD, sized by a Bayesian belief.

    Belief: r_t = a + b*x_t + eps,  theta=(a,b) ~ N(m,P), updated once per bar from the observation
    whose 12h forward window closed at this bar. Enter at P(edge>cost)>Q_IN, hold while >Q_OUT.
    """

    rebalance_frequency = staticmethod(lambda dates: dates)   # every bar, exactly

    def __init__(self, asset, feature="retail_z", spread_field="half_bp",
                 q_in=Q_IN, q_out=Q_OUT):
        self.asset = asset
        self.feature = feature
        self.spread_field = spread_field
        self.q_in = q_in            # BOOK: indifference is 0.50 (ch11:262, ch12:92)
        self.q_out = q_out
        self.reset()

    def reset(self):
        self.m = np.zeros(2)
        self.P = np.eye(2) * 1e6          # diffuse: no edge assumed, no confidence in that either
        self.s2 = np.nan
        self.n_obs = 0
        self.pos_side = 0.0               # our INTENT, see header note
        self.pos_bar = None
        self._px, self._fz, self._sp, self._ts = [], [], [], []
        self.trace = []                   # (t, b, sd_b, yhat, v, side) for the cell plot

    def required_data(self):
        return [self.feature, self.spread_field]

    def generate_weights(self, data, t):
        # append this bar's scalars; O(1) per call, no re-slicing of history
        self._px.append(float(data.prices[self.asset].iloc[-1]))
        self._fz.append(float(data.feature(self.feature)[self.asset].iloc[-1]))
        self._sp.append(float(data.feature(self.spread_field)[self.asset].iloc[-1]))
        self._ts.append(t)
        i = len(self._px) - 1

        # ---- belief update: fold in the observation whose forward window closed at THIS bar ----
        j = i - HF
        if j >= 0 and np.isfinite(self._fz[j]) and np.isfinite(self._px[j]):
            r = (np.log(self._px[i]) - np.log(self._px[j])) * 1e4
            z = np.array([1.0, self._fz[j]])
            Pm = self.P / LAMBDA
            if not np.isfinite(self.s2):
                self.s2 = r ** 2 + 1.0
            S = float(z @ Pm @ z) + self.s2
            K = (Pm @ z) / S
            resid = r - float(z @ self.m)
            self.m = self.m + K * resid
            self.P = (np.eye(2) - np.outer(K, z)) @ Pm
            self.s2 = (self.s2 * self.n_obs + resid ** 2) / (self.n_obs + 1)
            self.n_obs += 1

        w = 0.0
        x = self._fz[i]
        yhat = v = np.nan
        if self.n_obs >= MIN_OBS and np.isfinite(x):
            zt = np.array([1.0, x])
            yhat = float(zt @ self.m)
            v = max(float(zt @ self.P @ zt), 1e-12)
            sv = np.sqrt(v)
            c = cost_bp(self._sp[i], HF, t)   # <-- the SAME half-spread the engine charges

            if self.pos_side == 0.0:                                   # flat -> maybe enter
                if (yhat - c) / sv > norm.ppf(self.q_in):
                    self.pos_side, self.pos_bar = +SIZE, i
                elif (-yhat - c) / sv > norm.ppf(self.q_in):
                    self.pos_side, self.pos_bar = -SIZE, i
            else:                                                      # in -> maybe stay
                held = i - self.pos_bar
                stay = (((yhat - c) / sv > norm.ppf(self.q_out)) if self.pos_side > 0
                        else ((-yhat - c) / sv > norm.ppf(self.q_out)))
                if held >= MAXH or not stay:
                    self.pos_side, self.pos_bar = 0.0, None
            w = self.pos_side

        self.trace.append((t, self.m[1], np.sqrt(self.P[1, 1]), yhat, v, w))
        return pd.Series({self.asset: w})

    def __repr__(self):
        return (f"CrowdFadeStrategy(HF={HF}, q_in={self.q_in}, q_out={self.q_out}, MAXH={MAXH}, "
                f"LAMBDA={LAMBDA}, MIN_OBS={MIN_OBS}, SIZE={SIZE})")


# =================================================================================================
# DRY RUN — exercise generate_weights over the panel before handing it to the engine.
# This is a diagnostic instance; a FRESH one is built for the engine in cell 4.
# =================================================================================================
_probe = CrowdFadeStrategy(ASSET)
for _t in panel.dates:
    _probe.generate_weights(panel.as_of(_t), _t)

TR = pd.DataFrame(_probe.trace, columns=["t", "b", "sd_b", "yhat", "v", "w"]).set_index("t")
in_tr, in_va = TR.index <= TRAIN_END, TR.index >= VAL0
flips = int((TR.w.diff().fillna(0) != 0).sum())
entries = int(((TR.w != 0) & (TR.w.shift(1).fillna(0) == 0)).sum())

print("=" * 104)
print("STRATEGY")
print("=" * 104)
print(f"  {_probe!r}")
print(f"  rebalance_frequency .... callable -> every bar ({len(panel.dates):,} of {len(panel.dates):,})")
print(f"  required_data() ........ {_probe.required_data()}")
print(f"  belief observations .... {_probe.n_obs:,} folded in "
      f"(first trade allowed after {MIN_OBS})")
print(f"  final belief ........... b = {_probe.m[1]:+.4f}  sd(b) = {np.sqrt(_probe.P[1,1]):.4f}"
      f"   a = {_probe.m[0]:+.4f}")
print(f"  sign of b .............. {'NEGATIVE — fades the crowd, as specified' if _probe.m[1] < 0 else 'POSITIVE — FOLLOWS the crowd, contradicts the spec'}")

print(f"\n  bars in a position ..... {int((TR.w != 0).sum()):,}  ({100*(TR.w != 0).mean():.1f}% of bars)")
print(f"    long .................. {int((TR.w > 0).sum()):,}")
print(f"    short ................. {int((TR.w < 0).sum()):,}")
print(f"  entries ................ {entries:,}   weight changes {flips:,}")
print(f"  TRAIN entries .......... {int(((TR.w != 0) & (TR.w.shift(1).fillna(0) == 0) & in_tr).sum()):,}")
print(f"  VAL entries ............ {int(((TR.w != 0) & (TR.w.shift(1).fillna(0) == 0) & in_va).sum()):,}")
print(f"  weights seen ........... {sorted(TR.w.unique())}   (must be a subset of [-1, 0, +1])")
assert set(np.round(TR.w.unique(), 9)) <= {-1.0, 0.0, 1.0}, "weights outside +-SIZE"
print(f"  no-trade warmup bars ... {int((TR.index < TR.index[MIN_OBS + HF]).sum()):,}"
      f"  (all inside TRAIN: {TR.index[MIN_OBS + HF] <= TRAIN_END})")

# =================================================================================================
fig, ax = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(TR.index, TR.b, color=PAL[0], lw=1.4, label="belief coefficient b")
ax[0].fill_between(TR.index, TR.b - 2 * TR.sd_b, TR.b + 2 * TR.sd_b,
                   color=PAL[0], alpha=.18, label="+-2 sd")
ax[0].axhline(0, color="#0b0b0b", lw=1.0)
ax[0].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[0].axvspan(VAL0, TR.index.max(), color=PAL[3], alpha=.13)
ax[0].set_ylabel("b  (bp per 1 sd of crowd z)")
ax[0].set_title("The belief, learned bar by bar — b below zero means fading the crowd\n"
                f"ends at {_probe.m[1]:+.2f} +- {np.sqrt(_probe.P[1,1]):.2f}; the band is the engine's own uncertainty")
ax[0].legend(frameon=False, fontsize=9)

ax[1].fill_between(TR.index, 0, TR.w, step="mid", color=PAL[5], alpha=.75)
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[1].axvspan(VAL0, TR.index.max(), color=PAL[3], alpha=.13)
ax[1].set_ylabel("target weight")
ax[1].set_ylim(-1.4, 1.4)
ax[1].set_title(f"Position: {entries:,} entries, in the market {100*(TR.w != 0).mean():.0f}% of bars")

fig.tight_layout()
cellplot(fig, 2, "strategy_belief")
