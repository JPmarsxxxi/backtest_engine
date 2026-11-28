"""Does the broken (shared-variance) model skip the turbulent regime?

Hypothesis: baseline regime 1 has alpha=0.9999929, so its predictive band is
enormous and never triggers -> the model effectively trades only in regime 0.
Arm 5 (switching_variance) gives both regimes sane alphas, so it trades in both.

Measured here: per-regime bar counts, entries, and realised P&L, OOS only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

NB = Path(__file__).resolve().parent
for p in (r"C:\Users\User\backtest_engine\backtest_engine2",
          r"C:\Users\User\backtest_engine", str(NB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arms import Arm0_Baseline, Arm5_SwitchingVar
from run_arms import panel, train_dates, test_dates, HALF_BPS, CAPITAL, make
from backtest.costs import CompositeCostModel, Spread, LiquidityCap
from backtest.engine import Engine


def instrument(cls):
    class Traced(cls):
        def generate_weights(self, data, t):
            pre = int(np.argmax(self._filt)) if self._filt is not None else -1
            g, a, eta, _ = self._regime_params(self._filt) if self._filt is not None else (0, 0, 0, -1)
            band = self._q() * eta
            w = super().generate_weights(data, t)
            self._trace_rows.append({
                "date": t, "regime_pre": pre, "alpha": a, "eta": eta,
                "band_halfwidth": band, "pos_after": self._pos,
                "gross": float(w.abs().sum()),
            })
            return w
    Traced.__name__ = f"Traced_{cls.__name__}"
    return Traced


for label, cls in (("BASELINE (shared variance)", Arm0_Baseline),
                   ("ARM 5 (switching variance)", Arm5_SwitchingVar)):
    s = make(instrument(cls))
    s._trace_rows = []
    eng = Engine(panel, s, costs=CompositeCostModel([Spread(half_bps=HALF_BPS)]),
                 liquidity=LiquidityCap(cap_pct=0.10, adv_lookback=20),
                 initial_capital=CAPITAL)
    res = eng.run(train_dates=train_dates, test_dates=test_dates)

    tr = pd.DataFrame(s._trace_rows).set_index("date")
    tr = tr.loc[tr.index >= pd.Timestamp("2022-07-01")]
    rets = res.returns.reindex(tr.index).fillna(0.0)

    print("\n" + "=" * 72)
    print(label)
    print("=" * 72)
    print(f"  fitted regimes (gamma, alpha, eta): {[tuple(np.round(x,5)) for x in s._ar]}")
    tr["entry"] = (tr["pos_after"] != 0) & (tr["pos_after"].shift(1).fillna(0) == 0)
    for r in sorted(tr["regime_pre"].unique()):
        m = tr["regime_pre"] == r
        inpos = m & (tr["pos_after"] != 0)
        print(f"  regime {r}: bars {int(m.sum()):4d} ({m.mean():5.1%})  "
              f"band half-width {tr.loc[m,'band_halfwidth'].median():8.3f}  "
              f"entries {int(tr.loc[m,'entry'].sum()):3d}  "
              f"bars in position {int(inpos.sum()):4d}  "
              f"P&L {rets[inpos].sum():+.4f}")
    print(f"  TOTAL entries {int(tr['entry'].sum())}, bars in position "
          f"{int((tr['pos_after']!=0).sum())}, sum rets {rets.sum():+.4f}")
