from __future__ import annotations

import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd


class CostCoverage:
    """Skip trades where the spread cost is missing, and report it loudly.

    ``half_bps`` is the date x asset half-spread frame fed to RealizedSpread (e.g. from
    spread_source.resolve). It is read point-in-time exactly as RealizedSpread reads it: the last row
    with index <= t. A trade in an asset whose cell there is NaN (or that has no column) is not
    executed: it is recorded as skipped. Entries and exits are skipped alike, so a held position can
    be stuck through a gap; the report counts that. Nothing in the cost frame or the prices is changed.

    Why: RealizedSpread charges a NaN cell as zero, so without this a missing cost is a free trade.

    After a run, the report (Engine puts it in ``result.metadata["cost_coverage"]``) is printed. Above
    any threshold (share of trades, share of notional, or one asset's share of its own trades) it is
    also raised as a warning that asks for the missing data to be fetched. ``fetch_hint(asset, start,
    end)`` may return a string naming what to fetch (e.g. exact files) for each missing range.
    """

    def __init__(self, half_bps: pd.DataFrame, warn_trades: float = 0.01, warn_notional: float = 0.01,
                 warn_asset: float = 0.05, fetch_hint: Optional[Callable] = None, verbose: bool = True):
        if not half_bps.index.is_monotonic_increasing:
            raise ValueError("half_bps index must be sorted")
        self.half_bps = half_bps
        self.warn_trades, self.warn_notional, self.warn_asset = warn_trades, warn_notional, warn_asset
        self.fetch_hint = fetch_hint
        self.verbose = verbose

    def available(self, dates: pd.DatetimeIndex, assets) -> np.ndarray:
        """n x m bool: is there a cost at each (date, asset), read point-in-time (last row <= t)."""
        f = self.half_bps.reindex(columns=assets)
        return f.reindex(dates, method="ffill").notna().to_numpy()

    def report(self, dates, assets, ok: np.ndarray, attempted: np.ndarray, skipped: np.ndarray,
               positions: np.ndarray) -> dict:
        assets = list(assets)
        tried = attempted != 0
        n_tried, n_skip = int(tried.sum()), int((skipped != 0).sum())
        notional, notional_skip = float(np.abs(attempted).sum()), float(np.abs(skipped).sum())
        per_asset, runs = {}, []
        for j, a in enumerate(assets):
            nt, ns = int(tried[:, j].sum()), int((skipped[:, j] != 0).sum())
            stuck = (positions[:, j] != 0) & ~ok[:, j]
            if nt or ns or stuck.any():
                per_asset[a] = {"tried": nt, "skipped": ns, "skip_share": ns / nt if nt else 0.0,
                                "notional_skipped": float(np.abs(skipped[:, j]).sum()),
                                "stuck_bars": int(stuck.sum()), "longest_stuck": _longest(stuck)}
            if nt or stuck.any():
                for s, e in _runs(~ok[:, j]):
                    runs.append({"asset": a, "start": dates[s], "end": dates[e], "bars": e - s + 1})
        share_t = n_skip / n_tried if n_tried else 0.0
        share_n = notional_skip / notional if notional else 0.0
        bad_assets = [a for a, r in per_asset.items() if r["skip_share"] > self.warn_asset]
        fetch = share_t > self.warn_trades or share_n > self.warn_notional or bool(bad_assets)
        if fetch and self.fetch_hint is not None:
            for r in runs:
                r["fetch"] = self.fetch_hint(r["asset"], r["start"], r["end"])
        return {"trades_tried": n_tried, "trades_skipped": n_skip, "skip_share_trades": share_t,
                "notional_tried": notional, "notional_skipped": notional_skip, "skip_share_notional": share_n,
                "per_asset": per_asset, "missing_runs": runs, "assets_over_threshold": bad_assets,
                "fetch_needed": fetch}

    def announce(self, rep: dict) -> None:
        head = (f"COST COVERAGE: skipped {rep['trades_skipped']:,} of {rep['trades_tried']:,} trades "
                f"({rep['skip_share_trades']:.2%}), {rep['skip_share_notional']:.2%} of notional, "
                "because the spread cost was missing")
        lines = [head]
        for a, r in rep["per_asset"].items():
            if r["skipped"] or r["stuck_bars"]:
                lines.append(f"  {a}: skipped {r['skipped']}/{r['tried']} ({r['skip_share']:.1%}), "
                             f"held with no cost {r['stuck_bars']} bars (longest {r['longest_stuck']})")
        for r in rep["missing_runs"][:50]:
            lines.append(f"  no cost: {r['asset']} {r['start']} -> {r['end']} ({r['bars']} bars)"
                         + (f"  fetch: {r['fetch']}" if r.get("fetch") else ""))
        if len(rep["missing_runs"]) > 50:
            lines.append(f"  ... {len(rep['missing_runs']) - 50} more ranges in metadata['cost_coverage']")
        msg = "\n".join(lines)
        if self.verbose:
            print(msg)
        if rep["fetch_needed"]:
            warnings.warn("FETCH DATA: too many trades were skipped for missing costs "
                          f"(thresholds: trades {self.warn_trades:.0%}, notional {self.warn_notional:.0%}, "
                          f"per asset {self.warn_asset:.0%}; over: {rep['assets_over_threshold'] or 'overall'}). "
                          "Fetch quotes or taker-side trades for the ranges listed, then rerun.\n" + msg,
                          stacklevel=3)


def _runs(mask: np.ndarray):
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _longest(mask: np.ndarray) -> int:
    return max((e - s + 1 for s, e in _runs(mask)), default=0)
