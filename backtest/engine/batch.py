"""Batch fast path: run a strategy over many paths at once (vectorized `Strategy.generate_weights_batch`).

Moved here from backtest/simulation/batch.py on 2026-11-21 (SPEC_ENGINE Part D: the old Monte Carlo package was
removed; this file was kept because the AUDIT said "keep as a fast path"). It carries, unchanged, the two pieces
it needs from the old package: `MonteCarloResult` (the per-path result container, from simulation/mc.py) and
`panel_from_returns` (from simulation/base.py). For Monte Carlo nulls use mc_generators.MonteCarloEngine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from backtest.data import DataPanel
from backtest.strategy.base import Strategy


@dataclass
class MonteCarloResult:
    path_returns: dict[str, pd.DataFrame]      # gen_name -> DataFrame[date x path_i]
    path_equity: dict[str, pd.DataFrame]
    initial_capital: float
    n_paths: int
    seed: int
    generator_configs: dict[str, dict]

    def metrics_per_path(self) -> dict[str, list]:
        from backtest.metrics.report import compute_metrics

        out: dict[str, list] = {}
        for name, rets_df in self.path_returns.items():
            eq_df = self.path_equity[name]
            reports = []
            for col in rets_df.columns:
                ret = rets_df[col].dropna()
                eq = eq_df[col].dropna()
                reports.append(compute_metrics(ret, eq))
            out[name] = reports
        return out

    def aggregate_metrics(self) -> dict[str, dict[str, float]]:
        all_reports = self.metrics_per_path()
        keys = [
            "sharpe", "sortino", "calmar", "modified_sharpe", "psr",
            "max_drawdown", "time_under_water", "var_5", "cvar_5",
            "ann_return", "ann_vol", "total_return", "total_pnl",
            "total_costs", "longest_underwater",
            "hit_rate", "turnover", "information_ratio", "beta",
        ]
        out: dict[str, dict[str, float]] = {}
        for name, reports in all_reports.items():
            d: dict[str, float] = {}
            for k in keys:
                arr = np.asarray([getattr(r, k) for r in reports], dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) == 0:
                    d[f"{k}_mean"] = float("nan")
                    d[f"{k}_std"] = float("nan")
                    d[f"{k}_min"] = float("nan")
                    d[f"{k}_max"] = float("nan")
                else:
                    d[f"{k}_mean"] = float(arr.mean())
                    d[f"{k}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                    d[f"{k}_min"] = float(arr.min())
                    d[f"{k}_max"] = float(arr.max())
            out[name] = d
        return out

    def sensitivity_table(
        self,
        metrics: Sequence[str] = ("sharpe", "sortino", "max_drawdown", "psr"),
        quantiles: Sequence[float] = (0.05, 0.50, 0.95),
    ) -> pd.DataFrame:
        all_reports = self.metrics_per_path()
        rows = []
        idx = []
        for name, reports in all_reports.items():
            row: dict[str, float] = {}
            for m in metrics:
                arr = np.asarray([getattr(r, m) for r in reports], dtype=float)
                arr = arr[np.isfinite(arr)]
                if len(arr) == 0:
                    row[f"{m}_mean"] = float("nan")
                    for q in quantiles:
                        row[f"{m}_q{int(round(q * 100)):02d}"] = float("nan")
                else:
                    row[f"{m}_mean"] = float(arr.mean())
                    for q in quantiles:
                        row[f"{m}_q{int(round(q * 100)):02d}"] = float(np.quantile(arr, q))
            rows.append(row)
            idx.append(name)
        return pd.DataFrame(rows, index=pd.Index(idx, name="generator"))

    def summary(
        self,
        metrics: Sequence[str] = ("sharpe", "sortino", "max_drawdown", "psr"),
        quantiles: Sequence[float] = (0.05, 0.50, 0.95),
    ) -> pd.DataFrame:
        """Print per-generator sensitivity table; return the DataFrame."""
        table = self.sensitivity_table(metrics=metrics, quantiles=quantiles)
        gens = list(self.path_returns.keys())
        print(
            f"Monte Carlo summary: {self.n_paths} paths × {len(gens)} generators "
            f"({', '.join(gens)})"
        )
        print(table.round(4).to_string())
        return table

    def plot(self, figsize: tuple = (13, 8)):
        """Multi-panel matplotlib tearsheet: per-generator equity overlays
        (top), Sharpe distribution (middle), max-drawdown distribution (bottom).
        Returns the matplotlib Figure.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot(). "
                "Install with: pip install backtest[viz]"
            ) from e

        gens = list(self.path_returns.keys())
        n_gens = max(len(gens), 1)
        reports = self.metrics_per_path()

        fig = plt.figure(figsize=figsize)
        for i, name in enumerate(gens):
            ax = plt.subplot2grid((3, n_gens), (0, i), fig=fig)
            eq_df = self.path_equity[name]
            for col in eq_df.columns:
                ax.plot(eq_df.index, eq_df[col], color="C0", alpha=0.25, lw=0.7)
            median = eq_df.median(axis=1)
            ax.plot(eq_df.index, median, color="C3", lw=1.5, label="median")
            ax.axhline(self.initial_capital, color="gray", ls="--", lw=0.8)
            ax.set_title(name)
            if i == 0:
                ax.set_ylabel("equity")
            ax.tick_params(axis="x", rotation=30)

        ax_sr = plt.subplot2grid((3, n_gens), (1, 0), colspan=n_gens, fig=fig)
        for name in gens:
            sharpes = np.array(
                [r.sharpe for r in reports[name] if np.isfinite(r.sharpe)]
            )
            if len(sharpes) > 0:
                ax_sr.hist(
                    sharpes, bins=max(5, len(sharpes) // 2),
                    alpha=0.5, label=name,
                )
        ax_sr.axvline(0, color="gray", ls="--", lw=0.8)
        ax_sr.set_xlabel("annualized Sharpe")
        ax_sr.set_ylabel("count")
        ax_sr.set_title("Per-generator Sharpe distribution")
        ax_sr.legend(loc="best", frameon=False)

        ax_dd = plt.subplot2grid((3, n_gens), (2, 0), colspan=n_gens, fig=fig)
        for name in gens:
            dds = np.array(
                [r.max_drawdown for r in reports[name]
                 if np.isfinite(r.max_drawdown)]
            )
            if len(dds) > 0:
                ax_dd.hist(
                    dds, bins=max(5, len(dds) // 2),
                    alpha=0.5, label=name,
                )
        ax_dd.set_xlabel("max drawdown")
        ax_dd.set_ylabel("count")
        ax_dd.set_title("Per-generator max drawdown distribution")
        ax_dd.legend(loc="best", frameon=False)

        fig.tight_layout()
        return fig


def panel_from_returns(
    returns: np.ndarray,
    assets: Sequence[str],
    dates: pd.DatetimeIndex,
    init_price: float = 100.0,
) -> DataPanel:
    """Materialize one path of simple returns into a DataPanel.

    returns shape: (n_steps, n_assets). Prices seed at init_price and cumprod.
    """
    if returns.ndim != 2:
        raise ValueError(
            f"returns must be 2-D (n_steps, n_assets), got {returns.shape}"
        )
    if returns.shape[0] != len(dates):
        raise ValueError(
            f"returns has {returns.shape[0]} steps, dates has {len(dates)}"
        )
    if returns.shape[1] != len(assets):
        raise ValueError(
            f"returns has {returns.shape[1]} assets, assets has {len(assets)}"
        )
    prices = init_price * np.cumprod(1.0 + returns, axis=0)
    df = pd.DataFrame(prices, index=pd.DatetimeIndex(dates), columns=list(assets))
    # check_outliers=False: synthetic data shouldn't trigger real-data warnings.
    return DataPanel(df, check_outliers=False)


class BatchDataView:
    """Read-only batch snapshot at bar t.

    Mirrors DataView.prices but as ndarray (N, T_so_far, K) instead of
    DataFrame. Strategies that opt into batch mode read from this in their
    generate_weights_batch(view, t) method.
    """

    __slots__ = ("_all_prices", "t", "assets")

    def __init__(self, all_prices: np.ndarray, t: int, assets: Sequence[str]):
        self._all_prices = all_prices
        self.t = int(t)
        self.assets = list(assets)

    @property
    def prices(self) -> np.ndarray:
        return self._all_prices[:, : self.t + 1, :]


@dataclass
class BatchResult:
    path_returns: np.ndarray            # (N, T - warmup_bars)
    path_equity: np.ndarray             # (N, T - warmup_bars)
    weights: np.ndarray                 # (N, T - warmup_bars, K)
    dates: pd.DatetimeIndex             # length T - warmup_bars
    initial_capital: float
    n_paths: int

    def to_monte_carlo_result(
        self,
        gen_name: str = "batch",
        seed: int = 0,
        generator_configs: Optional[dict] = None,
    ) -> MonteCarloResult:
        """Repackage as MonteCarloResult for downstream sensitivity_table etc."""
        cols = [f"path_{i}" for i in range(self.n_paths)]
        rets_df = pd.DataFrame(self.path_returns.T, index=self.dates, columns=cols)
        eq_df = pd.DataFrame(self.path_equity.T, index=self.dates, columns=cols)
        cfgs = generator_configs if generator_configs is not None else {gen_name: {}}
        return MonteCarloResult(
            path_returns={gen_name: rets_df},
            path_equity={gen_name: eq_df},
            initial_capital=self.initial_capital,
            n_paths=self.n_paths,
            seed=seed,
            generator_configs=cfgs,
        )

    def summary(self) -> dict:
        """Print per-path aggregate stats; return aggregate metrics dict."""
        from backtest.metrics import compute_metrics

        reports = []
        for p in range(self.n_paths):
            r = pd.Series(self.path_returns[p], index=self.dates).dropna()
            e = pd.Series(self.path_equity[p], index=self.dates).dropna()
            reports.append(compute_metrics(r, e))

        keys = ["sharpe", "sortino", "calmar", "max_drawdown", "psr"]
        agg: dict = {}
        for k in keys:
            arr = np.array(
                [getattr(r, k) for r in reports if np.isfinite(getattr(r, k))]
            )
            if len(arr) > 0:
                agg[f"{k}_mean"] = float(arr.mean())
                agg[f"{k}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                agg[f"{k}_min"] = float(arr.min())
                agg[f"{k}_max"] = float(arr.max())
            else:
                for s in ("mean", "std", "min", "max"):
                    agg[f"{k}_{s}"] = float("nan")

        print(f"BatchResult: {self.n_paths} paths × {len(self.dates)} bars")
        for k in keys:
            print(
                f"  {k:<14s} mean={agg[f'{k}_mean']:+.4f}  "
                f"std={agg[f'{k}_std']:.4f}  "
                f"min={agg[f'{k}_min']:+.4f}  max={agg[f'{k}_max']:+.4f}"
            )
        return agg

    def plot(self, figsize: tuple = (13, 4.5)):
        """1×2 dashboard: per-path equity overlay + per-path Sharpe distribution.
        Returns the matplotlib Figure.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "matplotlib is required for plot(). "
                "Install with: pip install backtest[viz]"
            ) from e
        from backtest.metrics import compute_metrics

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        for p in range(self.n_paths):
            axes[0].plot(
                self.dates, self.path_equity[p],
                color="C0", alpha=0.35, lw=0.9,
            )
        axes[0].axhline(self.initial_capital, color="gray", ls="--", lw=0.8)
        axes[0].set_title(f"Per-path equity ({self.n_paths} paths)")
        axes[0].set_ylabel("equity")

        sharpes = []
        for p in range(self.n_paths):
            r = pd.Series(self.path_returns[p], index=self.dates).dropna()
            e = pd.Series(self.path_equity[p], index=self.dates).dropna()
            rep = compute_metrics(r, e)
            if np.isfinite(rep.sharpe):
                sharpes.append(rep.sharpe)
        sharpes = np.array(sharpes)
        if len(sharpes) > 0:
            axes[1].hist(
                sharpes, bins=max(5, len(sharpes) // 2),
                color="C0", alpha=0.7, edgecolor="white",
            )
            axes[1].axvline(
                sharpes.mean(), color="C3", lw=2.0,
                label=f"mean = {sharpes.mean():.2f}",
            )
        axes[1].axvline(0, color="gray", ls="--", lw=0.8)
        axes[1].set_xlabel("annualized Sharpe")
        axes[1].set_ylabel("count")
        axes[1].set_title("Per-path Sharpe distribution")
        axes[1].legend(loc="best", frameon=False, fontsize=8)

        fig.tight_layout()
        return fig


def run_batch(
    strategy: Strategy,
    paths: np.ndarray,
    assets: Sequence[str],
    dates: pd.DatetimeIndex,
    warmup_bars: int = 0,
    initial_capital: float = 1_000_000.0,
    init_price: float = 100.0,
) -> BatchResult:
    """Vectorized backtest of a batch-capable strategy across N paths.

    Strategy must define generate_weights_batch(view, t) -> ndarray (N, K).
    Constraints in exchange for speed: no costs, no liquidity caps,
    no risk overlay, all assets always eligible. paths is (N, T, K) of
    simple returns; output is sliced to [warmup_bars:] for parity with
    MonteCarloEngine.
    """
    if not hasattr(strategy, "generate_weights_batch"):
        raise TypeError(
            f"{type(strategy).__name__} does not implement generate_weights_batch; "
            "batch mode requires the strategy to opt in."
        )
    if paths.ndim != 3:
        raise ValueError(f"paths must be 3-D (N, T, K), got {paths.shape}")
    N, T, K = paths.shape
    if T != len(dates):
        raise ValueError(f"paths has {T} steps, dates has {len(dates)}")
    if K != len(assets):
        raise ValueError(f"paths has {K} assets, assets has {len(assets)}")
    if warmup_bars < 0 or warmup_bars >= T:
        raise ValueError(f"warmup_bars must be in [0, {T})")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")

    dates = pd.DatetimeIndex(dates)
    prices = init_price * np.cumprod(1.0 + paths, axis=1)  # (N, T, K)

    # Use post-warmup dates for rebalance bar selection so the first post-warmup
    # bar IS a rebalance — matches MonteCarloEngine's behavior under start=.
    post_warmup_dates = dates[warmup_bars:]
    rebal = pd.DatetimeIndex(strategy.rebalance_dates(post_warmup_dates))
    rebalance_mask = dates.isin(rebal)

    positions = np.zeros((N, K), dtype=np.float64)
    cash = np.full(N, float(initial_capital), dtype=np.float64)
    eq = np.empty((N, T), dtype=np.float64)
    rets = np.zeros((N, T), dtype=np.float64)
    weights_hist = np.zeros((N, T, K), dtype=np.float64)

    for t in range(T):
        if t > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = prices[:, t, :] / prices[:, t - 1, :]
            ratios = np.where(np.isfinite(ratios), ratios, 1.0)
            positions = positions * ratios

        equity = positions.sum(axis=1) + cash
        eq[:, t] = equity

        if t > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                rets[:, t] = (eq[:, t] - eq[:, t - 1]) / np.where(
                    eq[:, t - 1] != 0, eq[:, t - 1], 1.0
                )

        if t < warmup_bars:
            continue

        if rebalance_mask[t]:
            view = BatchDataView(prices, t, assets)
            target_w = strategy.generate_weights_batch(view, dates[t])
            target_w = np.asarray(target_w, dtype=np.float64)
            if target_w.shape != (N, K):
                raise ValueError(
                    f"generate_weights_batch returned shape {target_w.shape}, "
                    f"expected ({N}, {K})"
                )
            target_dollars = target_w * equity[:, None]
            trades = target_dollars - positions
            positions = target_dollars
            cash = cash - trades.sum(axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            weights_hist[:, t, :] = positions / np.where(
                equity[:, None] != 0, equity[:, None], 1.0
            )

    # Match per-path Engine convention: returns[0] is NaN on the entry bar
    # (no prior bar in the post-warmup frame to diff against).
    path_rets = rets[:, warmup_bars:].copy()
    path_rets[:, 0] = np.nan

    return BatchResult(
        path_returns=path_rets,
        path_equity=eq[:, warmup_bars:],
        weights=weights_hist[:, warmup_bars:, :],
        dates=pd.DatetimeIndex(dates[warmup_bars:]),
        initial_capital=float(initial_capital),
        n_paths=N,
    )
