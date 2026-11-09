"""ScoreEngine (D19, D20, D22, D23, D26, D27): per-date rank scores of a Signal against the answer. No price-side field exists."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from . import metrics as M
from ._rank import avg_rank, row_corr, row_demean_groups, row_partial_pwl
from .guard import GuardError
from .panel import PanelError, SignalPanel
from .signal import Signal, SignalError
from .signal_hygiene import shuffle_within_dates
from .splitters import BlockSplit, CombinatorialPurgedCV, Splitter, WalkForward

EXTRA_PIECES = 10  # D60: fixed, never tuned


class EngineError(ValueError):
    pass


class ScoreResult:
    """Per-date table, sign-applied scores, metadata. Deliberately has no equity, returns, weights, positions, trades or costs."""

    def __init__(self, per_date, scores, metadata, tripwire, nw_lag, step, seed):
        self.per_date, self.scores, self.metadata, self.tripwire = per_date, scores, metadata, tripwire
        self._lag, self._step, self._seed = nw_lag, step, seed
        self.no_prices_line = M.NO_PRICES_LINE

    def card(self, block: str, clean: bool = False) -> dict:
        return M.card(self.per_date[self.per_date["block"] == block], self._lag, self._step, self._seed, clean)

    def block_table(self, clean: bool = False) -> pd.DataFrame:
        return pd.DataFrame({b: self.card(b, clean) for b in self.per_date["block"].unique()}).T

    def ic_series(self, block: str | None = None) -> pd.Series:
        d = self.per_date if block is None else self.per_date[self.per_date["block"] == block]
        return d["ic"]

    def report_text(self) -> str:
        lines = [self.no_prices_line, M.ECONOMICS_LINE, M.PERSISTENCE_NOTE]
        for b in self.per_date["block"].unique():
            c = self.card(b)
            lines.append(f"{b}: mean score {c['mean_score']:+.4f} (t {c['t']:.2f}, effective sample {c['n_eff']:.1f} of {c['n_scored_dates']} dates); "
                         f"extra over baseline {c['extra_mean']:+.4f} (t {c['extra_t']:.2f}, effective sample {c['extra_n_eff']:.1f}); "
                         f"bar for |t| at 5 percent {c['t_bar']:.2f}, p fixed-b {c['p_fixed_b']:.3f}, p sign-flip {c['p_signflip']:.3f} (score); "
                         f"extra: bar {c['extra_t_bar']:.2f}, p fixed-b {c['extra_p_fixed_b']:.3f}, p sign-flip {c['extra_p_signflip']:.3f}; "
                         f"hit rate {c['hit_rate']:.2f}; rank autocorr {c['rank_autocorr']:.3f}")
            if self.metadata.get("quality_declared"):
                k = self.card(b, clean=True)
                lines.append(f"{b} without flagged cells: mean score {k['mean_score']:+.4f} (t {k['t']:.2f}, effective sample {k['n_eff']:.1f})")
            tw = self.tripwire[b]
            lines.append(f"{b} tripwire: shuffled z {tw['shuffle_z']:+.2f}, real |mean| {abs(tw['real_mean']):.4f} -> {'FLAGGED' if tw['flagged'] else 'quiet'}")
        return "\n".join(lines)


class FoldResult:
    def __init__(self, splitter_id, spec_sha256, splits_sha256, fold_tables, path_tables, n_splits, n_paths, nw_lag, step, guard_log_hash, seed):
        self.splitter, self.spec_sha256, self.splits_sha256 = splitter_id, spec_sha256, splits_sha256
        self.fold_tables, self.path_tables = fold_tables, path_tables
        self.n_splits, self.n_paths = n_splits, n_paths
        self.guard_log_hash, self._lag, self._step, self._seed = guard_log_hash, nw_lag, step, seed
        self.no_prices_line = M.NO_PRICES_LINE
        self.path_scores = pd.DataFrame({j: t["ic"] for j, t in enumerate(path_tables)})

    def path_cards(self) -> pd.DataFrame:
        return pd.DataFrame([M.card(t, self._lag, self._step, self._seed) for t in self.path_tables])

    def aggregate(self) -> pd.DataFrame:
        c = self.path_cards()[["mean_score", "t", "hit_rate", "extra_mean", "spread", "rank_autocorr", "n_eff"]]
        return c.agg(["mean", "std", "min", "max"]).T


class ScoreEngine:
    def __init__(self, panel: SignalPanel, signal: Signal, *, nw_lag: int, step: int, seed: int, tripwire_z: float, ic_cap: float,
                 neutralise_against, min_stocks: int, min_baseline_share: float):
        if not isinstance(signal, Signal):
            raise EngineError("signal must be a Signal (sign and min_history are required on it)")
        if neutralise_against not in (None, "group"):
            raise EngineError("neutralise_against must be None or 'group' here (regression neutralising lives in pipeline.neutralise)")
        if neutralise_against == "group" and panel.group_array() is None:
            raise EngineError("neutralise_against='group' needs a group frame on the panel")
        if not panel.guard.sealed_names():
            raise EngineError("the SPLITS file declares no sealed block")
        for k, v in dict(nw_lag=nw_lag, step=step, min_stocks=min_stocks).items():
            if not isinstance(v, (int, np.integer)) or v < (0 if k == "nw_lag" else 1):
                raise EngineError(f"{k} must be an integer in range")
        if tripwire_z <= 0 or ic_cap <= 0 or not (0 <= min_baseline_share <= 1):
            raise EngineError("tripwire_z and ic_cap must be positive, min_baseline_share in [0, 1]")
        missing = [n for n in signal.required_data() if n not in panel.signal_names and n not in ("baseline", "group")]
        if missing:
            raise EngineError(f"signal needs data not on the panel: {missing}")
        self.panel, self.signal = panel, signal
        self.nw_lag, self.step, self.seed = int(nw_lag), int(step), int(seed)
        self.tripwire_z, self.ic_cap = float(tripwire_z), float(ic_cap)
        self.neutralise, self.min_stocks, self.min_baseline_share = neutralise_against, int(min_stocks), float(min_baseline_share)

    # ------------------------------------------------------------------ arrays
    def _ranks(self, which: str) -> np.ndarray | None:
        cache = self.panel.__dict__.setdefault("_rank_cache", {})
        if which not in cache:
            a = self.panel.answer_for_scoring() if which == "a" else self.panel.baseline_array()
            cache[which] = None if a is None else avg_rank(a)
        return cache[which]

    def stats(self, S: np.ndarray, ix: np.ndarray, with_extra: bool = True) -> pd.DataFrame:
        """Per-date statistics for score array S (rows = panel rows ix). S is already sign-applied."""
        p = self.panel
        A = p.answer_for_scoring()[ix]
        Ra = self._ranks("a")[ix]
        Rb = self._ranks("b")
        Rb = None if Rb is None else Rb[ix]
        pos = p.pos_of[ix]
        S = S.copy()
        S[pos < self.signal.min_history] = np.nan
        Rs = avg_rank(S)
        pres = ~np.isnan(Rs)
        Rn = Rs
        if self.neutralise == "group":
            G = p.group_array()[ix]
            if (pres & (G < 0)).any():
                raise PanelError("a scored stock has no group label; exclude it explicitly with the quality mask (D47)")
            Rn = row_demean_groups(Rs, G, pres)
        Mu = pres & ~np.isnan(Ra)
        n_used = Mu.sum(1)
        ic = row_corr(Rn, Ra, Mu)
        ic[n_used < self.min_stocks] = np.nan
        out = dict(pos=pos, n_scored=pres.sum(1), n_used=n_used, ic=ic)
        q = p.quality[ix] if p.quality is not None else None
        extra = np.full(len(ix), np.nan)
        base_ic = np.full(len(ix), np.nan)
        if with_extra and Rb is not None:
            Mb = Mu & ~np.isnan(Rb)
            share = Mb.sum(1) / np.maximum(pres.sum(1), 1)
            extra = row_partial_pwl(Rn, Ra, Rb, Mb, EXTRA_PIECES)
            extra[(share < self.min_baseline_share) | (Mb.sum(1) < self.min_stocks)] = np.nan
            base_ic = row_corr(Rb, Ra, Mb)
        out.update(extra=extra, base_ic=base_ic)
        npres = np.maximum(pres.sum(1), 1)[:, None]
        pct = (Rs - 0.5) / npres
        top, bot = Mu & (pct >= 2 / 3), Mu & (pct < 1 / 3)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["spread"] = np.where(top.any(1) & bot.any(1), np.where(top, A, 0).sum(1) / top.sum(1) - np.where(bot, A, 0).sum(1) / bot.sum(1), np.nan)
        out["rank_ac"] = M.rank_autocorr(np.where(pres, Rs, np.nan), pos, 1, self.step)
        if q is not None:
            Mc = Mu & ~q
            ic_c = row_corr(Rn, Ra, Mc)
            ic_c[Mc.sum(1) < self.min_stocks] = np.nan
            ex_c = np.full(len(ix), np.nan)
            if with_extra and Rb is not None:
                Mbc = Mc & ~np.isnan(Rb)
                ex_c = row_partial_pwl(Rn, Ra, Rb, Mbc, EXTRA_PIECES)
                ex_c[Mbc.sum(1) < self.min_stocks] = np.nan
            out.update(ic_clean=ic_c, extra_clean=ex_c)
        else:
            out.update(ic_clean=ic, extra_clean=extra)
        reason = np.where(pos < self.signal.min_history, "below min_history",
                          np.where(n_used < self.min_stocks, "too few stocks", np.where(np.isnan(ic), "constant or all tied", "")))
        out["reason"] = reason
        return pd.DataFrame(out, index=p.dates[ix])

    def _tripwire(self, S, ix, ic_real, k) -> dict:
        rng = np.random.default_rng(self.seed + k)
        sh = self.stats(shuffle_within_dates(S, rng), ix, with_extra=False)["ic"].dropna().to_numpy()
        z = float(sh.mean() / (sh.std(ddof=1) / np.sqrt(len(sh)))) if len(sh) > 2 and sh.std() > 0 else float("nan")
        real = float(np.nanmean(ic_real)) if np.isfinite(ic_real).any() else float("nan")
        flagged = bool(not np.isfinite(z) or abs(z) > self.tripwire_z or abs(real) > self.ic_cap)
        return dict(shuffle_mean=float(sh.mean()) if len(sh) else np.nan, shuffle_z=z, real_mean=real, flagged=flagged,
                    note=f"flag if |shuffled z| > {self.tripwire_z} or |real mean| > {self.ic_cap}")

    # ------------------------------------------------------------------ runs
    def _block_dates(self, name: str, unlock=None) -> pd.DatetimeIndex:
        g = self.panel.guard
        if name not in g.by_name:
            raise EngineError(f"block {name!r} is not in the declared SPLITS")
        if g.by_name[name].sealed:
            g.check("score", [g.by_name[name].lo], spec_sha256=self.signal.spec_sha256(), unlock=unlock)
            raise EngineError(f"block {name!r} is sealed; the panel holds no sealed dates and this tool never scores them")
        d = g.dates_of(name, self.panel.dates)
        if len(d) == 0:
            raise EngineError(f"block {name!r} has no panel dates")
        g.check("score", d, spec_sha256=self.signal.spec_sha256())
        return d[:: self.step]

    def _scores(self, signal: Signal, dates: pd.DatetimeIndex) -> np.ndarray:
        raw = signal.generate_scores_batch(self.panel, dates)
        if not raw.index.equals(pd.DatetimeIndex(dates)) or not raw.columns.equals(self.panel.assets):
            raise SignalError("generate_scores_batch returned the wrong index or columns")
        return raw.to_numpy(dtype=float) * signal.sign

    def run(self, blocks: list[str], unlock=None) -> ScoreResult:
        if not blocks or len(set(blocks)) != len(blocks):
            raise EngineError("blocks must be a non-empty list of distinct named blocks (D20)")
        tables, score_frames, tw = [], [], {}
        for k, b in enumerate(blocks):
            d = self._block_dates(b, unlock)
            ix = self.panel.date_index(d)
            S = self._scores(self.signal, d)
            t = self.stats(S, ix)
            t.insert(0, "block", b)
            tables.append(t)
            score_frames.append(pd.DataFrame(S, index=d, columns=self.panel.assets))
            tw[b] = self._tripwire(S, ix, t["ic"].to_numpy(), k)
        per = pd.concat(tables)
        meta = dict(start=str(per.index[0].date()), end=str(per.index[-1].date()), n_dates=len(per), n_scored_dates=int(per["ic"].notna().sum()),
                    fit_windows=[], spec_sha256=self.signal.spec_sha256(), splits_sha256=self.panel.guard.splits_sha256,
                    guard_log_hash=self.panel.guard.log_hash(), blocks=list(blocks), sealed=self.panel.guard.sealed_names(),
                    quality_declared=self.panel.quality is not None, horizon=self.panel.horizon, answer_start_offset=self.panel.offset,
                    freq=self.panel.freq, nw_lag=self.nw_lag, step=self.step, neutralise_against=self.neutralise,
                    no_prices_line=M.NO_PRICES_LINE, economics=M.ECONOMICS_LINE,
                    share_dates_scored=float(per["ic"].notna().mean()), share_stocks_scored=float((per["n_used"] / len(self.panel.assets)).mean()))
        return ScoreResult(per, pd.concat(score_frames), meta, tw, self.nw_lag, self.step, self.seed)

    def run_folds(self, splitter: Splitter) -> FoldResult:
        """Fit mode: a fresh copy of the signal per fold, fitted on a view that shows only training dates and resolved answers."""
        if isinstance(splitter, BlockSplit):
            raise EngineError("BlockSplit has no fit; use run(blocks=...) for plain scoring")
        sha = self.signal.spec_sha256()
        fold_tables = []
        for f in splitter.folds:
            sig = copy.deepcopy(self.signal)
            ref = getattr(splitter, "refit_every", None)
            chunks = [f.test] if not ref else [f.test[i:i + ref] for i in range(0, len(f.test), ref)]
            parts = []
            for c in chunks:
                train = f.train if not ref else self.panel.dates[self.panel._gpos[self.panel.dates].to_numpy() <= self.panel._gpos[c[0]] - splitter.purge]
                if ref and len(train) == 0:
                    raise EngineError("refit has no training dates")
                sig.fit(self.panel.fit_view(train, spec_sha256=sha))
                self.panel.guard.check("score", c, spec_sha256=sha, multi=True)
                ix = self.panel.date_index(c)
                parts.append(self.stats(self._scores(sig, c), ix))
            t = pd.concat(parts)
            t.insert(0, "block", f.label)
            fold_tables.append(t)
        if isinstance(splitter, CombinatorialPurgedCV):
            gdates = splitter.groups
            paths = []
            for pm in splitter.paths():
                rows = [fold_tables[pm[g]].loc[fold_tables[pm[g]].index.isin(gdates[g])] for g in range(splitter.n_groups)]
                paths.append(pd.concat(rows).sort_index())
            n_splits, n_paths = splitter.n_splits, splitter.n_paths
        elif isinstance(splitter, WalkForward):
            paths = [pd.concat(fold_tables).sort_index()]
            n_splits, n_paths = len(fold_tables), 1
        else:
            raise EngineError("unknown splitter")
        return FoldResult(splitter.identity(), sha, self.panel.guard.splits_sha256, fold_tables, paths, n_splits, n_paths,
                          self.nw_lag, self.step, self.panel.guard.log_hash(), self.seed)
