"""MonteCarloEngine: run a strategy's statistic over generated paths, with the frozen generator selection
(selection/SPEC.md S1-S8, S16-S19, S22, S24). Strategy-agnostic: it takes returns, positions or scores and a
statistic; it knows nothing about any one idea.

Moved here from the backtest-routine's lib/montecarlo.py (SPEC_ENGINE E4, 2026-11-21) so any caller uses one copy.

    mce = MonteCarloEngine.from_frozen(spec_dir, sha256, workers=4)      # the frozen selection, sha-checked
    r, dates = MonteCarloEngine.train_returns(mid, live)                 # rows the nulls redraw
    out = mce.price_nulls(r, {"book": weights}, block="3M", fit_only="6M", k_cum=K, bars_per_year=bpy)
    out["realism"] = mce.realism(r, draws=50, block_length=24, stretches=8)
    body = mce.save("results.json", out)                                  # what a gate reads
    md = mce.report_md(body)                                              # the report section, generated

Statistics (S3): price paths - the book's gross return per bar, mid to mid (positions held into a bar times that bar's
simple return), per block and per book; panels - the mean per-date rank correlation of a signal with the answer per
block. Costs are excluded: the null tests the signal, not the venue. Nulls (S4): (a) fixed signal, always: the real
positions stay, the returns are redrawn; (b) recomputed signal, only when the caller shows the signal reads the price
alone (`reads_prices_only`): the signal function runs on each generated path. Each null is reported on its own: no
combined p-value, no headline, no verdict words (S5).

Tail realism (SPEC_ENGINE E3): for each selected null, fitted on all the rows given, `draws` generated series of the
length of one real stretch are compared with the real stretches on the tail shape xi of block maxima (primary; mc_standard's tail_index
fit) and excess kurtosis (shown only) through mc_standard.realism.check_realism. The shape, not the tail index, is
compared: a normal-like tail has xi <= 0 and no finite index, so indexes cannot be compared there. The limits are the
real data's own range across `stretches` equal stretches: a generated median outside that range is reported as
"tails not matched", never hidden and never a stop.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import os

import numpy as np
import pandas as pd

__all__ = ["MonteCarloEngine", "MC_REPORT_HEADING", "book_gross_stat", "rank_ic_stat", "recomputed_stat"]

MC_REPORT_HEADING = "## Monte Carlo nulls"
REALISM_TEXT = ("tail realism: each null's generated series, one stretch long, against the real data's stretches: the "
                "tail shape xi of block maxima (decides; 0 = normal-like tails, about 1/3 for t(3); tail index = 1/xi "
                "when xi > 0) and excess kurtosis (shown only); limits = the real data's own range of xi across its "
                "equal stretches (with 8 stretches, a null whose tails truly match falls outside with probability "
                "2 x 0.5^8, about 0.8%)")


def _sel():
    return importlib.import_module("mc_generators.selection")


def _iso(index):
    return [pd.Timestamp(t).isoformat() for t in index]


# ------------------------------------------------------------------------------------------ statistics (picklable)
def book_gross_stat(generated, block, *, weights):
    """Mean gross return per bar of the held positions: sum_i w_i (exp(r_i) - 1). `weights[block.name]` is the
    (rows, instruments) array of positions held into each row of the block."""
    return float(np.mean(np.sum(weights[block.name] * np.expm1(generated), axis=1)))


def _row_rank_corr(a, b):
    ra = np.argsort(np.argsort(a, axis=1), axis=1).astype(float)
    rb = np.argsort(np.argsort(b, axis=1), axis=1).astype(float)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / den, np.nan)


def rank_ic_stat(generated, block, *, signal):
    """Mean per-date rank correlation of the frozen signal with the (generated) answer over the block's dates."""
    c = _row_rank_corr(signal[block.name], generated)
    return float(np.nanmean(c)) if np.isfinite(c).any() else 0.0


_SIGNAL_CACHE = {}


def _load_fn(path, function):
    key = (path, function)
    if key not in _SIGNAL_CACHE:
        sp = importlib.util.spec_from_file_location(f"frozen_signal_mc_{abs(hash(key))}", path)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        _SIGNAL_CACHE[key] = getattr(mod, function)
    return _SIGNAL_CACHE[key]


def recomputed_stat(generated, block, *, signal_file, function, price_key, history, columns, last_price, index):
    """Null (b): the frozen signal run on the real prices up to the block plus a generated path for the block, then
    the gross per bar of its target weights held into each bar. `history` is the real prices before the block; the
    signal is handed {price_key: prices}."""
    fn = _load_fn(signal_file, function)
    path = last_price[block.name] * np.exp(np.cumsum(generated, axis=0))
    gen = pd.DataFrame(path, index=pd.DatetimeIndex(index[block.name]), columns=columns)
    px = pd.concat([history[block.name], gen])
    w = fn({price_key: px}).reindex(px.index).reindex(columns=columns).fillna(0.0).to_numpy()
    k = len(history[block.name])
    held = w[k - 1:k - 1 + generated.shape[0]]
    return float(np.mean(np.sum(held * np.expm1(generated), axis=1)))


def _fmt(v, nd=4):
    return "-" if v is None else (f"{v:.{nd}g}" if isinstance(v, float) else str(v))


class MonteCarloEngine:
    """A frozen generator selection, run walk forward on any strategy's statistic (see the module docstring)."""

    def __init__(self, selection: dict, *, sha256: str | None = None, workers: int = 1):
        self.selection = selection
        self.sha256 = sha256
        self.workers = int(workers)

    # ---------------------------------------------------------------------------------------- loading
    @classmethod
    def from_frozen(cls, spec_dir, sha256, *, workers=1):
        """The selection frozen by `mc_generators.selection.freeze`, refused if its sha256 changed (edge case 2)."""
        if not sha256:
            raise AssertionError("no frozen sha256 for the Monte Carlo selection - freeze it first (rule S)")
        return cls(_sel().load_frozen(spec_dir, sha256), sha256=sha256, workers=workers)

    # ---------------------------------------------------------------------------------------- the rows nulls redraw
    @staticmethod
    def train_returns(prices, live=None):
        """Log returns on the bars every instrument can be priced at (and, with `live`, is live). Rows with any
        missing price are cut, never filled; a return spans the gap to the previous kept bar. -> (DataFrame, iso)."""
        px = prices.copy()
        if live is not None:
            px = px.where(live.reindex_like(px).fillna(False).astype(bool))
        px = px.dropna(how="any")
        r = np.log(px / px.shift(1)).iloc[1:]
        return r, _iso(r.index)

    @staticmethod
    def answer_panel(answer, signal):
        """Panels: the assets with an answer and a signal on every date (the panel nulls need a full panel), as
        (answer DataFrame, signal DataFrame, iso dates, note)."""
        a, s = answer.astype(float), signal.reindex_like(answer).astype(float)
        keep = a.notna().all() & s.notna().all()
        note = f"{int(keep.sum())} of {a.shape[1]} assets have an answer and a signal on every date; the nulls use these"
        return a.loc[:, keep], s.loc[:, keep], _iso(a.index), note

    @staticmethod
    def weights_into_rows(weights, rows_index):
        """The position held INTO each return row: the weights at the previous kept row (what earns that row's return)."""
        w = weights.astype(float).fillna(0.0)
        held = w.reindex(rows_index.union(w.index)).ffill().fillna(0.0)
        prev = pd.Series(rows_index[:-1], index=rows_index[1:])
        out = pd.DataFrame(0.0, index=rows_index, columns=w.columns)
        out.loc[prev.index] = held.loc[prev.values].to_numpy()
        first = held.index[held.index < rows_index[0]]
        if len(first):
            out.iloc[0] = held.loc[first[-1]].to_numpy()
        return out

    @staticmethod
    def reads_prices_only(fn, data, real_weights, price_key):
        """Null (b) runs only when the signal needs nothing but the prices: it must run on {price_key} alone and give
        its real output. Returns (bool, reason)."""
        try:
            w = fn({price_key: data[price_key]})
        except Exception as exc:  # noqa: BLE001 - any failure means it reads more than the prices
            return False, f"the signal reads more than {price_key} ({type(exc).__name__}: {exc}); null (b) not run"
        a = w.reindex_like(real_weights).fillna(0.0).to_numpy()
        b = real_weights.fillna(0.0).to_numpy()
        if a.shape != b.shape or not np.allclose(a, b, atol=1e-12):
            return False, "the signal's output changes without its other inputs; null (b) not run"
        return True, f"the signal reads {price_key} alone; null (b) runs"

    # ---------------------------------------------------------------------------------------- nulls
    def _blocks(self, dates, block, fit_only, start=None):
        for k, v in (("block", block), ("fit_only", fit_only)):
            if not v:
                raise AssertionError(f"montecarlo {k} missing - state it (no default, S8)")
        return _sel().make_blocks(dates, block=block, fit_only=fit_only, start=start)

    def _recheck(self, x, dates, blocks):
        if self.selection["nulls"]:   # flag features TRAIN did not have (a flag only; the selection stays frozen)
            return {"feature_recheck": _sel().feature_recheck(self.selection, x, dates, blocks, sealed_dates=[],
                                                              workers=self.workers)}
        return {}

    def _nulls(self, x, dates, blocks, stat, k_cum, bars_per_year):
        observed = {b.name: stat(x[b.start:b.end], b) for b in blocks}
        return _sel().walk_forward_nulls(self.selection, x, dates, blocks, observed=observed, statistic=stat,
                                         bars_per_year=bars_per_year, sealed_dates=[], k_cum=k_cum,
                                         workers=self.workers)

    def price_nulls(self, returns, books, *, block, fit_only, k_cum, bars_per_year, recompute=None):
        """Every frozen null on every block for each book. `books` = {label: weights DataFrame (fractions of equity
        at each bar)}. `recompute` = {"signal_file", "function", "prices", "price_key"} also runs null (b).
        Returns {"blocks": [...], "designs": {label: walk_forward_nulls output}, "feature_recheck": ...}."""
        dates = _iso(returns.index)
        blocks = self._blocks(dates, block, fit_only)
        x = returns.to_numpy()
        out = {"blocks": [{"name": b.name, "rows": b.end - b.start} for b in blocks], "designs": {},
               **self._recheck(x, dates, blocks)}
        for label, W in books.items():
            held = self.weights_into_rows(W.reindex(columns=returns.columns), returns.index).to_numpy()
            stat = functools.partial(book_gross_stat, weights={b.name: held[b.start:b.end] for b in blocks})
            out["designs"][f"fixed_signal/{label}"] = self._nulls(x, dates, blocks, stat, k_cum, bars_per_year)
        if recompute:
            px = recompute["prices"].reindex(columns=returns.columns)
            hist = {b.name: px.loc[:returns.index[b.start - 1]] if b.start > 0 else px.iloc[:0] for b in blocks}
            last = {b.name: hist[b.name].iloc[-1].to_numpy() if len(hist[b.name]) else px.iloc[0].to_numpy()
                    for b in blocks}
            idx = {b.name: list(returns.index[b.start:b.end]) for b in blocks}
            stat = functools.partial(recomputed_stat, signal_file=recompute["signal_file"],
                                     function=recompute["function"], price_key=recompute["price_key"], history=hist,
                                     columns=list(returns.columns), last_price=last, index=idx)
            out["designs"]["recomputed_signal"] = self._nulls(x, dates, blocks, stat, k_cum, bars_per_year)
        return out

    def score_nulls(self, answer, signals, block_ranges, *, k_cum, bars_per_year):
        """Panel nulls on the answer panel (S2), one design per signal, one block per named range
        (`block_ranges` = {name: (from, to_exclusive)}). The panel is the assets with an answer and every signal on
        every date. A first block with no data before it gets its S16 reason."""
        from mc_generators.selection.walk_forward import Block
        keep = answer.notna().all()
        for s in signals.values():
            keep &= s.reindex_like(answer).notna().all()
        a = answer.loc[:, keep].astype(float)
        idx, dates = a.index, _iso(a.index)
        note = (f"{int(keep.sum())} of {answer.shape[1]} assets have an answer and every signal on every date; "
                "the nulls use these")
        blocks = []
        for name, (lo, hi) in block_ranges.items():
            rows = np.flatnonzero((idx >= pd.Timestamp(lo)) & (idx < pd.Timestamp(hi)))
            if rows.size:
                blocks.append(Block(name, int(rows[0]), int(rows[-1]) + 1))
        x = a.to_numpy()
        out = {"blocks": [{"name": b.name, "rows": b.end - b.start} for b in blocks], "panel_note": note,
               "designs": {}, **self._recheck(x, dates, blocks)}
        for label, s in signals.items():
            sv = s.reindex_like(answer).loc[:, keep].to_numpy(float)
            stat = functools.partial(rank_ic_stat, signal={b.name: sv[b.start:b.end] for b in blocks})
            out["designs"][f"fixed_signal/{label}"] = self._nulls(x, dates, blocks, stat, k_cum, bars_per_year)
        return out

    # ---------------------------------------------------------------------------------------- tail realism (E3)
    def realism(self, returns, *, draws, block_length, stretches, master_seed=None, max_columns=10):
        """Per selected null: fitted (equal weights) on all rows of `returns`, `draws` generated series of the same length, each
        column checked against the real column (tail shape xi decides, kurtosis shown). Never raises on a mismatch:
        the result says "tails matched" / "tails not matched" / why it could not be checked."""
        from mc_standard.failures import CheckFailure
        from mc_standard.realism import RealismStat, check_realism, kurtosis_stat, stretch_wobble, tail_index
        from mc_standard.rng import stream
        from mc_generators.selection.select import null_variants
        from mc_generators.base import FitRefused
        from mc_generators.selection.walk_forward import make_spec
        x = np.asarray(returns, dtype=float)
        x = x.reshape(len(x), -1)
        n = x.shape[0]
        dates = _iso(returns.index) if hasattr(returns, "index") else [str(i) for i in range(n)]
        cols = list(returns.columns) if hasattr(returns, "columns") else list(range(x.shape[1]))
        seed = self.selection.get("master_seed", 0) if master_seed is None else master_seed
        stretch = n // int(stretches)
        index = tail_index(int(block_length), 0.95)
        tail = RealismStat(f"tail_shape_xi_block{int(block_length)}", lambda v: float(index.function(v)["xi"]), False)
        stats = [tail, kurtosis_stat()]
        out = {"text": REALISM_TEXT, "draws": int(draws), "block_length": int(block_length),
               "stretch_rows": stretch, "nulls": {}}
        if not self.selection.get("nulls"):
            out["reason"] = "no null selected"
            return out
        if self.selection.get("kind") != "price_path":
            out["reason"] = f"{self.selection.get('kind')} nulls: the tail check is per price series; not run"
            return out
        for name, variant, settings in null_variants(self.selection):
            key = f"{name}/{variant}"
            try:
                fitted = make_spec(name, settings).fit(x, weights=None, dates=dates, sealed_dates=[],
                                                       learning_window=[dates[0][:10], dates[-1][:10]])
            except FitRefused as refused:
                out["nulls"][key] = {"result": "not checked", "reason": f"refused: {refused.code}: {refused.message}"}
                continue
            # like for like: each generated series is one stretch long, as the real values the limits come from
            gen = [fitted.sample(stream(seed, f"realism/{key}", k), n_steps=stretch) for k in range(int(draws))]
            per_col = {}
            for j, c in enumerate(cols[:max_columns]):
                real = x[:, j]
                wob = stretch_wobble(tail, real, stretch)
                if not isinstance(wob, dict):
                    per_col[str(c)] = {"result": "not checked",
                                       "reason": f"the real series has too few blocks of {block_length} per stretch"}
                    continue
                limits = {tail.name: [wob["min"], wob["max"]]}
                try:
                    rep = check_realism(real, [g[:, j] for g in gen], stats, limits, stretch, None)
                    per_col[str(c)] = {"result": "tails matched", "report": rep}
                except CheckFailure as e:
                    per_col[str(c)] = {"result": "tails not matched", "rule": e.rule_id, "found": e.found,
                                       "limits": limits, "real_xi": float(tail.function(real))}
            res = sorted({v["result"] for v in per_col.values()})
            out["nulls"][key] = {"result": res[0] if len(res) == 1 else "mixed", "columns": per_col}
        return out

    # ---------------------------------------------------------------------------------------- results and report
    def save(self, results_path, out, *, label=None):
        """results.json["montecarlo"]: what a gate checks (S22). No combined or headline p-value is ever written."""
        s = self.selection
        body = {"montecarlo_version": _sel().MONTECARLO_VERSION, "selection_sha256": self.sha256, "label": label,
                "no_null": s.get("no_null"), "eligible": sorted(s.get("nulls", {})), "dropped": s.get("dropped", {}),
                "present": s.get("eligibility", {}).get("present", []), **out}
        try:
            d = json.load(open(results_path, encoding="utf-8"))
        except FileNotFoundError:
            d = {}
        d["montecarlo"] = body
        json.dump(d, open(results_path, "w", encoding="utf-8"), indent=1, default=str)
        return body

    @staticmethod
    def tables(out):
        """One table per design: every null on every block, side by side, with the 5% and K-deflated lines."""
        tabs = {}
        for design, res in out["designs"].items():
            rows = [{"null": r["generator"], "variant": r["variant"], "block": r["block"], "rows": r["rows"],
                     "observed": r["observed"], "p_value": r["p_value"], "draws": r.get("draws"),
                     "stop": (r.get("stop") or "").split(": ", 1)[-1], "N_e": (r.get("n_effective") or {}).get("label"),
                     "reason": r.get("reason")} for r in res["rows"]]
            tabs[design] = pd.DataFrame(rows)
        return tabs

    def report_md(self, body):
        """The report section, generated (no wording chosen by the caller): features and sizes, eligible nulls with
        their record rows and settings, dropped nulls with reasons, tail realism, every null on every block with the
        5% and K-deflated lines. No verdict, no combined number (S5, S19)."""
        selection = self.selection
        L = [MC_REPORT_HEADING, ""]
        if body.get("label"):
            L += [f"**{body['label']}** (replication: K uncounted).", ""]
        L += ["Random-data nulls fitted only on data before each block, chosen by a frozen rule from the known-answer "
              "record (not by judgement). Each null is reported on its own: there is no combined p-value.", ""]
        feats = selection.get("diagnosis", {}).get("features", {})
        L += ["| feature | present | size | threshold | p-value | note |", "|---|---|---|---|---|---|"]
        for f, v in feats.items():
            L.append(f"| {f} | {v.get('present')} | {_fmt(v.get('magnitude'))} | {_fmt(v.get('threshold'))} | "
                     f"{_fmt(v.get('p_value'))} | {(v.get('reason') or '').replace('|', '/')[:120]} |")
        L.append("")
        if body.get("no_null"):
            L += [body["no_null"] + ". No p-value is shown as evidence.", ""]
        for name, e in selection.get("nulls", {}).items():
            rows = e.get("record_rows", {})
            used = "; ".join(f"{k}: {((r or {}).get('row') or {}).get('task', '-')}" for k, r in rows.items())
            L.append(f"- **{name}**{' (conservative, low power)' if e.get('conservative') else ''}: settings "
                     f"`{json.dumps(e.get('settings'), sort_keys=True)}`; record rows: {used}")
            warn = (e.get("rule") or {}).get("warning")
            if warn:
                L.append(f"  - {warn}")
        for name, d in selection.get("dropped", {}).items():
            L.append(f"- {name} not run: {d.get('reason')}")
        L.append("")
        rz = body.get("realism")
        if rz:
            L += [f"**Tail realism** ({rz['text']}; {rz['draws']} generated series per null, tail-index blocks of "
                  f"{rz['block_length']} rows, stretches of {rz['stretch_rows']} rows):", ""]
            if rz.get("reason"):
                L.append(f"- not run: {rz['reason']}")
            for key, v in rz.get("nulls", {}).items():
                if "columns" not in v:
                    L.append(f"- {key}: {v['result']} ({v.get('reason')})")
                    continue
                parts = []
                for c, cv in v["columns"].items():
                    if cv["result"] == "tails matched":
                        st = {r["statistic"]: r for r in cv["report"]["statistics"]}
                        t = next(r for k, r in st.items() if k.startswith("tail_shape"))
                        k_ = st["excess_kurtosis"]
                        parts.append(f"{c}: tails matched (tail shape xi real {_fmt(t['real'], 3)}, generated median "
                                     f"{_fmt(t['generated_median'], 3)}, real range {_fmt(t['limits'][0], 3)} to "
                                     f"{_fmt(t['limits'][1], 3)}; kurtosis real {_fmt(k_['real'], 3)}, generated "
                                     f"{_fmt(k_['generated_median'], 3)})")
                    elif cv["result"] == "tails not matched":
                        f_ = next(iter(cv["found"].values())) if isinstance(cv["found"], dict) and cv["found"] else {}
                        lim = next(iter(cv["limits"].values()))
                        parts.append(f"{c}: TAILS NOT MATCHED (tail shape xi real {_fmt(cv.get('real_xi'), 3)}, "
                                     f"generated median {_fmt(f_.get('generated_median'), 3)}, outside the real "
                                     f"range {_fmt(lim[0], 3)} to {_fmt(lim[1], 3)}; {cv['rule']})")
                    else:
                        parts.append(f"{c}: {cv['result']} ({cv.get('reason')})")
                L.append(f"- {key}: " + "; ".join(parts))
            L.append("")
        rc = body.get("feature_recheck")
        if rc:
            L += ["**Feature recheck before each block** (features absent on TRAIN, same tests and thresholds, on the "
                  f"{rc.get('window_rows')} rows before the block; a flag only, the selection is not changed): "
                  f"rechecked {', '.join(rc.get('rechecked') or []) or 'none'}.", ""]
            for r in rc.get("blocks", []):
                if r.get("warning"):
                    L.append(f"- {r['block']}: {r['warning']}")
                elif r.get("reason"):
                    L.append(f"- {r['block']}: not checked: {r['reason']}")
            if not rc.get("warnings"):
                L.append("- no block shows a feature TRAIN did not have.")
            L.append("")
        for design, res in body.get("designs", {}).items():
            lines = res.get("lines", {})
            L += [f"### {design}", f"Lines: 5% and the K-deflated bar {_fmt(lines.get('alpha_k'))} (Sidak, K_cum = "
                  f"{lines.get('k_cum')}).", "",
                  "| null | variant | block | observed | p-value | draws | stop | N_e | reason |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in res.get("rows", []):
                stop = "cap reached" if "cap reached" in (r.get("stop") or "") else ("h reached" if r.get("stop") else "-")
                L.append(f"| {r['generator']} | {r['variant']} | {r['block']} | {_fmt(r.get('observed'))} | "
                         f"{_fmt(r.get('p_value'))} | {_fmt(r.get('draws'))} | {stop} | "
                         f"{(r.get('n_effective') or {}).get('label') or '-'} | "
                         f"{(r.get('reason') or '').replace('|', '/')[:100]} |")
            L.append("")
        return "\n".join(L)


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
