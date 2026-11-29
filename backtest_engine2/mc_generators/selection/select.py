"""Freeze the selection and run every frozen null walk forward (selection/SPEC.md S1, S5, S7, S8, S13-S19, S24).

`select` = diagnose -> eligible (record only) -> settings by stated tests -> a TRAIN fit per eligible generator
(S15: a refusal there means its feature is not identified, so it is dropped with the refusal). The result is plain
JSON; `freeze` writes it with sorted keys and returns its sha256, `load_frozen` refuses a file whose sha256 differs
(edge case 2). Same data, record and seed give the same file (S24).

`walk_forward_nulls` runs each frozen null on each scored block: weighted refit on rows strictly before the block
(S8, S9), then the Besag-Clifford sequential p-value (S7) with h = 10 and cap ceil(h / alpha_K) - 1, alpha_K the
Sidak bar with K_cum. The statistic is the caller's (strategy-agnostic, S21): `statistic(generated, block)` gets
the generated returns for the block's rows; large values are evidence against the null (one-sided). Each null is
reported on its own; nothing is combined (S5). Block methods also run at half and double length, labelled
sensitivity (S14, STW's table).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from mc_standard import CheckFailure, RepetitionFailed, sequential_pvalue, stream

from ..base import FitRefused
from .walk_forward import Block, fit_for_block, guard_rows, make_spec

D = importlib.import_module("mc_generators.selection.diagnose")
E = importlib.import_module("mc_generators.selection.eligibility")
S = importlib.import_module("mc_generators.selection.settings")

MONTECARLO_VERSION = 1
SELECTION_FILE = "montecarlo_selection.json"
NO_NULL_TEXT = "no null in the record controls false alarms on this data"  # S19 wording.


# ------------------------------------------------------------------------------------------ select and freeze
def _code_hash() -> str:
    """sha256 over mc_generators' and mc_standard's source (tests, results and caches left out)."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[2]
    for package in ("mc_generators", "mc_standard"):
        for path in sorted((root / package).rglob("*.py")):
            rel = path.relative_to(root)
            if {"tests", "__pycache__", "results", "audit"} & set(rel.parts):
                continue
            digest.update(rel.as_posix().encode("utf-8"))
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def data_fingerprint(data) -> str:
    digest = hashlib.sha256(np.ascontiguousarray(data.returns, dtype=float).tobytes())
    digest.update("|".join(data.dates).encode("utf-8"))
    return digest.hexdigest()


def select(data, *, master_seed: int, record: dict | None = None) -> dict:
    """The frozen selection for one TRAIN window (S1). `record` defaults to the known-answer results on disk."""
    record = E.load_record() if record is None else record
    thresholds = E.thresholds(record, data.kind)
    diagnosis = D.diagnose(data, thresholds={f: v["value"] for f, v in thresholds.items()}, master_seed=master_seed)
    eligibility = E.eligible(diagnosis["features"], record, data.kind)
    chosen = S.choose_settings(eligibility["eligible"], data, master_seed=master_seed)
    nulls, dropped = {}, {}
    for name in eligibility["eligible"]:
        rule = chosen[name]
        if rule.get("settings") is None:
            dropped[name] = {"stage": "settings", "reason": rule.get("reason"), "detail": rule}
            continue
        try:
            fitted = make_spec(name, rule["settings"]).fit(data.returns, **data.fit_args())
        except FitRefused as refused:  # S15: not identified on TRAIN.
            dropped[name] = {"stage": "train_fit", "refusal": refused.to_dict(),
                             "reason": f"refused on TRAIN ({refused.code}): its feature is not identified (S15)"}
            continue
        nulls[name] = {"settings": rule["settings"], "rule": {k: v for k, v in rule.items() if k != "settings"},
                       "card": fitted.card.to_dict() if hasattr(fitted.card, "to_dict") else str(fitted.card),
                       "record_rows": eligibility["generators"][name]["record_rows"],
                       "conservative": eligibility["generators"][name]["conservative"]}
    out = {"montecarlo_version": MONTECARLO_VERSION, "kind": data.kind, "master_seed": int(master_seed),
           "train": {"first_date": data.dates[0], "last_date": data.dates[-1], "rows": int(data.returns.shape[0]),
                     "assets": int(data.returns.shape[1]), "fingerprint": data_fingerprint(data)},
           "code_sha256": _code_hash(), "thresholds": thresholds, "diagnosis": diagnosis,
           "eligibility": eligibility, "nulls": nulls, "dropped": dropped,
           "no_null": None if nulls else (eligibility.get("no_eligible_reason") or NO_NULL_TEXT)}
    return D._jsonable(out)


def canonical(selection: dict) -> bytes:
    return (json.dumps(selection, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False) + "\n").encode()


def freeze(selection: dict, folder: Path) -> str:
    """Write montecarlo_selection.json into the prepared spec folder; return its sha256."""
    body = canonical(selection)
    (Path(folder) / SELECTION_FILE).write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def load_frozen(folder: Path, sha256: str) -> dict:
    """Edge case 2: the frozen selection changed after prep -> the run stops (rule S)."""
    body = (Path(folder) / SELECTION_FILE).read_bytes()
    found = hashlib.sha256(body).hexdigest()
    if found != sha256:
        raise CheckFailure("A1", "The frozen Monte Carlo selection changed after prep (rule S).",
                           {"file": str(Path(folder) / SELECTION_FILE), "sha256": found}, sha256)
    return json.loads(body)


# ------------------------------------------------------------------------------------------ blocks
def _stamp(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text) if len(text) > 10 else dt.datetime.combine(dt.date.fromisoformat(text),
                                                                                       dt.time())


def _add(day: dt.datetime, length: str) -> dt.datetime:
    """Calendar arithmetic for spec lengths like '3M', '1Y', '2W', '10D' (S8; no default)."""
    if not isinstance(length, str) or len(length) < 2 or not length[:-1].isdigit() or length[-1] not in "DWMY":
        raise CheckFailure("A1", "A calendar length must be a whole number and D, W, M or Y.", length, "e.g. '3M'")
    k, unit = int(length[:-1]), length[-1]
    if unit == "D":
        return day + dt.timedelta(days=k)
    if unit == "W":
        return day + dt.timedelta(weeks=k)
    months = k * (12 if unit == "Y" else 1)
    y, m = divmod(day.month - 1 + months, 12)
    year, month = day.year + y, m + 1
    for d in (day.day, 30, 29, 28):
        try:
            return day.replace(year=year, month=month, day=d)
        except ValueError:
            continue
    raise AssertionError("unreachable")


def make_blocks(dates: list[str], *, block: str, fit_only: str, start: str | None = None) -> list[Block]:
    """Scored blocks of calendar length `block` after a fit-only stretch of `fit_only` (S8). TRAIN's first stretch
    gets no Monte Carlo result. With `start` (a later window's first date), blocks start there instead and every
    earlier row is fit-only. The last block may be shorter (it ends at the data's end); its row count is stated."""
    days = [_stamp(d) for d in dates]
    first = _stamp(start) if start else _add(days[0], fit_only)
    i = next((k for k, d in enumerate(days) if d >= first), len(days))
    out = []
    while i < len(days):
        end_day = _add(days[i], block)
        j = next((k for k in range(i, len(days)) if days[k] >= end_day), len(days))
        out.append(Block(f"{dates[i]}..{dates[j - 1]}", i, j))
        i = j
    return out


# ------------------------------------------------------------------------------------------ walk-forward nulls
def sidak_bar(k_cum: int) -> float:
    """S5: 1 - 0.95^(1/K_cum)."""
    if not (isinstance(k_cum, int) and k_cum >= 1):
        raise CheckFailure("A1", "K_cum must be a whole number of at least 1.", k_cum, ">= 1")
    return 1 - 0.95 ** (1 / k_cum)


def null_variants(selection: dict) -> list[tuple[str, str, dict]]:
    """(generator, variant label, settings): every frozen null, plus block methods at half and double (S14)."""
    out = []
    for name, entry in sorted(selection["nulls"].items()):
        out.append((name, "main", entry["settings"]))
        lengths = entry.get("rule", {}).get("sensitivity_lengths")
        if lengths:
            for label, length in zip(("half", "double"), lengths):
                out.append((name, f"sensitivity_{label}", dict(entry["settings"], block_length=int(length))))
    return out


def _one_null(task: tuple) -> dict:
    (name, variant, settings, values, dates, block, observed, statistic, bars_per_year, sealed, kind, seed,
     alpha_k, h) = task
    row = {"generator": name, "variant": variant, "block": block.name, "rows": block.end - block.start,
           "observed": observed}
    fit = fit_for_block(name, settings, values, dates, block, bars_per_year=bars_per_year, sealed_dates=sealed,
                        kind=kind)
    row["n_effective"] = {k: fit["ne"].get(k) for k in ("n_effective", "label", "skipped", "scored_by")}
    if fit["fitted"] is None:
        row.update(p_value=None, reason=fit["reason"])  # S16.
        return row
    fitted, n_steps = fit["fitted"], block.end - block.start

    def draw(rng):
        try:
            generated = fitted.sample(rng, n_steps=n_steps)
        except FitRefused as refused:
            raise RepetitionFailed("E8", f"refused: {refused.code}", refused.found, "a generated block") from refused
        return float(statistic(generated, block))
    cap = D.sequential_cap(h, alpha_k)
    est = sequential_pvalue(draw, observed, h=h, max_draws=cap,
                            rng_stream=lambda k: stream(seed, f"montecarlo/{name}/{variant}/{block.name}", k))
    row.update(p_value=est.value, se=est.se, draws=est.n, cap=cap, stop=est.method, reason=None)
    return row


def walk_forward_nulls(selection: dict, values: np.ndarray, dates: list[str], blocks: list[Block], *,
                       observed: dict[str, float], statistic: Callable[[np.ndarray, Block], float],
                       bars_per_year: float, sealed_dates, k_cum: int, workers: int) -> dict:
    """Every frozen null on every block, side by side (S5). `observed[block.name]` is the real statistic. With
    workers > 1 the (null, block) pairs run in processes, so `statistic` must be picklable (a top-level function or
    functools.partial of one); results are identical at any worker count (streams per null and block, S24)."""
    values = np.asarray(values, dtype=float).reshape(len(dates), -1)
    alpha_k = sidak_bar(k_cum)
    lines = {"alpha_5pct": 0.05, "alpha_k": alpha_k, "k_cum": k_cum}
    if not selection["nulls"]:
        return {"lines": lines, "rows": [], "no_null": selection["no_null"] or NO_NULL_TEXT}
    missing = [b.name for b in blocks if b.name not in observed]
    if missing:
        raise CheckFailure("A1", "Every scored block needs its observed statistic.", missing, "observed[block]")
    tasks = [(name, variant, settings, values, list(dates), b, float(observed[b.name]), statistic, bars_per_year,
              list(sealed_dates), selection["kind"], selection["master_seed"], alpha_k, D.SEQUENTIAL_H)
             for name, variant, settings in null_variants(selection) for b in blocks]
    if workers <= 1:
        rows = [_one_null(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_one_null, tasks))
    return {"lines": lines, "rows": rows, "no_null": None,
            "note": "each null is reported on its own; no combined or headline p-value (S5)"}


# ------------------------------------------------------------------------------------------ feature recheck
RECHECK_SKIPPED = {
    "slow_signal": "not rechecked: it measures the frozen signal, not the data",
    "few_assets": "not rechecked: the number of instruments or stocks does not change after selection",
}
RECHECK_WARNING = ("{features} found in the rows before this block but not in TRAIN: the frozen nulls may be too "
                   "simple here, so a low p-value on this block may come from the missing feature and not from an "
                   "edge")


def _recheck_tests(data, master_seed: int) -> dict:
    return {"fat_tails": lambda: D.fat_tails(data), "clustering": lambda: D.clustering(data),
            "regimes": lambda: D.regimes(data, master_seed=master_seed),
            "moving_correlation": lambda: D.moving_correlation(data, master_seed=master_seed),
            "long_memory": lambda: D.long_memory(data),
            "linked_assets": lambda: D.linked_assets(data, master_seed=master_seed)}


def _recheck_seed(master_seed: int, block: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{master_seed}/recheck/{block}".encode()).digest()[:4], "big")


def _recheck_block(task: tuple) -> dict:
    block, values, dates, sealed, kind, features, thresholds, master_seed, window = task
    lo, hi = max(0, block.start - window), block.start
    out = {"block": block.name, "rows": hi - lo, "new": [], "warning": None, "results": {}}
    if hi - lo < 50:
        out["reason"] = f"{hi - lo} rows before the block; the feature tests need at least 50"
        return out
    guard_rows(dates, hi, block, sealed)  # S8: only rows strictly before the block, none sealed.
    out["first_date"], out["last_date"] = dates[lo], dates[hi - 1]
    data = D.train_data(values[lo:hi], dates=dates[lo:hi], learning_window=[dates[lo][:10], dates[hi - 1][:10]],
                        sealed_dates=list(sealed), kind=kind)
    tests = _recheck_tests(data, _recheck_seed(master_seed, block.name))
    for name in features:
        result = tests[name]()
        result.decide(thresholds.get(name), larger_is_stronger=True)
        out["results"][name] = {"present": result.present, "p_value": result.p_value,
                                "magnitude": result.magnitude, "threshold": result.threshold}
        if result.present:
            out["new"].append(name)
    if out["new"]:
        out["warning"] = "WARNING: " + RECHECK_WARNING.format(features=", ".join(out["new"]))
    return out


def feature_recheck(selection: dict, values: np.ndarray, dates: list[str], blocks: list[Block], *,
                    sealed_dates, workers: int) -> dict:
    """Before each scored block, rerun the selection's feature tests (same tests, same 5% rule, same record
    thresholds) on the rows just before it, as many as TRAIN had, and flag any feature TRAIN did not have. A flag
    only: the frozen selection is never changed (S1), and the block's own rows are never used (S8). Only features
    absent on TRAIN are rechecked; a feature already present already shaped the selection."""
    values = np.asarray(values, dtype=float).reshape(len(dates), -1)
    feats = selection.get("diagnosis", {}).get("features", {})
    thresholds = {f: (v or {}).get("value") for f, v in selection.get("thresholds", {}).items()}
    absent = [f for f, v in feats.items() if f in _RECHECKABLE and not v.get("present")
              and v.get("status") != "not_applicable"]
    skipped = {f: RECHECK_SKIPPED.get(f, "not applicable on TRAIN") for f, v in feats.items()
               if f not in absent and not v.get("present")}
    window = int(selection["train"]["rows"]) if absent else 0
    tasks = [(b, values, list(dates), list(sealed_dates), selection["kind"], absent, thresholds,
              selection["master_seed"], window) for b in blocks]
    if not absent:
        rows = []
    elif workers <= 1:
        rows = [_recheck_block(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_recheck_block, tasks))
    return {"rechecked": absent, "skipped": skipped, "window_rows": window, "blocks": rows,
            "warnings": {r["block"]: r["warning"] for r in rows if r["warning"]},
            "note": "a flag only: the frozen selection is not changed (S1); the rows before each block are used, "
                    "never the block itself (S8)"}


_RECHECKABLE = ("fat_tails", "clustering", "regimes", "moving_correlation", "long_memory", "linked_assets")
