"""Realism and usefulness report (SPEC 5.4). It shows values; it gives no verdict.

For a fitted generator and real data the user names (with their dates), it writes side by side:
- each statistic's real value, its stretch-to-stretch wobble on the real data (mc_standard's
  `stretch_wobble`), and the generated values' median and 5-95% range with order-statistic intervals;
- optionally a strategy statistic's distribution under the generator against real stretches the generator
  did not learn from (E2): held-out dates must lie outside the card's learning window and off sealed dates;
- flags wherever the real value sits outside the generated range, in either direction, and plainly when the
  generator makes risk look smaller than the real record (for statistics the user marks as risk measures);
- when the fit reports an infinite fourth moment (garch and dcc, Bollerslev Theorem 2), every statistic the
  user marks as depending on the fourth moment is marked unreliable for this generator (SPEC section 6, V1).
Limits come from the user's plan, never from here (E1, mc_standard I1 and I5).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from mc_standard import CheckFailure, RealismStat, mean_error, quantile_interval, rate_interval
from mc_standard.realism import stretch_wobble

from .base import Fitted, prepare, require, require_int, sample_paths

RISK_DIRECTIONS = ("higher_is_riskier", "lower_is_riskier")
NO_VERDICT = ("This report shows real and generated values side by side and gives no verdict on the generator: "
              "limits come from the user's plan. Results under a generator are conditional on it and are not a "
              "forecast (L6).")


def _value(result) -> float | None:
    if result is None:
        return None
    value = float(result["value"]) if isinstance(result, dict) else float(result)
    return value if np.isfinite(value) else None


def _safe(stat: RealismStat, series: np.ndarray):
    try:
        return _value(stat.function(series))
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return None


def _spread(values: Sequence[float]) -> dict:
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size < 20:
        return {"n": int(v.size), "note": "too few generated values for a range"}
    low, mid, high = (quantile_interval(v, p, confidence=0.95) for p in (0.05, 0.5, 0.95))
    return {"n": int(v.size), "median": mid.to_dict(), "p05": low.to_dict(), "p95": high.to_dict(),
            "mean": mean_error(v, sampling="plain", confidence=0.95).to_dict()}


def _flag(name: str, real: float | None, spread: dict, risk: str | None) -> str | None:
    if real is None or "p05" not in spread:
        return None
    low, high = spread["p05"]["value"], spread["p95"]["value"]
    if low <= real <= high:
        return None
    side = "above" if real > high else "below"
    text = f"{name}: the real value {real:.4g} is {side} the generated 5-95% range [{low:.4g}, {high:.4g}]."
    if risk and ((side == "above") == (risk == "higher_is_riskier")):
        text += " The generator makes risk look smaller than the real record."
    elif risk:
        text += " The generator makes risk look larger than the real record."
    return text


def _infinite_fourth_moment(fitted: Fitted) -> list[int]:
    """Assets whose fit reports no finite fourth moment (garch, dcc). Empty when none does or none reports."""
    assets = (fitted.fit_record or {}).get("assets") or []
    return [i for i, a in enumerate(assets) if isinstance(a, dict) and a.get("fourth_moment_finite") is False]


def build_report(fitted: Fitted, *, real, dates, sealed_dates, statistics: Sequence[RealismStat],
                 to_series: Callable[[np.ndarray], np.ndarray], stretch_length: int, n_paths: int, master_seed: int,
                 workers: int, risk_statistics: Mapping[str, str], fourth_moment_statistics: Sequence[str],
                 strategy_statistic: Callable | None = None,
                 strategy_name: str | None = None, strategy_risk: str | None = None,
                 held_out: Sequence[tuple] | None = None) -> dict:
    """`real` with its `dates` must be dates the user named, inside the card's learning window. `held_out` is
    a list of (values, dates) stretches the generator did not learn from. `fourth_moment_statistics` names the
    statistics that depend on the fourth moment (kurtosis and the like); the user states them, possibly none.
    Every argument is stated."""
    window = fitted.card.learning_window
    if window is None:
        raise CheckFailure("Q7", "A realism report needs a fitted generator with a learning window.", None,
                           "a fitted generator")
    data = prepare(real, dates=dates, learning_window=list(window), sealed_dates=sealed_dates)
    stretch_length = require_int("stretch_length", stretch_length, minimum=2)
    require("to_series", to_series)
    risk_statistics = dict(require("risk_statistics", risk_statistics))
    bad = {k: v for k, v in risk_statistics.items() if v not in RISK_DIRECTIONS}
    if bad:
        raise CheckFailure("A1", "Risk directions must be stated as one of the allowed words.", bad,
                           list(RISK_DIRECTIONS))
    fourth = list(require("fourth_moment_statistics", fourth_moment_statistics))
    unknown = sorted(set(fourth) - {stat.name for stat in statistics})
    if unknown:
        raise CheckFailure("A1", "fourth_moment_statistics must name statistics in `statistics`.", unknown,
                           [stat.name for stat in statistics])
    infinite = _infinite_fourth_moment(fitted)
    real_series = np.asarray(to_series(data.values), dtype=float).ravel()
    paths = sample_paths(fitted, master_seed=master_seed, namespace="report/realism", n_paths=n_paths,
                         n_steps=data.values.shape[0], workers=workers)
    generated_series = [np.asarray(to_series(p), dtype=float).ravel() for p in paths]
    rows, flags = [], []
    for stat in statistics:
        real_value = _safe(stat, real_series)
        spread = _spread([_safe(stat, s) for s in generated_series])
        risk = risk_statistics.get(stat.name)
        flag = _flag(stat.name, real_value, spread, risk)
        flags += [flag] if flag else []
        unreliable = None
        if infinite and stat.name in fourth:
            unreliable = (f"{stat.name}: unreliable for this generator. Its fit has no finite fourth moment for "
                          f"{len(infinite)} of {len(fitted.fit_record['assets'])} assets (Bollerslev Theorem 2), "
                          "so generated values of a fourth-moment statistic do not settle (V1).")
            flags.append(unreliable)
        rows.append({"statistic": stat.name, "shown_only": stat.secondary, "risk_direction": risk,
                     "real": real_value, "real_stretch_wobble": stretch_wobble(stat, real_series, stretch_length),
                     "generated": spread, "flag": flag, "unreliable": unreliable})
    report = {"generator": fitted.card.to_dict(), "real_dates": [data.dates[0], data.dates[-1]],
              "n_real_rows": int(data.values.shape[0]), "n_paths": n_paths, "master_seed": master_seed,
              "stretch_length": stretch_length, "statistics": rows, "flags": flags, "reading": NO_VERDICT,
              "fourth_moment_statistics": fourth, "assets_without_finite_fourth_moment": infinite}
    if strategy_statistic is not None:
        report["strategy"] = _strategy_part(fitted, window, sealed_dates, strategy_statistic,
                                            require("strategy_name", strategy_name), strategy_risk,
                                            require("held_out", held_out), n_paths, master_seed, workers)
        if report["strategy"]["flag"]:
            report["flags"].append(report["strategy"]["flag"])
    return report


def _strategy_part(fitted, window, sealed_dates, statistic, name, risk, held_out, n_paths, master_seed, workers):
    if risk is not None and risk not in RISK_DIRECTIONS:
        raise CheckFailure("A1", "strategy_risk must be one of the allowed words or None.", risk, list(RISK_DIRECTIONS))
    stretches = []
    for values, dates in held_out:
        checked = prepare(values, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=sealed_dates)
        if not (checked.dates[-1] < window[0] or checked.dates[0] > window[1]):
            raise CheckFailure("B3", "A held-out stretch overlaps the generator's learning window, so it is not "
                                     "held out.", [checked.dates[0], checked.dates[-1]], f"outside {list(window)}")
        stretches.append(checked)
    lengths = {s.values.shape[0] for s in stretches}
    if len(lengths) != 1:
        raise CheckFailure("A1", "Held-out stretches must share one length so one generated distribution serves "
                                 "them all.", sorted(lengths), "one length")
    length = lengths.pop()
    paths = sample_paths(fitted, master_seed=master_seed, namespace="report/strategy", n_paths=n_paths,
                         n_steps=length, workers=workers)
    generated = [float(statistic(p)) for p in paths]
    spread = _spread(generated)
    real = [float(statistic(s.values)) for s in stretches]
    low, high = spread["p05"]["value"], spread["p95"]["value"]
    above = sum(v > high for v in real)
    below = sum(v < low for v in real)
    outside = above + below
    flag = None
    if outside:
        flag = (f"{name}: {outside} of {len(real)} held-out real stretches fall outside the generated 5-95% range "
                f"({above} above, {below} below; about 10% would be expected).")
        risky = above if risk == "higher_is_riskier" else below if risk == "lower_is_riskier" else 0
        if risky > len(real) * 0.05:
            flag += " The generator makes risk look smaller than the real record."
    return {"name": name, "risk_direction": risk, "stretch_length": length, "generated": spread,
            "held_out": [{"dates": [s.dates[0], s.dates[-1]], "value": v} for s, v in zip(stretches, real)],
            "outside_generated_range": rate_interval(outside, len(real), confidence=0.95).to_dict() if real else None,
            "flag": flag}


def render(report: dict) -> str:
    card = report["generator"]
    lines = [f"# Realism and usefulness: {card['name']}", "", report["reading"], "",
             f"Real data: {report['real_dates'][0]} to {report['real_dates'][1]} ({report['n_real_rows']} rows). "
             f"Generated: {report['n_paths']} paths, master seed {report['master_seed']}. Learning window: "
             f"{card['learning_window']}.", "", f"Generator's known bias (card): {card['known_bias']}", "",
             "| Statistic | Real | Real stretches (min, median, max) | Generated median | Generated 5-95% |",
             "|---|---|---|---|---|"]
    for row in report["statistics"]:
        wob = row["real_stretch_wobble"]
        wob_text = wob if isinstance(wob, str) else f"{wob['min']:.4g}, {wob['median']:.4g}, {wob['max']:.4g}"
        gen = row["generated"]
        mid = f"{gen['median']['value']:.4g}" if "median" in gen else gen.get("note", "")
        rng = f"{gen['p05']['value']:.4g} to {gen['p95']['value']:.4g}" if "p05" in gen else ""
        real = "unavailable" if row["real"] is None else f"{row['real']:.4g}"
        name = (row["statistic"] + (" (shown only)" if row["shown_only"] else "")
                + (" (unreliable: no finite fourth moment)" if row.get("unreliable") else ""))
        lines.append(f"| {name} | {real} | {wob_text} | {mid} | {rng} |")
    if "strategy" in report:
        s = report["strategy"]
        gen = s["generated"]
        lines += ["", f"## {s['name']} on held-out stretches ({s['stretch_length']} rows)", "",
                  f"Generated median {gen['median']['value']:.4g}, 5-95% {gen['p05']['value']:.4g} to "
                  f"{gen['p95']['value']:.4g}.", "", "| Held-out dates | Real value |", "|---|---|"]
        lines += [f"| {h['dates'][0]} to {h['dates'][1]} | {h['value']:.4g} |" for h in s["held_out"]]
    lines += ["", "## Flags", ""] + ([f"- {f}" for f in report["flags"]] or ["- None."])
    return "\n".join(lines) + "\n"


def save_report(report: dict, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    path = folder / "report.md"
    path.write_text(render(report), encoding="utf-8")
    return path
