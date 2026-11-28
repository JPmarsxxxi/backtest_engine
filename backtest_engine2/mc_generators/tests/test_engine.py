"""MonteCarloEngine (engine.py): a strategy's statistic over generated paths with a frozen selection. Moved from the
backtest-routine's tests/test_montecarlo.py with the runner itself (SPEC_ENGINE E4); the tail realism check is new
(E3). Made-up data only."""
import functools
import json

import numpy as np
import pandas as pd
import pytest

from mc_generators import MonteCarloEngine
from mc_generators.engine import book_gross_stat
from mc_generators.selection.walk_forward import Block

SIGNAL_PY = '''import pandas as pd
def signal(data):
    mid = data["venue_mid"]
    return (mid > mid.rolling(20, min_periods=20).mean()).astype(float) * 0.5
'''
SIGNAL_FUNDING_PY = '''def signal(data):
    return (data["funding"].reindex(data["venue_mid"].index).ffill() > 0).astype(float)
'''
GBM_SETTINGS = {"parameter_uncertainty": "fixed", "singular_covariance": "eigen"}


def _prices(n=700, assets=("AAA",), seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame(100 * np.exp(np.cumsum(0.01 * rng.standard_normal((n, len(assets))), axis=0)), idx,
                        list(assets))


def _selection(seed=7, nulls=("gbm", "iid_resample")):
    settings = {"gbm": GBM_SETTINGS, "iid_resample": {}, "block_bootstrap": {"method": "stationary", "block_length": 5}}
    return {"kind": "price_path", "master_seed": seed, "no_null": None,
            "nulls": {n: {"settings": settings[n], "rule": {}} for n in nulls}}


# ------------------------------------------------------------------------------------------ pieces
def test_train_returns_cut_never_fill():
    mid = _prices(10, ("A", "B"))
    mid.iloc[4, 1] = np.nan
    r, dates = MonteCarloEngine.train_returns(mid)
    assert len(r) == 8 and mid.index[4] not in r.index          # the row with a missing price is cut
    assert np.isclose(r.loc[mid.index[5], "A"], np.log(mid.iloc[5, 0] / mid.iloc[3, 0]))   # spans the gap
    assert dates[0] == mid.index[1].isoformat()


def test_book_gross_equals_hand_mid_to_mid():
    """S3: the statistic is the tripwire's gross: positions held into a bar times that bar's simple return."""
    mid = _prices(50, ("A", "B"))
    w = pd.DataFrame(np.random.default_rng(1).uniform(-0.5, 0.5, mid.shape), mid.index, mid.columns)
    r, _ = MonteCarloEngine.train_returns(mid)
    held = MonteCarloEngine.weights_into_rows(w, r.index).to_numpy()
    b = Block("all", 0, len(r))
    got = book_gross_stat(r.to_numpy(), b, weights={"all": held})
    hand = (w.shift(1) * (mid / mid.shift(1) - 1)).sum(axis=1).iloc[1:].mean()
    assert np.isclose(got, hand)


def test_reads_prices_only():
    mid = _prices(100)
    ns, ns2 = {}, {}
    exec(SIGNAL_PY, ns)
    ok, why = MonteCarloEngine.reads_prices_only(ns["signal"], {"venue_mid": mid}, ns["signal"]({"venue_mid": mid}),
                                                 "venue_mid")
    assert ok
    exec(SIGNAL_FUNDING_PY, ns2)
    data = {"venue_mid": mid, "funding": pd.DataFrame({"AAA": 1.0}, mid.index)}
    ok, why = MonteCarloEngine.reads_prices_only(ns2["signal"], data, ns2["signal"](data), "venue_mid")
    assert not ok and "null (b) not run" in why                    # edge case 6


def _quick_recheck(selection, values, dates, blocks, *, sealed_dates, workers):
    rows = [{"block": b.name, "rows": b.start, "new": [], "warning": None, "results": {}} for b in blocks]
    return {"rechecked": ["clustering"], "skipped": {}, "window_rows": 1, "blocks": rows, "warnings": {},
            "note": "test stand-in"}


@pytest.fixture
def quick_recheck(monkeypatch):
    import importlib
    for mod in ("mc_generators.selection", "mc_generators.selection.select"):
        monkeypatch.setattr(importlib.import_module(mod), "feature_recheck", _quick_recheck)


def _price_run(tmp_path, workers, recompute=True):
    mid = _prices()
    f = tmp_path / "signal.py"
    f.write_text(SIGNAL_PY)
    ns = {}
    exec(SIGNAL_PY, ns)
    W = ns["signal"]({"venue_mid": mid}).fillna(0.0)
    r, _ = MonteCarloEngine.train_returns(mid)
    rc = {"signal_file": str(f), "function": "signal", "prices": mid, "price_key": "venue_mid"} if recompute else None
    mce = MonteCarloEngine(_selection(), sha256="a" * 64, workers=workers)
    return mce, mce.price_nulls(r, {"headline": W}, block="3M", fit_only="1Y", k_cum=3, bars_per_year=365,
                                recompute=rc)


def test_price_nulls_s24_and_the_report_has_no_combined_number(tmp_path, quick_recheck):
    mce, one = _price_run(tmp_path, 1)
    _, four = _price_run(tmp_path, 4)
    assert json.dumps(one, sort_keys=True, default=str) == json.dumps(four, sort_keys=True, default=str)   # S24
    assert set(one["designs"]) == {"fixed_signal/headline", "recomputed_signal"}
    rows = one["designs"]["fixed_signal/headline"]["rows"]
    assert any(r["p_value"] is not None for r in rows)
    assert all((r["p_value"] is None) == bool(r["reason"]) for r in rows)
    body = mce.save(str(tmp_path / "results.json"), one)
    assert body["selection_sha256"] == "a" * 64 and body["eligible"] == ["gbm", "iid_resample"]
    md = mce.report_md(body)
    assert md.startswith("## Monte Carlo nulls") and "K-deflated" in md and "no combined p-value" in md
    assert not any(k for k in json.load(open(tmp_path / "results.json"))["montecarlo"] if "combined" in k)


def test_score_nulls_first_block_reason_and_inputs_untouched():
    """Panels: one design per signal; the first block has nothing before it (S16); inputs are not changed."""
    rng = np.random.default_rng(5)
    idx = pd.date_range("2020-01-03", periods=520, freq="W-FRI")
    cols = [f"s{i}" for i in range(30)]
    answer = pd.DataFrame(rng.standard_normal((520, 30)), idx, cols)
    answer.iloc[:5, 3] = np.nan                                     # a stock missing early: dropped from the nulls
    sig = pd.DataFrame(rng.standard_normal((520, 30)), idx, cols)
    before = (answer.copy(), sig.copy())
    sel = {"kind": "panel", "master_seed": 4, "no_null": None,
           "nulls": {"panel_date_blocks": {"settings": {"method": "stationary", "block_length": 4}, "rule": {}}}}
    ranges = {"b1": ("2020-01-01", "2023-01-01"), "b2": ("2023-01-01", "2024-01-01"), "b3": ("2024-01-01", "2025-01-01")}
    out = MonteCarloEngine(sel).score_nulls(answer, {"sig": sig}, ranges, k_cum=2, bars_per_year=52)
    rows = {r["block"]: r for r in out["designs"]["fixed_signal/sig"]["rows"]}
    assert rows["b1"]["p_value"] is None and rows["b1"]["reason"]
    assert rows["b3"]["p_value"] is not None
    assert "29 of 30" in out["panel_note"]
    pd.testing.assert_frame_equal(answer, before[0])
    pd.testing.assert_frame_equal(sig, before[1])


def test_feature_recheck_warning_reaches_the_report():
    rc = {"rechecked": ["clustering"], "skipped": {}, "window_rows": 300, "note": "a flag only",
          "blocks": [{"block": "b1", "warning": None, "reason": "20 rows before the block; the feature tests need at "
                                                                   "least 50", "new": []},
                     {"block": "b2", "warning": "WARNING: clustering found in the rows before this block but not in "
                                                "TRAIN", "new": ["clustering"]}],
          "warnings": {"b2": "WARNING: clustering found in the rows before this block but not in TRAIN"}}
    mce = MonteCarloEngine(_selection())
    md = mce.report_md({"designs": {}, "feature_recheck": rc})
    assert "- b2: WARNING: clustering found" in md and "- b1: not checked:" in md
    md = mce.report_md({"designs": {}, "feature_recheck": dict(rc, blocks=[], warnings={})})
    assert "no block shows a feature TRAIN did not have" in md


def test_edge_case_7_cap_reached_shows_draws_in_table_and_report():
    import mc_generators.selection as SEL
    mid = _prices()
    r, dates = MonteCarloEngine.train_returns(mid)
    mce = MonteCarloEngine(_selection())
    blocks = mce._blocks(dates, "3M", "1Y")[-1:]
    stat = functools.partial(book_gross_stat, weights={blocks[0].name: np.ones((blocks[0].end - blocks[0].start, 1))})
    res = SEL.walk_forward_nulls(mce.selection, r.to_numpy(), dates, blocks, observed={blocks[0].name: 1e9},
                                 statistic=stat, bars_per_year=365, sealed_dates=[], k_cum=1, workers=1)
    rows = [x for x in res["rows"] if x["p_value"] is not None]
    assert rows and all("cap reached" in x["stop"] and x["draws"] == x["cap"] == 199 for x in rows)
    assert all(x["p_value"] == pytest.approx(1 / 200) for x in rows)
    out = {"blocks": [], "designs": {"fixed_signal/book": res}}
    tab = mce.tables(out)["fixed_signal/book"]
    assert (tab.loc[tab.p_value.notna(), "draws"] == 199).all()
    md = mce.report_md({"designs": out["designs"]})
    assert md.count("| cap reached |") == len(rows) and "| 199 |" in md


# ------------------------------------------------------------------------------------------ tail realism (E3)
def test_realism_catches_thin_tails_and_passes_a_resampler():
    """t(3) returns: the normal null's generated tails are thinner than the real ones (TAILS NOT MATCHED); the i.i.d.
    resampler draws the real values, so its tails match."""
    idx = pd.date_range("2020-01-01", periods=4000, freq="h")
    r = pd.DataFrame(np.random.default_rng(1).standard_t(3, size=(4000, 1)) * 0.01, idx, ["X"])
    mce = MonteCarloEngine(_selection(5))
    out = mce.realism(r, draws=30, block_length=24, stretches=8)
    assert out["nulls"]["gbm/main"]["result"] == "tails not matched"
    assert out["nulls"]["iid_resample/main"]["result"] == "tails matched"

    md = mce.report_md({"designs": {}, "realism": out})
    assert "gbm/main: X: TAILS NOT MATCHED" in md and "iid_resample/main: X: tails matched" in md
    again = mce.realism(r, draws=30, block_length=24, stretches=8)          # seeded: same answer twice
    assert json.dumps(again, sort_keys=True, default=str) == json.dumps(out, sort_keys=True, default=str)


def test_realism_says_why_it_did_not_run():
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    r = pd.DataFrame(np.random.default_rng(1).standard_normal((100, 1)) * 0.01, idx, ["X"])
    out = MonteCarloEngine(_selection(5, ("gbm",))).realism(r, draws=5, block_length=24, stretches=8)
    assert out["nulls"]["gbm/main"]["columns"]["X"]["result"] == "not checked"
    panel = MonteCarloEngine({"kind": "panel", "master_seed": 1, "nulls": {"panel_two_way": {"settings": {}}}})
    assert "not run" in panel.realism(r, draws=5, block_length=5, stretches=8)["reason"]
    none = MonteCarloEngine({"kind": "price_path", "master_seed": 1, "nulls": {}})
    assert none.realism(r, draws=5, block_length=5, stretches=8)["reason"] == "no null selected"


# ------------------------------------------------------------------------------------------ acceptance 9 (moved)
def test_acceptance_9_fixed_signal_null_false_alarms_at_5pct_over_the_record_count():
    """No-edge made-up price path, a moving-average book, `price_nulls`: over the record's repetitions the share of
    first blocks with p <= 5% is inside mc_standard's 99% gate around 5%, for each null on its own."""
    from mc_standard.gate import gate_rate
    from mc_standard.known_answers.battery import RUNS_RATE
    ns = {}
    exec(SIGNAL_PY, ns)
    hits = {"gbm": 0, "iid_resample": 0}
    idx = pd.date_range("2022-01-01", periods=400, freq="D")
    for k in range(RUNS_RATE):
        rng = np.random.default_rng(10_000 + k)
        mid = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * rng.standard_normal((400, 1)), axis=0)), idx, ["AAA"])
        W = ns["signal"]({"venue_mid": mid}).fillna(0.0)
        r, _ = MonteCarloEngine.train_returns(mid)
        out = MonteCarloEngine(_selection(k)).price_nulls(r, {"book": W}, block="1M", fit_only="1Y", k_cum=1,
                                                          bars_per_year=365)
        first = out["blocks"][0]["name"]
        for row in out["designs"]["fixed_signal/book"]["rows"]:
            if row["block"] == first and row["variant"] == "main":
                assert row["p_value"] is not None, row["reason"]
                hits[row["generator"]] += row["p_value"] <= 0.05
    for name, events in hits.items():
        g = gate_rate(events, RUNS_RATE, measure="false_alarm", nominal=0.05)
        assert g.outcome == "pass" and g.full_precision, (name, g)


def test_realism_normal_data_normal_null_matches_at_hourly_size():
    """Normal returns of hourly size (sd 0.005): a normal null and a resampler both match (shape xi near 0, which has
    no finite tail index - the reason the shape, not the index, is compared)."""
    idx = pd.date_range("2020-01-01", periods=8760, freq="h")
    r = pd.DataFrame(np.random.default_rng(2).standard_normal((8760, 1)) * 0.005, idx, ["X"])
    out = MonteCarloEngine(_selection(5)).realism(r, draws=30, block_length=24, stretches=8)
    assert {v["result"] for v in out["nulls"].values()} == {"tails matched"}
