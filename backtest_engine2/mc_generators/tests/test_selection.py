"""Selection (selection/SPEC.md): edge cases 4, 5, 9, 11, 12, acceptance 4 (built features), 6 (on a made-up record)
and 8 (truncation). Made-up data only."""
import importlib
import math

import numpy as np
import pytest

from mc_standard import CheckFailure

from .helpers import business_dates, garch_series

D = importlib.import_module("mc_generators.selection.diagnose")
E = importlib.import_module("mc_generators.selection.eligibility")
W = importlib.import_module("mc_generators.selection.walk_forward")


def _data(x, kind="price_path", **kw):
    x = np.asarray(x, dtype=float)
    x = x.reshape(x.shape[0], -1)
    dates = business_dates(x.shape[0])
    return D.train_data(x, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[], kind=kind, **kw)


# ------------------------------------------------------------------------------------------ S7 cap
def test_sequential_cap_resolves_the_bar():
    assert D.sequential_cap(10, 0.05) == 199
    for alpha in (0.05, 0.01, 1 - 0.95 ** (1 / 7)):
        cap = D.sequential_cap(10, alpha)
        assert 10 / (cap + 1) <= alpha + 1e-12 and 10 / cap > alpha


# ------------------------------------------------------------------------------------------ acceptance 4
def test_fat_tails_detected_and_not():
    rng = np.random.default_rng(1)
    heavy = D.fat_tails(_data(0.01 * rng.standard_t(3, 1500)))
    normal = D.fat_tails(_data(0.01 * rng.standard_normal(1500)))
    assert heavy.significant is True and normal.significant is False


def test_clustering_detected_and_not():
    rng = np.random.default_rng(2)
    assert D.clustering(_data(garch_series(rng, 1500, alpha=0.1, beta=0.85))).significant is True
    assert D.clustering(_data(rng.standard_normal(1500))).significant is False


def test_slow_signal_detected_and_not():
    rng = np.random.default_rng(3)
    n, phi = 1500, 0.98
    slow = np.empty(n)
    slow[0] = rng.standard_normal()
    for t in range(1, n):
        slow[t] = phi * slow[t - 1] + math.sqrt(1 - phi**2) * rng.standard_normal()
    r = 0.01 * rng.standard_normal(n)
    yes = D.slow_signal(_data(r, signal=slow, hold_rows=5, nw_lag=10))
    no = D.slow_signal(_data(r, signal=rng.standard_normal(n), hold_rows=5, nw_lag=10))
    assert yes.significant is True and no.significant is False


def test_linked_assets_detected_and_not():
    rng = np.random.default_rng(4)
    f = rng.standard_normal((500, 1))
    linked = D.linked_assets(_data(0.01 * (rng.standard_normal((500, 4)) + f)), master_seed=1)
    free = D.linked_assets(_data(0.01 * rng.standard_normal((500, 4))), master_seed=1)
    assert linked.significant is True and free.significant is False
    assert "stopped" in free.detail["sequential"]["stop"]  # No link: ten shifts beat it early.


def test_few_assets_is_a_count():
    t = D.few_assets(_data(np.zeros((60, 3)) + np.random.default_rng(0).standard_normal((60, 3))))
    assert t.magnitude == 3 and t.decide(5, larger_is_stronger=False).present is True
    assert D.few_assets(_data(np.random.default_rng(0).standard_normal((60, 8)))).decide(
        5, larger_is_stronger=False).present is False


def test_long_memory_estimator_detects_d():
    """Robinson 1995 log-periodogram slope: ARFIMA(0, 0.4, 0) detected, white noise not."""
    from scipy import special
    rng = np.random.default_rng(5)
    n, d, burn = 2500, 0.4, 3000
    k = np.arange(1, n + burn)
    psi = np.concatenate([[1.0], np.exp(special.gammaln(k + d) - special.gammaln(k + 1) - special.gammaln(d))])
    x = np.convolve(rng.standard_normal(n + burn), psi)[:n + burn][burn:]
    m = int(n**0.5)
    assert D.log_periodogram_d(x, m=m, trim=0)["p_one_sided"] <= 0.05
    assert D.log_periodogram_d(rng.standard_normal(n), m=m, trim=0)["p_one_sided"] > 0.05
    assert D.log_periodogram_d(x, m=m, trim=0)["se"] == pytest.approx(math.pi / math.sqrt(24 * m), rel=0.25)


# ------------------------------------------------------------------------------------------ edge case 11
def test_significant_but_below_threshold_is_not_present():
    t = D.FeatureTest("clustering", "tested", "", "ARCH LM R^2", p_value=0.001, magnitude=0.01, significant=True)
    t.decide(0.05)
    assert t.present is False and "0.01" in t.reason and "0.05" in t.reason and "edge case 11" in t.reason


# ------------------------------------------------------------------------------------------ eligibility on a made-up record
def _cell(task, g, lower, upper, full=True):
    return {"task": task, "generator": g, "rate": (lower + upper) / 2, "lower": lower, "upper": upper, "n": 1900,
            "failed_repetitions": 0 if full else 50, "full_precision": full, "outcome": ""}


def _record(bad_at: dict, kind="price_path"):
    """Every generator fine on tidy and every family strength, except bad_at[(family, strength)] = [generators]
    with false alarms above 5%. Magnitudes: the strengths themselves."""
    rec = {}
    for g in E.generators_for(kind):
        for measure in ("false_alarm", "power"):
            t = f"battery/{g}/{kind}/tidy/{measure}"
            rec[t] = _cell(t, g, 0.03, 0.065)
    for family, spec in E.FAMILIES.items():
        if kind not in spec["kinds"]:
            continue
        for s in spec["strengths"]:
            rec[f"family_magnitudes/{kind}/{family}@{s}"] = {"magnitude_median": float(s)}
            for g in E.generators_for(kind):
                for measure in ("false_alarm", "power"):
                    t = f"families/{g}/{kind}/{family}@{s}/{measure}"
                    bad = g in bad_at.get((family, s), [])
                    rec[t] = _cell(t, g, 0.08, 0.12) if (bad and measure == "false_alarm") else _cell(t, g, 0.03, 0.065)
    return rec


def _features(**present):
    out = {f: {"present": False, "magnitude": None} for f in D.FEATURES}
    out["long_memory"] = {"present": False, "magnitude": None}
    for f, mag in present.items():
        out[f] = {"present": True, "magnitude": mag}
    return out


def test_thresholds_take_the_weakest_failing_strength():
    rec = _record({("clustering", 0.06): ["iid_resample"], ("clustering", 0.15): ["gbm"],
                   ("few_assets_graded", 3): ["gbm"], ("few_assets_graded", 2): ["gbm"]})
    th = E.thresholds(rec, "price_path")
    assert th["clustering"]["value"] == 0.06
    assert th["few_assets"]["value"] == 3  # Weakest failing = most assets that fail (fewer is stronger).
    assert th["fat_tails"]["value"] == math.inf


def test_eligible_uses_the_nearest_strength_at_or_above():
    rec = _record({("clustering", 0.1): ["iid_resample"]})
    out = E.eligible(_features(clustering=0.07), rec, "price_path")  # Nearest at or above 0.07 is 0.1.
    assert "iid_resample" not in out["eligible"] and "gbm" in out["eligible"]
    row = out["generators"]["gbm"]["record_rows"]["clustering"]
    assert row["strength"] == 0.1 and row["row"]["task"].endswith("clustering@0.1/false_alarm")
    out = E.eligible(_features(clustering=0.05), rec, "price_path")  # Nearest is 0.06, where all are fine.
    assert "iid_resample" in out["eligible"]


def test_few_assets_nearest_stronger_level():
    rec = _record({("few_assets_graded", 3): ["permutation"]})
    out = E.eligible(_features(few_assets=4), rec, "price_path")  # 4 assets -> the 3-asset cell.
    assert out["generators"]["permutation"]["record_rows"]["few_assets"]["strength"] == 3
    assert "permutation" not in out["eligible"]


def test_acceptance_6_tidy_and_inconclusive():
    rec = _record({})
    rec["battery/gbm/price_path/tidy/false_alarm"] = _cell("battery/gbm/price_path/tidy/false_alarm", "gbm", 0.07,
                                                           0.1)
    rec["battery/dcc/price_path/tidy/false_alarm"] = _cell("battery/dcc/price_path/tidy/false_alarm", "dcc", 0.03,
                                                           0.06, full=False)
    out = E.eligible(_features(), rec, "price_path")
    assert "gbm" not in out["eligible"] and "dcc" not in out["eligible"] and "garch" in out["eligible"]
    assert "inconclusive" in " ".join(out["generators"]["dcc"]["reasons"])
    for g in out["eligible"]:
        assert out["generators"][g]["record_rows"]["tidy"]["row"]["lower"] <= 0.05


def test_edge_case_9_conflict_names_the_features():
    gens = list(E.generators_for("price_path"))
    rec = _record({("linked_assets_graded", 2.0): gens[:5], ("slow_signals_graded", 0.98): gens[5:]})
    out = E.eligible(_features(linked_assets=1.5, slow_signal=0.97), rec, "price_path")
    assert out["eligible"] == []
    assert "linked_assets" in out["no_eligible_reason"] and "slow_signal" in out["no_eligible_reason"]


def test_undecided_feature_blocks_everything():
    f = _features()
    f["regimes"] = {"present": None, "magnitude": None, "reason": "waiting"}
    out = E.eligible(f, _record({}), "price_path")
    assert out["eligible"] == [] and "regimes" in out["no_eligible_reason"]


def test_conservative_label():
    rec = _record({})
    t = "battery/gbm/price_path/tidy/false_alarm"
    rec[t] = _cell(t, "gbm", 0.001, 0.02)
    out = E.eligible(_features(), rec, "price_path")
    assert out["generators"]["gbm"]["eligible"] and out["generators"]["gbm"]["conservative"]


# ------------------------------------------------------------------------------------------ walk forward
def _series(n=700, assets=1, seed=7):
    return garch_series(np.random.default_rng(seed), n, assets=assets)


def test_edge_case_5_guard_raises_before_fitting():
    dates = business_dates(300)
    block = W.Block("b1", 200, 250)
    with pytest.raises(CheckFailure) as err:
        W.guard_rows(dates, 201, block, [])
    assert err.value.rule_id == "Q6"
    with pytest.raises(CheckFailure) as err:
        W.guard_rows(dates, 200, block, [dates[150]])  # A sealed row inside the fit rows.
    assert err.value.rule_id == "Q6"
    W.guard_rows(dates, 200, block, [dates[260]])  # Sealed rows after the block are not touched.


def test_edge_case_4_too_little_data_gives_a_reason():
    x = _series(120)
    dates = business_dates(120)
    out = W.fit_for_block("garch", {"mean": "constant", "asymmetry": "off", "innovation": "normal", "nu_rule": None,
                                    "nu": None, "start": "last_fitted", "burn_in": 0,
                                    "parameter_uncertainty": "fixed"},
                          x, dates, W.Block("b", 40, 80), bars_per_year=252, sealed_dates=[], kind="price_path")
    assert out["fitted"] is None and out["reason"]


def test_edge_case_12_long_grid_values_skipped_and_stated():
    x = _series(500)
    dates = business_dates(500)
    choice = W.choose_ne("gbm", {"parameter_uncertainty": "fixed", "singular_covariance": "eigen"}, x, dates,
                         W.Block("b", 400, 450), bars_per_year=252, sealed_dates=[], kind="price_path")
    assert set(choice["skipped"]) == {"2Y", "4Y"} and "longer than" in choice["skipped"]["4Y"]
    assert choice["label"] in ("3M", "6M", "1Y")


@pytest.mark.parametrize("name,settings", [
    ("gbm", {"parameter_uncertainty": "fixed", "singular_covariance": "eigen"}),
    ("garch", {"mean": "constant", "asymmetry": "off", "innovation": "normal", "nu_rule": None, "nu": None,
               "start": "last_fitted", "burn_in": 0, "parameter_uncertainty": "fixed"}),
    ("block_bootstrap", {"method": "stationary", "block_length": 5}),
])
def test_acceptance_8_truncation(name, settings):
    """No fitted parameter changes when every row on or after the block's first date is altered."""
    x = _series(800)
    dates = business_dates(800)
    block = W.Block("b", 650, 700)
    a = W.fit_for_block(name, settings, x, dates, block, bars_per_year=252, sealed_dates=[], kind="price_path")
    y = x.copy()
    y[block.start:] = np.random.default_rng(99).standard_normal(y[block.start:].shape) * 5
    b = W.fit_for_block(name, settings, y, dates, block, bars_per_year=252, sealed_dates=[], kind="price_path")
    assert a["ne"]["n_effective"] == b["ne"]["n_effective"]
    if not hasattr(a["fitted"], "params"):  # Resamplers: the rows they draw from and their draw weights.
        np.testing.assert_array_equal(a["fitted"].values, b["fitted"].values)
        np.testing.assert_array_equal(a["fitted"].probabilities, b["fitted"].probabilities)
        assert a["fitted"].values.shape[0] == block.start
        return
    pa, pb = a["fitted"].params, b["fitted"].params
    for key in pa:
        va, vb = pa[key], pb[key]
        if isinstance(va, np.ndarray):
            np.testing.assert_array_equal(va, vb)
        elif isinstance(va, (int, float)):
            assert va == vb


# ------------------------------------------------------------------------------------------ select, freeze, nulls
SEL = importlib.import_module("mc_generators.selection.select")


def _book_mean(generated, block):
    """A made-up statistic: mean of the first column (top-level, so it pickles for workers)."""
    return float(np.mean(generated[:, 0]))


def _selection(nulls):
    return {"montecarlo_version": 1, "kind": "price_path", "master_seed": 11, "no_null": None,
            "nulls": {n: {"settings": s, "rule": r} for n, (s, r) in nulls.items()}}


GBM = {"parameter_uncertainty": "fixed", "singular_covariance": "eigen"}


def test_blocks_by_calendar():
    dates = business_dates(600)
    blocks = SEL.make_blocks(dates, block="3M", fit_only="1Y")
    assert dates[blocks[0].start] >= "2011-01-04" and dates[blocks[0].start - 1] < "2011-01-04"
    assert all(a.end == b.start for a, b in zip(blocks, blocks[1:])) and blocks[-1].end == 600
    with pytest.raises(CheckFailure):
        SEL.make_blocks(dates, block="3 months", fit_only="1Y")


def test_edge_case_2_changed_selection_stops(tmp_path):
    sha = SEL.freeze({"a": 1, "nulls": {}}, tmp_path)
    assert SEL.load_frozen(tmp_path, sha) == {"a": 1, "nulls": {}}
    (tmp_path / SEL.SELECTION_FILE).write_text('{"a": 2, "nulls": {}}\n')
    with pytest.raises(CheckFailure):
        SEL.load_frozen(tmp_path, sha)


def test_edge_case_3_no_null_reads_s19():
    out = SEL.walk_forward_nulls({"kind": "price_path", "master_seed": 1, "nulls": {},
                                  "no_null": SEL.NO_NULL_TEXT + "; features: linked_assets"},
                                 np.zeros((10, 1)), business_dates(10), [], observed={}, statistic=_book_mean,
                                 bars_per_year=252, sealed_dates=[], k_cum=3, workers=1)
    assert out["rows"] == [] and out["no_null"].startswith(SEL.NO_NULL_TEXT)


def test_s24_same_results_at_one_and_four_workers_and_sensitivity_rows():
    x = _series(700) * 0.01
    dates = business_dates(700)
    blocks = SEL.make_blocks(dates, block="3M", fit_only="2Y")
    sel = _selection({"gbm": (GBM, {}), "block_bootstrap": ({"method": "stationary", "block_length": 6},
                                                             {"sensitivity_lengths": [3, 12]})})
    observed = {b.name: float(np.mean(x[b.start:b.end, 0])) for b in blocks}
    kw = dict(observed=observed, statistic=_book_mean, bars_per_year=252, sealed_dates=[], k_cum=4)
    one = SEL.walk_forward_nulls(sel, x, dates, blocks, workers=1, **kw)
    four = SEL.walk_forward_nulls(sel, x, dates, blocks, workers=4, **kw)
    assert one == four
    variants = {(r["generator"], r["variant"]) for r in one["rows"]}
    assert variants == {("gbm", "main"), ("block_bootstrap", "main"), ("block_bootstrap", "sensitivity_half"),
                        ("block_bootstrap", "sensitivity_double")}
    assert one["lines"]["alpha_k"] == pytest.approx(1 - 0.95 ** 0.25)
    for r in one["rows"]:
        assert (r["p_value"] is None) == (r["reason"] is not None)  # A result or a stated reason (S22).
        if r["p_value"] is not None:
            assert r["cap"] == D.sequential_cap(10, one["lines"]["alpha_k"])


# ------------------------------------------------------------------------------------------ feature recheck
def _recheck_selection(train_rows):
    feats = {f: {"present": False, "status": "tested"} for f in D.FEATURES}
    feats["few_assets"] = {"present": False, "status": "not_applicable"}
    sel = _selection({"gbm": (GBM, {})})
    sel.update(train={"rows": train_rows}, diagnosis={"features": feats},
               thresholds={f: {"value": 0.0} for f in D.FEATURES})
    return sel


def test_feature_recheck_flags_a_feature_that_appears_after_train_and_never_changes_the_selection():
    rng = np.random.default_rng(5)
    calm = 0.01 * rng.standard_normal((400, 1))
    clustered = 0.01 * garch_series(rng, 600, omega=0.02, alpha=0.25, beta=0.73)
    x = np.vstack([calm, clustered])
    dates = business_dates(x.shape[0])
    blocks = [W.Block("early", 400, 420), W.Block("late", 980, 1000)]
    sel = _recheck_selection(400)
    frozen = repr(sel)
    one = SEL.feature_recheck(sel, x, dates, blocks, sealed_dates=[], workers=1)
    assert repr(sel) == frozen  # A flag only (S1).
    assert set(one["skipped"]) == {"slow_signal", "few_assets"} and "clustering" in one["rechecked"]
    by = {r["block"]: r for r in one["blocks"]}
    assert by["early"]["last_date"] < dates[400] and by["late"]["last_date"] < dates[980]  # S8: rows before only.
    assert "clustering" not in by["early"]["new"]
    assert "clustering" in by["late"]["new"] and by["late"]["warning"].startswith("WARNING: ")
    assert one["warnings"]["late"] == by["late"]["warning"]
    assert SEL.feature_recheck(sel, x, dates, blocks, sealed_dates=[], workers=2) == one  # S24.


def test_feature_recheck_states_why_a_block_is_not_checked():
    sel = _recheck_selection(400)
    out = SEL.feature_recheck(sel, 0.01 * np.ones((60, 1)), business_dates(60), [W.Block("b", 30, 60)],
                              sealed_dates=[], workers=1)
    assert out["blocks"][0]["warning"] is None and "need at least 50" in out["blocks"][0]["reason"]


# ------------------------------------------------------------------------------------------ acceptance 4 (the rest)
F = importlib.import_module("mc_generators.known_answers.families")


def test_regimes_detected_and_not():
    """Two-state variance (sd ratio 3, the record's regimes family at strength 3) detected; one state not."""
    rng = np.random.default_rng(21)
    yes = D.regimes(_data(0.01 * F.regime_noise(rng, (1000, 1), 3.0)), master_seed=1)
    no = D.regimes(_data(0.01 * rng.standard_normal(1000)), master_seed=1)
    assert yes.significant is True and no.significant is False


def test_moving_correlation_detected_and_not():
    """DCC a = 0.10 (the record family's strongest strength) detected; a = 0 (constant correlation, same per-asset
    GARCH) not."""
    rng = np.random.default_rng(22)
    yes = D.moving_correlation(_data(0.01 * F.dcc_noise(rng, (1000, 5), 0.10)), master_seed=1)
    no = D.moving_correlation(_data(0.01 * F.dcc_noise(rng, (1000, 5), 0.0)), master_seed=1)
    assert yes.significant is True and no.significant is False


def test_long_memory_feature_detected_and_not():
    """The feature test itself (|returns|, m = floor(sqrt n), L1): the record family at d = 0.4 detected; i.i.d.
    noise with the same rows not."""
    rng = np.random.default_rng(23)
    yes = D.long_memory(_data(0.01 * F.long_memory_noise(rng, (F.LONG_ROWS, 1), 0.4)))
    no = D.long_memory(_data(0.01 * rng.standard_normal(F.LONG_ROWS)))
    assert yes.significant is True and no.significant is False
    assert yes.magnitude > no.magnitude


# ------------------------------------------------------------------------------------------ edge case 5 (planted rows)
def test_edge_case_5_planted_future_row_raises_before_any_fit(monkeypatch):
    """A row dated on the block's first date planted before the block, and a sealed row inside the fit rows: the
    walk-forward run raises Q6 before choosing N_e or fitting anything."""
    x = _series(400) * 0.01
    dates = business_dates(400)
    block = W.Block("b1", 300, 320)
    called = []
    monkeypatch.setattr(W, "choose_ne", lambda *a, **k: called.append(1))
    sel = _selection({"gbm": (GBM, {})})
    kw = dict(observed={"b1": 0.0}, statistic=_book_mean, bars_per_year=252, k_cum=1, workers=1)
    planted = list(dates)
    planted[299] = dates[300]  # The future row: dated on the block's first date, placed before it.
    with pytest.raises(CheckFailure) as err:
        SEL.walk_forward_nulls(sel, x, planted, [block], sealed_dates=[], **kw)
    assert err.value.rule_id == "Q6"
    with pytest.raises(CheckFailure) as err:
        SEL.walk_forward_nulls(sel, x, dates, [block], sealed_dates=[dates[100]], **kw)
    assert err.value.rule_id == "Q6"
    assert called == []


# ------------------------------------------------------------------------------------------ edge case 10
def test_edge_case_10_long_memory_and_block_methods(monkeypatch):
    """Without a long-memory record family, long memory makes the block methods ineligible (Lahiri 1993 via
    edge case 10); with one, the record decides (here it lets them through, and fails them at a stronger level)."""
    rec = _record({("long_memory", 0.4): ["block_bootstrap"]})
    out = E.eligible(_features(long_memory=0.15), rec, "price_path")  # Nearest at or above: 0.2, all fine.
    assert "block_bootstrap" in out["eligible"]
    assert out["generators"]["block_bootstrap"]["record_rows"]["long_memory"]["strength"] == 0.2
    out = E.eligible(_features(long_memory=0.35), rec, "price_path")  # 0.4: the record fails it.
    assert "block_bootstrap" not in out["eligible"]
    monkeypatch.setattr(E, "FAMILY_OF", {k: v for k, v in E.FAMILY_OF.items() if k != "long_memory"})
    out = E.eligible(_features(long_memory=0.15), rec, "price_path")
    assert "block_bootstrap" not in out["eligible"]
    assert "Lahiri 1993" in " ".join(out["generators"]["block_bootstrap"]["reasons"])


def test_a_panel_whose_mean_never_changes_has_no_time_series_feature():
    """Bucketed answers with fixed shares every date have the same cross-sectional mean every date: the series tests
    are not applicable (they used to divide by zero), the cross-sectional ones still run."""
    rng = np.random.default_rng(31)
    buckets = np.array([0.0, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 1.0])
    x = np.stack([rng.permutation(buckets) for _ in range(300)])
    data = _data(x, kind="panel")
    assert data.series() == []
    out = D.diagnose(data, thresholds={f: None for f in D.FEATURES}, master_seed=1)["features"]
    for f in D.SERIES_TESTS:
        assert out[f]["status"] == "not_applicable" and "no series varies" in out[f]["reason"]
    assert out["few_assets"]["status"] == "tested"
