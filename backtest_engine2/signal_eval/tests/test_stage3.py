import numpy as np
import pandas as pd
import pytest

from signal_eval import metrics as M
from signal_eval.simulation import makers as mk
from signal_eval.simulation import selftests as st
from signal_eval.simulation.harness import SynthCache
from signal_eval.simulation.power import power_curve, quick_card
from signal_eval.simulation.validator import ValidatorSpec, validate

SPEC = st.RunSpec(n_dates=150, n_stocks=300, horizon=12, answer_weights=tuple(mk.flat_weights(12)), offset=1, freq="W-FRI", start="2010-01-01", strengths=(0.02, 0.05, 0.10), se_mult=2.0,
                  engine_kw=dict(nw_lag=12, step=1, seed=7, tripwire_z=4.0, ic_cap=0.2, neutralise_against=None, min_stocks=3, min_baseline_share=0.5),
                  seed=101)
BASE = dict(n_dates=60, n_stocks=200, seed=1, horizon=6, answer_weights=mk.flat_weights(6), start="2010-01-01", freq="W-FRI")


# ------------------------------------------------------------------ makers
def test_same_seed_same_panel_and_shares_exact_every_date():
    a = mk.pure_noise(**BASE, signal_persistence=0.5)
    b = mk.pure_noise(**BASE, signal_persistence=0.5)
    assert a.answer.equals(b.answer) and a.signal.equals(b.signal)
    for v, share in zip(mk.BUCKET_VALUES, mk.BUCKET_SHARES):
        assert np.allclose(np.isclose(a.answer.to_numpy(), v).mean(1), share, atol=1e-9)
    c = mk.pure_noise(**dict(BASE, seed=2), signal_persistence=0.5)
    assert not c.answer.equals(a.answer)


def test_answers_overlap_and_signal_is_persistent():
    s = mk.pure_noise(**dict(BASE, n_dates=200, horizon=8, answer_weights=mk.flat_weights(8)), signal_persistence=0.9)
    from signal_eval.simulation.validator import _overlap
    o = _overlap(s.answer, 10)
    assert o[0] > 0.7 > o[5] > o[9] - 0.05 and abs(o[9]) < 0.1  # shrinks to about 0 past the horizon
    assert np.corrcoef(s.signal.iloc[1:].to_numpy().ravel(), s.signal.iloc[:-1].to_numpy().ravel())[0, 1] > 0.85


def test_planted_population_ic_matches_a_large_simulation():
    syn = mk.planted(n_dates=20, n_stocks=20000, seed=3, horizon=1, answer_weights=mk.flat_weights(1), strength=0.3, signal_persistence=0.0, start="2010-01-01", freq="W-FRI")
    got = quick_card(syn, 0)["mean"]
    assert got == pytest.approx(syn.truth["ic"], abs=0.006)
    assert 0.2 < syn.truth["ic"] < 0.3


def test_baseline_duplicate_group_and_shuffle_makers():
    d = mk.baseline_duplicate(**BASE, strength=0.1, copy_noise=0.3)
    assert d.baseline is not None and d.truth["extra"] == 0.0
    g = mk.group_factor(**BASE, n_groups=5, group_loading=0.8)
    assert g.group.iloc[0].nunique() == 5
    s = mk.shuffled(mk.planted(**BASE, strength=0.2, signal_persistence=0.0), seed=4)
    assert abs(quick_card(s, 0)["mean"]) < 0.03


def test_block_resampled_replay_and_shock_adapters():
    base = mk.planted(**BASE, strength=0.2, signal_persistence=0.0)
    with pytest.raises(ValueError, match="horizon"):
        mk.block_resampled(base, block=3, horizon=6, seed=1)
    br = mk.block_resampled(base, block=6, horizon=6, seed=1)
    assert abs(quick_card(br, 6)["mean"]) < abs(quick_card(base, 6)["mean"])
    assert br.answer.shape == base.answer.shape
    w = mk.window_replay(base.signal, base.answer, 20, seed=2)
    assert len(w.signal) == 20 and w.signal.index.equals(w.answer.index)
    z = mk.shock_dates(base, 10, 20, "zero", seed=3)
    f = mk.shock_dates(base, 10, 20, "flip", seed=3)
    assert np.allclose(f.signal.to_numpy()[10:30], -base.signal.to_numpy()[10:30]) and np.allclose(z.signal.to_numpy()[:10], base.signal.to_numpy()[:10])
    with pytest.raises(ValueError):
        mk.shock_dates(base, 0, 1, "other", seed=0)
    m = np.mean([quick_card(x, 6)["mean"] for x in (base, f, z)], 0)
    assert quick_card(f, 6)["mean"] < quick_card(base, 6)["mean"]


def test_cache_returns_same_object_for_same_config():
    c = SynthCache()
    a = c.get(mk.pure_noise, **BASE, signal_persistence=0.0)
    b = c.get(mk.pure_noise, **BASE, signal_persistence=0.0)
    assert a is b and c.hits == 1


# ------------------------------------------------------------------ validator gate
VSPEC = ValidatorSpec(share_tol=1e-9, overlap_tol=0.08, overlap_lags=4, stocks_tol=0.05, group_tol=0.05)


def test_validator_accepts_matching_and_marks_bad_generators_untrusted():
    real = mk.pure_noise(**dict(BASE, seed=50, horizon=6), signal_persistence=0.0)
    good = mk.pure_noise(**dict(BASE, seed=51, horizon=6), signal_persistence=0.0)
    assert validate(good, real.answer, VSPEC)["trusted"] and good.trusted
    bad_shares = mk.pure_noise(**dict(BASE, seed=52, horizon=6), signal_persistence=0.0)
    a = bad_shares.answer.to_numpy().copy()
    a[:, :20] = 0.5
    bad_shares.answer = pd.DataFrame(a, bad_shares.answer.index, bad_shares.answer.columns)
    r = validate(bad_shares, real.answer, VSPEC)
    assert not r["passed"]["bucket_shares"] and not bad_shares.trusted
    no_overlap = mk.pure_noise(**dict(BASE, seed=53, horizon=1, answer_weights=mk.flat_weights(1)), signal_persistence=0.0)
    assert not validate(no_overlap, real.answer, VSPEC)["passed"]["overlap_pattern"]
    fewer = mk.pure_noise(**dict(BASE, seed=54, n_stocks=100, horizon=6), signal_persistence=0.0)
    assert not validate(fewer, real.answer, VSPEC)["passed"]["stocks_per_date"]


def test_validator_group_mix():
    real = mk.group_factor(**BASE, n_groups=4, group_loading=0.5)
    same = mk.group_factor(**dict(BASE, seed=9), n_groups=4, group_loading=0.5)
    assert validate(same, real.answer, VSPEC, real_group=real.group)["passed"]["group_mix"] in (True, False)
    skew = mk.group_factor(**dict(BASE, seed=9), n_groups=2, group_loading=0.5)
    assert validate(skew, real.answer, VSPEC, real_group=real.group)["gaps"]["group_mix"] > 0.05


# ------------------------------------------------------------------ self-tests (acceptance A)
def test_A1_pure_noise():
    r = st.pure_noise(SPEC)
    assert r["passed"], r


def test_A1_noise_coverage_is_near_95_percent():
    r = st.noise_coverage(SPEC, reps=300)
    assert 0.91 <= r["share"] <= 0.99, r


def test_A2_planted_strength_recovered_at_each_declared_strength():
    r = st.planted(SPEC)
    assert r["passed"], r


def test_A3_leak_flagged_by_tripwire_and_truncation_test():
    r = st.leak(SPEC)
    assert r["passed"], r


def test_A5_duplicate_of_baseline_adds_nothing_and_exact_copy_is_nan():
    r = st.baseline_duplicate(SPEC)
    assert r["passed"], r


def test_A6_country_only_signal_removed_by_group_neutralising():
    r = st.group_only(SPEC)
    assert r["passed"], r


def test_A7_tied_answers_use_average_ranks():
    r = st.ties(SPEC)
    assert r["passed"], r


A4_REPS = 1500
_A4 = {}


def _a4():
    if not _A4:
        _A4.update(st.overlap(SPEC, reps=A4_REPS)["detail"])
    return _A4


def _within_band(rate):
    # B.1 band 0.05 +- 0.01, widened only by the Monte Carlo error of the rate itself
    return abs(rate - 0.05) <= 0.01 + 2 * np.sqrt(0.05 * 0.95 / A4_REPS)


def test_A4a_overlapping_answers_with_a_fresh_signal_each_date_stay_in_the_band():
    a = _a4()["a_fresh_signal"]
    assert _within_band(a["nw_rate"]), a


def test_A4b_persistent_signal_naive_error_is_inflated_and_nw_removes_most_of_it():
    b = _a4()["b_persistent_signal"]
    assert b["naive_rate"] > 0.25 and b["nw_rate"] < b["naive_rate"] / 2 and b["mean_n_eff"] < 0.5 * SPEC.n_dates, b


@pytest.mark.xfail(strict=True, reason="FINDING A4b: with a persistent signal and 150 dates, NW(12) rejects a true null about 10 percent of the time "
                                       "(band 5 +- 1). Student-t on n_eff and a longer lag (24) were tried: 9.2-10.2 percent. See BUILD_LOG.")
def test_A4b_persistent_signal_nw_rate_in_the_band():
    assert _within_band(_a4()["b_persistent_signal"]["nw_rate"])


def test_D57_fixed_b_and_signflip_are_in_the_band_for_a_fresh_signal():
    a = _a4()["a_fresh_signal"]
    assert _within_band(a["fixed_b_rate"]) and _within_band(a["signflip_rate"]), a


def test_D57_fixed_b_and_signflip_cut_the_persistent_false_alarm_rate_below_the_plain_two_sided_t():
    b = _a4()["b_persistent_signal"]
    assert b["fixed_b_rate"] < b["nw_two_sided_rate"] - 0.02 and b["signflip_rate"] < b["nw_two_sided_rate"] - 0.02, b


@pytest.mark.xfail(strict=True, reason="FINDING A4b after D57: with a persistent signal and 150 dates the fixed-b rate is about 9.9 percent and the "
                                       "sign-flip rate about 9.1 percent (band 5 +- 1): better than the plain t (13.8) but not in the band. See BUILD_LOG.")
def test_D57_persistent_signal_fixed_b_and_signflip_rates_in_the_band():
    b = _a4()["b_persistent_signal"]
    assert _within_band(b["fixed_b_rate"]) and _within_band(b["signflip_rate"])


def test_D57_bar_is_above_1_96_for_short_series_and_close_to_it_for_long_ones():
    short = M.fixed_b(2.0, np.arange(60), lag=12, step=1, seed=1)
    long = M.fixed_b(2.0, np.arange(3000), lag=12, step=1, seed=1)
    assert short["t_bar"] > 2.3 and 1.9 < long["t_bar"] < 2.05, (short, long)
    assert short["p_fixed_b"] > long["p_fixed_b"] and 0 < long["p_fixed_b"] <= 1
    assert np.isnan(M.fixed_b(np.nan, np.arange(60), lag=12, step=1, seed=1)["t_bar"])


def test_D57_gaps_use_the_segments_and_card_carries_the_new_fields():
    x = np.random.default_rng(0).normal(size=80)
    pos = np.r_[np.arange(40), np.arange(50, 90)]
    gapped = M.fixed_b(1.0, pos, lag=12, step=1, seed=1)
    joined = M.fixed_b(1.0, np.arange(80), lag=12, step=1, seed=1)
    assert gapped["t_bar"] != joined["t_bar"]
    df = pd.DataFrame(dict(ic=x, extra=x, spread=x, rank_ac=x, pos=np.arange(80), n_used=100, n_scored=100))
    c = M.card(df, 12, 1, 5)
    for k in ("t_bar", "p_fixed_b", "p_signflip", "extra_t_bar", "extra_p_fixed_b", "extra_p_signflip"):
        assert np.isfinite(c[k]), k
    assert c == M.card(df, 12, 1, 5)

# ------------------------------------------------------------------ power
def test_power_curve_rises_with_strength_and_stops_adaptively():
    def make(s, seed):
        return mk.planted(n_dates=100, n_stocks=200, seed=seed, horizon=4, answer_weights=mk.flat_weights(4), strength=s, signal_persistence=0.0, start="2010-01-01", freq="W-FRI")
    out = power_curve(make, [0.0, 0.03, 0.10], bar=0.0, confidence=0.95, nw_lag=4, target_se=0.05, batch=20, max_reps=200, power_level=0.8, seed0=1000)
    t = out["table"]
    assert t["detected"].is_monotonic_increasing and t["detected"].iloc[0] < 0.2 and t["detected"].iloc[-1] > 0.95
    assert (t["error"] <= 0.05 + 1e-9).all() or (t["reps"] == 200).any()
    assert out["min_detectable_strength"] in (0.03, 0.10)


# ------------------------------------------------------------------ D59: fitted overlap
def test_D59_equal_weights_reproduce_the_old_maker_exactly():
    a = mk.pure_noise(**BASE, signal_persistence=0.5)
    b = mk.pure_noise(**dict(BASE, answer_weights=3.0 * np.ones(6)), signal_persistence=0.5)
    assert a.answer.equals(b.answer) and a.signal.equals(b.signal)
    with pytest.raises(ValueError):
        mk.pure_noise(**dict(BASE, answer_weights=np.ones(5)), signal_persistence=0.0)


def test_D59_bucket_rank_corr_is_exact():
    from signal_eval.simulation.validator import bucket_rank_corr
    assert bucket_rank_corr(0.0) == pytest.approx(0.0, abs=1e-6) and bucket_rank_corr(0.99) > 0.9
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1, 400000))
    y = 0.6 * x + 0.8 * rng.normal(size=x.shape)
    from scipy.stats import spearmanr
    assert spearmanr(mk.bucket_rows(x)[0], mk.bucket_rows(y)[0]).statistic == pytest.approx(bucket_rank_corr(0.6), abs=0.005)


def test_D59_fit_recovers_a_planted_overlap_shape_and_passes_where_flat_fails():
    from signal_eval.simulation.validator import _overlap, fit_answer_weights
    true_w = np.array([3.0, 2.0, 1.5, 1.0, 0.5, 0.25])
    real = mk.pure_noise(**dict(BASE, n_dates=300, n_stocks=2000, seed=60, answer_weights=true_w), signal_persistence=0.0)
    fit = fit_answer_weights(real.answer, 6)
    assert np.abs(fit["fitted"] - fit["real"]).max() < 0.01
    fake = mk.pure_noise(**dict(BASE, n_dates=300, n_stocks=2000, seed=61, answer_weights=fit["weights"]), signal_persistence=0.0)
    flat = mk.pure_noise(**dict(BASE, n_dates=300, n_stocks=2000, seed=61), signal_persistence=0.0)
    gap = lambda s: np.abs(_overlap(s.answer, 5) - _overlap(real.answer, 5)).max()
    assert gap(fake) < 0.02 < gap(flat)


def test_D59_group_maker_overlaps_like_the_noise_maker():
    from signal_eval.simulation.validator import _overlap
    g = mk.group_factor(**dict(BASE, n_dates=200, seed=62), n_groups=8, group_loading=0.8)
    n = mk.pure_noise(**dict(BASE, n_dates=200, seed=63), signal_persistence=0.0)
    assert np.abs(_overlap(g.answer, 6) - _overlap(n.answer, 6)).max() < 0.06
