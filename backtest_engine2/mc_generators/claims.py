"""What each generator keeps and breaks: the one table that cards are written from and tests read.

SPEC acceptance 4: every claim names the measures that test it (`known_answers/keeps_breaks.py`).
A claim may apply only under some settings (for example asymmetry is kept only when it is on), so
each has a condition on the generator's settings. Card text is generated here and never written by hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

ALWAYS: Callable[[dict], bool] = lambda settings: True


@dataclass(frozen=True)
class Claim:
    generator: str
    side: str                    # "keeps" or "breaks"
    text: str
    measures: tuple[str, ...]    # names in known_answers.keeps_breaks.MEASURES
    when: Callable[[dict], bool] = ALWAYS
    source: str = ""

    @property
    def claim_id(self) -> str:
        return f"{self.generator}:{self.side}:{self.measures[0]}"


def _law(*laws: str) -> Callable[[dict], bool]:
    return lambda s: s.get("innovation") in laws


CLAIMS: tuple[Claim, ...] = (
    # ---------------------------------------------------------------- resamplers
    Claim("iid_resample", "keeps", "each date's whole cross-section", ("cross_section",), source="V6(1), H1"),
    Claim("iid_resample", "keeps", "each asset's marginal distribution, drift and volatility", ("marginal",),
          source="V6(1)"),
    Claim("iid_resample", "breaks", "all time order: autocorrelation and slow signals", ("time_order_broken",),
          source="G1, R1"),
    Claim("iid_resample", "breaks", "volatility clustering", ("clustering_broken",), source="G1"),
    Claim("permutation", "keeps", "each date's whole cross-section", ("cross_section",), source="R1, E5"),
    Claim("permutation", "keeps", "the exact set of observed rows (dates shuffled without replacement)",
          ("exact_values",), source="R1"),
    Claim("permutation", "breaks", "time order: autocorrelation and slow signals", ("time_order_broken",), source="R1"),
    Claim("permutation", "breaks", "volatility clustering", ("clustering_broken",), source="R1"),
    Claim("block_bootstrap", "keeps", "each date's whole cross-section", ("cross_section",), source="G1-G8"),
    Claim("block_bootstrap", "keeps", "dependence within blocks, at lags well below the block length",
          ("within_block_dependence",), source="G1-G8"),
    Claim("block_bootstrap", "breaks", "dependence across block joins, at lags beyond the block length",
          ("across_block_dependence_broken",), source="G1-G8"),
    # ---------------------------------------------------------------- i.i.d. path models
    Claim("gbm", "keeps", "the mean, variance and correlation of log returns", ("mean_cov",), source="P3-P5, P11"),
    Claim("gbm", "breaks", "fat tails", ("fat_tails_broken",), source="P9"),
    Claim("gbm", "breaks", "volatility clustering", ("clustering_broken",), source="P9"),
    Claim("gbm", "breaks", "asymmetry (skew)", ("skew_broken",), source="P4"),
    Claim("gbm", "breaks", "any certainty about the drift: the data barely pin it down (P11)",
          ("drift_uncertainty",), source="P11"),
    Claim("student_t", "keeps", "the mean and covariance", ("mean_cov",), source="M2, M4"),
    Claim("student_t", "keeps", "heavy tails", ("heavy_tails",), source="M2"),
    Claim("student_t", "keeps", "tail dependence between assets", ("tail_dependence",), source="M2"),
    Claim("student_t", "breaks", "volatility clustering (days are i.i.d.)", ("clustering_broken",), source="M4"),
    Claim("student_t", "breaks", "different tail weights per asset: one tail index for all", ("one_tail_index",),
          source="M2, M4"),
    Claim("student_t", "breaks", "asymmetry (skew)", ("skew_broken",), source="M4"),
    Claim("merton_jump", "keeps", "jumps: a Poisson number per step", ("jump_counts_poisson",), source="P8"),
    Claim("merton_jump", "keeps", "heavy tails", ("heavy_tails",), source="P8, P12"),
    Claim("merton_jump", "keeps", "skew with the sign of the mean jump", ("skew_kept",), source="P12"),
    Claim("merton_jump", "breaks", "volatility clustering", ("clustering_broken",), source="P9"),
    Claim("merton_jump", "breaks", "any certainty about the jump rate: it is poorly pinned down (P12)",
          ("jump_rate_spread",), source="P12"),
    # ---------------------------------------------------------------- volatility models
    Claim("garch", "keeps", "volatility clustering", ("clustering_kept",), source="V1"),
    Claim("garch", "keeps", "fat conditional tails, from the stated innovation law", ("conditional_tails",),
          when=_law("student_t", "resampled"), source="V3, V5"),
    Claim("garch", "keeps", "asymmetry: shocks of one sign raise later volatility more", ("asymmetry_kept",),
          when=lambda s: s.get("asymmetry") in ("positive", "negative"), source="V4"),
    Claim("garch", "keeps", "same-date dependence between assets' shocks (whole residual rows are redrawn)",
          ("same_date_shocks_kept",), when=_law("resampled"), source="V5, INFERENCE"),
    Claim("garch", "breaks", "links between assets (each asset is its own model)", ("cross_asset_broken",),
          when=_law("normal", "student_t"), source="SPEC 5.1"),
    Claim("garch", "breaks", "some persistence: fits are biased slightly below the data's (V9)",
          ("persistence_bias",), source="V9"),
    Claim("dcc", "keeps", "volatility clustering per asset", ("clustering_kept",), source="M1"),
    Claim("dcc", "keeps", "time-varying correlation", ("time_varying_correlation",), source="M1"),
    Claim("dcc", "breaks", "structural breaks in correlation, and anything else outside the model",
          ("correlation_break_missed",), source="M1, Engle 2002 7.3"),
    # ---------------------------------------------------------------- regimes
    Claim("regime_switch", "keeps", "regime persistence: calm and wild periods that last", ("regime_persistence",),
          source="S4, S5"),
    Claim("regime_switch", "keeps", "fat tails from mixing regimes", ("heavy_tails",), source="S6"),
    Claim("regime_switch", "breaks", "volatility clustering inside a regime", ("within_regime_clustering_broken",),
          source="S6"),
    Claim("regime_switch", "breaks", "slow decay of absolute-return autocorrelation: it decays exponentially",
          ("exponential_acf_decay",), source="S6"),
    Claim("regime_switch", "breaks", "any memory in how long a regime lasts: stays are geometric",
          ("geometric_sojourns",), source="S5"),
    # ---------------------------------------------------------------- ranking panels
    Claim("panel_date_blocks", "keeps", "same-date links between stocks", ("same_date_links",), source="K1"),
    Claim("panel_date_blocks", "keeps", "time structure inside a block", ("within_block_dependence",), source="K1"),
    Claim("panel_date_blocks", "breaks", "links across block joins", ("across_block_dependence_broken",), source="K1"),
    Claim("panel_stock_resample", "keeps", "each stock's own history", ("stock_history",), source="K2, H1"),
    Claim("panel_stock_resample", "breaks", "stocks' shared exposure to dates; bands may be too narrow (H3)",
          ("same_date_links_broken",), source="K2, H3"),
    Claim("panel_two_way", "keeps", "clustering by stock and by date, under Menzel's additive model",
          ("two_way_effects",), source="K3"),
    Claim("panel_two_way", "breaks", "time order: dates are treated as exchangeable (K4)", ("time_order_broken",),
          source="K4"),
)

GENERATORS = tuple(dict.fromkeys(claim.generator for claim in CLAIMS))


def claims_for(name: str, settings: dict) -> list[Claim]:
    found = [claim for claim in CLAIMS if claim.generator == name]
    if not found:
        raise KeyError(f"no claims table for generator {name!r}")
    return [claim for claim in found if claim.when(settings)]


def card_text(name: str, settings: dict) -> tuple[str, str]:
    """(keeps, breaks) for the card, in table order."""
    chosen = claims_for(name, settings)
    keeps = "; ".join(c.text for c in chosen if c.side == "keeps") or "nothing claimed"
    breaks = "; ".join(c.text for c in chosen if c.side == "breaks") or "nothing claimed"
    return keeps, breaks
