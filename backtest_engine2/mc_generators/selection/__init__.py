"""Agent-run generator selection (selection/SPEC.md): diagnose TRAIN features, choose generators eligible from
the known-answer record, choose their settings by stated tests, freeze, and run every eligible null walk forward."""
from .diagnose import FEATURES, TrainData, diagnose, train_data
from .eligibility import eligible, load_record, thresholds
from .settings import choose_settings
from .select import (MONTECARLO_VERSION, NO_NULL_TEXT, SELECTION_FILE, feature_recheck, freeze, load_frozen,
                     make_blocks, select, sidak_bar, walk_forward_nulls)

__all__ = ["FEATURES", "MONTECARLO_VERSION", "NO_NULL_TEXT", "SELECTION_FILE", "TrainData", "choose_settings",
           "diagnose", "eligible", "feature_recheck", "freeze", "load_frozen", "load_record", "make_blocks", "select", "sidak_bar",
           "thresholds", "train_data", "walk_forward_nulls"]
