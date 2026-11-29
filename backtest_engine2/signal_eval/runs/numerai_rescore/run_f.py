"""Acceptance F: re-score the five Numerai candidates with signal_eval. Run from backtest_engine2:  python signal_eval/runs/numerai_rescore/run_f.py
TEST is sealed and never loaded. Only C1, C2, C3 and VAL are read."""
import json
import os
import sys
import time

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")
sys.path.insert(0, r"C:\Users\User\eda-routine")

import numpy as np
import pandas as pd

import eda_guard as G
from signal_eval import metrics as M
from signal_eval.engine import ScoreEngine
from signal_eval.guard import Guard
from signal_eval.panel import FieldSpec, SignalPanel
from signal_eval.pipeline.construct import CompositeBuilder
from signal_eval.registry import Registry
from signal_eval.signal import NamedFeature
from signal_eval.signal_hygiene import constant_dates

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\Users\User\eda-routine\data\numerai_v6_train_2003-2018"
FT, BENCH = DATA + r"\features_targets.parquet", DATA + r"\benchmark.parquet"
RUN = r"C:\Users\User\eda-routine\runs\2026-10-29_numerai-v6-confounders"
FEAT = r"C:\Users\User\eda-routine\features"
TARGET = "target_jupiter_60"
LOG = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---- 1. SPLITS from the run's declared file; TEST sealed
sp = json.load(open(DATA + r"\SPLITS.json"))
doc = {"slices": [dict(name=s["name"], sealed=False, **{"from": s["from"], "to_exclusive": s["to_exclusive"]}) for s in sp["slices"]]}
doc["slices"].append(dict(name="TEST", sealed=True, **{"from": "2019-01-04", "to_exclusive": "2100-01-01"}))
SPL = os.path.join(OUT, "SPLITS_signal_eval.json")
json.dump(doc, open(SPL, "w"), indent=1)
guard = Guard(SPL, log_path=os.path.join(OUT, "guard_log.jsonl"))
LOG("splits sha", guard.splits_sha256)
SLICES = ["C1", "C2", "C3", "VAL"]
BLOCK = {s["name"]: (pd.Timestamp(s["from"]), pd.Timestamp(s["last_friday"]) + pd.Timedelta(hours=23, minutes=59, seconds=59)) for s in sp["slices"]}


def load(cols, sl, cell, path=FT):
    lo, hi = BLOCK[sl]
    decl = {"instrument": "Numerai v6 stock-Friday panel (anonymous features, rank-bucket answers)", "venue": "Numerai (cleaned bundle numerai_v6_train_2003-2018)",
            "time_col": "date", "columns": {c: "other" for c in dict.fromkeys(list(cols) + ["date"])}}
    df = G.load(path, OUT, cell, decl, use=[c for c in cols if c != "date"], train_lo=lo, train_hi=hi, read_only_used=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---- 2. keys per slice
DEC = ["feature_momentum_52w_factor", "feature_market_cap_factor"]
keys = {}
for sl in SLICES:
    k = load(["numerai_ticker", "feature_country", TARGET] + DEC + ["date"], sl, f"keys_{sl}")
    b = load(["numerai_ticker", "lgbm_jupiter_60", "date"], sl, f"bench_{sl}", path=BENCH)
    k = k.merge(b, on=["numerai_ticker", "date"], how="left")
    guard.check("load", pd.DatetimeIndex(k["date"].unique()))
    keys[sl] = k
    LOG(sl, len(k), "rows", k["date"].nunique(), "dates")
dates = pd.DatetimeIndex(sorted(set().union(*[set(k["date"]) for k in keys.values()])))
tick = pd.Index(sorted(set().union(*[set(k["numerai_ticker"]) for k in keys.values()])))
for sl, k in keys.items():
    k["di"] = dates.get_indexer(k["date"])
    k["ti"] = tick.get_indexer(k["numerai_ticker"])


def wide(col_by_slice):
    a = np.full((len(dates), len(tick)), np.nan)
    for sl in SLICES:
        k = keys[sl]
        a[k["di"].to_numpy(), k["ti"].to_numpy()] = col_by_slice(sl)
    return pd.DataFrame(a, dates, tick)


answer = wide(lambda s: keys[s][TARGET].to_numpy(float))
baseline = wide(lambda s: keys[s]["lgbm_jupiter_60"].to_numpy(float))
f1 = wide(lambda s: keys[s]["feature_momentum_52w_factor"].to_numpy(float))
f2 = wide(lambda s: keys[s]["feature_market_cap_factor"].to_numpy(float))
LOG("wide frames", answer.shape)

# ---- 3. composites, one member column at a time, batches of 60
members = {f: json.load(open(rf"{FEAT}\{f}_members.json")) for f in ("f012", "f013", "f014")}
builders = {f: CompositeBuilder(len(m), dates, tick) for f, m in members.items()}
union = sorted(set().union(*[set(m) for m in members.values()]))
for sl in SLICES:
    k = keys[sl]
    sub_dates = pd.DatetimeIndex(sorted(k["date"].unique()))
    sub_cols = tick  # slice frames carry every ticker; absent stock-dates stay NaN and rank-skip
comp_acc = {f: np.zeros((len(dates), len(tick))) for f in members}
for bi in range(0, len(union), 60):
    cols = union[bi:bi + 60]
    for sl in SLICES:
        X = load(["numerai_ticker"] + cols + ["date"], sl, f"members_{sl}_b{bi // 60}")
        k = keys[sl]
        assert (X["numerai_ticker"].to_numpy() == k["numerai_ticker"].to_numpy()).all() and (X["date"].to_numpy() == k["date"].to_numpy()).all()
        di, ti = k["di"].to_numpy(), k["ti"].to_numpy()
        for c in cols:
            a = np.full((len(dates), len(tick)), np.nan)
            a[di, ti] = X[c].to_numpy(float)
            fr = pd.DataFrame(a, dates, tick)
            fr_sl = fr.loc[sorted(set(k["date"]))]
            from signal_eval._rank import avg_rank
            R = avg_rank(fr_sl.to_numpy())
            R = R - np.nanmean(R, axis=1, keepdims=True)
            rows = dates.get_indexer(fr_sl.index)
            for f, m in members.items():
                if c in m:
                    comp_acc[f][rows] += m[c] * np.nan_to_num(R)
        del X
    LOG("member batch", bi // 60 + 1, "of", int(np.ceil(len(union) / 60)))
comps = {}
for f, m in members.items():
    c = pd.DataFrame(comp_acc[f] / len(m), dates, tick)
    c = c.where(answer.notna() | True)  # composite exists only where the stock-date exists
    present = answer.notna() | baseline.notna() | f1.notna() | f2.notna()
    comps[f] = c.where(present)
frames = {"F1": f1, "F2": f2, "F3": comps["f012"], "F4": comps["f013"], "F5": comps["f014"]}

# ---- 4. panel and engine
panel = SignalPanel(signal=frames, answer=answer, guard=guard, horizon=12, answer_start_offset=1, freq="W-FRI", answer_kind="supplied",
                    specs={**{k: FieldSpec(lag=0) for k in frames}, "baseline": FieldSpec(lag=0)}, baseline=baseline,
                    answer_values=[0, 0.25, 0.5, 0.75, 1])
census = panel.checklist("F1")
LOG("checklist", json.dumps({k: census[k] for k in ("n_dates", "n_stocks", "stocks_per_date", "constant_signal_dates", "answer_value_set")}, default=str))
KW = dict(nw_lag=12, step=1, seed=11, tripwire_z=4.0, ic_cap=0.2, neutralise_against=None, min_stocks=20, min_baseline_share=0.5)
EXPECT = {"F1": [0.0151, 0.0086, 0.0096, 0.0017], "F2": [0.0087, 0.0065, 0.0073, 0.0075], "F3": [0.0084, 0.0085, 0.0127, 0.0130],
          "F4": [0.0071, 0.0083, 0.0085, 0.0044], "F5": [0.0184, 0.0117, 0.0069, 0.0078]}
reg = Registry(os.path.join(OUT, "registry_d57"))
rows, texts = [], []
for name in frames:
    sig = NamedFeature(name, sign=1, min_history=0)
    res = ScoreEngine(panel, sig, **KW).run(SLICES)
    texts.append(f"== {name}\n" + res.report_text())
    for sl, exp in zip(SLICES, EXPECT[name]):
        c = res.card(sl)
        rows.append(dict(idea=name, block=sl, new_extra=c["extra_mean"], report_extra=exp, diff=c["extra_mean"] - exp, extra_t=c["extra_t"],
                         extra_n_eff=c["extra_n_eff"], extra_t_bar=c["extra_t_bar"], extra_p_fixed_b=c["extra_p_fixed_b"], extra_p_signflip=c["extra_p_signflip"],
                         t_bar=c["t_bar"], p_fixed_b=c["p_fixed_b"], p_signflip=c["p_signflip"], own_score=c["mean_score"], own_t=c["t"], n_eff=c["n_eff"], dates=c["n_scored_dates"]))
    for sl in SLICES:
        c = res.card(sl)
        reg.log(spec_sha256=sig.spec_sha256(), engine_config=dict(KW, block=sl), splitter_sha=guard.splits_sha256, splits_sha256=guard.splits_sha256,
                data_sha=panel.data_sha(), ic_series=res.ic_series(sl), card=c, tripwire_flagged=res.tripwire[sl]["flagged"],
                guard_log_hash=guard.log_hash(), family="numerai_v6_rescore", committed=True, rule_file=rf"{RUN}\candidates\{name}.md")
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "F_table.csv"), index=False)
open(os.path.join(OUT, "RESULTS.txt"), "w", encoding="utf-8").write("\n\n".join(texts))
pd.set_option("display.width", 200)
print(tab.round(5).to_string())
print("max abs diff", tab["diff"].abs().max())
