import numpy as np
import pandas as pd

from signal_eval.panel import FieldSpec, SignalPanel

BUCKETS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
CUT = np.cumsum([0.05, 0.20, 0.50, 0.20, 0.05])


def bucketise(z: np.ndarray) -> np.ndarray:
    """Rank each row of z into the 5/20/50/20/5 percent buckets (ties broken by order, which is random for continuous z)."""
    r = (np.argsort(np.argsort(z, axis=1), axis=1) + 0.5) / z.shape[1]
    return BUCKETS[np.minimum(np.searchsorted(CUT, r, side="right"), 4)]


def dates_for(guard, names=("EXPLORE", "C1")):
    out = []
    for n in names:
        s = guard.by_name[n]
        out.append(pd.date_range(s.lo, s.hi - pd.Timedelta(days=1), freq="W-FRI"))
    return out[0].append(out[1:]) if len(out) > 1 else out[0]


def make_panel(guard, n_stocks=300, strength=0.0, seed=0, horizon=4, offset=1, baseline=None, group=None, names=("EXPLORE", "C1"),
               quality=None, specs_lag=0, extra_signals=None):
    rng = np.random.default_rng(seed)
    idx = dates_for(guard, names)
    cols = [f"s{i}" for i in range(n_stocks)]
    z = rng.normal(size=(len(idx), n_stocks))
    ans = pd.DataFrame(bucketise(z), idx, cols)
    u = (ans.to_numpy() - 0.5) / ans.to_numpy().std()
    u = (u - u.mean(1, keepdims=True)) / u.std(1, keepdims=True)
    sig = pd.DataFrame(strength * u + np.sqrt(1 - strength**2) * rng.normal(size=z.shape), idx, cols)
    sigs = {"signal": sig}
    specs = {"signal": FieldSpec(lag=specs_lag)}
    for k, f in (extra_signals or {}).items():
        sigs[k] = f(idx, cols)
        specs[k] = FieldSpec(lag=0)
    if baseline is not None:
        specs["baseline"] = FieldSpec(lag=0)
        baseline = baseline(idx, cols, ans, sig)
    return SignalPanel(signal=sigs, answer=ans, guard=guard, horizon=horizon, answer_start_offset=offset, freq="W-FRI",
                       answer_kind="supplied", specs=specs, baseline=baseline, group=group(idx, cols) if group else None,
                       quality=quality(idx, cols) if quality else None), sig, ans


ENGINE_KW = dict(nw_lag=4, step=1, seed=7, tripwire_z=4.0, ic_cap=0.2, neutralise_against=None, min_stocks=20, min_baseline_share=0.5)
