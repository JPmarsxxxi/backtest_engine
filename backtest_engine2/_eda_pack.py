"""Build the EDA PACK — one pre-computed exploratory summary of everything banked, which every
lens then reads through its own perspective.

Design constraints:
  * It ASSERTS NOTHING. Every line is a measurement. No priors, no expected effects, no verdicts.
    A lens must cite a number from this pack to propose anything (finding-alphas/lenses.md rule 2).
  * It is the SAME for every lens. Any difference in what the lenses propose therefore comes from
    the perspective, not from different evidence — which is the thing being tested.
  * Compact enough to fit in a prompt, rich enough to point at something specific.
  * Discovery sample only. `--split-end` seals the rest; omit for synthetic input.

Measured per instrument family: return scale by horizon, sign-persistence by horizon, distribution
shape, intraday/weekday structure, and — where BID/ASK exists — the real cost and how behaviour
differs across measured liquidity states.
"""
import argparse
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
OUT_MD = os.path.join(DATA, "eda_pack.md")
L = []


def say(s=""):
    L.append(s)
    print(s)


def _ts(df):
    """These 1-min files carry open_time as a column over a RangeIndex."""
    if "open_time" in df.columns:
        t = pd.to_datetime(df.open_time, unit="ms", utc=True, errors="coerce")
        if t.isna().all():
            t = pd.to_datetime(df.open_time, utc=True, errors="coerce")
        return df.set_index(t)
    if not isinstance(df.index, pd.DatetimeIndex):
        return None
    return df


def ret_profile(mid, horizons, label, half_bp=None):
    """Scale, sign-persistence and shape of returns, horizon by horizon."""
    rows = []
    for q in horizons:
        m = mid.iloc[::q]
        r = (m.pct_change() * BP).dropna()
        if len(r) < 500:
            continue
        nx = r.shift(-1).dropna()
        r0 = r.loc[nx.index]
        persist = float((np.sign(r0) * nx).mean())      # >0 continuation, <0 reversion, in bp
        se = float(nx.std() / np.sqrt(len(nx)))
        rows.append({
            "horizon": q, "n": len(r), "vol_bp": float(r.std()),
            "persist_bp": persist, "persist_t": persist / se if se else np.nan,
            "ac1": float(r.autocorr(1)) if len(r) > 10 else np.nan,
            "skew": float(r.skew()), "kurt": float(r.kurt()),
            "half_bp": float(half_bp.median()) if half_bp is not None else np.nan,
        })
    return pd.DataFrame(rows)


def fx_section(split_end, horizons=(1, 5, 15, 30, 60, 240)):
    pairs = sorted({os.path.basename(f).replace("_bid_1m.parquet", "")
                    for f in glob.glob(os.path.join(DATA, "*_bid_1m.parquet"))})
    if not pairs:
        return
    say("\n## FX majors — 1-min, with MEASURED bid/ask\n")
    allp = []
    for p in pairs:
        try:
            b = _ts(pd.read_parquet(os.path.join(DATA, f"{p}_bid_1m.parquet"))).close
            a = _ts(pd.read_parquet(os.path.join(DATA, f"{p}_ask_1m.parquet"))).close
        except Exception as e:
            say(f"  {p.upper()}: SKIP {type(e).__name__}")
            continue
        d = pd.concat([b.rename("bid"), a.rename("ask")], axis=1).dropna()
        d = d[d.ask > d.bid]
        if split_end is not None:
            d = d[d.index <= split_end]
        mid = (d.bid + d.ask) / 2
        half = (d.ask - d.bid) / 2 / mid * BP
        prof = ret_profile(mid, horizons, p, half)
        prof.insert(0, "instrument", p.upper())
        allp.append(prof)
        # intraday shape of cost and of volatility
        hr = pd.DataFrame({"h": mid.index.hour, "sp": half.values,
                           "rv": (mid.pct_change() * BP).abs().values}).groupby("h").median()
        say(f"### {p.upper()}  n={len(d):,}  {d.index.min().date()}..{d.index.max().date()}  "
            f"median half-spread {half.median():.3f} bp")
        say("  horizon  vol_bp  persist_bp  persist_t     ac1    skew    kurt")
        for _, r in prof.iterrows():
            say(f"  {int(r.horizon):>6d}m {r.vol_bp:>7.2f} {r.persist_bp:>+11.4f} "
                f"{r.persist_t:>+10.2f} {r.ac1:>+7.4f} {r['skew']:>+7.2f} {r['kurt']:>7.1f}")
        say(f"  half-spread by UTC hour (median bp): "
            f"{ {int(k): round(v, 3) for k, v in hr.sp.items()} }")
        say(f"  |1-min move| by UTC hour (median bp): "
            f"{ {int(k): round(v, 3) for k, v in hr.rv.items()} }")
        # behaviour across MEASURED liquidity states, 60-min horizon
        q = 60
        m2, h2 = mid.iloc[::q], half.iloc[::q]
        r2 = (m2.pct_change() * BP).dropna()
        h2 = h2.reindex(r2.index)
        nx = r2.shift(-1)
        ok = nx.notna() & h2.notna()
        st = pd.qcut(h2[ok], 5, labels=False, duplicates="drop")
        line = []
        for s in sorted(pd.unique(st.dropna())):
            sel = st == s
            # FORWARD vol, not the vol of the return INTO t. The first version of this pack
            # reported r2 (the return ENDING at t), which is contemporaneous with the spread
            # quintile and therefore close to tautological — a wide spread accompanies a big move
            # that just happened. Caught 2026-08-15 by the underwriter lens auditing the pack it
            # had been given. Measured difference on USDJPY q0->q4: backward 9.9->19.3 (1.95x)
            # vs FORWARD 11.8->16.3 (1.38x) — the effect is real but was overstated by ~half.
            line.append(f"q{int(s)}: persist {float((np.sign(r2[ok][sel]) * nx[ok][sel]).mean()):+.4f}bp "
                        f"fwd_vol {float(nx[ok][sel].std()):.1f} "
                        f"past_vol {float(r2[ok][sel].std()):.1f} "
                        f"sprd {float(h2[ok][sel].median()):.3f}")
        say(f"  60-min behaviour by MEASURED spread quintile at t "
            f"(fwd_vol = vol of the return AFTER t, which is the one that matters): "
            + " | ".join(line))
        say()
    if allp:
        pd.concat(allp).to_parquet(os.path.join(DATA, "eda_pack_fx.parquet"))


def daily_section(path, title, split_end, vol_path=None):
    try:
        px = pd.read_parquet(path)
    except Exception as e:
        say(f"\n## {title}: UNAVAILABLE ({type(e).__name__})")
        return
    say(f"\n## {title}\n")
    if isinstance(px.columns, pd.MultiIndex):
        names = list(dict.fromkeys(px.columns.get_level_values(0)))
        close = pd.DataFrame({n: px[n]["close"] for n in names if "close" in px[n].columns})
        opn = pd.DataFrame({n: px[n]["open"] for n in names if "open" in px[n].columns})
    else:
        close, opn = px, None
    if split_end is not None:
        close = close[close.index <= split_end.tz_localize(None)]
        if opn is not None:
            opn = opn[opn.index <= split_end.tz_localize(None)]
    r = close.pct_change() * BP
    say(f"  names {close.shape[1]}   rows {close.shape[0]}   "
        f"{close.index.min().date()}..{close.index.max().date()}")
    say(f"  daily vol (median across names) {r.std().median():.0f} bp   "
        f"cross-sectional dispersion (median daily sd across names) {r.std(axis=1).median():.0f} bp")
    say(f"  mean pairwise correlation {r.corr().values[np.triu_indices(r.shape[1], 1)].mean():.3f}")
    say(f"  skew (median across names) {r.skew().median():+.2f}   "
        f"kurt {r.kurt().median():.1f}")
    # overnight vs intraday split, where an open exists
    if opn is not None and opn.shape[1]:
        on = (opn / close.shift() - 1) * BP
        idy = (close / opn - 1) * BP
        say(f"  OVERNIGHT (close->open) mean {on.mean().median():+.2f} bp  vol {on.std().median():.0f}")
        say(f"  INTRADAY  (open->close) mean {idy.mean().median():+.2f} bp  vol {idy.std().median():.0f}")
        stale = (opn == close.shift()).mean()
        bad = stale[stale > 0.05]
        if len(bad):
            say(f"  STALE OPEN (open==prev close) >5% of days: "
                f"{ {k: f'{v:.0%}' for k, v in bad.items()} }")
    # sign persistence at daily and weekly scale
    for lag, nm in ((1, "1d"), (5, "5d")):
        rr = (close.pct_change(lag) * BP)
        nx = rr.shift(-lag)
        p = (np.sign(rr) * nx).stack().dropna()
        say(f"  sign-persistence {nm}->{nm}: {p.mean():+.2f} bp  "
            f"t {p.mean() / (p.std() / np.sqrt(len(p))):+.2f}  n {len(p):,}")
    if vol_path:
        try:
            v = pd.read_parquet(vol_path)
            say(f"  volume matrix available: {v.shape}")
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-end", default=None)
    args = ap.parse_args()
    se = pd.Timestamp(args.split_end, tz="UTC") if args.split_end else None

    say("# EDA PACK — measurements only, no claims")
    say(f"\ndiscovery sample: {'ALL DATA' if se is None else f'<= {se.date()}'}   "
        f"(everything after is SEALED)")
    say("\nEvery number below is a measurement on the discovery sample. Nothing here is a")
    say("hypothesis, a prior, or a recommendation. A lens must cite a number from this pack.")

    fx_section(se)
    daily_section(os.path.join(DATA, "ftmo_equities.parquet"),
                  "US equities (40 FTMO names + SPY), daily OHLC", se)
    daily_section(os.path.join(DATA, "world_indices.parquet"),
                  "World index cash, daily OHLC", se)
    daily_section(os.path.join(DATA, "sp400_prices.parquet"),
                  "S&P 400 cross-section, daily close (400 names)", se,
                  vol_path=os.path.join(DATA, "sp400_volume.parquet"))

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n\nwrote {OUT_MD}  ({len(''.join(L)):,} chars)", file=sys.stderr)
