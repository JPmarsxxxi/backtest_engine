"""Arc B / Step 3 — the GROSS CEILING of the earnings announcement premium on the FTMO equities.

This is deliberately NOT a backtest. The standing rule ([[spread-cost-playbook]]) says an idea with
edge/cost under 5-10x dies before backtesting, and Arc B's banked estimate was ~2x. The #030 lesson
says establish the ZERO-COST ceiling before doing anything clever about execution. So the only
question here is: how many basis points does the premium pay per event, gross? That number sets the
cost budget, and Monday's real FTMO spread measurement then decides yes or no.

THE TRADE (B1), and it is NOT a bet on the earnings result:
    hold the stock through the session BEFORE the news breaks, and be flat when it breaks.
Savor & Wilson (JFQA 2013): stocks earn abnormal returns on announcement days as compensation for
bearing announcement risk. The tradable, risk-free-of-surprise form is the run-up, exited before the
release. Market-adjusted (long stock, short SPY) so it is dollar-neutral and carries no index beta —
which is also how the 59-equity breadth book would trade it.

TIMING IS EVERYTHING, and this is why the calendar had to come from EDGAR rather than an API:
    after_close on D   news breaks D close -> D+1 open   =>  pre-window is D-1 close -> D close
    before_open on D   news breaks D-1 close -> D open   =>  pre-window is D-2 close -> D-1 close
Get that backwards and you are holding THROUGH the announcement — a completely different trade with
~10x the variance. `intraday` filings (221) are excluded: the window is genuinely ambiguous.

Also reported, per [[selectivity-must-pay]]: the same window on all NON-announcement days, because
an event book that earns less than always-on is a tilt and not a product.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4

px = pd.read_parquet(f"{DATA}\\ftmo_equities.parquet")
cal = pd.read_parquet(f"{DATA}\\earnings_calendar.parquet")
cal = cal[cal.when != "intraday"]
spy = px["SPY"].dropna(subset=["open", "close"])


def tstat(x):
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


rows, miss = [], 0
for tk, g in cal.groupby("ticker"):
    if tk not in px.columns.get_level_values(0):
        continue
    d = px[tk].dropna(subset=["open", "close"])
    if len(d) < 500:
        continue
    pos = pd.Series(np.arange(len(d)), index=d.index)
    c, o = d.close.values, d.open.values
    # market leg aligned to this ticker's own trading days
    s = spy.reindex(d.index).ffill()
    sc, so = s.close.values, s.open.values

    for _, e in g.iterrows():
        if e.date not in pos.index:
            miss += 1
            continue
        i = int(pos.loc[e.date])
        # k = index of the last close BEFORE the news breaks
        k = i if e.when == "after_close" else i - 1
        if k - 2 < 0 or k + 1 >= len(d):
            continue
        rows.append({
            "ticker": tk, "date": e.date, "when": str(e.when), "year": e.date.year,
            # the trade: the session before the news, market-adjusted
            "pre1": (c[k] / c[k - 1] - 1 - (sc[k] / sc[k - 1] - 1)) * BP,
            "pre5": (c[k] / c[max(k - 5, 0)] - 1 - (sc[k] / sc[max(k - 5, 0)] - 1)) * BP,
            # what we are deliberately NOT taking: the announcement gap itself
            "gap": (o[k + 1] / c[k] - 1 - (so[k + 1] / sc[k] - 1)) * BP,
            "post": (c[k + 1] / o[k + 1] - 1 - (sc[k + 1] / so[k + 1] - 1)) * BP,
        })

ev = pd.DataFrame(rows)
print(f"events used {len(ev)}   tickers {ev.ticker.nunique()}   "
      f"{ev.date.min().date()} -> {ev.date.max().date()}   (filing date not a trading day: {miss})")

# BASELINE: the same 1-day market-adjusted return on every NON-announcement day, same tickers
base = []
evset = {(t, d) for t, d in zip(ev.ticker, ev.date)}
for tk in ev.ticker.unique():
    d = px[tk].dropna(subset=["open", "close"])
    s = spy.reindex(d.index).ffill()
    r = ((d.close / d.close.shift() - 1) - (s.close / s.close.shift() - 1)) * BP
    r = r.dropna()
    keep = [ts for ts in r.index if (tk, ts) not in evset]
    base.append(r.loc[keep])
base = pd.concat(base)

print("\n" + "=" * 86)
print("B1  THE RUN-UP — hold the session BEFORE the news, market-adjusted, flat into the release")
print("=" * 86)
print(f"{'sample':16s} {'n':>6s} {'pre-1day bp':>12s} {'t':>7s} {'baseline bp':>12s} {'t(diff)':>8s}")
for lbl, sub in [("all 2004-2026", ev), ("2015-2026", ev[ev.year >= 2015]),
                 ("2020-2026", ev[ev.year >= 2020]),
                 ("after_close only", ev[ev.when == "after_close"]),
                 ("before_open only", ev[ev.when == "before_open"])]:
    if len(sub) < 50:
        continue
    print(f"{lbl:16s} {len(sub):>6d} {sub.pre1.mean():>+12.2f} {tstat(sub.pre1):>+7.2f} "
          f"{base.mean():>+12.2f} {welch(sub.pre1, base):>+8.2f}")
print(f"\n  5-day run-up (all): {ev.pre5.mean():+.2f} bp  t {tstat(ev.pre5):+.2f}")

print("\n" + "=" * 86)
print("WHAT WE ARE NOT TAKING — the announcement gap itself, for scale")
print("=" * 86)
print(f"  gap mean {ev.gap.mean():+7.2f} bp   mean |gap| {ev.gap.abs().mean():7.2f} bp   "
      f"sd {ev.gap.std():7.1f} bp")
print(f"  post-gap session (drift) {ev.post.mean():+7.2f} bp   t {tstat(ev.post):+.2f}")
print(f"  -> holding THROUGH the release has {ev.gap.std() / ev.pre1.std():.1f}x the volatility of "
      f"the run-up. That is the trade we are deliberately not making.")

print("\n" + "=" * 86)
print("COST GATE — the whole point of this file")
print("=" * 86)
edge = ev[ev.year >= 2015].pre1.mean()
print(f"  gross edge per event (2015-2026): {edge:+.2f} bp")
for name, rt in [("banked FTMO equity spread (~2.5-3.9 bp half)", 6.4),
                 ("optimistic (2.5 bp half)", 5.0)]:
    print(f"  vs {name:44s} round trip {rt:.1f} bp  ->  {edge / rt:5.2f}x  "
          f"{'PASS' if edge / rt >= 5 else 'FAIL (rule needs >=5x)'}")
ev.to_parquet(f"{DATA}\\arcB_events.parquet")
