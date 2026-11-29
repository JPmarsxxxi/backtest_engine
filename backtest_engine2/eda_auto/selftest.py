"""Prove the guard refuses what it promises to refuse. Run before trusting a run."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np
import guard as G

RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_selftest_run")
os.makedirs(RUN, exist_ok=True)
ok = fail = 0

def check(label, cond, detail=""):
    global ok, fail
    if cond: ok += 1;   print(f"  PASS  {label} {detail}")
    else:    fail += 1; print(f"  FAIL  {label} {detail}")

def refuses(label, fn):
    try:
        fn(); check(label, False, "-> did NOT raise")
    except G.GuardError as e:
        check(label, True, f"-> refused: {str(e)[:66]}")

print("\n1. peek opens no data\n" + "-"*72)
p = G.peek("metrics")
check("peek returns column meanings", p["columns"]["count_long_short_ratio"] == "ratio_headcount_all")
check("headcount vs notional distinguished",
      p["columns"]["count_toptrader_long_short_ratio"] != p["columns"]["sum_toptrader_long_short_ratio"])
check("peek carries traps", len(p["traps"]) >= 4)
refuses("peek on unknown family", lambda: G.peek("nonsense"))

print("\n2. the seal (2023-03-20)\n" + "-"*72)
m = G.load("metrics", "btcusdt", RUN, "selftest", cols=["count_long_short_ratio", "c"], slice="all")
check("btc metrics sealed", m.index.max() < G.SEAL, f"last {m.index.max()}")
check("btc discovery rows = 267,339", len(m) == 267339, f"{len(m):,}")
e = G.load("metrics", "ethusdt", RUN, "selftest", cols=["count_long_short_ratio"], slice="all")
check("eth discovery rows = 136,505", len(e) == 136505, f"{len(e):,}")
fu = G.load("funding", "solusdt", RUN, "selftest", cols=["funding"], slice="all")
check("funding sealed", fu.index.max() < G.SEAL, f"last {fu.index.max()}")
pk = G.load("perp", "btcusdt_5m", RUN, "selftest", cols=["close"], slice="all")
check("perp klines sealed", pk.index.max() < G.SEAL, f"last {pk.index.max()}")
check("perp klines are tz-aware UTC", str(pk.index.tz) == "UTC")

refuses("unknown file", lambda: G.load("metrics", "solusdt", RUN, "selftest"))
refuses("unknown column", lambda: G.load("metrics", "btcusdt", RUN, "selftest", cols=["oi"]))

print("\n3. the panel\n" + "-"*72)
pan = G.panel("btcusdt", RUN, "selftest",
              cols=["count_long_short_ratio", "sum_toptrader_long_short_ratio"], slice="all")
check("bar close is named for what it is", "bar_close" in pan.columns and "c" not in pan.columns)
check("panel sealed", pan.index.max() < G.SEAL)
refuses("a coin with no positioning data", lambda: G.panel("solusdt", RUN, "selftest"))

# the coverage facts the card states
cov = pan["count_long_short_ratio"].notna().mean() * 100
check("retail coverage 97.85% (card)", abs(cov - 97.85) < 0.05, f"got {cov:.2f}%")
tt = pan["sum_toptrader_long_short_ratio"].notna().mean() * 100
check("top-trader coverage 65.53% (card)", abs(tt - 65.53) < 0.05, f"got {tt:.2f}%")

# the 2022 gap is NOT 'all of 2022'
mon = pan["sum_toptrader_long_short_ratio"].loc["2022"].notna().resample("ME").mean() * 100
check("June 2022 is ~79% present, not zero", abs(mon.iloc[5] - 79.0) < 1.5, f"got {mon.iloc[5]:.1f}%")
check("Feb 2022 really is ~0", mon.iloc[1] < 1.0, f"got {mon.iloc[1]:.1f}%")

pf = G.panel("btcusdt", RUN, "selftest", cols=["count_long_short_ratio"], with_funding=True)
check("funding aligned onto 5-min", pf["funding"].notna().mean() > 0.99)

print("\n4. returns and lookahead\n" + "-"*72)
refuses("return built from a positioning ratio",
        lambda: G.forward_return(pan, "count_long_short_ratio", "ratio_headcount_all", 12, RUN, "s"))
refuses("entry_lag=0 (the t-is-bar-open trap)",
        lambda: G.forward_return(pan, "bar_close", "bar_close", 12, RUN, "s", entry_lag=0))
f = G.forward_return(pan, "bar_close", "bar_close", 12, RUN, "selftest")
check("mid-free bar-close return builds", np.isfinite(f).sum() > 260_000,
      f"{int(np.isfinite(f).sum()):,} finite")

s = pd.Series(np.arange(100.0) + 100, index=pd.date_range("2022-01-01", periods=100, freq="5min", tz="UTC"))
d = pd.DataFrame({"bar_close": s})
fr = G.forward_return(d, "bar_close", "bar_close", 10, RUN, "s", entry_lag=1)
check("return is strictly forward of entry_lag",
      abs(fr.iloc[0] - np.log(s.iloc[11] / s.iloc[1])) < 1e-12)

print("\n5. belief arithmetic\n" + "-"*72)
t = G.posterior(0.25, [("paper", 4, 1.6), ("tracker", 3, 1.4), ("tracker", 3, 1.5), ("framing", 3, 1.2)])
check("both units on every row", {"odds", "prob_pct"} <= set(t.columns))
check("x105 chain: odds 0.591", abs(t.odds.iloc[-1] - 0.591) < 0.002, f"got {t.odds.iloc[-1]}")
check("...which is 37%, NOT 59%", abs(t.prob_pct.iloc[-1] - 37.15) < 0.1, f"got {t.prob_pct.iloc[-1]}%")
t2 = G.posterior(0.25, [("paper",4,1.6),("tracker",3,1.4),("tracker",3,1.5),("framing",3,1.2),("fresh",1,0.9)])
check("inconclusive LR 0.9 -> 34.7%", abs(t2.prob_pct.iloc[-1] - 34.72) < 0.1, f"got {t2.prob_pct.iloc[-1]}%")
refuses("prior of 0", lambda: G.posterior(0.0, []))
refuses("unknown tier", lambda: G.posterior(0.3, [("x", 9, 1.2)]))

print("\n6. splits inside discovery\n" + "-"*72)
sp = G.declare_split(RUN, pan, ["count_long_short_ratio"], "2022-06-01")
check("explore inside discovery", pd.Timestamp(sp["EXPLORE"]["last"]) < G.SEAL)
check("confirm inside discovery", pd.Timestamp(sp["CONFIRM"]["last"]) < G.SEAL)
refuses("split past the seal", lambda: G.declare_split(RUN, pan, ["count_long_short_ratio"], "2024-01-01"))
# 2022-12-01 is NOT refused and should not be: explore keeps 16 clean months against 11 empty ones,
# which clears the 60% floor honestly. Splitting at 2022-02-01 puts the blackout in CONFIRM instead.
okay = G.declare_split(RUN, pan, ["sum_toptrader_long_short_ratio"], "2022-12-01")
check("a split that merely straddles the gap is allowed",
      okay["EXPLORE"]["usable_pct"] > 60, f"explore {okay['EXPLORE']['usable_pct']}% usable")
refuses("split whose confirm side is mostly the 2022 blackout",
        lambda: G.declare_split(RUN, pan, ["sum_toptrader_long_short_ratio"], "2022-02-01"))

print("\n7. unit safety - the mistakes open models actually made\n" + "-"*72)
import json
ex = G.panel("btcusdt", RUN, "selftest", cols=["count_long_short_ratio"])
check("panel defaults to EXPLORE", ex.index.max() < G.EXPLORE_END, f"last {ex.index.max()}")
check("explore rows = 244,875", len(ex) == 244875, f"{len(ex):,}")
co = G.panel("btcusdt", RUN, "selftest", cols=["count_long_short_ratio"], slice="confirm")
check("confirm must be asked for, and sits 2023-01-01 .. seal",
      co.index.min() >= G.EXPLORE_END and co.index.max() < G.SEAL, f"{co.index.min()} .. {co.index.max()}")
refuses("unknown slice", lambda: G.panel("btcusdt", RUN, "selftest", slice="train"))
check("bars(hours=24) = 288", G.bars(hours=24) == 288)
check("bars(days=7) = 2016", G.bars(days=7) == 2016)
refuses("bars needs exactly one unit", lambda: G.bars())
f24 = G.forward_return(ex, hours=24, run_dir=RUN, cell="s")
f288 = G.forward_return(ex, "bar_close", "bar_close", 288, RUN, "s")
check("hours=24 is identical to 288 bars", bool(np.allclose(f24.dropna(), f288.dropna())))
refuses("horizon and hours together", lambda: G.forward_return(ex, horizon=24, hours=24))
refuses("no horizon at all", lambda: G.forward_return(ex))
pf2 = G.panel("btcusdt", RUN, "selftest", cols=["funding", "count_long_short_ratio"])
check("'funding' in cols just works (what the 30B tried)",
      "funding" in pf2.columns and pf2.funding.notna().mean() > 0.99)
try:
    G.load("metrics", "btcusdt", RUN, "s", cols=["funding"]); check("funding hint", False)
except G.GuardError as e:
    check("asking metrics for funding explains where it lives", "with_funding=True" in str(e))
os.environ["EDA_RUN"] = RUN
G.load("metrics", "btcusdt", "made_up_folder", "s", cols=["c"])
os.environ.pop("EDA_RUN")
check("an invented run folder is not created when EDA_RUN is pinned",
      not os.path.exists("made_up_folder"))
last = [json.loads(l) for l in open(os.path.join(RUN, "ACCESS.jsonl"))][-1]
check("...and the log records what the agent tried", last.get("agent_passed_run_dir") == "made_up_folder")

print("\n" + "="*72)
print(f"  {ok} passed, {fail} failed")
print("="*72)
sys.exit(1 if fail else 0)
