"""Arc A / Step 3b — three kill tests on the A2 (global pre-FOMC) result.

A2 said: every index rises ahead of an FOMC announcement, most strongly in Europe (GER40 +36 bp,
t=+4.4) and weakly in Asia-Pacific. Before that is worth anything:

  K1 DECOMPOSITION. GER40's close-to-close day-D window (11:30 ET D-1 -> 11:30 ET D) CONTAINS the
     whole of #037's SPY overnight (16:00 -> 09:30 ET). If the premium lives in GER40's overnight
     leg, this is #037 repackaged with a wider spread and nothing has been learned. If it lives in
     the European SESSION leg (09:00-17:30 CET on FOMC day), it is a genuinely different window —
     and an intraday one, which is what we actually went looking for.

  K2 ERA. Lucca-Moench circulated in 2011 and published in the JF in 2015. A published anomaly
     that does not decay is suspicious; one that decays to nothing is untradeable. Either way the
     pre/post split is the number that decides whether this is a live edge or a history lesson.
     This is the test #016 failed in FORWARD testing after passing everything in-sample, so it is
     run early and read literally.

  K3 PROXIMITY GRADIENT. The story says the premium is compensation accrued in the hours running
     up to 14:00 ET. Then its size should scale with how close each market's window ENDS to the
     announcement. If the gradient is flat or inverted, the geography in A2 is coincidence and the
     story is decoration.
"""
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BP = 1e4
START = "1999-01-01"

px = pd.read_parquet(f"{DATA}\\world_indices.parquet")
meta = pd.read_parquet(f"{DATA}\\world_indices_meta.parquet")
mac = pd.read_parquet(f"{DATA}\\macro_event_calendar.parquet")
FOMC = pd.DatetimeIndex(sorted(mac[mac.event == "FOMC"].date.unique()))

# hours by which each market's day-D window CLOSES before the 14:00 ET announcement.
# local close -> ET, on standard time (DST shifts it by an hour either way; the ranking is stable).
CLOSE_ET = {"GER40": 11.5, "FRA40": 11.5, "EU50": 11.5, "ESP35": 11.5,   # 17:30 CET
            "UK100": 11.5,                                               # 16:30 GMT
            "JP225": 2.0, "HK50": 4.0, "AUS200": 2.0,                     # Asia-Pacific
            "US500": 16.0}                                                # 16:00 ET, AFTER the news
LEAD_H = {k: (14.0 - v if v <= 14 else 14.0 - v + 24) for k, v in CLOSE_ET.items()}
LEAD_H["US500"] = -2.0     # SPX day-D close is 2h AFTER the decision: its window STRADDLES

print("=" * 92)
print("K1  DECOMPOSITION — where inside day D does the premium sit?")
print("=" * 92)
print(f"{'index':7s} {'n':>4s} | {'overnight (bp)':>26s} | {'session (bp)':>26s} | {'day':>8s}")
print(f"{'':7s} {'':>4s} | {'event':>8s} {'base':>7s} {'t(dif)':>8s} | "
      f"{'event':>8s} {'base':>7s} {'t(dif)':>8s} | {'event':>8s}")


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


k1 = {}
for label in ["GER40", "FRA40", "EU50", "JP225", "HK50", "US500"]:
    df = px[label].dropna(subset=["open", "close"])
    df = df[df.index >= START]
    if not bool(meta.loc[label, "open_usable"]):
        continue
    on = ((df.open / df.close.shift() - 1) * BP).dropna()
    se = ((df.close / df.open - 1) * BP).dropna()
    dy = ((df.close / df.close.shift() - 1) * BP).dropna()
    f_on, f_se, f_dy = on.index.isin(FOMC), se.index.isin(FOMC), dy.index.isin(FOMC)
    k1[label] = (on[f_on].mean(), se[f_se].mean())
    print(f"{label:7s} {int(f_dy.sum()):>4d} | "
          f"{on[f_on].mean():>+8.2f} {on[~f_on].mean():>+7.2f} {welch(on[f_on], on[~f_on]):>+8.2f} | "
          f"{se[f_se].mean():>+8.2f} {se[~f_se].mean():>+7.2f} {welch(se[f_se], se[~f_se]):>+8.2f} | "
          f"{dy[f_dy].mean():>+8.2f}")

print("\n" + "=" * 92)
print("K2  ERA — Lucca-Moench WP 2011, JF 2015. Does the premium survive publication?")
print("=" * 92)
ERAS = [("1999-2010 pre-WP", "1999-01-01", "2010-12-31"),
        ("2011-2015 WP->JF", "2011-01-01", "2015-12-31"),
        ("2016-2026 post-JF", "2016-01-01", "2026-12-31")]
print(f"{'index':7s} {'win':5s} | " + " | ".join(f"{e[0]:>22s}" for e in ERAS))
print(f"{'':7s} {'':5s} | " + " | ".join(f"{'n':>4s} {'ev bp':>8s} {'t(dif)':>7s}" for _ in ERAS))
for label, win in [("GER40", "day"), ("FRA40", "day"), ("EU50", "day"), ("UK100", "day"),
                   ("JP225", "day"), ("US500", "on"), ("US500", "day")]:
    df = px[label].dropna(subset=["open", "close"])
    r = ((df.open / df.close.shift() - 1) if win == "on"
         else (df.close / df.close.shift() - 1)) * BP
    r = r.dropna()
    cells = []
    for _, a, b in ERAS:
        s = r[(r.index >= a) & (r.index <= b)]
        f = s.index.isin(FOMC)
        cells.append(f"{int(f.sum()):>4d} {s[f].mean():>+8.2f} {welch(s[f], s[~f]):>+7.2f}"
                     if f.sum() >= 15 else f"{'':>21s}")
    print(f"{label:7s} {win:5s} | " + " | ".join(cells))

print("\n" + "=" * 92)
print("K3  PROXIMITY GRADIENT — premium vs hours the window closes BEFORE 14:00 ET")
print("=" * 92)
g = []
for label in ["GER40", "FRA40", "EU50", "ESP35", "UK100", "JP225", "HK50", "AUS200"]:
    df = px[label].dropna(subset=["open", "close"])
    df = df[df.index >= START]
    dy = ((df.close / df.close.shift() - 1) * BP).dropna()
    f = dy.index.isin(FOMC)
    g.append({"index": label, "lead_h": LEAD_H[label],
              "ev_bp": dy[f].mean(), "t": welch(dy[f], dy[~f])})
gd = pd.DataFrame(g).sort_values("lead_h")
for _, r in gd.iterrows():
    bar = "#" * max(0, int(round(r.ev_bp / 2)))
    print(f"  {r['index']:7s} closes {r.lead_h:>4.1f} h before the decision  "
          f"{r.ev_bp:>+7.2f} bp  t {r.t:>+5.2f}  {bar}")
c = np.corrcoef(gd.lead_h, gd.ev_bp)[0, 1]
print(f"\n  corr(hours-before-decision, premium) = {c:+.2f}   "
      f"({'CONFIRMS' if c < -0.5 else 'DOES NOT CONFIRM'} the story: closer to the "
      f"announcement -> bigger premium)")
