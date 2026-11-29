# === #046 Cell 10 — CROSS-ASSET: does the net-of-cost label reproduce on ETH and SOL? ===
# Uses the C7 finding from #045 (log 2026-08-24), the 2x2 of whose-funding-fires x which-asset-trades
# at a 1h hold:   BTC-sig->BTC +9.71 (t 2.24)   BTC-sig->ETH +11.03 (t 2.26)
#                 ETH-sig->BTC -0.49            ETH-sig->ETH -1.56
# "The asset was never the problem - ETH's funding is the problem. BTC's perp is where the aggregate
#  leveraged crypto bet sits; ETH funding is pushed by staking/DeFi/ratio trades."
# So BTC funding is the MARKET-WIDE crowding gauge and it travels. Each coin therefore gets:
#     its OWN funding features   (kept - the model may still find something, user's call)
#   + BTC's funding features     (the gauge that actually works)
#   + a CROSS-WIRED adv          xadv = -sign(btc_funding_z) * own_ret_4h / (own_rv * sqrt(48))
#       i.e. "BTC says shorts are crowded, and THIS coin is moving against them" - the mechanism,
#       cross-asset, expressed exactly as #045's rule expresses it within one asset.
#
# SEAL: pre-2024-08 only. That window is 'Open for work' in _SEALED_HOLDOUT.md for ETH and SOL.
# NO SEAL IS SPENT. Prices from the KLINES files (2020-09), not the metrics file (2021-12) - that
# loading error is what shortened C5's ETH window to 2.66 yr.
#
# PRE-REGISTERED PASS (written before the run): hit rate must RISE with confidence on at least 2 of
# the 3 coins, AND net > 0 at the 75th-percentile confidence cut on those. Net alone is not a pass.
# ONE model per coin - forest depth 1 exactly as tuned on BTC. No per-coin retuning.
import os, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
START, END = pd.Timestamp("2020-09-14"), pd.Timestamp("2024-08-01")
H, ZW, VOLW, EMB = 144, 8640, 288, 288
COMM_RT, SWAP_NIGHT, FRI = 6.50, 30.0 / 365 * 100, 3.0
SPREAD = {"BTC": 0.129, "ETH": 2.503, "SOL": 3.004}      # x098, measured live 2026-09-02
FILES = {"BTC": ("btcusdt_metrics_5m", "btcusdt_funding_8h"),
         "ETH": ("ethusdt_5m", "ethusdt_funding_8h"),
         "SOL": ("solusdt_5m", "solusdt_funding_8h")}
zs = lambda s: (s - s.rolling(ZW, min_periods=ZW // 3).mean()) / s.rolling(ZW, min_periods=ZW // 3).std()


def load(tag):
    px, fu = FILES[tag]
    d = pd.read_parquet(os.path.join(D, px + ".parquet"))
    d["t"] = pd.to_datetime(d["t"])
    d = d[(d.t >= START) & (d.t < END)].sort_values("t").drop_duplicates("t").reset_index(drop=True)
    f = pd.read_parquet(os.path.join(D, fu + ".parquet"))
    f["t"] = pd.to_datetime(f["t"]).dt.floor("min")
    d = pd.merge_asof(d, f.rename(columns={"t": "ft"}), left_on="t", right_on="ft", direction="backward")
    return d.set_index("t")


RAW = {k: load(k) for k in FILES}
for k, v in RAW.items():
    print("{}  {:>9,} bars  {} -> {}".format(k, len(v), str(v.index[0])[:10], str(v.index[-1])[:10]))


def base_feats(d):
    lc = np.log(d.c)
    lr = lc.diff()
    rv = lr.rolling(VOLW).std()
    F = pd.DataFrame(index=d.index)
    F["funding"] = d.funding
    F["funding_z"] = zs(d.funding)
    F["rv_24h"] = rv
    F["rv_ratio"] = rv / rv.rolling(2016).mean()
    for h, nm in ((12, "ret_1h"), (48, "ret_4h"), (144, "ret_12h"), (288, "ret_24h")):
        F[nm] = lc.diff(h)
    F["adv"] = -np.sign(F.funding_z) * F.ret_4h / (rv * np.sqrt(48))
    F["taker_buy_sh"] = d.tbv / d.v
    return F, lc, rv


BASE = {k: base_feats(v) for k, v in RAW.items()}
bF = BASE["BTC"][0]
OUT = {}
for tag in FILES:
    d = RAW[tag]
    F, lc, rv = BASE[tag]
    b = bF.reindex(F.index)                                   # BTC gauge on this coin's clock
    F["btc_funding_z"] = b.funding_z
    F["btc_adv"] = b.adv
    F["btc_ret_4h"] = b.ret_4h
    F["btc_ret_12h"] = b.ret_12h
    F["xadv"] = -np.sign(b.funding_z) * F.ret_4h / (rv * np.sqrt(48))     # the cross-wired mechanism
    idx = F.index
    roll_h = np.array([22 if ((x.month, x.day) >= (12, 8) or (x.month, x.day) <= (3, 8)) else 21 for x in idx])
    mins = ((roll_h - idx.hour.values) % 24) * 60 - idx.minute.values
    F["bars_to_roll"] = np.where(mins <= 0, mins + 1440, mins) // 5
    F["hour"], F["dow"] = idx.hour, idx.dayofweek
    is_roll = np.r_[False, (idx.hour.values[1:] == roll_h[1:]) & (idx.hour.values[:-1] != roll_h[1:])]
    cum_r_ = np.cumsum(is_roll * np.where(idx.dayofweek.values == 4, FRI, 1.0))

    n = len(F)
    ar = np.arange(n)
    te_ = np.minimum(ar + H, n - 1)
    g = (lc.values[te_] - lc.values) * 1e4
    cost = COMM_RT + SPREAD[tag] + SWAP_NIGHT * (cum_r_[te_] - cum_r_)
    y = np.where(g > cost, 1, np.where(g < -cost, -1, 0)).astype(np.int8)
    F["cost_bp_now"] = cost
    valid = F.notna().all(axis=1).values & (ar + H < n)

    conc = np.zeros(n + 2)
    vi = np.where(valid)[0]
    np.add.at(conc, vi + 1, 1)
    np.add.at(conc, te_[vi] + 1, -1)
    conc = np.cumsum(conc)[:n]
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1e-9), 0.0)
    cs = np.r_[0.0, np.cumsum(inv)]
    uq = (cs[np.minimum(te_ + 1, n)] - cs[ar + 1]) / np.maximum(te_ - ar, 1)

    tv = idx.values
    B1 = np.datetime64("2023-03-01")
    keep = valid & ~((tv < B1) & (tv[te_] >= B1))
    s0 = int(np.searchsorted(tv, B1))
    keep[s0:s0 + EMB] = False
    sp = np.where(keep, np.where(tv < B1, 0, 1), -1)
    OUT[tag] = dict(F=F, y=y, g=g, cost=cost, uq=uq, sp=sp, te=te_, idx=idx)
    print("{}  feats {}  train {:,} (N_eff {:,.0f})  val {:,} (N_eff {:,.0f})  |  long {:.0f}% short {:.0f}% flat {:.0f}%".format(
        tag, F.shape[1], int((sp == 0).sum()), (sp == 0).sum() * uq[sp == 0].mean(),
        int((sp == 1).sum()), (sp == 1).sum() * uq[sp == 1].mean(),
        (y[valid] == 1).mean() * 100, (y[valid] == -1).mean() * 100, (y[valid] == 0).mean() * 100))

print("\n" + "=" * 104)
print("CROSS-ASSET TEST - forest depth 1, net-of-cost label, per-coin costs, validation only")
print("=" * 104)
RES = {}
for tag in FILES:
    o = OUT[tag]
    tr, va = o["sp"] == 0, o["sp"] == 1
    act = tr & (o["y"] != 0)
    Xtr, ytr = o["F"].values[act], (o["y"][act] == 1).astype(int)
    w = o["uq"][act] / o["uq"][act].mean()
    rf = RandomForestClassifier(n_estimators=1000, max_depth=1, max_features=13, min_samples_leaf=5,
                                max_samples=min(float(o["uq"][act].mean()) * 3, .99),
                                random_state=7, n_jobs=-1).fit(Xtr, ytr, sample_weight=w)
    p = rf.predict_proba(o["F"].values[va])[:, 1]
    av = (o["y"] != 0)[va]
    auc = roc_auc_score((o["y"][va][av] == 1).astype(int), p[av])
    side = np.where(p >= .5, 1, -1)
    conf = np.maximum(p, 1 - p)
    vidx = np.where(va)[0]
    rows = []
    print("\n{}   val AUC {:.4f}   (spread {:.3f} bp, mean cost {:.2f} bp)".format(
        tag, auc, SPREAD[tag], o["cost"][va].mean()))
    print("  {:>10}{:>9}{:>9}{:>11}{:>11}{:>9}{:>9}".format(
        "min conf", "trades", "hit %", "gross bp", "net bp", "Sharpe", "P(>0)"))
    for q in (0.0, .50, .75, .90):
        thr = 0.0 if q == 0 else float(np.quantile(conf, q))
        busy, gg, nn = -1, [], []
        for i, gi in enumerate(vidx):
            if conf[i] < thr or gi <= busy:
                continue
            e = o["te"][gi]
            gr = (np.log(RAW[tag].c.values[e]) - np.log(RAW[tag].c.values[gi])) * 1e4 * side[i]
            gg.append(gr)
            nn.append(gr - o["cost"][gi])
            busy = e
        if len(gg) < 10:
            print("  {:>10.4f}{:>9}   -- too few --".format(thr, len(gg)))
            rows.append(np.nan)
            continue
        gg, nn = np.array(gg), np.array(nn)
        yrs = (o["idx"][va][-1] - o["idx"][va][0]).days / 365.25
        rng = np.random.default_rng(53)
        bs = np.array([rng.choice(nn, len(nn), replace=True).mean() for _ in range(3000)])
        rows.append((gg > 0).mean() * 100)
        print("  {:>10.4f}{:>9}{:>8.2f}%{:>11.2f}{:>+11.2f}{:>9.2f}{:>9.3f}".format(
            thr, len(gg), (gg > 0).mean() * 100, gg.mean(), nn.mean(),
            nn.mean() / nn.std() * np.sqrt(len(nn) / yrs), (bs > 0).mean()))
        if q == .75:
            RES[tag] = dict(hit75=(gg > 0).mean() * 100, net75=nn.mean(), p75=(bs > 0).mean())
    h = [x for x in rows if not np.isnan(x)]
    RES.setdefault(tag, {})["rising"] = len(h) >= 3 and h[0] < h[1] < h[2]
    imp = pd.Series(rf.feature_importances_, index=list(o["F"].columns)).sort_values(ascending=False)
    print("  top features: " + ", ".join("{} {:.3f}".format(k, v) for k, v in imp.head(5).items()))

print("\n" + "=" * 104)
print("PRE-REGISTERED VERDICT: hit rate rising with confidence on >=2 of 3, net>0 at the 75th pct cut")
print("=" * 104)
npass = 0
for tag, r in RES.items():
    ok = r.get("rising", False) and r.get("net75", -1) > 0
    npass += ok
    print("  {:<6} rising {:<6} net@75 {:>+8.2f} bp  P {:.3f}   -> {}".format(
        tag, str(r.get("rising")), r.get("net75", np.nan), r.get("p75", np.nan), "PASS" if ok else "fail"))
print("\n  {} of 3 coins pass  ->  {}".format(npass, "REPRODUCES" if npass >= 2 else "DOES NOT REPRODUCE"))
