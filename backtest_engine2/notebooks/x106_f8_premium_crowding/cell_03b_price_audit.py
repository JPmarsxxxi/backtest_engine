# Cell 3b — Price audit (read-only; D20). Who is wrong when the panel price and FTMO's tick mid disagree?
# Witnesses at every bar close: (1) panel `price` (P&L price), (2) FTMO tick mid at the close (cell 3),
# (3) Binance spot close (independent venue), (4) FTMO's own H1 bar from MT5 (what the panel was built from:
# bid close + bar spread/2). Nothing is changed.
import MetaTrader5 as mt5

binance = pd.DataFrame({c: CL[c].set_axis(CL[c].index + BAR) for c in COINS}).reindex(grid)[COINS]

# FTMO H1 bars, server clock -> UTC bar END (server bar open + 1h, converted)
assert mt5.initialize(), mt5.last_error()
H1 = {}
for c in COINS:
    mt5.symbol_select(f"{c}USD", True)
    r = pd.DataFrame(mt5.copy_rates_range(f"{c}USD", mt5.TIMEFRAME_H1,
                     (utc_to_server(grid[:1])[0] - pd.Timedelta(hours=2)).tz_localize("UTC").to_pydatetime(),
                     (utc_to_server(grid[-1:])[0] + pd.Timedelta(hours=1)).tz_localize("UTC").to_pydatetime()))
    assert len(r), f"{c}: no H1 bars from MT5 {mt5.last_error()}"
    srv_end = pd.to_datetime(r.time, unit="s") + BAR
    ny = (srv_end - pd.Timedelta(hours=7)).dt.tz_localize(NY, ambiguous="NaT", nonexistent="NaT")
    r["utc"] = ny.dt.tz_convert("UTC").dt.tz_localize(None)
    r["h1_mid"] = r.close + r.spread * mt5.symbol_info(f"{c}USD").point / 2
    H1[c] = r.dropna(subset=["utc"]).set_index("utc")["h1_mid"]
mt5.shutdown()
h1 = pd.DataFrame(H1).reindex(grid)[COINS]

def bp(x, ref):
    return (x / ref - 1) * 1e4

gap = bp(tmid, prices).where(live)
big = gap.abs() > 10
rows = []
for (t, c) in big[big].stack().index:
    rows.append(dict(t=t, coin=c, panel=prices.loc[t, c], tick=tmid.loc[t, c], binance=binance.loc[t, c],
                     h1=h1.loc[t, c], age_s=age.loc[t, c], spread=spread_bp.loc[t, c]))
A = pd.DataFrame(rows)
A["panel_vs_bin"] = bp(A.panel, A.binance).abs()
A["tick_vs_bin"] = bp(A.tick, A.binance).abs()
A["panel_eq_h1"] = bp(A.panel, A.h1).abs() < 1


def verdict(r):
    if np.isnan(r.binance):
        return "no Binance witness"
    near = max(20.0, r.spread)                 # 'agrees with Binance' = within max(20 bp, the FTMO spread)
    p_ok, t_ok = r.panel_vs_bin <= near, r.tick_vs_bin <= near
    if t_ok and not p_ok:
        return "PANEL wrong"
    if p_ok and not t_ok:
        return "TICK wrong/stale"
    if p_ok and t_ok:
        return "both close to Binance (small gap)"
    return "both far from Binance"


A["verdict"] = A.apply(verdict, axis=1)
A["stale"] = A.age_s > 60
print(f"bars audited (|tick mid - panel| > 10 bp): {len(A):,} of {int(live.sum().sum()):,} live bars\n")
print(A.groupby("verdict").agg(bars=("t", "size"), median_gap_bp=("panel_vs_bin", "median"),
                               stale_quote_share=("stale", "mean"), panel_equals_FTMO_H1=("panel_eq_h1", "mean"))
      .round(2).sort_values("bars", ascending=False).to_string())

for v in ("PANEL wrong", "TICK wrong/stale"):
    s = A[A.verdict == v]
    if s.empty:
        continue
    print(f"\n[{v}] by month: " + ", ".join(f"{k}: {n}" for k, n in s.t.dt.to_period("M").value_counts().sort_index().items()))
    print(f"[{v}] by UTC hour (bar end): " + ", ".join(f"{k}h: {n}" for k, n in s.t.dt.hour.value_counts().sort_index().items() if n >= 5))
    print(f"[{v}] by coin: {s.coin.value_counts().to_dict()}")
    cols = ["t", "coin", "panel", "tick", "binance", "h1", "age_s"]
    print(s.assign(err=np.maximum(s.panel_vs_bin, s.tick_vs_bin)).nlargest(4, "err")[cols].to_string(index=False))

# is a 'PANEL wrong' bar a one-bar spike (out and straight back)? that is the signature of a bad print
pw = A[A.verdict == "PANEL wrong"]
if len(pw):
    spike = []
    for _, r in pw.iterrows():
        i = grid.get_loc(r.t)
        if 0 < i < len(grid) - 1:
            a_, b_ = prices[r.coin].iloc[i - 1], prices[r.coin].iloc[i + 1]
            spike.append(abs(bp(r.panel, a_)) > 3 * abs(bp(b_, a_)) if np.isfinite(a_) and np.isfinite(b_) else np.nan)
    print(f"\n'PANEL wrong' bars that are one-bar spikes (move out, then back): {np.nanmean(spike):.0%}")

# ---- plot: verdict counts by month ------------------------------------------------------------------------------
import plotly.graph_objects as go
ct = A.groupby([A.t.dt.to_period("M").astype(str), "verdict"]).size().unstack(fill_value=0)
order = [v for v in ["PANEL wrong", "TICK wrong/stale", "both far from Binance", "both close to Binance (small gap)",
                     "no Binance witness"] if v in ct.columns]
fig = go.Figure()
for i, v in enumerate(order):
    fig.add_trace(go.Bar(x=ct.index, y=ct[v], name=v, marker_color=(PAL + [GRAY])[i if i < 4 else 8]))
n_pw = int((A.verdict == "PANEL wrong").sum()); n_tw = int((A.verdict == "TICK wrong/stale").sum())
fig.update_layout(barmode="stack", title=f"Price disagreements by month: panel wrong in {n_pw} bars, "
                  f"FTMO tick wrong/stale in {n_tw} (Binance as referee)", legend=dict(orientation="h", y=1.1),
                  yaxis_title="bars with |tick mid - panel| > 10 bp")
cellplot(fig, 3, "price_audit")
A.to_parquet(NB + r"\data\price_audit_TRAIN.parquet")
