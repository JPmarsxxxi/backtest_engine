# Cell 7 — Stage 5, risk overlay as a DIAGNOSTIC (D51): FTMO margin fit + FTMO rule breaches on existing equity curves.
# No new runs, K unchanged. Rules: eda-routine/rules/ftmo_2step_100k.json (max daily loss 5% of initial vs the
# balance at 00:00 Prague; max loss 10% static, floor $90,000).
import json
RULES = json.load(open(r"C:\Users\User\eda-routine\rules\ftmo_2step_100k.json"))
DAILY = RULES["max_daily_loss"]["pct_of_initial"] / 100 * CAPITAL
FLOOR = RULES["max_loss"]["floor_usd"]

# ---- 1. margin: what FTMO requires to hold $1 of each coin -------------------------------------------------------
assert mt5.initialize(), mt5.last_error()
lev = {}
for c in COINS:
    sym = f"{c}USD"; tk = mt5.symbol_info_tick(sym); info = mt5.symbol_info(sym)
    m = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, 1.0, tk.ask)
    lev[c] = info.trade_contract_size * tk.ask / m if m else np.nan
acct = mt5.account_info(); mt5.shutdown()
print("FTMO crypto leverage per coin (notional / margin, 1 lot): " + ", ".join(f"{c} 1:{v:.2f}" for c, v in lev.items())
      + f" | account leverage 1:{acct.leverage}")
need = 1.0 / min(lev.values())
print(f"margin needed for 100% gross on the most restrictive coin: {need:.0%} of equity -> "
      f"{'fits' if need < 1 else ("EXACTLY 100% — no headroom" if abs(need - 1) < 1e-6 else 'DOES NOT FIT')} (FTMO margin call levels not modelled)")

# ---- 2. FTMO rule check on existing equity curves ------------------------------------------------------------------
RUNS7 = {"weekly TRAIN (5b every_168h)": R5B["every_168h"], "weekly VAL (6)": rv,
         "hourly TRAIN (4 rank_d0, CAPPED*)": R["rank_d0"], "hourly VAL (6b)": rv_og}


def ftmo_check(eq):
    prague = eq.index.tz_localize("UTC").tz_convert("Europe/Prague")
    day = pd.Series(prague.date, index=eq.index)
    out = {"max DD %": float((eq / eq.cummax() - 1).min() * 100)}
    first_daily, first_max, worst = None, None, 0.0
    start_bal = eq.iloc[0]
    for d, e in eq.groupby(day):
        floor_d = start_bal - DAILY
        if first_daily is None and e.min() < floor_d:
            first_daily = e[e < floor_d].index[0]
        worst = min(worst, (e.iloc[-1] / start_bal - 1) * 100)
        start_bal = e.iloc[-1]                                   # next day's 00:00 Prague balance ~ last hourly mark
    hit = eq[eq < FLOOR]
    first_max = hit.index[0] if len(hit) else None
    out.update({"worst day %": worst, "first 5% daily-loss breach": first_daily or "none",
                "first 10% max-loss breach": first_max or "none",
                "days to max-loss breach": ((first_max - eq.index[0]).total_seconds() / 86400) if first_max is not None else np.nan,
                "final equity $": eq.iloc[-1]})
    return out

T7 = pd.DataFrame({k: ftmo_check(r.equity_curve) for k, r in RUNS7.items()}).T
print("\nFTMO 2-Step 100k rule check (equity marked hourly; intrahour moves not seen):")
print(T7.to_string())
print("\n* the hourly TRAIN run was made with the Binance-volume cap (D18) that D32 later removed; no uncapped hourly "
      "TRAIN run exists yet (K unchanged here by D51).")

import plotly.graph_objects as go
fig = go.Figure()
for i, (k, r) in enumerate(RUNS7.items()):
    eq = r.equity_curve
    fig.add_trace(go.Scatter(x=(eq.index - eq.index[0]).total_seconds() / 86400, y=eq, name=k, line=dict(color=PAL[i], width=1.5)))
fig.add_hline(y=FLOOR, line=dict(color=DIV[2], width=1.2, dash="dash"), annotation_text="FTMO max-loss floor $90k")
dd = T7["days to max-loss breach"]
fig.update_layout(title=f"Equity vs FTMO's $90k floor: every book breaches it; hourly in {dd.iloc[2]:.0f}-{dd.iloc[3]:.0f} days, "
                        f"weekly in {dd.iloc[1]:.0f} (VAL) / {dd.iloc[0]:.0f} (TRAIN) days",
                  xaxis_title="days since start", yaxis_title="equity, $ (log)", yaxis_type="log",
                  legend=dict(orientation="h", y=1.12))
cellplot(fig, 7, "ftmo_rules")
