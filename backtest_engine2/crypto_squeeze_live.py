"""#045 FUNDING-SQUEEZE — LIVE (candidate 'a', the og spec logic). BTCUSD on FTMO.

THE RULE, unchanged from the arc. Nothing here is fitted:
    fire  =  funding_z < -1.5  AND  adv > 1.0        -> BUY, hold a FLAT 12 hours, close.
    funding_z = z-score of the Binance BTCUSDT perp funding rate over a 30-day window (8640 5-min bars)
    adv       = -sign(funding_z) * 4h_log_return / (24h_realised_vol * sqrt(48))
"Crowded short, and price is moving against them" -> buy in front of the forced covering.

WHY THIS ONE IS LIVE AND THE ML MODELS ARE NOT (2026-09-02, user's call):
  test split, BTC 2024-01-02..2024-07-31, $10k, 1x notional, all costs charged
    a  THIS RULE (real 12h hold)      21 trades  61.90%  +41.88 bp  Sharpe 1.30  maxDD  -6.52%  P 0.840
    b  forest d8, barrier label      152 trades  55.26%   +5.96 bp  Sharpe 0.57                 P 0.670
    c  forest d1, net-of-cost label   85 trades  65.88%  +19.95 bp  Sharpe 1.18  maxDD -17.32%  P 0.816
  Both ML variants BREACH FTMO's 10% static loss limit at 1x notional, unlevered. This rule does not.
  It also has the best bp/trade, the best Sharpe and the best P-value, on a twentieth of the trades.

WHAT THIS RUN IS AND IS NOT. It is NOT a validation - the power analysis says confirming a Sharpe
~0.56 edge takes >13 years, and 1,318 trades at ~3/month is 25 years. It IS a monitoring exercise
with a downside tripwire: real fills instead of assumed ones, implementation bugs exposed, and a
kill if it is badly wrong. Do not read a good month as evidence.

PRE-COMMITTED KILL LINE (written 2026-09-02, BEFORE the first live trade).
Per-trade sd from the test window = 194 bp. One-sided 95%: if the true edge were zero, the running
mean would fall below these only 5% of the time. Breach = stop, do not re-tune.
        n >= 20 trades   kill if mean net < -71.4 bp
        n >= 40 trades   kill if mean net < -50.5 bp
        n >= 60 trades   kill if mean net < -41.2 bp
    HARD STOP at any time: account drawdown from peak >= 8% (FTMO's static limit is 10%).
Confirming a SMALL POSITIVE edge is not achievable here and is not the goal.
"""
import os, sys, json, time, urllib.request, zipfile, io
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MAGIC = 160165                      # unique - never shared (160160/61 fx, 160162/64 overnight)
SYMBOL, BINANCE = "BTCUSD", "BTCUSDT"
LOTS = 0.06                         # ~46% of a $10k account. Sizing does not change bp/trade;
                                    # smaller size is strictly safer for a measurement exercise.
Z_ENTRY, ADV_ENTRY = -1.5, 1.0
HOLD_MIN = 720                      # 12h, flat
ZW, VOLW, TRW = 8640, 288, 48       # 30d z-score, 24h vol, 4h trend  (all in 5-min bars)
DD_HARD_STOP = 0.08
DRY = False
BARS_PQ = os.path.join(DATA, "crypto_squeeze_bars.parquet")
FUND_PQ = os.path.join(DATA, "crypto_squeeze_funding.parquet")
LOG_PQ = os.path.join(DATA, "crypto_squeeze_live_log.parquet")
STATUS = os.path.join(DATA, "crypto_squeeze_status.txt")
B = "https://fapi.binance.com"


def _get(url, timeout=25):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout)
    return json.loads(r.read())


def _fetch_klines(start_ms=None, limit=1500):
    u = "{}/fapi/v1/klines?symbol={}&interval=5m&limit={}".format(B, BINANCE, limit)
    if start_ms:
        u += "&startTime={}".format(int(start_ms))
    k = _get(u)
    if not k:
        return pd.DataFrame(columns=["t", "c"])
    d = pd.DataFrame([(int(r[0]), float(r[4])) for r in k], columns=["ms", "c"])
    d["t"] = pd.to_datetime(d.ms, unit="ms")
    return d[["t", "c", "ms"]]


def _fetch_funding(limit=500):
    f = _get("{}/fapi/v1/fundingRate?symbol={}&limit={}".format(B, BINANCE, limit))
    d = pd.DataFrame([(int(r["fundingTime"]), float(r["fundingRate"])) for r in f], columns=["ms", "funding"])
    d["t"] = pd.to_datetime(d.ms, unit="ms")
    return d[["t", "funding"]]


def history(min_bars=ZW + VOLW + 64):
    """Cache-backed 5-min bars + funding. Fetches only what is new. The z-score needs 30 days of
    bars, so a cold start pulls ~7 pages; every tick after that pulls one."""
    bars = pd.read_parquet(BARS_PQ) if os.path.exists(BARS_PQ) else pd.DataFrame(columns=["t", "c", "ms"])
    if len(bars) < min_bars:
        need = min_bars - len(bars) + 64
        start = int((datetime.now(timezone.utc) - timedelta(minutes=5 * need)).timestamp() * 1000)
        chunks = []
        while True:
            ch = _fetch_klines(start_ms=start)
            if ch.empty:
                break
            chunks.append(ch)
            start = int(ch.ms.iloc[-1]) + 1
            if ch.ms.iloc[-1] > (time.time() - 300) * 1000 or len(chunks) > 12:
                break
            time.sleep(0.15)
        if chunks:
            parts = [x for x in ([bars] + chunks) if len(x)]      # never concat an empty frame
            bars = pd.concat(parts, ignore_index=True) if parts else bars
    else:
        fresh = _fetch_klines(start_ms=int(bars.ms.max()) + 1, limit=500)
        if len(fresh):
            bars = pd.concat([bars, fresh], ignore_index=True)
    bars = bars.dropna(subset=["t"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    bars.tail(ZW * 2).to_parquet(BARS_PQ)

    fu = _fetch_funding()
    if os.path.exists(FUND_PQ):
        old = pd.read_parquet(FUND_PQ)
        fu = pd.concat([x for x in (old, fu) if len(x)], ignore_index=True)
    fu = fu.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    fu.tail(3000).to_parquet(FUND_PQ)
    return bars, fu


def signal():
    """Return (fired, funding_z, adv, bar_time, n_bars). Uses only CLOSED bars."""
    bars, fu = history()
    if len(bars) < ZW // 3 + VOLW:
        return False, np.nan, np.nan, None, len(bars)
    d = pd.merge_asof(bars.sort_values("t"), fu.rename(columns={"t": "ft"}).sort_values("ft"),
                      left_on="t", right_on="ft", direction="backward")
    lc = np.log(d.c)
    rv = lc.diff().rolling(VOLW).std()
    z = (d.funding - d.funding.rolling(ZW, min_periods=ZW // 3).mean()) / \
        d.funding.rolling(ZW, min_periods=ZW // 3).std()
    tr = lc.diff(TRW)
    adv = -np.sign(z) * tr / (rv * np.sqrt(TRW))
    i = len(d) - 1
    if not (np.isfinite(z.iloc[i]) and np.isfinite(adv.iloc[i])):
        return False, np.nan, np.nan, d.t.iloc[i], len(d)
    fired = bool((z.iloc[i] < Z_ENTRY) and (adv.iloc[i] > ADV_ENTRY))
    return fired, float(z.iloc[i]), float(adv.iloc[i]), d.t.iloc[i], len(d)


def resolve():
    if not mt5.symbol_select(SYMBOL, True):
        return None
    return SYMBOL if mt5.symbol_info(SYMBOL) else None


def _pos():
    p = mt5.positions_get(symbol=SYMBOL)
    for x in (p or []):
        if x.magic == MAGIC:
            return x
    return None


def _order(side, lots, comment, position=None):
    """position=<ticket> is required to CLOSE on this account. Found 2026-09-08: this
    account runs in hedging mode, not netting - an opposite-direction order with no
    position ticket does not close anything, it opens a second, independent position.
    The very first live trade (2026-09-05) hit exactly this: the 12h exit sent a bare
    SELL, which opened a new short instead of closing the long, and the code then
    believed itself flat while MT5 still held both. It retried every minute for 3 days
    (3,158 'not enough money' failures) because every retry was itself another
    unticketed order attempt. Both stray positions closed by hand 2026-09-08."""
    tk = mt5.symbol_info_tick(SYMBOL)
    px = tk.ask if side == "BUY" else tk.bid
    req = dict(action=mt5.TRADE_ACTION_DEAL, symbol=SYMBOL, volume=float(lots),
               type=mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL,
               price=px, deviation=50, magic=MAGIC, comment=comment[:31],
               type_time=mt5.ORDER_TIME_GTC, type_filling=mt5.ORDER_FILLING_IOC)
    if position is not None:
        req["position"] = position
    if DRY:
        print("DRY {} {} {} @ {:.2f}".format(side, lots, SYMBOL, px)); return None
    return mt5.order_send(req)


def _fill_price(r, side):
    """The real fill, not the pre-trade quote. r.price came back 0.00 on both legs of
    the first live trade (2026-09-05/06) - this broker does not reliably populate it
    on the order result. r.deal is the resulting deal's ticket; its own history record
    carries the true executed price and is the reliable source. Falls back to the
    live tick only if even that is unavailable - an approximation, not a real fill."""
    if r is not None and getattr(r, "deal", None):
        deals = mt5.history_deals_get(ticket=r.deal)
        if deals:
            return deals[0].price
    if r is not None and r.price:
        return r.price
    tk = mt5.symbol_info_tick(SYMBOL)
    return tk.ask if side == "BUY" else tk.bid


def _deal_net(position_ticket, entry_fill, volume, tries=6, wait_s=0.5):
    """Net from the venue's own cash flows (live-trading SPEC S3), not a hard-coded cost:
    (profit + commission + swap + fee) / (volume * contract size * entry fill) in bp.
    Replaces the fixed commission-plus-swap formula, which charged a swap whether or not a rollover was crossed."""
    for _ in range(tries):
        deals = mt5.history_deals_get(position=position_ticket) or ()
        if any(d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY) for d in deals):
            cs = mt5.symbol_info(SYMBOL).trade_contract_size
            cash = {"deal_profit": float(sum(d.profit for d in deals)),
                    "deal_commission": float(sum(d.commission for d in deals)),
                    "deal_swap": float(sum(d.swap for d in deals)),
                    "deal_fee": float(sum(getattr(d, "fee", 0.0) for d in deals))}
            notional = float(volume) * cs * float(entry_fill)
            cash["net_bp"] = sum(cash.values()) / notional * 1e4 if notional else float("nan")
            return cash
        time.sleep(wait_s)
    return None


def _log(row):
    df = pd.DataFrame([row])
    if os.path.exists(LOG_PQ):
        df = pd.concat([pd.read_parquet(LOG_PQ), df], ignore_index=True)
    df.to_parquet(LOG_PQ)


def _kill_check():
    """The pre-committed tripwire. Returns a string if breached, else None."""
    if not os.path.exists(LOG_PQ):
        return None
    d = pd.read_parquet(LOG_PQ)
    d = d[d.action == "exit"]
    n, m = len(d), (d.net_bp.mean() if len(d) else 0.0)
    for lim, thr in ((60, -41.2), (40, -50.5), (20, -71.4)):
        if n >= lim and m < thr:
            return "KILL LINE BREACHED: n={} mean net {:+.2f} bp < {:+.1f}".format(n, m, thr)
    return None


def heartbeat():
    pass


def write_status(state, acct=None, err=None):
    lines = ["variant=045_squeeze_rule", "time=" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "state=" + state, "pid={}".format(os.getpid())]
    if acct is not None:
        lines += ["login={}".format(acct.login), "balance={:.2f}".format(acct.balance),
                  "equity={:.2f}".format(acct.equity)]
    if err:
        lines.append("err={}".format(err))
    k = _kill_check()
    if k:
        lines.append("KILL=" + k)
    try:
        with open(STATUS, "w") as f:
            f.write("\n".join(lines) + "\n")
    except Exception:
        pass


def step(sym, st):
    now = datetime.now(timezone.utc)
    k = _kill_check()
    if k:
        print(k + "  -- no new entries. Close manually and review.")
        st["halted"] = True

    acct = mt5.account_info()
    peak = max(st.get("peak_equity", acct.equity), acct.equity)
    st["peak_equity"] = peak
    if peak > 0 and (acct.equity / peak - 1) <= -DD_HARD_STOP:
        print("HARD STOP: drawdown {:.2%} from peak".format(acct.equity / peak - 1))
        st["halted"] = True

    pos = _pos()
    # ---- exit: a flat 12h from entry -----------------------------------------------------------
    if pos is not None:
        opened = st.get("open") or {}
        et = pd.Timestamp(opened.get("entry_time")) if opened.get("entry_time") else \
            pd.Timestamp(pos.time, unit="s", tz="UTC")
        if et.tzinfo is None:
            et = et.tz_localize("UTC")
        held = (now - et.to_pydatetime()).total_seconds() / 60.0
        if held >= HOLD_MIN:
            r = _order("SELL", pos.volume, "045sq exit", position=pos.ticket)
            ok = DRY or (r is not None and r.retcode == mt5.TRADE_RETCODE_DONE)
            if ok:
                exit_px = _fill_price(r, "SELL") if not DRY else mt5.symbol_info_tick(SYMBOL).bid
                ep = opened.get("entry_fill", pos.price_open)
                gross = (np.log(exit_px) - np.log(ep)) * 1e4
                try:                                       # a failed lookup must not block logging the close
                    cash = _deal_net(pos.ticket, ep, pos.volume) if not DRY else None
                except Exception as e:
                    print("deal cash-flow lookup failed: {}".format(e))
                    cash = None
                _log(dict(action="exit", time=now, symbol=SYMBOL, entry_time=et, exit_time=now,
                          entry_fill=ep, exit_fill=exit_px, gross_bp=gross,
                          net_bp=cash["net_bp"] if cash else float("nan"), held_min=held,
                          net_source="fills" if cash else "missing",
                          funding_z=opened.get("funding_z"), adv=opened.get("adv"),
                          account=acct.login, dry=DRY, **{k: v for k, v in (cash or {}).items() if k != "net_bp"}))
                print("{} EXIT after {:.0f}min  gross {:+.2f} bp".format(now.strftime("%F %T"), held, gross))
                st["open"] = None
            else:
                print("exit not filled rc={}".format(getattr(r, "retcode", None)))
        return

    # ---- entry ---------------------------------------------------------------------------------
    if st.get("halted"):
        return
    fired, z, adv, bt, nb = signal()
    if bt is None:
        print("insufficient history ({} bars) - warming up".format(nb)); return
    if st.get("last_bar") == str(bt):
        return
    st["last_bar"] = str(bt)
    if not fired:
        return
    r = _order("BUY", LOTS, "045sq entry")
    ok = DRY or (r is not None and r.retcode == mt5.TRADE_RETCODE_DONE)
    if ok:
        fill = _fill_price(r, "BUY") if not DRY else mt5.symbol_info_tick(SYMBOL).ask
        st["open"] = dict(entry_time=now.isoformat(), entry_fill=fill, funding_z=z, adv=adv)
        _log(dict(action="entry", time=now, symbol=SYMBOL, entry_time=now, entry_fill=fill,
                  funding_z=z, adv=adv, lots=LOTS, account=acct.login, dry=DRY))
        print("{} ENTER LONG  funding_z {:+.2f}  adv {:+.2f}  fill {:.2f}".format(
            now.strftime("%F %T"), z, adv, fill))
    else:
        print("entry not filled rc={} (10027 = AutoTrading button OFF)".format(getattr(r, "retcode", None)))


if __name__ == "__main__":
    if not mt5.initialize():
        print("MT5 init failed:", mt5.last_error()); sys.exit(1)
    print("account:", mt5.account_info().login, " symbol:", resolve())
    f, z, a, bt, nb = signal()
    print("bars {}  last {}  funding_z {:+.3f}  adv {:+.3f}  ->  {}".format(
        nb, bt, z, a, "FIRE" if f else "no signal"))
    print("kill check:", _kill_check() or "clear")
    mt5.shutdown()
