"""x098 - measure the real round-trip cost of every FTMO crypto CFD.

Banked as a file this time: x095 (the 2026-08-26 cost menu) was run inline and never saved, so its
ETHUSD 2.410 bp / BTCUSD 0.132 bp numbers could not be re-verified. This one is reusable.

Cost model, per round trip:
    commission  0.0325% per side of notional = 6.50 bp   (FTMO crypto, flat across symbols)
    spread      measured here, live, as a median over a sampling window
    swap        30%/yr charged BOTH sides = 8.22 bp per rollover crossed
"""
import sys, time, argparse
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

COMM_RT, SWAP_NIGHT = 6.50, 30.0 / 365 * 100
SYMS = ["BTCUSD", "ETHUSD", "XRPUSD", "SOLUSD", "LTCUSD", "BCHUSD",
        "ADAUSD", "DOTUSD", "DOGEUSD", "BNBUSD"]


def main(seconds, holds):
    if not mt5.initialize():
        print("MT5 initialize FAILED:", mt5.last_error())
        return 1
    a = mt5.account_info()
    if a is None:
        print("connected to terminal but NO ACCOUNT:", mt5.last_error())
        mt5.shutdown()
        return 1
    print("account {}  server {}  balance {:,.2f} {}  trade_allowed={}".format(
        a.login, a.server, a.balance, a.currency, a.trade_allowed))

    for s in SYMS:
        mt5.symbol_select(s, True)
    time.sleep(1.5)

    acc = {s: [] for s in SYMS}
    t0 = time.time()
    print("\nsampling live quotes for {}s ...".format(seconds), flush=True)
    while time.time() - t0 < seconds:
        for s in SYMS:
            tk = mt5.symbol_info_tick(s)
            if tk and tk.bid > 0 and tk.ask > 0:
                acc[s].append(((tk.ask - tk.bid) / ((tk.ask + tk.bid) / 2)) * 1e4)
        time.sleep(0.25)

    rows = []
    for s in SYMS:
        i = mt5.symbol_info(s)
        v = np.array(acc[s])
        if i is None or len(v) == 0:
            print("  {:<9} NO QUOTES".format(s))
            continue
        tk = mt5.symbol_info_tick(s)
        rows.append(dict(symbol=s, n=len(v), px=(tk.ask + tk.bid) / 2,
                         spread_bp=float(np.median(v)), sp_p90=float(np.percentile(v, 90)),
                         sp_min=float(v.min()), sp_max=float(v.max()),
                         swap_long=i.swap_long, swap_short=i.swap_short,
                         vol_min=i.volume_min, contract=i.trade_contract_size,
                         tradeable=(i.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL)))
    mt5.shutdown()

    d = pd.DataFrame(rows).sort_values("spread_bp")
    print("\n" + "=" * 108)
    print("FTMO CRYPTO COST MENU - round trip, bp of notional")
    print("=" * 108)
    print("{:<9}{:>12}{:>11}{:>10}{:>10}{:>9}".format(
        "symbol", "price", "spread bp", "p90", "min vol", "trade?")
        + "".join("{:>13}".format("TOTAL {}h".format(h)) for h in holds))
    for _, r in d.iterrows():
        line = "{:<9}{:>12,.4f}{:>11.3f}{:>10.3f}{:>10.2f}{:>9}".format(
            r.symbol, r.px, r.spread_bp, r.sp_p90, r.vol_min, "yes" if r.tradeable else "NO")
        for h in holds:
            rolls = max(1, int(np.ceil(h / 24.0)))          # a 12h+ hold crosses >=1 rollover
            line += "{:>13.2f}".format(COMM_RT + r.spread_bp + SWAP_NIGHT * rolls)
        print(line)
    print("\ncommission {:.2f} bp RT (0.0325%/side) + spread + swap {:.2f} bp per rollover crossed"
          .format(COMM_RT, SWAP_NIGHT))
    print("swap_long / swap_short (%/yr): " + ", ".join(
        "{} {:.0f}/{:.0f}".format(r.symbol, r.swap_long, r.swap_short) for _, r in d.iterrows()))
    out = "data/ftmo_crypto_cost_menu.parquet"
    d.to_parquet(out)
    print("\nbanked -> {}".format(out))

    print("\nWHAT A 12h SQUEEZE TRADE MUST CLEAR (gross bp) at a 3x edge/cost gate:")
    for _, r in d.iterrows():
        tot = COMM_RT + r.spread_bp + SWAP_NIGHT
        print("   {:<9} cost {:>6.2f} bp  ->  needs {:>6.1f} bp gross".format(r.symbol, tot, tot * 3))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=45)
    ap.add_argument("--holds", type=int, nargs="+", default=[12, 24])
    a = ap.parse_args()
    sys.exit(main(a.seconds, a.holds))
