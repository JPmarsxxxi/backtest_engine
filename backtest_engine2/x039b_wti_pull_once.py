"""Pull USOIL.cash ticks ONCE to parquet. Every later computation reads the file, not MT5,
so results are reproducible. (Two live-pull runs disagreed - one returned 53 release days,
the next returned zero - so the pull is not deterministic and must be pinned.)"""
import sys
from datetime import datetime, timedelta

import MetaTrader5 as mt5
import pandas as pd

OUT = r"C:\Users\User\AppData\Local\Temp\claude\C--Users-User-finding-alphas\c7b72fd6-9902-4713-bf41-82d4b3bedf8e\scratchpad\usoil_ticks.parquet"

if not mt5.initialize():
    print("INIT FAIL:", mt5.last_error()); sys.exit(1)
print("connected:", mt5.account_info().server)

now = datetime.now()
tk = mt5.copy_ticks_range("USOIL.cash", now - timedelta(days=365), now, mt5.COPY_TICKS_INFO)
err = mt5.last_error()
mt5.shutdown()

if tk is None or len(tk) == 0:
    print("PULL FAILED:", err); sys.exit(2)

t = pd.DataFrame(tk)
t["ts"] = pd.to_datetime(t.time_msc, unit="ms", utc=True)
t = t[(t.bid > 0) & (t.ask > 0)][["ts", "bid", "ask"]].reset_index(drop=True)
t.to_parquet(OUT, index=False)
print(f"saved {len(t):,} ticks  {t.ts.min()} -> {t.ts.max()}  -> {OUT}")
