# How much did the `on_bp != 0` filter inflate the quoted gross? A zero overnight gap is a REAL
# outcome (tick-size quantization in the 1990s, when SPY quoted in 1/16ths), not a bad tick.
import numpy as np
import pandas as pd
allv = np.isfinite(on_bp)
for lbl, m in (("1994+ (full)", np.ones(len(on_bp), bool)),
               ("2013+", d_now >= pd.Timestamp("2013-01-01"))):
    a = on_bp[eve & allv & m]
    b = on_bp[eve & keep & m]
    z = int((eve & allv & m).sum() - (eve & keep & m).sum())
    print(f"{lbl:<14} all events n={len(a):<4} mean {a.mean():+7.3f} bp   |   "
          f"keep-filtered n={len(b):<4} mean {b.mean():+7.3f} bp   |   "
          f"zero-gap nights dropped {z}, inflation {b.mean() - a.mean():+.3f} bp")
zr = on_bp[eve & allv & (on_bp == 0)]
print(f"\nzero-gap FOMC eves: {len(zr)}; by decade:")
print(pd.Series(1, index=d_now[eve & allv & (on_bp == 0)]).groupby(lambda d: f"{d.year//10*10}s").sum().to_string())
