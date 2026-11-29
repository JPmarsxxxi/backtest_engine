import numpy as np
for label, out, real in [("ADA-ONLY", out_a, rep_ada.sharpe), ("BASKET", out_b, rep_basket.sharpe)]:
    sh = np.array([o[0] for o in out]); nt = np.array([o[1] for o in out])
    print(f"{label}: trades/rep mean {nt.mean():.1f} (target {N_ENTRIES_REAL})  Sharpe mean {sh.mean():+.3f} "
          f"sd {sh.std():.3f}  real {real:+.3f}  p(null>=real)={(sh >= real).mean():.2f}")
