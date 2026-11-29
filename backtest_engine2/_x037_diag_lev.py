# Sizing arithmetic for the Stage 5 announcement: what leverage does a +10% FTMO target need,
# and does that leverage breach the 5% daily / 10% total loss rules on the observed tail?
import numpy as np
print(f"net bp/event: mean {net_bp.mean():+.2f}  median {np.median(net_bp):+.2f}  "
      f"std {net_bp.std():.1f}")
print(f"worst {net_bp.min():+.1f} bp   best {net_bp.max():+.1f} bp   "
      f"5th pct {np.percentile(net_bp,5):+.1f}   1st pct {np.percentile(net_bp,1):+.1f}")
print(f"per-event Sharpe {net_bp.mean()/net_bp.std():.3f}  -> annualised (x sqrt(7.9)) "
      f"{net_bp.mean()/net_bp.std()*np.sqrt(7.9):.2f}")
print()
for L in (1, 5, 10, 15, 20):
    yr = (1 + L*net_bp.mean()/1e4)**7.9 - 1
    print(f"  {L:>2}x leverage: {yr:+7.2%}/yr   worst single event {L*net_bp.min()/1e4:+7.2%}   "
          f"5th pct {L*np.percentile(net_bp,5)/1e4:+6.2%}"
          f"{'   <-- BREACHES 5% daily' if abs(L*net_bp.min()/1e4) > 0.05 else ''}")
print()
need = 0.10
L_need = (np.log1p(need)/7.9) / (net_bp.mean()/1e4)
print(f"leverage needed for +10%/yr: ~{L_need:.1f}x  -> worst observed event = "
      f"{L_need*net_bp.min()/1e4:+.1%} on one night")
