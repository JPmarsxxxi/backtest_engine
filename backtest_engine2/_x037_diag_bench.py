# Does the FOMC-eve book beat simply being long EVERY night, once both pay the same measured cost?
# Cell 7's IR of -0.638 is partly an artifact of exposure mismatch, but the question it raises is real:
# the event book is in the market 8 nights/yr; the all-nights book is in ~252. Selectivity has to pay
# for the forgone nights. #023 (live) is exactly the all-nights book with a filter, so this is also
# "does #037 add anything over what we already run?"
import numpy as np, pandas as pd
RT = (sp.entry_half_bp + sp.exit_half_bp).mean()          # 1.87 bp measured round trip
win = (d_now >= pd.Timestamp("2013-01-01"))

def book(mask, label, cost_bp):
    r = on_bp[mask & keep & win]
    n_yr = len(r) / 13.6
    net = r - cost_bp
    sh = net.mean() / r.std() * np.sqrt(n_yr)
    print(f"  {label:<26} n={len(r):<5} {r.mean():+7.2f} {net.mean():+7.2f} "
          f"{net.mean()*n_yr/100:+8.2f}% {n_yr:7.0f} {sh:+7.2f} {r.std():8.1f}")
    return net.mean() * n_yr / 100, sh

print(f"cost applied to BOTH books: {RT:.2f} bp round trip (measured at FOMC-eve stamps)")
print(f"\n  {'book':<26} {'n':<5} {'gross':>7} {'net':>7} {'ret/yr':>9} {'trd/yr':>7} {'Sharpe':>7} {'std bp':>8}")
a = book(eve, "FOMC-eve only (#037)", RT)
b = book(np.ones(len(on_bp), bool), "EVERY night", RT)
c = book(~eve, "every night EXCEPT eves", RT)
print(f"\n  -> every-night earns {b[0]/a[0]:.1f}x the annual return of the event book")
print(f"  -> Sharpe: event {a[1]:+.2f} vs every-night {b[1]:+.2f}")
print(f"\nBut the books are not exclusive. A combined book = every night, DOUBLE size on eves:")
w = np.where(eve, 2.0, 1.0)[keep & win]
r_all = on_bp[keep & win]; net_all = (r_all - RT) * w
n_yr = len(r_all) / 13.6
print(f"  combined: {net_all.mean()*n_yr/100:+.2f}%/yr  Sharpe "
      f"{net_all.mean()/ (r_all*w).std() * np.sqrt(n_yr):+.2f}")
