"""LEVEL-1 SYNTHETIC PROOF of the cost-aware optimizer (roadmap item #1).

Standard = the engine's known-edge test: build a world where we KNOW the answer, and check the tool
recovers it -- WITH controls that can FAIL it, so a pass is real and not rigged.

Design (isolates COST handling, not signal quality: all books get the SAME true alpha):
  3 books, each a dollar-neutral long/short weight vector on the same universe --
    EQ  = equal-weight by sign(alpha)          (naive, cost-blind)
    CB  = optimizer with cost terms = 0         (cost-BLIND optimizer = mean-variance)
    CA  = optimizer with real per-side costs    (cost-AWARE)
  All three ACTUALLY PAY the same real holding cost in realized P&L.

PASS (all four must hold):
  (1) MAIN (dispersed asymmetric cost):  net Sharpe  CA > CB  by a clear margin
  (2) SIGNATURE:                         gross Sharpe CA <= CB  (CA gives up gross to save net)
  (3) CONTROL zero-cost world:           CA == CB   (no spurious tilt when nothing to tilt for)
  (4) CONTROL symmetric-uniform cost:    CA ~ CB    (gain must come from DISPERSION, not fanciness)
"""
import numpy as np
import pandas as pd
from costaware_opt import optimize, holding_cost

RNG = np.random.default_rng(7)
N, T = 40, 4000
ANN = np.sqrt(252)
DAY = 1 / 252


def sharpe(x):
    return x.mean() / x.std() * ANN


def equal_weight(alpha, leverage=1.0):
    s = np.sign(alpha)
    s = s - s.mean()                      # dollar-neutral
    return leverage * s / (np.abs(s).sum() + 1e-12)


def cost_screen(alpha, cost_long, cost_short, leverage=1.0):
    """Naive one-line rule: DROP any name whose relevant-side holding cost exceeds |alpha|,
    then equal-weight the survivors dollar-neutral. Tests whether the optimizer beats a dumb screen."""
    side = np.where(alpha > 0, cost_long, cost_short)   # cost on the side you'd hold
    keep = np.abs(alpha) > side
    w = np.sign(alpha).astype(float) * keep
    if keep.any():
        w[keep] -= w[keep].mean()                       # dollar-neutral among survivors
    return leverage * w / (np.abs(w).sum() + 1e-12)


def make_world():
    """Return (alpha, Sigma, R, cL, cS): fixed alpha, factor+idio cov, T daily returns, per-side costs."""
    alpha = RNG.normal(0, 3e-4, N)                        # true daily expected returns (~3bp sd)
    beta = RNG.normal(1.0, 0.3, N)
    var_f, var_i = 0.01 ** 2, 0.01 ** 2                   # factor & idio daily variance
    Sigma = np.outer(beta, beta) * var_f + np.diag(np.full(N, var_i))
    f = RNG.normal(0, np.sqrt(var_f), T)
    idio = RNG.normal(0, np.sqrt(var_i), (T, N))
    R = f[:, None] * beta[None, :] + alpha[None, :] + idio  # realized daily returns

    # per-side HOLDING cost (daily drag, positive). Skewed: most cheap, a few oil/crypto-like brutal.
    # asymmetric: long vs short cost drawn independently. annual % -> daily.
    cL = RNG.exponential(0.10, N) * DAY                   # mean 10%/yr, tail to ~50%+/yr
    cS = RNG.exponential(0.10, N) * DAY
    return alpha, Sigma, R, cL, cS


def evaluate(w, R, cL, cS):
    gross = R @ w
    hc = holding_cost(w, cL, cS)                          # constant daily drag (weights static)
    net = gross - hc
    return dict(gross_sh=sharpe(gross), net_sh=sharpe(net),
                net_yr=net.mean() * 252 * 100, gross_yr=gross.mean() * 252 * 100,
                holdcost_bp=hc * 1e4)


def run_case(name, alpha, Sigma, R, cL, cS, gamma=8.0):
    w_eq = equal_weight(alpha)
    w_scr = cost_screen(alpha, cL, cS)                                           # naive cost-screen
    w_cb = optimize(alpha, Sigma, cost_long=None, cost_short=None, gamma=gamma)   # cost-blind
    w_ca = optimize(alpha, Sigma, cost_long=cL, cost_short=cS, gamma=gamma)       # cost-aware
    rows = {}
    for tag, w in [('EQ', w_eq), ('SCR', w_scr), ('CB', w_cb), ('CA', w_ca)]:
        rows[tag] = evaluate(w, R, cL, cS)
    print(f"\n=== {name} ===")
    df = pd.DataFrame(rows).T[['gross_sh', 'net_sh', 'gross_yr', 'net_yr', 'holdcost_bp']]
    df.columns = ['grossSh', 'netSh', 'gross%/yr', 'net%/yr', 'holdcost_bp/d']
    print(df.round(3).to_string())
    return rows, (w_cb, w_ca)


alpha, Sigma, R, cL, cS = make_world()

# ---- MAIN: dispersed asymmetric cost ----
main, (wcb, wca) = run_case("MAIN  (dispersed asymmetric holding cost)", alpha, Sigma, R, cL, cS)

# weight inspection: does CA pull away from the most expensive-to-hold names?
side_cost = np.where(wcb > 0, cL, cS)                     # cost on the side CB wants to hold
expensive = np.argsort(-side_cost)[:8]                    # 8 priciest positions under CB
print(f"\n  8 priciest CB positions -> avg |w|:  CB {np.abs(wcb[expensive]).mean():.4f}"
      f"   CA {np.abs(wca[expensive]).mean():.4f}   (CA should be smaller)")

# ---- CONTROL 1: zero-cost world (CA told costs=0 -> must equal CB) ----
z = np.zeros(N)
ctrl0, _ = run_case("CTRL-0 (zero-cost world: CA must == CB)", alpha, Sigma, R, z, z)
ca_eq_cb = np.allclose(ctrl0['CA']['net_sh'], ctrl0['CB']['net_sh'], atol=1e-6)

# ---- CONTROL 2: symmetric UNIFORM cost (no dispersion -> CA ~ CB) ----
u = np.full(N, 0.10 * DAY)
ctrlU, _ = run_case("CTRL-U (symmetric uniform cost: CA ~ CB, tiny gain)", alpha, Sigma, R, u, u)

# ---------------- VERDICT ----------------
main_gain = main['CA']['net_sh'] - main['CB']['net_sh']
unif_gain = ctrlU['CA']['net_sh'] - ctrlU['CB']['net_sh']
sig = main['CA']['gross_sh'] <= main['CB']['gross_sh'] + 1e-6

print("\n" + "=" * 62)
print("VERDICT")
print(f"  (1) MAIN net-Sharpe gain  CA-CB      = {main_gain:+.3f}   (want clearly > 0)")
print(f"  (2) SIGNATURE gross CA<=CB           = {sig}   (CA trades gross for net)")
print(f"  (3) CTRL-0 zero-cost  CA==CB         = {ca_eq_cb}")
print(f"  (4) CTRL-U uniform-cost gain         = {unif_gain:+.3f}   (want ~0, << main gain)")
passed = (main_gain > 0.10) and sig and ca_eq_cb and (unif_gain < 0.5 * main_gain)
print(f"\n  RESULT: {'PASS - cost-aware weighting validated' if passed else 'FAIL / inconclusive'}")
