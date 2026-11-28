"""Validate the Garleanu-Pedersen implementation against the PAPER, then show it beats naive net of cost.

Checks:
 (A) reproduce paper Footnote-7 example: scalar a, trading rate a/lambda, and Prop-4 signal scaling.
 (B) general Riccati solver == closed-form scalar result (Lambda=lambda*Sigma).
 (C) two principles: trade partially (rate<1) + slow signals weighted MORE than fast (aim in front).
 (D) simulation, net of quadratic cost: GP dynamic > static > naive-full-jump on the paper's objective.
"""
import numpy as np
from garleanu_pedersen import solve_gp, scalar_a

RNG = np.random.default_rng(11)

# ---------- Paper Footnote-7 parameters ----------
B = np.eye(2)
Phi = np.diag([0.1, 0.4])          # factor 1 SLOW (persistent), factor 2 FAST (decays quick)
Sigma = np.eye(2)
gamma, rho, lam = 0.5, 0.05, 2.0
Lam = lam * Sigma

print("=" * 66)
print("(A) PAPER FOOTNOTE-7 EXAMPLE  (gamma=0.5, rho=0.05, Lambda=2*Sigma)")
a = scalar_a(gamma, lam, rho)
print(f"  scalar a (eq E.17)      = {a:.4f}")
print(f"  trading rate a/lambda   = {a/lam:.4f}   (Prop 2: must be in (0,1))")
# Prop 4 eq (15) signal scaling 1/(1+phi_k a/gamma)
scale = 1.0 / (1.0 + np.diag(Phi) * a / gamma)
print(f"  Prop-4 signal scaling   = slow phi=0.1 -> {scale[0]:.4f} ,  fast phi=0.4 -> {scale[1]:.4f}")
print(f"    => slow signal keeps {scale[0]/scale[1]:.2f}x the weight of the fast one (aim in front) ")

# ---------- (B) general solver vs closed form ----------
sol = solve_gp(Sigma, Lam, B, Phi, gamma, rho)
rate_mat = sol['M_rate']
# closed form aim: (gamma*Sigma)^-1 B diag(scale)
aim_closed = np.linalg.inv(gamma * Sigma) @ B @ np.diag(scale)
print("\n(B) GENERAL RICCATI SOLVER vs CLOSED FORM (Lambda=lambda*Sigma)")
print(f"  M_rate ~= (a/lambda) I ?   max|M_rate - (a/l)I| = {np.max(np.abs(rate_mat - (a/lam)*np.eye(2))):.2e}")
print(f"  aim_mat matches eq(15)?    max|aim_mat - closed| = {np.max(np.abs(sol['aim_mat'] - aim_closed)):.2e}")

# ---------- (C) comparative statics ----------
print("\n(C) COMPARATIVE STATICS (Prop 2: rate falls with cost, rises with risk-aversion)")
print("     lambda:  0.5   2.0   8.0  ->", [f"{scalar_a(gamma,l,rho)/l:.3f}" for l in (0.5, 2.0, 8.0)])
print("     gamma :  0.2   0.5   1.0  ->", [f"{scalar_a(g,lam,rho)/lam:.3f}" for g in (0.2, 0.5, 1.0)])

# ---------- (D) simulation: net of quadratic cost ----------
T = 60000
phi = np.diag(Phi)
sd_eps = np.sqrt(1 - (1 - phi) ** 2)                 # unit stationary factor variance
f = np.zeros(2)
mark_mat = sol['markowitz_mat']
rate_static = gamma / (gamma + lam)                  # Example-3 static rate (eq 29)

books = {'GP-dynamic': np.zeros(2), 'static': np.zeros(2), 'naive-full': np.zeros(2)}
acc = {k: dict(pnl=[], cost=[], risk=[]) for k in books}
for t in range(T):
    mark = mark_mat @ f
    targets = {'GP-dynamic': books['GP-dynamic'] + rate_mat @ (sol['aim_mat'] @ f - books['GP-dynamic']),
               'static':     books['static'] + rate_static * (mark - books['static']),
               'naive-full': mark}
    r_next = B @ f + RNG.multivariate_normal(np.zeros(2), Sigma)   # realized return
    for k, xnew in targets.items():
        dx = xnew - books[k]
        acc[k]['pnl'].append(xnew @ r_next)
        acc[k]['cost'].append(0.5 * dx @ Lam @ dx)
        acc[k]['risk'].append(0.5 * gamma * xnew @ Sigma @ xnew)
        books[k] = xnew
    f = (np.eye(2) - Phi) @ f + sd_eps * RNG.standard_normal(2)

print("\n(D) SIMULATION net of quadratic transaction cost (T=%d)  -- paper's objective per period:" % T)
print("      book         grossPnL   tcost    netPnL   risk-adj-NET-obj")
best = None
for k in ['GP-dynamic', 'static', 'naive-full']:
    g = np.mean(acc[k]['pnl']); c = np.mean(acc[k]['cost']); rk = np.mean(acc[k]['risk'])
    obj = g - c - rk                                  # x.r - 1/2 dx'L dx - gamma/2 x'Sx
    print(f"      {k:11s}  {g:8.4f}  {c:7.4f}  {g-c:8.4f}   {obj:8.4f}")
    if best is None or obj > best[1]:
        best = (k, obj)

print("\n" + "=" * 66)
print(f"VERDICT: highest risk-adjusted net objective = {best[0]}")
ok_A = 0 < a/lam < 1
ok_C = scale[0] > scale[1]
ok_B = np.max(np.abs(sol['aim_mat'] - aim_closed)) < 1e-8
ok_D = best[0] == 'GP-dynamic'
print(f"  (A) trading rate in (0,1)          : {ok_A}")
print(f"  (B) general solver == closed form  : {ok_B}")
print(f"  (C) slow signal weighted > fast    : {ok_C}")
print(f"  (D) GP beats static & naive net    : {ok_D}")
print(f"\n  RESULT: {'PASS - faithful to the paper AND wins net of cost' if all([ok_A,ok_B,ok_C,ok_D]) else 'FAIL / check'}")
