# Skill 17b — Cost-Aware Construction (alpha pipeline Stage 5b / 5c / 5d)

> **Read `PROTOCOL.md`, `00-overview.md`, `12-alpha-overview.md` first.** Cell-loop and announcement rules apply.

> The *smart* signal→weights adapter. Instead of naive rank→weights, solve for weights that are optimal **net of per-side holding cost (swap)**. Three variants: **5b static** (single-period QP, `cost_aware`), **5c dynamic** (Gârleanu-Pedersen aim portfolio, turnover cost only, `garleanu_pedersen`), and **5d fusion** (`cost_aware_mpc`) — the multi-period MPC that does BOTH the dynamic trajectory AND the per-side holding cost (Boyd cvxportfolio Sec 5.2). 5d reduces to 5b at H=1 and to 5c at zero holding cost (both machine-precision-verified).

## Which one to use

| Signal profile | Tool | Why |
|---|---|---|
| Overnight hold, **slow / low-turnover** (carry, monthly factor) | **5b `cost_aware`** | holding cost dominates; no turnover to smooth → the dynamic part adds ≈0 (measured on carry: MPC +0.28 vs static +0.26). |
| **Fast, high-turnover** *and* holds overnight (swap) | **5d `cost_aware_mpc`** | you'd churn expensively chasing a fading signal — the MPC trades partially toward a decay-aware aim while paying the per-side swap. |
| High-turnover but **swap-free** (intraday, flat overnight) | **5c `garleanu_pedersen`** | only turnover cost matters; the closed form is cheap and needs no QP per bar. |

---

## When to load

- The book holds overnight on instruments whose **swap is dispersed / asymmetric** (FX, indices, metals, oil — *not* crypto, whose swap is symmetric → nothing to tilt on).
- You have a real gross signal **and** a covariance estimate, and want weights net of cost rather than raw rank.
- **Do NOT reach for it to rescue a dead signal** — it cannot manufacture a mean; it only reallocates. On near-uniform cost it adds ≈0.

---

## API

```python
from backtest.alpha_pipeline import cost_aware, garleanu_pedersen
from backtest.costs import Swap

# single source of the swap vector (also what the engine CHARGES):
swap = Swap.from_specs(ftmo_specs, symbols=universe, prices=last_px)   # backtest/costs/components.py:Swap.from_specs
cL, cS = cost_aware.costs_from_swap(swap, index=universe, periods_per_year=252)

# 5b static: per-rebalance cost-aware weights
w = cost_aware.run(alpha, Sigma, cost_long=cL, cost_short=cS,
                   gamma=8.0, leverage=1.0, dollar_neutral=True)        # backtest/alpha_pipeline/cost_aware.py:run

# 5c dynamic: solve once, then trade partially toward the aim each bar
sol = garleanu_pedersen.run(Sigma, Lam, B, Phi, gamma, rho)            # backtest/alpha_pipeline/garleanu_pedersen.py:run
x_t = x_prev + sol['M_rate'] @ (sol['aim_mat'] @ f_t - x_prev)
```

`source: backtest/alpha_pipeline/cost_aware.py:run`, `…/garleanu_pedersen.py:run`, `backtest/costs/components.py:Swap`.

---

## Math

- **5b static** (`cost_aware.run`): maximize `αᵀw − (γ/2)wᵀΣw − tc·‖w−w_prev‖₁ − cost_longᵀw⁺ − cost_shortᵀw⁻` s.t. `1ᵀw=0`, `‖w‖₁≤leverage`, `|wᵢ|≤cap`. Convex QP (cvxpy). Boyd et al. (cvxportfolio) holding-cost form, generalized to per-side. `cost_long/cost_short` are **per-period drags** (positive = pay, negative = credit) from `costs_from_swap`.
- **5c dynamic** (`garleanu_pedersen.run`): solves the value-function coefficients Axx/Axf (paper eqs E.4/E.5) → trading rate `M_rate = Λ⁻¹Axx` and aim `aim_t = Axx⁻¹Axf f_t`. Two principles: **trade partially** toward the aim (rate `a/λ<1`), and **aim in front** — slow-decay signals weighted more (Prop 4). Handles *turnover* cost over time; pair with 5b for the *holding* cost.

---

## Engine fit — the coherence rule

**The optimizer must weight on exactly the swap the engine charges.** Use one `Swap` object: `Swap.holding_cost()` charges it in the backtest; `Swap.rate_vectors()` → `costs_from_swap()` feeds the same numbers to the optimizer. Never build a second, parallel cost table for the optimizer.

---

## The load-bearing lesson (validated live, alpha log #036c)

Running the **cost-BLIND** optimizer can be **worse than naive equal-weight** — it concentrates into the highest-signal names, which on a carry/swap book are the highest-*cost* names. On the killed FX-carry book (net of real FTMO swap): equal-weight −0.11, **cost-blind −0.50**, **cost-aware +0.26** Sharpe. Only the cost-aware term flips it. *If you optimize, optimize net of cost — a half-measure hurts.*

---

## Mismatches with the spec

| Idea says | Pipeline has | Question to ask |
|---|---|---|
| "Weight the signal" | naive `rank` (Skill 17) vs cost-aware QP (17b). | Is there dispersed holding cost worth optimizing against? If costs are ~uniform, use rank — 17b adds nothing. |
| "Account for swap in sizing" | `cost_aware.run` w/ `Swap`-derived cost vectors. | Confirm the swap source is the *same* `Swap` the cost model charges (coherence rule). |
| "Trade toward a target slowly / weight persistent signals more" | `garleanu_pedersen.run` (5c dynamic). | Do you have factor loadings B + mean-reversion Φ? If not, use 5b static. |
| "Just optimize returns vs risk" | that's cost-blind — **flagged to hurt** on swap books. | Confirm intent; default to cost-aware. |

---
