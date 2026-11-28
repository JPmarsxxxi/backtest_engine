# cell_C3.3 — report

## Sub-claim tested

**C3.3** (`SUBCLAIMS.md`, floor question: assumption): Funding is actually a real,
continuously-realized cost at the size implied — sanity-check the annualized magnitude of `funding`
at its ±1.5σ threshold against a plausible position-holding cost (not a rounding/units error in how
funding compounds).

Belongs to **C3 — Funding-extremity reversal** (`CLAIMS.md`): a deeply extreme `funding` print
predicts BTC perp reversal because funding is a real, repeatedly-charged cash cost that forces
over-levered positions to close. This row checks the load-bearing premise directly: is the dollar
cost actually large at the threshold C3 trades on, or is it too small to matter (or a units error in
the other direction)?

## Test used

Off-menu relative to `skills/14c-eda.md`'s Step-2 tool table (no ADF/IC/KS test answers "is this
dollar amount plausible") — it is floor question **#2, Assumption**, a direct arithmetic
sanity-check. Serves C3.3 only, within claim C3.

**Construction (point-in-time, matching `cell_C3.1.py`'s shared PIT rule for the claim family):**
BTC `funding` (8-hourly, discovery-clipped), causal **expanding** z-score inclusive of the current
print, `min_periods=90`. Sliced to **explore** (2020-09-01 → 2022-12-31). Every print with
**|z| ≥ 1.5** (the pre-registered, non-swept threshold) is a "threshold-crossing bar" — exactly the
set of prints at which C3.5's rule would trigger a trade. The raw `|funding|` at those bars was
annualized two ways: **simple** (`|funding| × 3 × 365 × 100`, the conventional non-compounding
convention for quoting an annualized funding rate) and **compounded**
(`((1+|funding|)^1095 − 1) × 100`), the latter as a cross-check against a "forgot to compound" error.

## Numbers

| statistic | value |
|---|---|
| explore funding prints | 2,556 |
| bars with \|z\| ≥ 1.5 | **153** |
| median raw \|funding\| at those bars | 0.001004 (≈0.10% per 8h print) |
| **median simple-annualized \|funding\|** | **109.9%/yr** |
| mean simple-annualized | 115.8%/yr |
| 5th / 95th pct simple-annualized | 64.3% / 180.9% |
| min / max simple-annualized | 35.4% / 272.6% |
| median compounded-annualized (cross-check) | 199.9%/yr |
| compound / simple ratio at the median | 1.82x |

## Verdict against the pre-registered rule

- Supported if median simple-annualized ≥1%/yr and ≤10,000%/yr.
- Refuted if <1%/yr or >10,000%/yr.
- Inconclusive if <30 crossing bars.

**153 crossing bars found (well above the 30-bar floor); median simple-annualized cost = 109.9%/yr,
inside [1, 10,000]%/yr. Verdict: SUPPORTED.**

The assumption holds: at the ±1.5σ threshold C3.5 actually trades on, BTC funding implies a
double-digit-to-triple-digit annualized cost (roughly 35%–270%/yr across the crossing distribution,
median ~110%/yr). That is a real, economically large carrying cost — large enough that a levered
long or short paying it every 8 hours has a genuine financial reason to close, which is the
mechanism C3 requires. It is also nowhere near the 10,000%/yr units-error bar, so there is no sign of
a rounding or units mistake in how the raw `funding` column was read (raw prints are ~0.0001–0.003,
consistent with Binance's known basis-point-scale 8-hourly rate convention).

## What worries me, reported next to the verdict

- **Compounding is not cosmetic here.** The compound/simple ratio at the median is **1.82x**, not
  close to 1x — compounding pushes the median annualized cost from 109.9% to 199.9%/yr. For typical
  (non-extreme) funding prints compounding barely matters at 1095 periods/year; it matters here
  specifically because the ±1.5σ-crossing prints are themselves large per-period rates (~0.03%-0.25%
  per 8h). Both conventions land the verdict the same way (both comfortably inside [1%, 10,000%]), so
  this does not change SUPPORTED, but it means "the annualized cost" is convention-dependent by
  roughly 2x at this threshold, not a rounding-noise-level difference — a downstream cell that quotes
  a single annualized-cost number should say which convention it used.
- **This row is a magnitude sanity-check, not an economics/cost-clearance test.** It says the
  *implied* cost is large enough to be a plausible mechanism; it does **not** net this against a
  round-trip trading cost estimate or check that C3.5's actual gross reversal captures any of this
  100%+/yr funding drag as realized P&L — that comparison is C3.9's job, not this row's. No trading
  cost estimate is used or needed here since nothing is being traded in this cell.
- **C3.1 (existence) already came back REFUTED** on this same explore window/coin (`|IC|` 0.0032–
  0.0087 at 8h/24h/48h, all under the 0.03 bar, per `cell_C3.1_report.md`/`ATTEMPTS.md`). C3.3 passing
  says the *assumption* about funding's economic size is sound — it says nothing about whether C3's
  headline reversal effect actually exists in this data, which C3.1 already put in serious doubt.
  These are independent sub-claims (C3.3 has no `depends on` entry) and are reported as measured, not
  reconciled into a single claim-level verdict here.

## Cost sanity note

No round-trip trading cost estimate applies to this row — it measures a carrying cost implied by
data, not a strategy P&L. Per `skills/04-costs.md` §4b, no spread is measured anywhere in this
dataset; that estimate is reserved for C3.9 where an actual net-of-cost spread is computed.

## Files

- `cell_C3.3_rule.md` — pre-registered rule (written before code).
- `cell_C3.3.py` — measurement code.
- `cell_C3.3_results.csv` — per-crossing-bar raw funding / simple-annualized / compound-annualized values.
- `plots/cell_C3.3_annualized_funding_at_threshold.png` — histogram of simple-annualized \|funding\|
  at |z|≥1.5 crossing bars, with the 1%/yr and 10,000%/yr bars and the median marked.
