# cell_03 report — C3.2 assumption (legs not redundant)

**Sub-claim:** retail lean and top-trader lean are not redundant. **Test:** Pearson/Spearman corr,
raw levels + 7-day rolling z-score (off-menu, adapted; rule: `cell_03_rule.md`). **Data:** BTC
EXPLORE, `count_long_short_ratio` vs `sum_toptrader_long_short_ratio`, 139,344 joint bars (133,299
after rolling-window warmup). **Verdict: INCONCLUSIVE.**

## Numbers

| measure | pearson | spearman |
|---|---|---|
| raw levels | 0.2488 (p≈0) | 0.3899 (p≈0) |
| 7d rolling z-score | **0.0599** (p=3.5e-106) | 0.0484 (p=5.9e-70) |

Decision variable (per rule, rolling z-score Pearson) = **0.0599**.

## Verdict against the pre-committed rule

- REFUTED bar: > +0.5 — not hit.
- SUPPORTED bar: ≤ −0.05 — not hit.
- **INCONCLUSIVE band (−0.05, +0.5]: hit.** 0.0599 falls inside it.

**The rule is applied as written and it bites: this is not the outcome the tier-3 prior predicted.**
#045's −0.120 (tier-3, 30% trust) was negative; the fresh tier-1 measurement here is small but
**positive** on every one of the 4 measures (raw pearson, raw spearman, rolling-z pearson,
rolling-z spearman) — sign disagreement with the source I had trusted for this claim's mechanism
story. It does not cross the +0.5 redundancy-failure line, so it is not REFUTED — but it also does
not replicate the direction that motivated choosing C3 in the first place.

## What the data actually shows (explorer, not killer)

- Raw-level correlation (0.25–0.39) is meaningfully larger than the rolling-z-score correlation
  (0.05–0.06) — most of the raw comovement is common trend/level (both ratios drift over the same
  ~16-month window, e.g. shared bull-market crowding), not the fast, local comovement the rolling
  z-score isolates. This is itself informative for C3: normalizing away slow drift **before**
  differencing is doing real work, exactly what the mechanism story requires — it is only the
  **sign** of what's left over that disagrees with the tier-3 prior.
- The residual local correlation (~0.06) is small in absolute terms — legs are far from redundant
  in the sense the REFUTED bar cares about (+0.5). Whatever the spread nets out, it is not mostly
  canceling two near-identical signals.
- A small positive residual correlation is also consistent with a different, non-fatal mechanism:
  both legs may share a fast common factor (e.g. contemporaneous price move driving both cohorts'
  headline lean the same direction within the same 5-min bar) that a simple contemporaneous
  correlation cannot separate from the informed-vs-crowding divergence C3 actually needs. That is a
  question for **C3.3 (impostor)**, not this cell.

## Consequence for later sub-claims

- **No redirect claim opened.** INCONCLUSIVE per the pre-committed rule does not trigger the
  "propose a revised hypothesis" branch (14c Step 3.4) — proceeds to C3.3 with a stated caveat.
- **C3.3 (impostor)** should be read knowing the assumption gate did not cleanly pass: if the spread
  turns out to correlate with trailing volatility or trailing return, the sign-disagreement here is
  one plausible contributing reason, not an independent problem.
- **BELIEFS.md** update: this is tier-1, fresh, pre-registered — LR ≈0.9 per the rule's own
  INCONCLUSIVE branch (mild negative update, prior tier-3 replication did not clearly repeat).
- Caveat carried forward, protected: the disagreement is in **sign**, not magnitude — small and
  significant (p≈0 given n≈133k, but statistical significance at this sample size is a low bar;
  economic significance is what C3.5 actually tests).

## What was fixed this cell

Rolling z-score window fixed at 2016 bars (~7 days) as a **provisional** value only, explicitly
flagged not-yet-selected — C3.11 (specification stability) sweeps this properly later. Verified
analytically (and would have verified numerically if run) that a *static* whole-series z-score
would reproduce the raw-level correlation exactly, which is why raw levels are reported as context
rather than as a redundant third test.

## Ledger defect found and fixed this invocation (judge-returned)

**Defect:** `BELIEFS.md`'s evidence table runs entirely in **odds**, chained row over row
(prior_odds × LR_used), and is converted to a probability only once, on the final "Posterior" line
— per its own header formula ("odds form: prior_odds × ΠLR_used → posterior"). Claim 3's running
value after Step 1 was **0.591 odds = 37.1% probability** (matches `PLAN.md`'s 37%). This cell's
original update misread that "0.591" as if it were a probability of "59%," converted 59%→odds
(1.439), applied LR 0.9 → 1.295 odds, converted back → 56.4% ≈ "57%" — and wrote that into the
ledger as "down from 59%." Both numbers were wrong: the prior was never 59%, and the arithmetic
detoured through an extra, unneeded odds↔P round-trip instead of the table's own established
pattern of just multiplying the running odds by `LR_used`.

**Fix:** continued the correct chain: 0.591 × 0.9 = **0.532 odds → P ≈ 34.7%** (down from 37.1%).
No measured number and no verdict changed — corr=0.0599, the INCONCLUSIVE call, and LR_used=0.9 are
all untouched; only this one belief-bookkeeping step. Also relabeled the three evidence-table
headers (`odds→P` → `running odds`) and added explicit odds→P conversions to Claims 1 and 2's
posterior lines — their final numbers (14%, 25%) were already correct (odds and P round to the same
figure when odds are small), so nothing there needed correcting, only clarifying, to stop the same
misreading from happening again. Full detail in `BELIEFS.md`.

**Why this was easy to get wrong, and what would prevent it:** the table's column carries the label
"odds→P" while every cell inside it is actually still odds — the header promises a probability that
never actually appears until the prose line after the table. When the running value crosses into a
range that also looks plausible as a percentage (0.3–0.6, i.e. "30%–60%"), nothing in the table stops
a reader — including the writer of the next row — from treating it as one. Claims 1 and 2 never
surfaced this because their odds stayed low enough that odds≈P by coincidence; Claim 3 is exactly the
regime (odds getting close to 1) where the two diverge visibly. **Prevention:** rename the running
column so it cannot be misread as a probability (done above), or, better, carry **two** columns —
running odds and running P computed fresh each row from `odds/(1+odds)` — so every row is
self-auditing instead of the conversion happening once, silently, at the end where an error is
invisible until someone re-derives it.
