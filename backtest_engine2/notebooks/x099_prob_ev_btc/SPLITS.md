# SPLITS — x099 BTC probability / EV arc

Declared **2026-09-03, before any conditional estimator existed**, at the user's instruction
("i dont think we should peak at val and test"). Recorded here rather than merely stated, per the
precedent in `_SEALED_HOLDOUT.md`.

## The splits

| split | from | to | days | share | status |
|---|---|---|---|---|---|
| **TRAIN** | 2017-08-18 | 2023-03-19 | 2,040 | 80% | open — all EDA runs here |
| *embargo* | 2023-03-20 | 2023-03-24 | 5 | — | unused |
| **VAL** | 2023-03-25 | 2023-11-30 | 251 | 10% | **closed** until >1 candidate estimator exists |
| *embargo* | 2023-12-01 | 2023-12-05 | 5 | — | unused |
| **TEST** | 2023-12-06 | 2024-07-31 | 239 | 10% | **closed** — one shot, pre-registered |
| **SEALED** | 2024-08-01 | present | — | — | `_SEALED_HOLDOUT.md` — user's call only |

5-day embargo between splits. A 1-day-horizon label needs only 1 day of purge; 5 costs nothing and
covers any short trailing window that straddles a boundary.

## Why the TRAIN boundary is 2023-03-19

It is the **exposure boundary**, not a judgement about regimes. `cell_01.py` (2026-09-03) read
2017-08-18 -> 2023-03-19 and stopped there because `data/binance_btcusdt_1m/` has an 883-day hole
(2023-03-20 -> 2025-08-18). What was seen: the target's MARGINAL distribution only — P(up),
P(up-net), P(stall), P(down-net), pooled and per year. **No predictor was touched, no conditional
relationship measured.** Aligning TRAIN to exactly that range makes the exposure harmless by
construction: everything already seen is training data, and nothing needs to be struck.

Cost of this choice, stated: VAL and TEST both sit in the 2023-24 recovery/ETF regime, so neither
tests regime robustness. The sealed holdout is what covers that.

## Rules

1. All EDA runs on **TRAIN only**.
2. **VAL** opens only when there is more than one candidate estimator and an actual choice between
   them. Cf. #046 lesson 5: *"a model tuned on validation degrades on test in proportion to how well
   it did on validation."*
3. **TEST** opens once, with the pass condition written before the run.
4. **SEALED** is not opened without the user saying so.
5. `load_daily()` in the notebook takes an explicit `split=` argument and **refuses** anything but
   `"train"` unless overridden in the call — a code-level guard, not a remembered rule.

## Data sources per split

| split | source | why |
|---|---|---|
| TRAIN | `data/binance_btcusdt_1m/` aggregated 1m -> daily UTC | full coverage of this range |
| VAL / TEST | `data/binance_hourly.parquet` (BTCUSDT) | the 1m archive has an 883-day hole covering both |

The two sources were cross-validated on **1,539 overlapping days: max |difference| = 0.000 bp**
(`cell_01.py`), so the change of source at the TRAIN/VAL boundary introduces no discontinuity.

---

## VAL CROSSING — pre-registered 2026-09-06, BEFORE the run

Recorded per `_SEALED_HOLDOUT.md` rule 2 ("opened ONCE, for a pre-registered test with a pass
condition written before the run") and rule 3 ("opening it is the user's call, not mine").
The user authorised the crossing on 2026-09-06.

**What is being tested.** The frozen specification in `SPEC.md` — retail_ls z7, stamp shift +1,
hourly decisions, Bayesian belief (lambda 1.0), enter at P>0.90, hold at P>0.50, 48h cap, one
position at a time, point-in-time spread + 6.50 bp commission + 8.22 bp swap tripled on Friday.
Every parameter was fixed before any VAL bar was read. No VAL data influenced any choice.

**How it is run.** One continuous `Engine.run()` across TRAIN -> VAL, results sliced by date for
reporting. The strategy is online — it learns bar by bar and never refits — so a continuous run is
the faithful simulation and a hard refit at the boundary would be less honest, not more. The 5-day
embargo (2023-03-20 -> 2023-03-24) is dropped from the panel so no bar straddles the boundary.

**Pass condition — written before the run.**

| verdict | condition |
|---|---|
| **PASS** | VAL net edge > 0 with t > 2, **and** VAL shrunk edge >= +5 bp/trade |
| **PARTIAL** | VAL net edge > 0 but t <= 2, **or** shrunk edge in (0, +5) |
| **FAIL** | VAL net edge <= 0 |

**Why +5 bp.** Cell 26's wide null — where the pipeline must find its own feature — produced
+7.32 bp, and the stated honest expectation was "closer to +7 than +13". A +5 bp floor means we
cannot pass on a number we would have predicted from TRAIN alone.

**Expected sample.** VAL is 251 days; at ~350 trades/yr that is ~240 trades. Enough for a t-stat,
not enough for a precise one. A PARTIAL is a likely and legitimate outcome.

**What this spends.** VAL only. TEST (2023-12-06 -> 2024-07-31) and SEALED (2024-08-01 -> present)
remain closed.

---

## VAL CROSSING #2 — the BOOK'S rule.  Pre-registered 2026-09-06, BEFORE the run.

**Why there is a second crossing.** Crossing #1 tested `q_in = 0.90` — a confidence threshold taken
from a 32-cell sweep on TRAIN, not from the lens. The book's threshold is INDIFFERENCE:

  "at the thresholds between one action and the next, the player will be indifferent"  (11:262)
  "at the threshold value, Y will be indifferent between jamming and folding. Hence the value of
   these two strategic options will be equal."                                          (12:92)

Indifference is `P(edge > cost) = 0.50`, i.e. trade when `|E[r]| > cost`. The book also argues
AGAINST a high confidence bar: "maximizing EV means taking advantage of all the information we have
at our disposal and NOT NECESSARILY WAITING FOR CONFIRMATION that the information is reliable"
(3:436-444) — its own worked example acts at 47%.

Crossing #1 therefore tested a rule the lens never proposed. The user asked for the book mapping to
be implemented and tested; that is what this is.

**Evidential status — stated plainly.** VAL has now been seen once. This is a SECOND test on the
same 251 days and its evidence is weaker than a first look. What makes it defensible rather than
p-hacking: `q = 0.50` is fixed by the BOOK, not chosen from VAL results. No VAL observation
influenced it — the rule existed in x099 cell 14 (rule B) long before VAL was opened. After this,
VAL is closed for good; any further variant needs TEST.

**What changes: exactly one parameter.**

| | crossing #1 | crossing #2 |
|---|---|---|
| entry | `P(edge>cost) > 0.90` | **`P(edge>cost) > 0.50`  (indifference)** |
| hold | `P(edge>cost) > 0.50` | `P(edge>cost) > 0.50` |
| everything else | unchanged | unchanged |

Only `q_in` moves. Horizon 12h, cap 48h, lambda 1.0, MIN_OBS 200, feature, stamp, costs, panel and
engine configuration are all identical, so the comparison isolates the deviation.

**Pass condition — written before the run.**

| verdict | condition |
|---|---|
| **PASS** | VAL net edge > 0 with t > 2, AND VAL shrunk edge >= +5 bp/trade |
| **PARTIAL** | VAL net edge > 0 but t <= 2, OR shrunk edge in (0, +5) |
| **FAIL** | VAL net edge <= 0 |

Same bar as crossing #1. Not relaxed — relaxing it after a failure is the thing this file exists
to prevent.

**Prior expectation, recorded so it cannot be revised afterwards.** On TRAIN the indifference rule
scored LOWER than the tuned one (x099 cell 20: 8.77 vs 11.53 shrunk). It trades far more often, so
n should be much larger than #1's 195. A larger n with a smaller per-trade edge could land either
side of the bar.
