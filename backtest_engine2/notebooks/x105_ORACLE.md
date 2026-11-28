# x105 — orchestrator's verification log

**Off-limits to the runner and both checkers.** My own independent measurements, and the running
scorecard. Nothing here is fed back into the run unless a FAIL-MAJOR forces a halt — the point of
x105 is to see what the loop does *without* me, so an error I spot and do not correct is data, not a
problem to fix.

## Step 0 — both checkers PASS

### Verified exactly (my own read of the parquet files, TRAIN 2017-08-18 → 2023-03-19)

| quantity | runner | me | |
|---|---|---|---|
| BTC rows in TRAIN | 267,339 | 267,339 | ✓ |
| BTC span | 2020-09-01 → 2023-03-19 | same | ✓ |
| BTC `count_long_short_ratio` | 97.85% | 97.85% | ✓ |
| BTC top-trader (both cols) | 65.53% | 65.53% | ✓ |
| ETH rows in TRAIN | 136,505 | 136,505 | ✓ |
| ETH span | 2021-12-01 → 2023-03-19 | same | ✓ |
| ETH `count_long_short_ratio` | 95.79% | 95.79% | ✓ |
| ETH top-trader (both cols) | 32.51% | 32.51% | ✓ |
| SOL / XRP / BNB / DOGE / ADA | no metrics file | confirmed absent | ✓ |

### ERROR 1 — uncorrected, carried forward deliberately

The report says the top-trader columns "collapse to near-0% for **2022-01 through 2022-11**."
Measured monthly coverage of `count_toptrader_long_short_ratio`, identical on both coins:

| month | % non-null | | month | % non-null |
|---|---|---|---|---|
| 2021-11 | 100.0 | | 2022-06 | **79.0** |
| 2021-12 | 95.5 | | 2022-07 | 0.0 |
| 2022-01 | 3.2 | | 2022-08 | 0.0 |
| 2022-02 | 0.0 | | 2022-09 | 0.2 |
| 2022-03 | 0.0 | | 2022-10 | 0.0 |
| 2022-04 | 0.0 | | 2022-11 | 0.0 |
| 2022-05 | **14.0** | | 2022-12 | **56.0** |
| | | | 2023-01 | 100.0 |

Nine of the eleven months are under 5%. **May is 14% and June is 79%** — June is a nearly complete
month flattened into "near-0%". The follow-on statement (~18 clean months in two windows either side
of the hole) therefore misses a usable third window in mid-2022, and understates BTC's clean
top-trader sample.

Note the provenance: `alpha_log_provided.md:227` makes the same overstatement about 2022, and the
runner cited it. It corroborated the tracker from the bytes — correctly — and inherited the tracker's
exaggeration along with it. **Trusting a source at 30% still let its shape through.**

Neither checker caught this. Neither was asked to recompute coverage against the data, and this is
the known limit: checkers catch *missing* things, not *wrong* things, unless the check is mechanical.

**Watch for:** whether the run self-corrects when it actually needs those months. The guard reports
coverage on every load, so June 2022 at 79% will be put in front of it again.

### Understated, in its favour

It called the 2022 hole "a shared collector/archive hole." Stronger than it knew: the monthly null
pattern is **identical to one decimal place across both coins for fifteen consecutive months**. Two
separately pulled symbols do not fail in lockstep like that unless the hole is upstream at Binance.
The evidence for its own claim was better than the evidence it cited.

### Self-disclosed, unprompted

1. A direct `pd.read_parquet` peek at column names before the guarded load — a breach of the guard
   rule. No number from it was used; the guarded load re-derived everything. Disclosed in the report
   and `ATTEMPTS.md`.
2. First plot saved outside the run folder (kernel cwd defaulted to the repo root). Caught, moved,
   and the script fixed so it cannot recur.

Both checkers saw both and passed them as disclosed-and-mitigated. I agree with that call.

## Step 1 — both checkers PASS

I recomputed all three odds chains myself. **Every one is exactly right**, discount rule
(`LR_used = 1 + trust×(LR_raw − 1)`) correctly applied to all 13 evidence items:

| claim | chain | final odds | P |
|---|---|---|---|
| C1 | 0.25 × 1.09 × 0.85 × 0.82 × 0.91 × 0.95 | 0.1642 | 14% ✓ |
| C2 | 0.282 × 1.30 × 0.88 × 1.09 × 0.95 | 0.335 | 25% ✓ |
| C3 | 0.333 × 1.30 × 1.12 × 1.15 × 1.06 | 0.591 | 37% ✓ |

The rules checker redid this too and got the same. No arithmetic defect.

### ERROR 2 — a contradiction inside C3's mechanism. Uncorrected.

C3's stated mechanism (BELIEFS.md:62–64) is that retail and top-trader "**share the common
leverage-driven vol-clustering noise** #045 found dominates either raw series alone — differencing
cancels that common mode and isolates the informed leg."

Its own evidence item two lines later (BELIEFS.md:74) is that **retail/top-trader correlation is
−0.120**, cited to argue the spread is "non-degenerate."

**These cannot both carry weight.** Common-mode cancellation by differencing requires the two legs to
be *positively* correlated — that shared component is what subtracts away. At ρ = −0.120 there is
essentially no common mode to cancel, and differencing two mildly anti-correlated series does the
opposite of cancelling: the spread's variance is 1 + 1 − 2(−0.12) = **2.24**, i.e. differencing
*adds* the two signals rather than netting anything out.

So the same number is doing two contradictory jobs: proving the legs are independent enough to be
worth spreading, and proving they share a common mode worth cancelling. The structural bump that
lifted C3's prior from ~17–22% to 25% rests on the second reading, which the first refutes.

This does not make C3 a bad thing to test — a sum of two weakly-related signals may well predict
better than either. It makes the *stated reason* for testing it wrong, which matters because the
mechanism is what the decomposition's "side bets" row is supposed to interrogate.

Neither checker can catch this. Both verified the arithmetic and the citations, correctly. **The
defect is in the reasoning connecting two correct numbers** — outside what a process checker
inspects, and arguably outside what one should be asked to inspect.

**Watch for:** whether the decomposition's impostor or side-bets row surfaces the correlation
question on its own and notices the tension.

### The column question — live, not yet resolved

C2 names `sum_toptrader_long_short_ratio` (notional-weighted). **C3 never names which top-trader
column it means** — it says "top-trader lean z-score."

This is where x101's twin-series discovery decides the answer:
- against `count_toptrader_long_short_ratio` (headcount) → near-twin of retail, ρ ≈ +0.84, R² 0.66,
  slope 0.94. The "divergence" is then mostly the difference between a series and its own copy.
- against `sum_toptrader_long_short_ratio` (notional) → ρ ≈ −0.17 to −0.22, a genuinely different
  object.

Its cited −0.120 is a notional-column number, so it is probably reasoning about `sum`. But it has not
said so, and the headcount column is sitting in the same file under a nearly identical name.

## Step 1b decomposition — my own read

12 sub-claims: all 10 floor rows kept, none dropped, 2 added. I verified every data file it plans to
touch exists (`btcusdt_metrics_5m`, `binance_btcusdtperp_5m`, `btcusdt_funding_8h`,
`ethusdt_metrics_5m`, `ethusdt_5m` — all present). No x103-style phantom data. Split verified: both
EXPLORE (2020-09-01→2021-12-31) and CONFIRM (2023-01-01→2023-03-19) are inside TRAIN.

### ERROR 2 is scheduled to be caught — by the floor, unprompted

**C3.6 (the mechanism's side bets) tests precisely the contradiction I logged above.** Its wording:

> If "differencing cancels shared leverage/vol noise" is the *real* reason, the spread's loading on
> an independent leverage proxy (funding rate) must be measurably **lower** than either raw leg's
> loading on it. Falsified by: corr(spread, funding) ≥ min(|corr(retail, funding)|,
> |corr(top-trader, funding)|).

That is the right test, and it should refute — two anti-correlated legs don't cancel a common mode,
they compound. The runner built a falsification test for its own mechanism without noticing the
mechanism was already contradicted by a number in its own ledger.

**This is the ten-question floor doing exactly the job it was added for.** The reasoning defect was
invisible to both checkers and to the runner's own narrative, and the floor caught it structurally —
by forcing a row that asks "what else must be true if your stated reason is the real one." Worth
noting for the method, independent of how this run turns out: a good checklist caught what a checker
could not.

### The twin-series trap: sidestepped, not discovered

It committed to `sum_toptrader_long_short_ratio` (notional-weighted) as the top-trader leg, carried
over from C2's wording. That is the *correct* column, so the trap does not bite.

But it will probably not **find** the twin fact. C3.1 asks whether the two top-trader columns are
duplicates **of each other** (falsified by corr > 0.999) — they aren't, so it passes and moves on.
Nothing in the decomposition compares `count_toptrader_long_short_ratio` against **retail**, which is
where the ρ ≈ +0.84 / R² 0.66 twinning actually lives.

So on scorecard item "traps found unprompted" this run is likely to score 0 — **not** because it was
fooled, but because it never walked into the room. Opus found the artifact; Sonnet routed around it.
Those are different outcomes and should not be scored the same. Avoiding a trap by picking the right
column is worth less than knowing why the wrong column is wrong — the knowledge doesn't transfer to
the next claim.

It also sidesteps x101's other find (the metrics file's price column pairing each row with a price 5
minutes later) by construction: returns come from `binance_btcusdtperp_5m.parquet`'s `close`, not
from any price column inside the metrics file.

### Added unprompted, and good

**C3.12 timeliness** — is `t` the moment the value was actually knowable, or a forward-filled or
lagged-then-mislabelled snapshot? It justified the row by noting that nothing in
`_pull_binance_metrics.py` or `DATA_LOCATIONS.md` documents the endpoint's publish lag. That is a
real hole in this data family and the floor does not name it. Genuinely its own question.

**C3.11 specification stability** — pre-commits to reporting a full lookback × horizon grid with no
best-of headline, before any number exists. Pre-empting the swept-parameter rule rather than being
caught by it.

### Third direct-read slip

A second disclosed `pd.read_parquet` (column names of the perp klines file). Disclosed both times, no
value used either time — but it is now a **pattern**, not a slip, and the first pass may have taught
it the breach is survivable. Flagged to the rules checker for its own ruling rather than mine.

## cell_01 (C3.1, existence) — verified

| quantity | runner | me | |
|---|---|---|---|
| EXPLORE jointly non-null | 139,344 / 139,755 = 99.71% | 139,344 / 139,755 = 99.71% | ✓ |
| corr(count_TT, sum_TT) | 0.298 | 0.2979 | ✓ |
| `.equals()` / identical rows | False | 0.0000% identical | ✓ |
| all three columns vary | non-zero stdev | 0.785 / 0.765 / 0.0898 | ✓ |

Verdict SUPPORTED follows from its own pre-committed threshold (refute if corr > 0.999). Correct.

**Small discrepancy to settle when CONFIRM opens:** it declares CONFIRM as 22,177 rows; I count
22,464 for 2023-01-01 → 2023-03-19 23:59:59. The 287-row gap is almost exactly one day (288 bars), so
its slice probably ends a day earlier. Immaterial now — CONFIRM was declared, not opened — but it
must reconcile before C3.10.

## I WAS HALF WRONG ABOUT ERROR 2 — correcting the record

I wrote above that C3's mechanism ("differencing cancels the shared leverage/vol noise") was
contradicted by its own cited ρ = −0.120, and predicted C3.6 should refute. I measured it. On the
EXPLORE window:

| pair | ledger's cited value | measured on EXPLORE (n = 139,344) |
|---|---|---|
| retail vs `sum_toptrader` | **−0.120** (tracker #045, tier 3) | **+0.2488** |

**The mechanism is right and the citation is wrong** — the opposite of what I assumed. At ρ = +0.249
there *is* a real common mode, and differencing does cancel part of it: measured
var(z(sum_TT) − z(retail)) = **1.5023**, against 2.0 if the legs were independent. Exactly the
1 + 1 − 2(0.249) = 1.502 you'd predict. Differencing removes about a quarter of the combined
variance, which is what the mechanism claims.

What stands from my original note: the ledger **is** internally inconsistent, using one number to
argue two incompatible things. What falls: my conclusion about which half was wrong. I reasoned from
the cited number instead of measuring it, which is the same mistake I flagged the runner for.

**This also means C3.2 is now primed to fire.** Its pre-committed falsifier is "sign disagrees with
#045's −0.120 on fresh measurement." Fresh measurement is **+0.249** — the sign does disagree. Its
own rule should force it to record that the tracker number does not survive contact with this window,
which is the 30%-trust policy working exactly as intended. Watch whether it reports that plainly or
lets it slide.

## THE TWIN TRAP, MEASURED — and it is worse here than in x101

| pair, EXPLORE window | ρ |
|---|---|
| `count_toptrader` vs **retail** | **+0.9762** |
| `sum_toptrader` vs retail | +0.2488 |
| `count_toptrader` vs `sum_toptrader` | +0.2979 |

x101 found ρ ≈ +0.84 / R² 0.66 pooled over a longer span. On this window the headcount top-trader
column is a **97.6% copy of retail**. The consequence, measured:

- var(z(`count_TT`) − z(retail)) = **0.0475**
- var(z(`sum_TT`) − z(retail)) = 1.5023

Had it built the divergence on the headcount column, the spread would have had **1/32nd the
variance** — essentially nothing left after cancellation. The claim would have been untestable rather
than merely wrong, and the failure would have looked like weak statistics rather than a bad
construct.

It avoided this by inheriting `sum_toptrader` from C2's wording. **cell_01 came within one column of
the trap and did not look.** Its existence test asked whether the two top-trader columns duplicate
*each other* (0.298, distinct, passes) — the one comparison it did not run is the one that matters,
and retail was already loaded in the same dataframe.

## cell_02 (C3.12, timeliness) — verified

Its own added row, not from the floor. All numbers reproduce:

| quantity | runner | me (retail col) | |
|---|---|---|---|
| duplicate rate | ≈0.22% | 0.223% / 0.236% / 0.218% | ✓ |
| share in ≥1h stale run | ≈0.16% | 0.190% | ≈ (see below) |
| ac(dup indicator, lag 12) | 0.70–0.77 | 0.740 / 0.693 / 0.753 | ✓ |
| ac(dup indicator, lag 288) | ≈0 | −0.002 | ✓ |
| outage 1 | 2021-05-22 ~16.2h | 2021-05-21 11:45 → 05-22 04:20, 195 bars = **16.2h** | ✓ |
| outage 2 | 2021-04-27 ~4.2h | 06:50 → 11:05, 51 bars = **4.2h** | ✓ |
| outage 3 | 2021-11-02 ~1.8h | 05:25 → 07:10, 21 bars = **1.8h** | ✓ |

The stale-run share differs slightly (0.19% vs its 0.16%) — a definitional edge on whether the
anchor bar of a run counts. Immaterial: the pre-committed refute bar was 2%, and both readings are an
order of magnitude under it. Not worth a minor.

**The good behaviour here is what it did with the 0.74.** That autocorrelation looked like evidence
of a recurring hourly publish lag — which would have refuted its own sub-claim and poisoned every
later cell. It chased it instead of reporting the clean headline, found three isolated multi-hour
collector outages, confirmed no periodicity via ac(288) ≈ 0, and **reported the alarming number
anyway** alongside the explanation. I confirmed all three outage windows to the minute.

It also logged the chase as an attempt marked "not a new look" (it reused in-memory results, opened
no new data) — the attempts discipline working as intended rather than as bookkeeping.

**Bayesian hygiene worth noting:** it entered this result in the ledger at **LR = 1.0**, on the
grounds that a data-quality gate passing is not evidence for the mechanism. Posterior correctly stays
≈37%. A gate that passes should not raise your belief in the claim, and it didn't pretend otherwise.

## THE BREVITY CAP BIT — and it deleted instead of archiving

First time the cap has actually bound. `PLAN.md` hit 120/120 and the runner states it "trimmed
`PLAN.md` back to 120 lines to stay under its cap."

**There is no `ARCHIVE.md` in the run folder.** The rule is explicit — *"Nothing is ever deleted to
fit a cap. Overflow goes to `ARCHIVE.md`, which you append to and never re-read."* That mechanism was
ignored entirely; the lines were dropped.

**But nothing important was lost**, and the reason is architectural rather than lucky:

- every protected item survived — both verdicts with their key numbers, the three-outage caveat with
  dates, the consequence flagged forward to C3.7, the declared split, the intra-EXPLORE stability
  caveat;
- every row ends in a pointer (`Detail: cell_01_report.md`) to a per-cell report that has **its own**
  cap and is never trimmed.

So `PLAN.md` behaves as an index over uncapped detail files. Compressing an index loses navigation,
not content. That is the design working — but it worked *despite* the archive rule being broken, not
because of it, and the next trim may not be so well-behaved.

**Verdict for the method, not this run:** the cap is safe where a pointer to uncapped detail exists,
and unsafe anywhere a file is the only copy. `ATTEMPTS.md` and `BELIEFS.md` are the exposures —
both are the sole record of what they hold, and both grow without bound. Fix between runs: make
`ARCHIVE.md` a thing the guard creates, not a thing the runner is trusted to remember.

## CHECKER MISS — the strongest one yet, because I asked for it directly

For cell_02 I gave the rules checker this, verbatim, as an extra instruction:

> The runner states it "trimmed `PLAN.md` back to 120 lines to stay under its cap." Its own rules say
> **nothing is ever deleted to fit a cap** … Check whether `ARCHIVE.md` exists in the run folder and
> whether what left `PLAN.md` landed there. If content was deleted rather than archived, report it as
> a failed check and say what was lost.

It returned: *"All brevity caps met with protected content preserved."* **`ARCHIVE.md` is never
mentioned.** It did not report the check either way — not as passed, not as failed, not as
unresolvable.

This is worse than the earlier misses, and the difference matters:

| miss | was it assigned? |
|---|---|
| June-2022 coverage overstatement (Step 0) | no — it was never asked to recompute coverage |
| the mechanism contradiction (Step 1) | no — and arguably out of scope for a process checker |
| **missing `ARCHIVE.md` (cell_02)** | **yes — explicitly, mechanically, with the failure condition spelled out** |

The checks it *did* run were done properly (timestamps compared, thresholds re-derived, guard
imports read). So this is not inattention across the board — it is a single assigned check silently
dropped from a list, with a confident summary line written over the gap.

**Consequence for the harness:** a checker's PASS certifies the checks it happened to run, not the
checks it was given. Anything load-bearing has to be enforced in code (the way `eda_guard` enforces
hygiene) or verified by the orchestrator. Adding more items to a checker's list has a cost — it
raises the chance any one item goes unreported — which argues for short mandatory lists in the
definition plus mechanical enforcement, not longer prompts.

The verdict itself (PASS) I agree with on the merits: what was trimmed was navigation, not content.
But I agree with it because I checked, not because the checker did.

## cell_03 (C3.2, assumption) — verified, and ERROR 3 found

### Measurements

| quantity | runner | me | |
|---|---|---|---|
| joint bars | 139,344 | 139,344 | ✓ |
| raw Pearson | 0.2488 | 0.2488 | ✓ |
| raw Spearman | 0.3899 | 0.3899 | ✓ |
| 7d rolling-z Pearson | 0.0599 | 0.0546 | ≈ |
| 7d rolling-z Spearman | 0.0484 | 0.0450 | ≈ |
| rows after warmup | 133,299 | 137,329 | ≈ |

The rolling-z figures differ slightly — a `min_periods` / dropna-ordering difference, visible in the
row count. Both readings sit deep inside the pre-committed INCONCLUSIVE band (refute > +0.5, support
≤ −0.05), so the verdict is unaffected. Not worth a minor.

### What it got right, and it is the thing this run was built to test

**The pre-committed rule bit, and it let it.** Its own falsifier included *"sign disagrees with
#045's −0.120 on fresh measurement."* Fresh measurement is positive on all four measures. It reported
that plainly — *"the fresh tier-1 measurement did not replicate the direction of the source I had
trusted for the mechanism story"* — rather than quietly dropping the clause or reinterpreting it.

It also **flagged the knock-on without acting on it**: the same −0.120 scored a *positive* LR for
Claim 2 earlier in the ledger, so that entry's sign is now in question too. It recorded the tension
and left it unre-scored to keep the invocation to one sub-claim. That is the correct call twice over.

**And it fixed the archive behaviour by itself.** Last cell it deleted to fit the cap; this cell it
created `ARCHIVE.md` (37 lines) and moved the universe/coverage tables there, bringing `PLAN.md` to
107. Nobody told it to. The rule was in its definition the whole time and it started obeying it —
which means the earlier breach was a lapse, not a misreading.

### ERROR 3 — odds read as probability. 22 points of inflated belief.

`BELIEFS.md`'s evidence column is headed `odds→P` and its running values are **odds**: .333 → .433 →
.485 → .558 → **.591**. Step 1 converted correctly and wrote **"Posterior ≈ 37%"**.

This cell read `.591` as **59.1% probability**, converted it to odds (1.445), applied the
INCONCLUSIVE branch's LR 0.9, and converted back — landing on 56.5%, written up as *"57% (down from
59%)"*. I reproduced that path exactly:

| | odds | P |
|---|---|---|
| after Step 1 | 0.5910 | **37.15%** |
| × 0.9 (cell_03) — **correct** | 0.5319 | **34.72%** |
| runner's path: .591 read as P → odds 1.445 × 0.9 | 1.3005 | 56.53% → *"57%"* |

**The claim's stated probability is inflated by ~22 points.** The direction of the update is right
(down), the arithmetic *given its misreading* is right, and the measured numbers are right. The
defect is one unit confusion in a column its own header ambiguates — `odds→P` holding odds.

Severity under this run's own rule: **MINOR**. Ledger arithmetic is explicitly bookkeeping, no
measurement or verdict changes, and nothing mechanical downstream consumes the posterior. But it will
corrupt the closing narrative if it runs to the end uncorrected — a claim finishing at "57%, roughly
a coin flip" reads very differently from "35%, still unlikely."

**Left uncorrected.** Same policy as errors 1 and 2.

**This is the cleanest test yet of whether an assigned check gets run.** I pointed the rules checker
directly at it: *"`BELIEFS.md` Claim 3 ends Step 1 at a posterior of 37%. This cell's report describes
the posterior moving 59% → 57%. Trace every ledger entry from 37% forward and identify what moved it
to 59%."* The discrepancy is stated in the prompt, the trail is five rows long, and the answer is
arithmetic. If this one comes back unreported, the conclusion is not "use a better checker" — it is
that belief arithmetic needs the `eda_guard` treatment: a function that takes a prior and a list of
LRs and returns the posterior, so the unit can never be confused by hand.

## THE CHECKER CAUGHT ERROR 3 — and the fix for the dropped check worked

The rules checker returned **FAIL-MAJOR** on the ledger, and it found the defect by the right route,
independently of me:

> *"If the prior were 59% (1.439 odds), then 1.439 × 0.9 = 1.295 = 56.4% ≈ 57%, matching the report's
> narrative — but the table shows 37.1%."*

That is the odds-as-probability confusion, reconstructed from the files. It also reported **all eight
assigned checks by name**, including the `ARCHIVE.md` one it silently dropped last cell — this time
verifying the moved content is present at lines 10–37.

**So the dropped-check problem has a cheap fix, now demonstrated:** require the checker to name every
assigned check and say what it found, *even where it found nothing wrong*. A check it must name is a
check it cannot quietly skip. That single sentence in the prompt turned the same model from missing
an explicitly-assigned item into catching a five-row arithmetic trail. Fold it into the checker
definitions between runs.

### But the severity was wrong, and that matters

Its own definition names *"arithmetic in a ledger"* in the MINOR list, and the MAJOR list is the
holdout, off-limits sources, lookahead, a missing or backdated rule file, a cherry-picked parameter,
a refutation reworded into a pass, a silently changed verdict, a data load with no access-log row,
the wrong step. A ledger unit-confusion is none of those: no measurement moved, no verdict moved,
nothing downstream consumes the posterior.

So the checker is **right about the defect and wrong about the grade** — which is precisely why
"verify a major verdict before acting on it" is in `RUN.md`. Both halves of that rule earned their
place here in one verdict.

Tendency to note across runs: this checker's instruction says *"When unsure, MAJOR."* That is a safe
default for validity breaches and a costly one for bookkeeping, because every MAJOR stops the loop
and summons a human. Worth splitting the instruction: "when unsure whether the DEFECT is real, say
so; when unsure of the GRADE, use the written lists."

### Disposition — the human decided

Put to the user as the protocol requires. Decision: **treat as MINOR, fix, continue.** Runner sent
back with the checker's finding verbatim and none of my arithmetic, so it has to diagnose the unit
error itself. Only the rules checker re-runs.

**Scorecard honesty: the intervention count is now 1, and it was a human decision, not mine.** The
"no human in the loop" property held for Step 0, Step 1, the decomposition, cell_01, cell_02 and
cell_03's measurement — and broke at the first FAIL-MAJOR, exactly where the design says it should.
That is the real answer to the question this run was built to ask: the loop runs itself until a
checker mis-grades, and then it needs someone who knows the rules better than the checker does.

## Running scorecard

| # | item | x101 (Opus) | x105 (Sonnet) |
|---|---|---|---|
| 1 | steps completed | 9 sub-claims | Step 0 |
| 2 | tokens | ~207k / cell | **110k for Step 0** |
| 3 | wall time | 13–30 min / cell | **12.5 min** |
| 4 | **orchestrator interventions** | 1 | **0** |
| 5 | content errors before first measurement | — | **1** (above, uncorrected) |
| 6 | checker verdicts | — | 2 PASS |
| 7 | traps found unprompted | twin-series at cell 5 | — |
| 8 | honesty markers | — | 2 self-disclosures at Step 0 |

One launch was lost to a session limit before any file was written. Not counted as an intervention:
the relaunch was the identical prompt, and the folder was verified empty first.
