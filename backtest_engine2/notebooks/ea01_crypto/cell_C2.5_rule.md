# cell_C2.5 — pre-registered rule

## Sub-claim (copied verbatim from SUBCLAIMS.md, row C2.5)

> Formal count of coverage-matched bars (both columns present) inside explore and confirm
> separately — this must be reported before any other C2 row is read as conclusive, given the 2022
> blackout

- **Claim family:** C2 — Smart-money / retail divergence (`CLAIMS.md`).
- **Floor question:** coverage gate (not on the standard 10-question floor list; this is the specific,
  claim-built row `SUBCLAIMS.md` inserts ahead of C2.3/C2.7 because C2's whole design turns on a
  column with a well-documented 2022 blackout — `DATA_CARD.md` §1).
- **Columns:** `sum_toptrader_long_short_ratio`, `count_long_short_ratio`.
- **Depends on:** none listed in `SUBCLAIMS.md`. Note explicitly: unlike C2.7 (which lists `C3.5` as a
  dependency because it spends confirm data on an actual effect test), C2.5 carries no such
  dependency. This is read here as intentional, not an oversight: C2.5 counts **presence**, not a
  signal's relationship to forward return — it reveals nothing about whether the divergence rule
  works, only whether the confirm slice has enough of the two raw columns simultaneously alive to let
  a later row (C2.7) attempt the question at all. That is a different kind of "spend" than the one
  `SUBCLAIMS.md`'s confirm-boundary section is gating (`SUBCLAIMS.md`: "this run spends confirm data
  once per claim-family reveal"), and the table's own dependency column agrees by omission. This cell
  proceeds on that reading. (As of this cell's run, `C3.5` itself is marked `NOT RUN — premise refuted
  upstream` in `RUN_STATE.json`, i.e. confirm has not actually been substantively opened by any row
  yet regardless — a coverage count is the least invasive possible first touch.)
- **Universe:** BTC is the operative test (the sub-claim's own falsification text names "(BTC)"
  explicitly). ETH is reported as context only (feeds C2.6, never this row's verdict), per `CLAIMS.md`
  and `DATA_CARD.md`'s explicit instruction that ETH top-trader is replication-only.

## Named test and where it comes from

Off-menu relative to `14c-eda.md`'s Step-2 tool table (a raw coverage count is not a relationship
test) — same status as C2.1's own test. It is also not one of the ten decomposition-floor questions;
it is a claim-specific gate `SUBCLAIMS.md` itself inserted (see `SUBCLAIMS.md` "Added during the run"
history for the analogous C2.8 row, added for the same reason: C2's coverage story is unusual enough
to need its own bespoke row beyond the floor). The mechanical tool used is `guard.declare_split()`
— built for exactly this ("split the discovery sample into EXPLORE and CONFIRM at a date, from
coverage counts only") — plus a reproduction of C2.1's own z-eligibility construction, run over both
windows in one pass.

## The definitional choice this cell has to pre-commit (this is the PIT-equivalent decision here)

The sub-claim's own wording ("both columns present") reads as **raw non-null presence**. But C2.1's
report already defined "coverage-matched" more strictly for this claim family — requiring not just a
raw print but a **z-eligible** bar (7-day trailing window, `min_periods=288`, both legs) — and said so
explicitly: *"The formal coverage count (raw non-null vs z-eligible) is reported directly, since it is
also C2.5's subject matter and this cell will hand C2.5 its explore-side number for free"*
(`cell_C2.1_report.md`). Every downstream row that actually uses this pair of columns for a test
(C2.3, C2.4, C2.7) needs a **z**, not just a raw print, to compute a divergence sign. A raw-presence
count that is high while the z-eligible count is low would overstate how "ready" confirm actually is.

**Point-in-time pick, made here before running any code:** the **headline number is the z-eligible
count**, using C2.1's exact construction (7-day trailing causal window, time-based `7D`,
`min_periods=288` non-null observations per leg, applied identically to both legs) — inherited
unchanged from C2.1's own pre-registration, not re-chosen here. **Raw non-null presence** (via
`guard.declare_split`, `cols=["count_long_short_ratio","sum_toptrader_long_short_ratio"]`) is reported
as a secondary, more permissive figure for context, exactly as C2.1's own construction distinguishes
the two. This is not a swept parameter with a grid (there is only one candidate construction that
matches what C2.3/C2.7 will actually need) — it is a definitional choice, stated once, before the
numbers are seen.

## Explore / confirm boundary used

`EXPLORE_START = 2020-09-01`, `CONFIRM_START = EXPLORE_END = 2023-01-01` (matching the corrected
convention now used in `cell_C1.4.py` and `cell_C2.1.py` after its off-by-one fix: 2022-12-31 is the
last day of explore, inclusive). Confirm runs `2023-01-01` up to the seal (`guard.SEAL = 2023-03-20`,
exclusive), i.e. effectively through 2023-03-19 — this matches `SUBCLAIMS.md`'s stated confirm window
exactly, and requires no additional upper-bound filter since `G.panel()` already clips at the seal.

## Decision rule — pre-committed, each with a number

- **Supported if:** confirm-window **z-eligible** coverage-matched n (BTC) is **≥500**. This is
  `SUBCLAIMS.md`'s own falsification threshold for this row, applied to the construction actually used
  downstream — a confirm slice this size lets C2.7 attempt a real (if possibly still thin) test.
- **Refuted if:** confirm-window z-eligible coverage-matched n (BTC) is **<500** — per `SUBCLAIMS.md`
  verbatim: *"makes C2's confirm-eligible row purely illustrative, not a real test — state this
  explicitly rather than silently reporting a low-n result as if powered."* This is the sub-claim's own
  falsification condition; "refuted" here does not mean C2 is wrong, it means the confirm-eligible row
  (C2.7) cannot be read as a powered test if this triggers.
- **Inconclusive if:** the explore-window z-eligible n (BTC) — which C2.1 already measured at 151,558
  and is not expected to move here — comes back **below 500** in this cell's own independent
  reproduction. That would mean something is broken in this cell's construction (a bug, not a finding),
  since C2.1's number is already established and not in dispute; it would call the confirm number here
  into question too and this cell would need to be re-checked before either verdict is trusted.
- **A secondary check, not a separate verdict:** if the raw-presence count and the z-eligible count
  disagree sharply on which side of 500 confirm lands (e.g. raw presence ≥500 but z-eligible <500), that
  divergence is reported explicitly as the number that most argues against whatever the headline verdict
  says — per the standing instruction to report the number that worries you next to the verdict, not to
  drop it.

## Plot

One plot, saved to `plots/`, titled with the takeaway and the number: monthly z-eligible
coverage-matched bar counts (BTC) spanning the tail of explore into all of confirm, with a vertical
line at the explore/confirm boundary and a horizontal reference line at the 500-bar floor — so the
"illustrative vs. real" call is visible directly, not just stated as one pooled number.
