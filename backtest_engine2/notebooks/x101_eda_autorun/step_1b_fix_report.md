# Step 1b fix — holdout flags in BELIEFS.md (MINOR defect from the rules judge)

**Defect:** H2-e3 (Dunbar & Owusu-Amoako 2023) had no ⚑ flag. I never verified its sample dates: the paper
was paywalled and I read only the abstract. The rule is that a source with unverified sample dates is
treated as overlapping the holdout and flagged ⚑ *coverage unknown*.

## What I changed in `BELIEFS.md` (flags only)

| where | change | why |
|---|---|---|
| Legend, below the ⚑ definition | Added one sentence defining ⚑ *coverage unknown*. It also says a source published before 2023-03-19 counts as verified pre-holdout by its publication date | Needed so the new flag reads correctly. Added text only; no rule changed |
| H2-e3 Dunbar & Owusu-Amoako (2023) | + ⚑ *coverage unknown* | The defect the judge found |
| H3-e3 tracker #024 (COT reversal) | + ⚑ *coverage unknown* | Same defect: sample dates never verified |
| H4-e3 tracker #043 (1-min flow) | + ⚑ *coverage unknown* | Same defect |
| H4-e4 tracker #043/#044 (permanent impact) | + ⚑ *coverage unknown* | Same defect |
| H6, the "crypto momentum replicated across papers" item | + ⚑ *coverage unknown* on the unnamed papers. Liu & Tsyvinski (2021) is noted as pre-holdout | Same defect: no paper and no sample is named |
| H6, tracker #015 | + ⚑ *coverage unknown* | Same defect |
| H6, #041 | + ⚑ | Its sample is known to overlap. It is flagged at H1-e4 and H4-e6 but was missing here |
| Anchor A2 (tracker base rate, 5 entries) | + ⚑ *coverage unknown* | #045 is known to run to 2026 (H1-e3), and the other four were never verified. This is a prior anchor, not an evidence row, but it has the same defect |

**Checked and left unflagged:**
- H1-e1, H1-e2, H2-e7 and H3-e6 are cells from this run, so TRAIN only.
- Hou, Xue & Zhang (2020), KRT (2020), cookbook Ch.30 (the book is from 2019), Liu & Tsyvinski (2021) and Wen et al. (2022, sample 2013–2020 stated) were all published before the holdout or have stated sample dates.
- Every entry already carrying ⚑ was left as it was.
- H2-e1 is struck (LR 1.0). The ledger records it as TRAIN edges, and its source is off-limits, so I did not reopen it to check coverage. It is left unchanged.

**Nothing else changed.** No number, LR, odds, posterior, verdict, ordering or counter changed. No flag
needed a change of weight, because P is defined as the effect holding **on TRAIN**. ⚑ restricts a source to
mechanism and method, which is the role these rows already played, and every row already flagged ⚑ kept its
LR. So the new flags carry no weight change either.

## Other files
- `ATTEMPTS.md`: row 17 added. It is marked **NO DATA TOUCHED, adds ZERO to the look count**.
- `PLAN.md` was not touched: no sub-claim status changed. No data was loaded, so no ACCESS_LOG row was needed. No off-limits path was opened.

Halted.
