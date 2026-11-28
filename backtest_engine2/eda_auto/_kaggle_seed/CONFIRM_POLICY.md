# CONFIRM POLICY — who may open the confirm slice, and what counts as opening it

Decided by the run owner mid-run, after `cell_C2.5` correctly raised the question rather than
assuming. Read this before any cell that touches dates on or after **2023-01-01**.

## What happened

`SUBCLAIMS.md` nominated **C3.5** as the single cell that opens confirm, deliberately placed as late
as possible. Claim C3 was then refuted twice — on the whole distribution (`cell_C3.1`, independently
verified) and in the tails (`cell_C3.6`). C3.5 will not run, so the nominated opener no longer
exists.

## The ruling

**Counting is not looking.** Establishing how many rows exist in confirm, and how well covered a
column is there, measures nothing about any relationship between a signal and a return. It cannot
find a false effect because it does not look for an effect. `guard.declare_split` already does
exactly this by design, and did so at `cell_C1.1`. So:

- **Allowed without permission:** row counts, coverage percentages, date spans, missingness — for
  any claim. `cell_C2.5` is within this and its numbers stand.
- **Not allowed without being the nominated opener:** anything that relates a signal to a forward
  return on confirm data. Correlations, ICs, bucket returns, spreads, regressions, plots of an
  effect. One claim gets this, and only one.

## Who gets the one look

**Claim C1 — the retail-crowd fade.** Assigned before its remaining sub-claims reported, so the
choice was not made by looking at results first. Reasons: it is the strongest surviving claim on
explore; and the batch tracker records it working on TRAIN and then inverting on VAL, so an
out-of-sample look here settles a question that is already open rather than opening a new one.

**C2.7 does not open confirm.** It lists C3.5 as a dependency because it expected C3.5 to open the
door first. That door is not being opened for C2. Run C2.7 on explore only, or record it as not run
with this file as the reason — say which, do not quietly do the other.

## Why this is strict

Every additional effect measured on the same held-out data is another chance for something to pass
by luck, and the protection degrades roughly as fast as the looks accumulate. Two looks are not
twice the evidence; they are each worth meaningfully less than one. The slice is small — about 22,463
usable bars — and it is the only untouched data this run has. Spend it once.

If you believe your row genuinely needs confirm and is not the nominated opener, **stop and say so
in your report** rather than deciding for yourself. That is what `cell_C2.5` did, and it is why this
file exists.
