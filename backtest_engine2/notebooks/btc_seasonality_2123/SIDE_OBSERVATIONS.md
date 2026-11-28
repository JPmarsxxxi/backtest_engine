# SIDE OBSERVATIONS — btc_seasonality_2123 (not chased in this hunt, per skill 14c)

Logged as candidate hypotheses for a future hunt. Nothing here is a finding about the main claim, and nothing here has been tested beyond the single table it came from.

## S1 — the 01:00-05:00 UTC block is the WORST time of day (logged 2026-09-24)

- **Where seen:** Cell 2r, TRAIN only (2017-08-18 -> 2023-06-29, n = 2,109 days). 2h windows starting at 01, 02, 03 UTC: excess vs the average window **-6.65 / -7.93 / -6.07 bp**, excess t **-2.60 / -3.05 / -2.60**, ranks 23 / 24 / 22 of 24. The authors' own hourly table also names 03:00 and 04:00 as their worst hours, so it is consistent with their paper.
- **Status:** OBSERVATION. It is the extreme of a menu of 24 windows and has NOT been given the best-of-24 (two-sided) adjustment that the main claim got. Three adjacent starts being negative is one block seen three times, not three findings.
- **Why it might matter:** the mirror of the main claim. If the 21-23 UTC drift is real, the opposite side of the day may be a short-side or an avoid-filter (do not hold long through it). Size is about the same as the main effect (about 6-8 bp per 2h), so it faces the same cost problem (6.7 bp round trip on FTMO BTCUSD, swap -30%/yr on both sides).
- **Not to do in this hunt:** no test, no filter built on it, no use as a rescue for the main claim. Doing so would be picking a second effect after seeing the first one struggle.
- **If chased later:** own hunt, own TAP corner, best-of-24 two-sided adjustment first, TRAIN/VAL/SEALED split declared before any measurement (SPLITS.md range is already partly spent on this).
