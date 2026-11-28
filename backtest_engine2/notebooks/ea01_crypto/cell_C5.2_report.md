# cell_C5.2 — report

## Sub-claim tested

**C5.2** (claim C5, floor question: impostor): *The flow ratio is not simply tracking the
contemporaneous bar's own return (a same-bar look-ahead risk given taker volume and price move share
a bar) — check same-bar correlation vs next-bar correlation.*

Falsified if: same-bar |correlation| exceeds next-bar |correlation| by >3x **and** the claim's
headline test does not use strictly-lagged data.

Test, rule, and thresholds were pre-registered in `cell_C5.2_rule.md` before `cell_C5.2.py` was
written or run. Off the standard menu; maps to `14c-eda.md`'s decomposition-floor item #3
(Impostor) applied to C5.

## Data and construction

- BTC, explore only (2020-09-01 → 2022-12-31), loaded via `G.panel` → `G.forward_return`, entry_lag
  enforced ≥1 throughout.
- Same-bar return: `ln(c_t/o_t)` on the exact row the ratio is stamped at.
- Next-bar return: `G.forward_return(..., horizon=1, entry_lag=1)` — the guard's minimum legitimate
  lag; nothing faster than this can ever appear in a headline test in this pipeline.
- Correlation: Spearman ρ, non-null ratio rows only (no forward-fill), n≈207.6k ≫ the 500-row floor.

## Numbers

| window | n | Spearman ρ | t | p |
|---|---|---|---|---|
| same-bar (lag 0) | 207,604 | **-0.0501** | -22.85 | ~0 |
| next-bar (5min, entry_lag=1, horizon=1) | 207,602 | **-0.0124** | -5.66 | 1.5e-8 |
| context: 15min (3 bars) | 207,600 | -0.0232 | -10.59 | ~0 |
| context: 30min (6 bars) | 207,597 | -0.0094 | -4.29 | 1.75e-5 |
| context: 60min (12 bars) | 207,591 | -0.0063 | -2.86 | 4.3e-3 |

**Ratio |same-bar| / |next-bar| = 4.03x** (threshold: 3x). Both correlations are above the 0.01
noise floor, so the ratio is not an artifact of dividing by near-zero.

**Guard check (direct, not assumed):** calling `G.forward_return(..., entry_lag=0)` on this same
panel raises `GuardError: entry_lag=0 would trade on information you do not yet have; minimum is 1
bar.` — confirmed live in this cell, not just cited from the guard's source. Every headline test in
this run (C5.3 included) is built on `G.forward_return`, so no headline test in this pipeline can
ever be built on unlagged data.

## Verdict against the pre-registered rule: **SUPPORTED**

The falsification condition is a conjunction: ratio-blowup **and** an unlagged headline test. The
ratio condition alone did trip (4.03x > 3x), but the second half of the conjunction is structurally
impossible here — the guard refuses `entry_lag<1` unconditionally, confirmed above. So C5.2 as
literally written cannot be refuted inside this pipeline, and the correct verdict per the rule is
supported.

## The number that worries me (reported, not dropped)

The ratio itself — **4.03x, above the pre-registered 3x bar** — is a real finding even though it
doesn't flip the formal verdict. It means a naive analyst who read the same-bar correlation
(-0.0501) as "the effect" would overstate the tradable signal by roughly 4x relative to what a
properly-lagged test (-0.0124 at 5 minutes) actually supports. This is exactly the artifact C5.2
exists to catch, and the reason it doesn't refute the sub-claim is a property of this pipeline's
guard, not evidence that the underlying column is clean. **Anyone reading C5.3's headline number
should benchmark it against ~-0.01 to -0.02 in this ballpark, not against the same-bar -0.05.**

A second, unregistered observation from the same output: both the same-bar and the next-bar
correlations are **negative** — higher taker buy/sell volume ratio associates with a *lower* same-bar
and lower next-bar return. This is the opposite of the naive mechanical expectation (aggressive
buying should mechanically lift price within its own bar). I checked this isn't a Spearman-only
artifact: Pearson on the raw level also gives a negative same-bar correlation (-0.017). I did not
chase this further — it is out of scope for C5.2's impostor question — but it is worth naming
explicitly as a **new candidate observation for whoever runs C5.3**: the sign of this effect may run
opposite to the claim's stated "continuation" mechanism even before lag is considered, which C5.3's
own horizon curve should either confirm or contradict on its own terms. This is not a rescue or a
kill of C5 — it is a fact the next sub-claim needs to look at directly.

## Cost

Not applicable to this row — C5.2 is a same-bar-vs-lag impostor check, not an effect-size or
economics test. Cost sanity belongs to C5.8.

## What this means for C5

C5.2 does not block C5.3 (existence/effect test at 4 horizons). The impostor risk it was built to
catch is real in magnitude (4x) but structurally neutralized by this pipeline's lag enforcement, so
C5.3 can proceed. The one thing C5.3 should carry forward: read its horizon-curve numbers against the
~1-2bp-of-ρ ballpark set by the next-bar figure here, not against the inflated same-bar figure, and
note the sign puzzle above when interpreting whichever horizon(s) survive Bonferroni.

## Files

- Rule: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C5.2_rule.md`
- Code: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C5.2.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C5.2_same_vs_next_bar.png`
