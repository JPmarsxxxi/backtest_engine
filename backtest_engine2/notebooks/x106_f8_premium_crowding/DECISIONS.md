# x106 — F8 perp premium crowding: decision log

Purpose: a hand-walked run of one eda-routine TEST_REQUEST through the engine, logging every decision and the user's
reason, so the future backtest routine can preserve the nuances. One entry per decision.

Source: `eda-routine/runs/2026-10-13_crypto-features-1/TEST_REQUESTS.md` — F8, feature `features/f004.py`
(sha256 cef9dc81…), horizon h1, VAL IC +0.0210 (NW t 4.7), label COMBINE-ONLY.

Entry shape: **D<n> · cell · question** — options offered · **pick** · reason (user's words where given).

---

## Session opener (2026-10-14)

**D1 · opener · Where does the decision log live?** — (a) `notebooks/<name>/DECISIONS.md` next to the notebook;
(other) elsewhere · **(a)** · —

**D2 · opener · Notebook id?** — `x106_f8_premium_crowding` (x105 was the last) · **x106** · —

**D3 · opener · Holdout scope?** — (a) TRAIN+VAL only, TEST sealed for a later one-shot by the user; (b) TEST in this
walkthrough · **(b) with a condition: TEST is included but run LAST, and only if things hold on TRAIN and VAL** ·
"test included but done last if things hold on val and train"

**D4 · opener · Which candidate?** — F8 (the only VAL-PASS handed over) vs a VAL-inconclusive one (f002, f003) ·
**F8** · —

## Cell 1 — Setup + data load (2026-10-15)

**D5 · cell 1 · Data is stamped at bar OPEN but the value is the bar END; how to align?** — (a) re-stamp every series to
bar end (open + 1h); (b) keep open stamps + FieldSpec(lag=1) · **(a)** · "look ahead is strictly forbidden"

**D6 · cell 1 · Backtest window: FTMO-mid era (2022-01+) or all of TRAIN (2019+, Binance prints before 2022)?** —
(a) P&L on 2022-01 -> 2023-03-19 only (FTMO mid; ~14.5 months TRAIN + 8 months VAL later); (b) all TRAIN from 2019 on
Binance last-trade prints; (c) (a) as headline + 2019-21 as a labelled diagnostic · **(a)** · — (asked for a plain
explanation first; the deciding point given was that pre-2022 prints flicker bid<->ask by ~2.5 bp median, the same size
as F8's ~2 bp gross edge, so they cannot measure it. The SIGNAL still uses Binance spot closes + premium as in eda; only
the P&L price is restricted.)

**D7 · cell 1 · Universe?** — (a) trade AND rank only the 7 FTMO-mid coins (BTC ETH XRP LTC ADA DOGE DOT); (b) rank 9,
trade 7; (c) trade 9 with BNB/SOL on Binance prints · **(a)** · — (note: eda validated f004 ranking across up to 10
coins; ranking on 7 is a change from the frozen spec's universe, to be stated in the report)

**D8 · cell 1 · `new_source=True` bars (source switch / gap)?** — set price NaN at that bar (coin ineligible that hour)
vs forward-fill · **NaN, no forward-filling** · "no forward filling"

**D9 · cell 1 · TEST data is not in the eda copy (cut at 2023-11-30)?** — load TEST from the source panel in its own
later cell · **agreed** · —

## Cell 2 — Strategy (2026-10-17)

**D10 · cell 2 · The frozen spec is a feature + IC rule, not a portfolio. How to map ranks to weights?** — (a)
rank-weighted, all 7 coins, w ∝ rank − mid-rank, 100% gross; (b) equal-weight top-3 vs bottom-3 (what eda's +2.12 bp
cost line measured); (c) top-1 vs bottom-1 · **(a) AND (b), side by side** · "both interesting" — both count in K.

**D11 · cell 2 · Turnover control in the base strategy?** — (a) frozen spec as is: re-rank and rebalance every hour,
turnover control later as its own counted trial designed on TRAIN; (b) add it now · **(a)** · — (PROTOCOL §9:
implement the spec, don't refactor it)

**D12 · cell 2 · Execution latency? (eda review: F8 IC ~+0.02 -> ~+0.01 with a 1-bar delay)** — (a) same-bar fill
(engine default) as headline + 1-bar-delay stress run in Cell 4; (b) same-bar only; (c) 1-bar delay as headline ·
**(a)** · — both runs count in K.

**D13 · cell 2 · Size?** — 100% gross (50/50 dollar-neutral); real FTMO leverage limits belong to the risk stage ·
**agreed** · —

**D14 · cell 2 · top-3 book not dollar-neutral in 110 hours (~1%): exact f004 ties at the 3rd/5th place (f004 is a rank
of ranks on 7 coins, so ties happen)** — (a) coins tied at the boundary share the remaining slots equally; (b) fixed
coin-order tie-break; (c) flat on a boundary tie · **(a)** · "share the places" — nothing arbitrary decides who's in.
(Lesson for the routine: check net exposure == 0 every hour after building weights; ties are a real failure mode.)

## Cell 3 — Costs + liquidity (2026-10-17)

**D15 · cell 3 · Spread source (mandatory skill question)?** — (a) panel hourly MINIMUM spread (too cheap: ADA 24 vs
26-28 bp at the trade minute); (b) TARGET's constant per-coin trade-minute medians; (c) max of (a),(b); (d) TRUE
point-in-time: last FTMO bid/ask tick at or before each bar close, from MT5's FTMO tick history
(D:\trading_data\mt5_FTMO-Demo_bases\ticks, 2021-10 onward) · **(d)** · user's own idea after two explanations:
"why dont we just compute it continuously point in time, since we have both bid and asks" — the panel had no bid/ask,
but the MT5 tick cache does. Spot check 2022-06-01 13:00 UTC: BTC 2.8 bp, ADA 26.3 bp; tick mid 31,713.4 vs panel
31,712.13 (server = UTC+3 in June). Ticks not yet validated -> validation gates inside cell 3.
(Lesson for the routine: when the user is shown approximations, check first whether the raw quotes exist.)

**D16 · cell 3 · Overnight swap: the engine has nothing that fits (ShortBorrow = shorts only, every bar, 252d)** —
(a) custom CostModel.holding_cost at FTMO rollover; (b) leave out and state it · **(a), and confirm the rollover
timing by search** · "a and search to confirm the winter summer thing".
Evidence gathered: FTMO MT5 (FTMO-Demo, read 2026-10-17): all 7 coins swap_mode 5 (annual % of price), long −30 /
short −30 %/yr, triple-swap day = Friday. Server clock read UTC+3 on 2026-10-17. FTMO trading updates: platform
GMT+2 (winter) / GMT+3 (summer), and it switches with the US DST dates (2026: moved 8 Mar, EU followed 29 Mar) ->
server midnight = 17:00 New York = 21:00 UTC (US summer) / 22:00 UTC (US winter).
Rule implemented: charge 30/365 % = 8.22 bp × |position| on the bar that crosses 17:00 New York, ×3 on Friday,
0 on Saturday/Sunday (7 charges per week = 30%/yr). Assumptions stated: (i) today's 30%/yr applied to 2022-23 (swap
rates change; history not available); (ii) no Sat/Sun charge besides Friday ×3 — FTMO's own docs did not confirm.

**D17 · cell 3 · LiquidityCap needs volume in COINS; our field is Binance quote volume in $** — convert in cell 3
(coins = $ volume / price), Cell 1 data untouched · **convert** · —

**D18 · cell 3 · Impact / liquidity / account size?** — (a) no MarketImpact (FTMO CFD fills never reach Binance),
LiquidityCap(cap_pct=0.01, adv_lookback=20 hours), initial capital $100,000 · **(a)** · —

**D19 · cell 3 · Crossed (bid >= ask) or non-positive-spread ticks?** — (a) bad data: drop, use the last valid quote
before the bar close, print the count; (b) stop the cell and inspect · **(a)** · — (user asked first whether one is
ever PAID the spread: no — as a taker against FTMO's quote both buy and sell cost half the spread vs mid; a crossed
quote would book a negative cost = fake profit, which is why it must be dropped)

**D20 · cell 3 · Panel `price` (the P&L price) disagrees with FTMO's own tick mid at the bar close in 2,022 bars (2.8%)
by > 10 bp (median 17.5, p90 102, p99 272 bp; worst DOGE 2022-01-11 11:00 +11.9%). Clusters seen: early Jan 2022;
21:00 UTC with ~2h-old quotes (FTMO daily break?)** — (a) Cell 3b read-only audit: panel vs tick mid vs Binance close
(third witness) + FTMO's own H1 bars, then decide; (b) switch P&L price to tick mid at close, stale bars untradable;
(c) keep panel, note it · **(a)** · — (asked for a plain explanation of the problem)
(Lesson for the routine: cross-check the P&L price against an independent quote record BEFORE any engine run.)

## Cell 3b — Price audit result -> decisions (2026-10-17)

Audit (Binance close as third witness; FTMO H1 bars from MT5): of 2,022 bars with |tick mid − panel| > 10 bp:
1,382 both close to Binance (panel mid = bid + hour's MIN spread/2 -> small rounding vs true mid); 513 tick record
wrong (462 in Jan 2022: MT5 tick file broken, panel right); 82 panel wrong (65 in Feb–Mar 2022, panel = FTMO's own
H1 bar 93% -> FTMO bar file wrong); 45 both far (69% stale quotes). 89% of real errors in Jan–Mar 2022 = same window
the catalog flags FTMO's US500 feed invalid (2022-01-07 -> 03-28). Stale (> 10 min) quotes: 157 coin-bars, mostly
16:00–17:00 New York. (User asked twice for plain explanations, incl. "isnt the panel from bid and ask too" -> the
panel is bid close + guessed ask from the hour's narrowest spread; ticks are the real bid/ask.)

**D21 · cell 3c · Jan–Mar 2022?** — (a) start the P&L window 2022-04-01, NaN the 16 later "panel wrong" bars; (b) drop
Jan only, NaN all 82; (c) keep all · **(a)** · — TRAIN window 14.5 -> 11.5 months.

**D22 · cell 3c · Coin with no FTMO quote in the last 10 min at the close?** — (a) no trade: hold the position, no
spread charged; (b) ignore · **(a)** · —

**D23 · cell 3c · P&L price: panel or tick mid?** — (a) keep the panel price (validated vs Binance; small gaps are
rounding); (b) tick mid · **(a)** · —

## Cell 4 — Single-path engine (2026-10-17)

**D24 · cell 4 · Four runs (rank/top3 × same-bar/1-bar delay) = 4 trials, K_cum_train 1,415 -> 1,419?** · **yes** · —

**D25 · cell 4 · Engine force-closes a position (free) when its price is NaN, strategy re-buys after (paid)** —
PENDING. User: "in reality how would it work id want it to match reality everything done in backtests should try to
match reality, can we not port sth on the engine". (Standing principle recorded: every backtest mechanic must match
what would really happen in the account.)

**D26 · cell 4 · Engine compounds (sizes on current equity)?** · **ok** · —

**D27 · cell 4 · Engine default RiskConfig.max_position = 0.20 would silently clip the rank book's ±25% legs** — (a) off
for Cell 4, real FTMO limits in Cell 5; (b) keep 0.20 · **(a) off** · "we want to see the strategy at its purest"
(Lesson for the routine: print the engine's effective RiskConfig before the first run — defaults can clip silently.)

**D25 (resolved) · cell 4 · NaN-price bars (FTMO Saturday closures, D21 bad bars)** — (a) accept engine (free close,
paid re-entry, gap P&L missed); (b) match reality via engine hooks, no source change: FieldSpec(missing="ffill") on
prices so the engine never liquidates; a `closed` feature (original price NaN); Strategy.apply_risk sets closed AND
stale (D22) coins to weight = actual position / equity -> $0 traded; the gap move is booked at the first real price
after reopening · **(b)** · "yh confirmed" after asking "simply hold the position and continue at reopen or close it
completely?" -> hold, continue at reopen. Supersedes D8 inside this window (D8 was about the Binance->FTMO source
switch, which is now outside the window at 2022-01-01).

## After Cell 4 (2026-10-17)

Cell 4 result (TRAIN 2022-04 -> 2023-03, hourly, spec as frozen): gross +0.51..+0.71 bp/h (t 2.2..2.9, gross Sharpe
2.2..3.0), net −16..−19 bp/h; costs ~25-35x gross (each $ traded earns ~0.6 bp, costs ~17 bp); 1-bar delay did NOT
reduce gross on this window; LiquidityCap left $1.7-2.0M LTC unfilled (book net up to 46% early).

**D28 · after cell 4 · Next?** — (a) finish PROTOCOL stages on the spec as is; (b) turnover-control trial (D11's
promised separate counted trial, TRAIN-designed); (c) re-measure pure gross without the liquidity cap · **(b) first,
using the turnover machinery already in the engine** · "the insight here for the auto runs is to address the main
failure first".
(ROUTINE RULE: after the first engine run, name the dominant failure with numbers (here: cost per $ traded vs edge per
$ traded) and attack THAT next, before running the remaining PROTOCOL stages on a configuration already known to fail.)

## Cell 5 — Turnover-control trial (2026-10-17)

Machinery found (backtest/alpha_pipeline): turnover_control {hump, ema, linear, clamp, trade_when}; cost_aware QP (5b),
cost_aware_mpc (5d), garleanu_pedersen (5c). QP/MPC judged not a fit now (crypto swap symmetric; scalar tc vs our
4–53 bp per-coin spreads; needs alpha in return units + covariance).

**D29 · cell 5 · Grid + pick rule, declared BEFORE results** — hump band on weights (3 values), ema on f004 λ ∈ {0.5,
0.2, 0.05}, rebalance every 4h / 24h = 8 trials (K_cum_train 1,419 -> 1,427); freeze the highest TRAIN net Sharpe,
ties within 0.1 -> lower turnover; VAL checks only the frozen one, once · **ok** · —

**D30 · cell 5 · Scheme?** — rank only vs rank + top3 (8 more trials) · **rank** · —

**D31 · cell 5 · Hump band: one for all coins or per coin (XRP costs ~13x BTC)?** · **per coin** · "we want to try to
reduce trials as much as possible so if we need to do things properly then we prolly should".
Implementation: band_c(t) = k × cost_c(t), cost_c(t) = trailing-168h median of the coin's one-way cost (half bar-close
spread + 3.25 bp commission), point-in-time; k chosen so the AVERAGE band ≈ 0.05 / 0.10 / 0.15 at the window's mean
one-way cost — same 3 trials, no extra K.
(ROUTINE RULE: minimise trials. When one design is clearly the right one, build it directly instead of testing a
cruder variant first — every extra variant is a K the Deflated Sharpe will charge for.)

Cell 5 result (8 trials, TRAIN, cap on): every_24h net −0.38 bp/h (Sharpe −1.5, gross +0.61 of which +0.07 market
exposure from unfilled trades: 17% unfilled, |net w| avg 12%); ema_0.05 net −2.9 (clean, 1% unfilled); hump barely cuts
turnover (27x -> 22x/day). Pick rule -> every_24h, but the cap shaped it.

**D32 · after cell 5 · Liquidity cap (D18: 1% of 20h median Binance volume) vs FTMO reality** — FTMO MT5 limits read
2026-10-17: max per ORDER LTC ~$29k, DOGE ~$8k, XRP ~$65k, DOT ~$56k, ETH ~$121k, ADA ~$110k, BTC ~$407k; no per-symbol
position limit; leverage 1:30. (a) remove the Binance-volume cap; trades split into FTMO per-order max, filled at the
quote; (b) keep · **(a) remove** · "our sizes are always going to be small relative to the total asset im not like a
massive fund". Supersedes D18's cap. Not modelled, stated: slippage across 1–4 split orders; FTMO's own rules on
trading style.

**D33 · cell 5b · Re-run the 8 Cell 5 settings without the cap (D32) — K?** — I first suggested no new K, then
recommended counting · **count +8** · user: extending where the evidence points is fine "provided we count it".

**D34 · cell 5b · Extend the grid in the direction the results point?** — user: "thats where evidence points towards
though provided we count it". Agreed with two conditions declared BEFORE the re-run: (1) extension fixed now:
rebalance every 48h, 168h; ema λ 0.02, 0.01 (+4 trials); (2) stopping rule: ONE extension only — if the best lands on
the new edge, freeze it anyway and report "best at edge of tested range". Same D29 pick rule over all 12.
K_cum_train 1,427 -> 1,439 · **confirmed** · —
(ROUTINE RULE: directional extension of a grid is allowed when (a) counted in K, (b) declared before the next look,
(c) capped by a stopping rule; VAL stays untouched as the guard against fitting TRAIN noise.)

Cell 5b result (no cap, 12 runs, K 1,439): no setting net-positive on TRAIN; pick every_168h net −0.13 bp/h (Sharpe
−0.54), gross +0.33 (t 1.36, n.s.), at edge of range (D34 -> frozen, no further extension of THAT axis). ema family
cleanest (gross t ≥ 2.2 down to λ 0.02, exactly neutral). User asked whether runs were separate or joined: separate.

**D35 · cell 5c · "do combinations for the best": stack controls in one book, or blend separate books?** · **(a) stack**
(ema-smoothed f004 + slower rebalance clock) · —

**D36 · cell 5c · Grid** — ema λ {0.05, 0.02} × rebalance every {24h, 168h} = 4 trials, K_cum_train 1,439 -> 1,443;
hump excluded; pick rule D29 over all 16 settings · **confirmed** · —

**D37 · cell 5c · Declare this the last TRAIN search round before freezing?** — NOT agreed up front: "run first". Open.
(Note for the routine: the user defers stopping decisions until results are seen; the routine needs a hard cap on
search rounds since it cannot ask.)

Cell 5c result (4 stacked, K 1,443): ema_0.05+every_24h net −0.34 (gross t 2.26, best significant-gross setting);
stacking on the weekly clock killed the gross; D29 pick over all 16 still every_168h (net −0.13, gross t 1.36). All 16
net-negative on TRAIN.

**D37 (resolved) · Last TRAIN search round?** · **yes** (after seeing results) · —

**D38 · Freeze** — (a) every_168h per the declared D29 rule; (b) ema_0.05+every_24h (best significant gross) as a
logged override · **(a) every_168h** · — pre-commitment kept.
FROZEN SPEC: F8StrategyTC(rank, every=168, hold=closed|stale>600s, risk=none, f004@cef9dc81, delay 0, gross 1.0,
dollar-neutral); costs = commission 3.25 bp/side + point-in-time bar-close FTMO spread + FTMO rollover swap (30%/yr,
Fri x3); no liquidity cap; $100k; compounding. K_cum_train 1,443.

**D39 · Next** — VAL vs close on TRAIN · **run VAL** · — (pass rule to be declared before VAL is opened)

## Cell 6 — VAL (2026-10-17)

**D40 · cell 6 · VAL pass rule (declared before VAL is opened)** — SUPPORTED: net > 0 bp/h AND gross t ≥ 1.96;
REFUTED: net < 0 AND net t ≤ −1.65; else INCONCLUSIVE · **(a)** · — (stated: ~35 weekly rebalances, low power)

**D41 · cell 6 · Weekly phase** — keep TRAIN's (Friday 01:00 UTC bar end; first VAL rebalance Fri 2023-03-31) ·
**keep** · —
VAL data rules = TRAIN's (D5, D7, D15, D19, D21-type NaN for "panel wrong" bars, D22, D25, D16). Pre-declared STOP
(before any P&L) if the VAL price audit finds > 50 "panel wrong" bars or > 100 "tick wrong" bars (TRAIN after March:
16 and ~51 in 11.5 months) — a new data problem needs the user.

**VAL RESULT (cell 6, one shot, frozen every_168h):** audit clean (0 panel wrong, 1 tick wrong, 0 no-quote -> proceed);
35 weekly rebalances; gross +0.020 bp/h (t 0.08; market part +0.008), cost 0.462, net −0.442 bp/h (net t −1.68,
Sharpe −2.0), final $75,681. Verdict by D40: **REFUTED**. K_val (x106) = 1; VAL spent for this spec. D3: TEST runs only
"if things hold on val and train" -> TEST not opened.

**D42 · after VAL · Continue?** — user: "do for the og signal as well and were walking down all the stages to the end
btw, id want the auto version to stop at refutes but for the purpose of ingesting my preferences up till last lets
take this one all through".
(ROUTINE RULE: the automated routine STOPS at a REFUTED verdict. This walkthrough continues through every PROTOCOL
stage only to capture the user's preferences.)

**D43 · after VAL · Low-cost universe?** — I proposed fixed subsets {BTC,ETH} / {BTC,ETH,LTC} · user: "i want sth that
computes pit, not just hand it some arbitrary cheapest, we want a model that adjusts dynamically not hardcoded (note
this) ... vibe check the whole uni before the rank and only pick those whose expected edge at that time would exceed
cost and only then add them to the basket dynamically".
(ROUTINE RULE: no hardcoded universes or parameters chosen by hand from the whole sample. Any selection — coins, sizes,
bands — must be computed point-in-time from information available at t and adjust dynamically.)
(ROUTINE RULE: a coin enters the basket only when its expected edge over the hold exceeds its round-trip cost at that
moment — the cost/edge gate runs BEFORE ranking.)

**D44 · cell 5d (edge-vs-cost gate) design** — expected edge per coin = trailing-30d IC × trailing vol × F8 z-score
(Grinold), all PIT; round-trip cost = live bar-close spread + commission both ways · (1) hold horizon **24h, and 168h as
a 2nd trial**; (2) **(a)** enter when edge > cost, stay until edge flips sign, resize only when the change is worth its
own cost; (3) one-sided baskets — PENDING, user asked "what are other market neutral options from finding alphas?";
(4) warm-up: first ~720h of the window untraded, **ok**; (5) **2 trials** (H 24h, 168h), counted override of D37,
K_cum_train 1,443 -> 1,445; VAL only if it beats the frozen weekly book on TRAIN net Sharpe.

**D45 · cell 5d · Market neutrality for a gated (possibly one-sided) basket** — options from Finding Alphas / skill 16:
(1) dollar-neutral, flat when one-sided; (2) beta-neutral with a BTC hedge leg (trailing-30d beta to the EW 7-coin
market, PIT) and the hedge cost INCLUDED in the gate (coin enters only if edge > own round trip + |beta| × BTC round
trip); (3) bucket-neutral; (4) factor/PCA-neutral · **(2)** · "yh opt 2".
Implementation choices fixed now (not searched): trailing IC clipped at 0 (an anti-predictive spell means no trades,
never a reversed F8); equal unit size 0.10 of equity per gated coin; rehedge only when |residual book beta| > 0.05.

Cell 5d result (K 1,445): checks pass; median expected edge 2–12x below cost for every coin but BTC; gate pass rates
H24: BTC 22%, others ≤ 5%. H24 net −0.14 (avg gross 0.04), H168 net −1.69 (turnover 3.45x/day). Neither beats the
frozen weekly book. Two implementation flaws found by me: (1) a lone BTC bet was hedged with BTC itself -> cancelled;
(2) "exit when edge flips sign" churned around zero.

**D46 · cell 5e · Fix both and re-run the same 2 trials (K 1,445 -> 1,447)?** · **(a) yes** · —
Fixes, all PIT and dynamic (D43): hedge instrument = cheapest coin by live round trip that is NOT in the gated basket
and not closed/stale; gate_c = RT_c + |beta_c| x (cheapest other coin's live RT); exit to flat only when the edge
against the position exceeds the one-way exit cost; flip only when the opposite side passes the full gate.
(ROUTINE RULE: before running a new construction, dry-run it on a few bars and check the realised book does what the
design says — e.g. that a hedge never offsets its own bet.)

Cell 5e result (fixed gate, K 1,447): H24 net −0.17 (invested 18% of hours, mostly BTC/ETH), H168 net −1.90 (churn from
the hourly-noisy expected edge scaled to 168h). Neither beats frozen weekly -> no VAL (D44). Reading: F8's PIT expected
edge < FTMO crypto cost nearly all the time.

**D47 · cell 6b · VAL the original hourly spec (rank, hourly, corrected mechanics, no cap), D40 rule, K_val -> 2** · **yes**
**D48 · cell 6b · Scheme** · **rank only** (as D30)
**D49 · stages 5–10 · Which spec continues?** — (a) frozen weekly; (b) OG hourly; (c) both · **(c) both** · —
**D50 · TEST** — (a) keep sealed (D3: only if TRAIN+VAL hold — they did not); (b) open for the record · **(b) open** ·
user override of D3 for the walkthrough's completeness; TEST still runs LAST, after stages 5–10. (The automated routine
keeps D3 + D42: stop at REFUTED, TEST never opened on a refuted spec.)

**VAL RESULT (cell 6b, original hourly spec):** gross +0.741 bp/h (t 2.91, gross Sharpe 3.5) — REPLICATES TRAIN's
+0.708 (t 2.89) out of sample; cost 18.9 -> net −18.1 bp/h (net t −65). Verdict D40: **REFUTED** (costs). K_val = 2.
Reading: F8's hourly edge is real out of sample; the TRAIN-selected weekly book (gross t 1.36 on TRAIN) lost it on VAL
(gross t 0.08) -> slowing it down was fitting TRAIN noise.
(ROUTINE RULE: when picking among cost-reduction variants, require the variant's GROSS edge to stay significant on
TRAIN; a pick that wins net only by trading less, with an insignificant gross, is not a finding.)

## Cell 7 — Stage 5 risk overlay (2026-10-17)

**D51 · cell 7 · Risk stage form** — (a) diagnostic only: FTMO margin/leverage fit + FTMO rule breaches (5% daily loss
at Prague midnight, 10% static max loss) on the existing equity curves, K unchanged; (b) + vol-targeting variants (new
trials) · **(a)** · — ; gross kept at 1.0 (D27) · **yes**

**Cell 7 result:** FTMO crypto leverage on this (Swing-type) account = 1:1 for all 7 coins -> 100% gross needs 100% of
equity as margin, zero headroom. FTMO rules: every book breaches the $90k max-loss floor — hourly in 3–4 days (TRAIN
capped run / VAL), weekly on VAL day 67 (max DD −34%) and TRAIN day 347 (DD −18%); weekly TRAIN also breaches the 5%
daily loss on 2022-05-11 (CPI/LUNA day).
(ROUTINE RULE: read margin/leverage per instrument from the live account before sizing; FTMO account type changes
crypto leverage.)

**D52 · stage 6 · CPCV window** — user asked "why not train val and test" and "are we still doing any explorations?"
(no: exploration closed after cell 5e; both specs frozen) · options (a) TRAIN only; (b) TRAIN+VAL descriptive;
(c) TEST one-shot NEXT for both frozen specs (D40 rule, same data rules/stop conditions), then stages 6–10 on
TRAIN+VAL+TEST labelled descriptive · **(c)** · — updates D50 ("TEST last") -> "TEST next, then descriptive stages".
(ROUTINE RULE: holdouts are ordered by exploration, not by stage number — once selection is closed, the one-shot
holdout check can run before the descriptive stages, which may then use all data.)

## Cell 9 — TEST, one shot (2026-10-17)

**D53 · cell 9 · TEST build** — (1) P&L price = FTMO H1-bar recipe (bid close + bar spread/2), as the panel · **yes**;
(2) Binance spot 1h klines + perp premiumIndexKlines 2023-11 -> 2024-07 from data.binance.vision into a new raw,
never-edited folder D:\trading_data\eda-routine_data\crypto_test_raw_2023-11_2024-07 (seal 2024-08-01 respected)
· **yes**; (3) seam check: Nov 2023 download must equal the eda copy exactly, else stop · **yes**.
Same rules as VAL (D40 verdicts, stop conditions before P&L). K_test = 2.

**TEST RESULT (cell 9, one shot each):** seam Nov 2023 exact (0.0 diff, all 7 coins, spot + premium). FTMO H1 recipe
== validated panel 99.9% for 6 coins, 0% for DOT (README: DOT's MT5 bar spread is 10x too small; the panel corrected
it, my recipe did not) -> DOT TEST price sits a steady 12.7 bp below the true mid (IQR 11.2–13.9, hour-to-hour change
0.06 bp): a level offset, not a return error. Audit: 27 panel wrong, 22 tick wrong, 0 no-quote -> proceed.
Weekly (D38): gross −0.10 (t −0.30), net −0.54 (net t −1.61) -> **INCONCLUSIVE** (just inside −1.65).
Hourly OG (D47): gross +0.50 bp/h (t 1.75; TRAIN 0.71/2.89, VAL 0.74/2.91), net −14.5 -> **REFUTED**. K_test = 2.
(ROUTINE RULE: a TEST build must reuse the exact price-validation corrections of the source panel — read the panel
README's per-instrument fixes and apply them, or the TEST prices differ from TRAIN/VAL's construction.)

**D54 · stage 6 · CPCV layout** — (a) joined across the unloaded embargo gaps as "closed"; (b) separate blocks: TRAIN
split in 4 + VAL + TEST = 6 groups, 2 test groups, 15 splits, positions reset at block starts · **(b)** · —
Defaults carried (consistent with D41/D52): weekly phase pinned to Fri 01:00 UTC; no new K (descriptive, specs frozen);
selection-procedure CPCV skipped.

**D55 · venue** — after the institutional/market-maker cost explanation, user: "i do feel were leaning to ftmo too much
though cuz at some point i might not even trade ftmo i might just trade my own stuff".
(ROUTINE RULE: the venue is a PARAMETER, not an assumption. Cost model, margin, swap/funding and trading hours come from
a venue profile; every result reports gross (venue-free) plus net under each profile in use — e.g. FTMO CFD, exchange
taker, exchange maker — so a "dead" verdict is recorded as "dead at this venue".)

**D56 · cell 10 · Venue profiles in CPCV** — (a) gross + FTMO measured + two ASSUMED exchange tiers (taker, maker),
labelled; (b) gross + FTMO only · **(a)** · — ; taker tier number PENDING (user asked for a simpler explanation).

**D57 · after TEST · Scope** — user: "leave out the binance thing for now lets do just the ftmo which we have here, i want
to setup the routine thats the main goal of this run ... after single path run it should report all its done and stop
for my go ahead / instructions as to whether to progress further down". Binance venue profile (Cell 9b) shelved
(DATA_SOURCES.md: real Binance bid/ask only ~2023-05 -> 2024-04; raw-first rule; costs only from the venue traded).
Walkthrough stages 6–10 not run; walkthrough closed here (partial) to build the routine.
(ROUTINE RULE: the routine runs one idea through data -> strategy -> costs -> single-path engine run, writes a full
report, and STOPS. Anything further (turnover control, holdouts, CPCV, DSR, registry) only on the user's instruction.)

## Routine design (2026-10-18)

**D58 · location** · **new folder C:\Users\User\backtest-routine**
**D59 · new situation mid-run** · **(a) stop early, question in DECISIONS_NEEDED.md**
**D60 · checking** · **gate.py + ONE notebook per run (what the user reads)**. User rule (must): every code block has a
plain-language heading stating its intention and, concisely, how it implements it; gate.py fails a run without them.
**D61 · follow-on steps** · **(a) user writes INSTRUCTIONS in TARGET.md, routine continues the same run folder**
**D62 · defaults table** (D5, D6/D21, D7, D8->D25, D19–D21, D22, D15, D16, D32, D10/D13/D27, D14, checks, D12, D11/D24)
· **ok** · — user asked "wdym defaults" first: defaults = the user's own past choices re-applied unattended.
