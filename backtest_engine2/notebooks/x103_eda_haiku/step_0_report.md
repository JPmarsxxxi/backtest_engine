# Step 0 — TAP corner selection: Retail-vs-pro positioning divergence on altcoins

## The corner

| Axis | Fixed at | Status |
|---|---|---|
| **Idea / Dataset** | Retail-vs-top-trader positioning divergence on Binance perpetual futures (5-min granularity) | seeded |
| **Performance parameter** | Directional sign accuracy of 1-day forward close-to-close return | **FROZEN** |
| **Region / Universe** | Altcoins: SOL, XRP, ADA, DOGE (bottom tier by taker fees, top tier by retail crowding) | chosen |

## Why this axis is frozen

The 1-day horizon is the sweet spot: **long enough to avoid noise (funding settle 8h), short enough to avoid overnight swap killing the edge** (#045 12h hold survives, line 476; #044 1h version dies on commission, line 476). Freezing the parameter prevents sweep-fitting and keeps both other axes explorable.

## Justification against the batch tracker

### Why this corner is empty

1. **BTC/ETH single-asset, short-term signals are mature and deployed** (line 322: `BTC_045_squeeze_tick`, magic 160165 live since 2026-09-02).
   - #045 tested BTC funding-squeeze (1h–48h), passed BTC (t +2.24), refuted ETH (t −0.63 on C5), line 451.
   - Cross-asset replication attempted but failed on ETH (line 262-263).
   
2. **Line 2513: "positioning axis now sampled and ~dry for FTMO"** — true for single-asset, cost-viable instruments (BTC/ETH). Altcoins are NOT cost-viable for FTMO (line 317: XRP needs 77.5 bp gross at 3x gate; #045 grosses ~55 bp). This corner **does not inherit that blocker**.

3. **Retail-vs-top-trader decomposition exists but not tested as divergence**:
   - Retail median L/S 1.604 (long-biased), top-trader 1.394 (less long), corr −0.120 (line 425).
   - C1 tested retail crowding alone; vol control zeroed it (line 429: t +7.38 → −0.56).
   - **Never tested:** retail long + top-trader short (or vice versa) as a directional *reversal* signal.

4. **Altcoins as a primary universe (not cross-checks)**:
   - #045 C5–C8 tested SOL, XRP, ADA as replications to BTC; all failed or were weak (line 451-453).
   - But that was testing "does BTC's funding work on them?" (it doesn't).
   - **Never tested:** their own positioning decomposition as directional predictors.
   - Data banked: `ethusdt_metrics_5m.parquet`, `solusdt_funding_8h.parquet`, `xrpusdt_funding_8h.parquet` exist (verified in `data/`).

### Why this corner is not low-hanging fruit

- **Cost is lower on altcoins IF the venue is crypto spot or crypto futures (not FTMO CFD)**. FTMO CFD has no altcoin tier better than XRP at 11 bp (line 313). But Step 1 is free to pivot venues — this step just constrains the data search.
- **Retail concentration is higher on altcoins**: retail tend to chase performance, and alts outperform in bull markets. If retail crowds and pros fade, divergence is most visible there.
- **Liquidity and feasibility**: Binance perpetuals (alts included) have published positioning data at 5-min (line 425). No FX-style "fast positioning feed missing" blocker (line 382).

### Failure modes this corner might share

**Arc A (#038–#039)** — own-event premia KILLED (central bank events, line 850). **Not a risk here**: we're predicting price movement from positioning flow, not from calendar events. The mechanism is continuous flow, not event-driven.

**Arc #024 (COT positioning)** — killed by swap and universe concentration (oil carried it, line 2490-2492). **Relevant risk**: single-name concentration. This corner hedges by testing a basket (top 4 alts), not one.

**#041 volatility harvesting** — effect lived in venues we cannot trade, inverted in venues we can (line 809). **Relevant risk**: the signal might be real but not tradeable on the alts-via-FTMO path. Mitigated by staying generic on venue until Step 1b.

## Next step

Proceed to **Step 1: belief ledger & claim selection**. The ledger will itemize hypotheses from the positioning corpus (Donnelly, Tulchinsky, and the pack dynamics literature) and measure prior confidence. Choose the highest-leverage claim to test against this corner.
