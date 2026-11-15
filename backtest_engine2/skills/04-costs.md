# Skill 04 — Costs and Liquidity

> **Read `PROTOCOL.md` and `skills/00-overview.md` first.** Cell-loop and announcement rules in PROTOCOL apply.

> Reminder from PROTOCOL §6: **costs are mandatory**. Stage 3 (configuring costs + liquidity) must happen before Stage 4 (single-path engine run). No first-look "gross" run unless the user explicitly opts in.

---

## When to load

- **Stage 3** of every backtest (configuring `CompositeCostModel` + `LiquidityCap`).
- Any later cell that adds, removes, or retunes a cost component.
- Any cell that introduces a strategy needing market impact / borrow / liquidity throttling.

---

## What you'll find here

1. The cost interface (`CostModel` ABC).
2. When the engine charges trade-cost vs holding-cost.
3. `Commission` — bps or per-share, with formulas.
4. `Spread` — scalar / dict / Series of per-asset half-bps (constant in time).
4b. `RealizedSpread` + `spread_source` — TIME-VARYING per-bar half-spread. Source order: real bid/ask → trade-rebuilt (trades with taker side) → missing. OHLC estimators are opt-in only.
5. `MarketImpact` — sqrt or linear, ADV-based.
6. `ShortBorrow` — annualized rate on shorts, charged every bar.
7. `CompositeCostModel` — additive composition.
8. `LiquidityCap` — the orthogonal trade throttle (not a cost).
9. Volume requirements — which components need it, how each behaves when it's missing.
10. Common mismatches and the questions to ask.
11. Minimal valid cell.
12. Validation checklist.
13. Anti-patterns.

---

## 1. The cost interface

```python
class CostModel(ABC):
    @abstractmethod
    def trade_cost(self, trades: pd.Series, view: DataView) -> float: ...

    def holding_cost(self, positions: pd.Series, view: DataView) -> float:
        return 0.0
```
`source: backtest/costs/base.py:11–18`

| Argument | What it is |
|---|---|
| `trades` | **Signed dollar** amounts. Positive = buy (long open or short cover). Negative = sell (long close or short open). Indexed by asset. |
| `positions` | **Signed dollar** exposures. Positive = net long. Negative = net short. Indexed by asset. |
| `view` | `DataView` at the current bar — used for the last price (`view.prices.iloc[-1]`) and recent volume (`view.volume.tail(...)`). |

Return value: a single **float** (total dollar cost for this bar across all assets — not per-asset).

Two constants used throughout `backtest/costs/components.py`:
- `_BPS = 10_000.0` — `bps=2` means `2 / 10_000 = 0.0002` of notional.
- `_TRADING_DAYS = 252` — used by `ShortBorrow` for the daily-rate conversion.

---

## 2. When the engine charges what

From `Engine.run` (`source: backtest/engine/engine.py:191–252`):

| Cost type | Charged on | Inputs |
|---|---|---|
| `holding_cost` | **Every bar** (not just rebalance bars) | current `positions` series, current `view` |
| `trade_cost`   | Only on rebalance bars, **after** liquidity throttling | the *executed* trades (not what the strategy proposed), current `view` |

Cash bookkeeping (per bar, in order):
1. `cash -= holding_cost` (every bar)
2. If rebalance bar:
   - `executed` = strategy weights → target dollars → trades, throttled by `LiquidityCap`
   - `cash -= executed.sum() + trade_cost` (line 245)

This means **`trade_cost` sees `executed`, not `proposed_trades`** — if liquidity capped your trade to 10% of what you wanted, you pay commission/spread/impact on 10%, not 100%. Don't model partial-fill rebates.

---

## 3. `Commission`

```python
Commission(bps=None, per_share=None)
```
**Pass exactly one.** Both or neither → `ValueError`. `source: backtest/costs/components.py:22–26` and `costs_test.py:56–60`.

### 3.1 Bps mode

```python
cost = |trades|.sum() * bps / 10_000
```
`source: backtest/costs/components.py:28–30`

- Flat across assets.
- No price lookup — depends only on dollar notional.
- `bps=2` means 2 basis points = 0.0002.

### 3.2 Per-share mode

```python
prices = view.prices.iloc[-1].reindex(trades.index)
shares = (|trades| / prices).replace([±inf], NaN).fillna(0)
cost   = shares.sum() * per_share
```
`source: backtest/costs/components.py:31–33`

- Uses the **last available price in the view** (i.e. at `view.t`).
- Asset with NaN price → 0 shares → no cost (silent zero, see §10).
- `per_share=0.005` means half a cent per share.

---

## 4. `Spread`

```python
Spread(half_bps)
```
where `half_bps` is one of:
- `float` / `int` — uniform across all assets,
- `dict[str, float]` — per-asset; missing assets → 0,
- `pd.Series` — per-asset; missing assets → 0.

`source: backtest/costs/components.py:36–46`

### 4.1 Scalar

```python
cost = |trades|.sum() * half_bps / 10_000
```

### 4.2 Per-asset (dict or Series)

```python
rates = Series(half_bps).reindex(trades.index).fillna(0.0) / 10_000
cost  = (|trades| * rates).sum()
```

- "Half-spread" because the convention is that the full bid-ask spread is `2 × half_bps`, and a market order eats half of it.
- A name not in the dict pays **zero spread** — flag this if it's a surprise (§10).

---

## 4b. `RealizedSpread` + `spread_source` — time-varying spread

`Spread` (§4) is **constant** per asset. `RealizedSpread` charges a **per-bar, per-asset** half-spread — the point-in-time analogue. Build the input frame with `spread_source`, then feed it to the model.

### Source order (user decision 2026-11-15, crypto cost trial)

1. **Real bid/ask quotes** — `from_bidask(bid, ask)`. Always first: get them if they can be had.
2. **No quotes, but trade prints with the taker side** — `from_trades(trades, tick)` (one asset) or `from_trades_panel({asset: trades}, tick)`. The trade-rebuilt spread.
3. **Neither** — the cost is **missing** (NaN, labelled). Never filled (data-hygiene rule 9), never a silent OHLC fallback.

`resolve(quoted=..., trade_rebuilt=...)` applies this order per cell and returns `(half_bps, label)`, label ∈ `quoted` / `trade_rebuilt` / `missing`.

```python
from backtest.costs import RealizedSpread, spread_source as ss

q_half = ss.from_bidask(bid, ask)                                     # 1. MEASURED
t_half, n_orders = ss.from_trades_panel(trades_by_asset, tick=ticks)  # 2. TRADE-REBUILT (hourly, labelled by bar END)
half_bp, label = ss.resolve(quoted=q_half, trade_rebuilt=t_half)      # 3. missing stays NaN

rs = RealizedSpread(half_bps=half_bp)       # or attach as a panel feature 'spread' and use RealizedSpread(field="spread")
```
`cost = |trades| * half_bp(t) / 1e4` per bar (half-spread convention); reads PIT (last row ≤ `view.t`). `source: backtest/costs/components.py:RealizedSpread`, `source: backtest/costs/spread_source.py:from_bidask`, `…:from_trades`, `…:resolve`

**⚠️ `RealizedSpread` charges a NaN cell as ZERO** (`fillna(0)`), so a "missing" cell on its own means free trading. **Always pass the same frame to `CostCoverage`** (user decision 2026-11-15: skip, report loudly, prompt to fetch):

```python
from backtest.costs.coverage import CostCoverage
eng = Engine(panel, strat, costs=CompositeCostModel([RealizedSpread(half_bps=half_bp), ...]),
             coverage=CostCoverage(half_bp))          # same frame, same point-in-time read
res = eng.run()
res.skipped                                           # date x asset: trades NOT executed for a missing cost
res.metadata["cost_coverage"]                         # counts, shares, per asset, missing ranges
```
- A trade in a cell with no cost is **skipped**: not executed, not charged, recorded in `res.skipped`. Entries and exits alike, so a held position can be **stuck** through a gap. The report counts stuck bars and the longest stretch per asset.
- Every run prints `COST COVERAGE: skipped n of N trades ...`, with a per-asset breakdown and the date ranges with no cost.
- Above a threshold (default: 1% of trades, 1% of notional, or 5% of any one asset's trades), the report is also raised as a `FETCH DATA` warning listing the ranges to fetch. `fetch_hint(asset, start, end)` can name the exact files. Fetch, then rerun. Don't switch to an OHLC estimate to make the warning go away.
- Nothing is filled: the cost frame and the prices are never changed.

### The trade-rebuilt rule (`trade_orders`; validated in `C:\Users\User\crypto-cost-trial\TRIAL.md`)

Input per asset: trades with `t` (ms, UTC), `price`, `qty`, and `taker_buy` (or Binance `is_buyer_maker`, True = seller took), time-ordered; `tick` as a scalar or a time-indexed Series.
- **Order** = consecutive prints with the same ms and taker side. Touch = best price (min for buys, max for sells); VWAP and notional over the prints.
- **Own side** = the touch (a buy shows the ask, a sell the bid).
- **Other side** = touch of the latest *strictly earlier* opposite-side order the same UTC day, put at exactly 1 tick away when it is closer or on the wrong side. None that day → NaN.
- **Half-spread** = |VWAP − mid| / mid × 1e4 with mid = (own + other)/2. Per bar: the notional-weighted mean, plus the order count and notional. Bars are labelled by their END and cover `[end − bar, end)`, so a value at t uses only trades before t. A bar with no priced order is NaN.

**Accuracy** (fresh 2021-23 Binance spot days, against real quotes, nothing fitted): smaller coins 0.97-1.06× the real cost on average, 90% of hours within 0.74-1.36×, typical miss 0.3-0.8 bp; BTC/ETH 0.85×, typical miss 0.25-0.38 bp. The error grows in volatile hours, so use a high percentile as the backtest buffer. **Validated on Binance spot only**: other venues, perps, and order sizes larger than those that traded are untested. It measures the cost of the orders that happened. Add fees separately (they dominate for BTC/ETH: ~10 bp taker against ~0.1-0.5 bp spread).

### Which of our sources can use which rule (checked 2026-11-15)

| Source | What we hold | Rule |
|---|---|---|
| Binance crypto | 1-min klines + aggTrades (`is_buyer_maker`); Tardis quotes on the 1st of each month | 2 (trades); 1 on Tardis days. The monthly aggTrades pull on D: is incomplete (208/527) |
| Dukascopy / FTMO / MT5 | bid/ask ticks | 1 |
| Alpaca equities | NBBO quotes (open/close snapshots on D:, full pull running) | 1. US stock trades carry no taker flag, so rule 2 can't run |
| Coinbase / Bitstamp / Upbit | 1-h candles only | missing until trades with the taker side are pulled |

### OHLC estimators — opt-in only

`estimate(high, low, close, open_, method=..., window=...)` (`edge`, `abdi_ranaldo`, `corwin_schultz`, `roll`) stays available **only when the user asks for it by name**. It gets the level wrong where it was tested: on Binance spot 2020-21, EDGE was ~3× too high for BTC/ETH with hourly correlation 0.3-0.65, and CS/AR were worse. A daily-bar test on US stocks failed every cell (e.g. EDGE 19.6× too high on big-stock closes). If passed to `resolve(estimated=...)`, it is labelled `ohlc_estimate`.
**Look-ahead fixed 2026-11-15:** CS and AR used to read bar t+1 (`shift(-1)`) at bar t. They now use the pair (t−1, t). Any result built on the old CS/AR costs had future information in its costs.

### Attaching as a panel feature
For `RealizedSpread(field="spread")`, attach the frame in Stage 1: `DataPanel(prices, volume=vol, features={"spread": half_bp})`. Or skip the feature and pass `RealizedSpread(half_bps=half_bp)` directly.

---

## 5. `MarketImpact`

```python
MarketImpact(k, kind="sqrt", adv_lookback=20)
```

- `kind` must be `"sqrt"` or `"linear"` — else `ValueError`. `source: backtest/costs/components.py:59–60`
- **Requires `view.volume`** — raises `ValueError("MarketImpact requires volume on the data panel")` if absent. `source: backtest/costs/components.py:66–67`

### 5.1 Formulas

```python
adv_shares    = view.volume.tail(adv_lookback).median()
adv_notional  = (adv_shares * view.prices.iloc[-1]).reindex(trades.index)
ratio         = (|trades| / adv_notional).replace([±inf], NaN).fillna(0)

if kind == "sqrt":
    impact_bps = k * sqrt(ratio)
else:  # linear
    impact_bps = k * ratio

cost = (|trades| * impact_bps / 10_000).sum()
```
`source: backtest/costs/components.py:65–76`

### 5.2 Worked example

From the test (`costs_test.py:99–106`): `MarketImpact(k=10, kind="sqrt")`, asset A with 1M shares ADV at $100 → ADV_notional = $100M. A $1M trade → ratio = 0.01 → impact_bps = `10 * sqrt(0.01) = 1.0` bps → cost = `1_000_000 * 1.0 / 10_000 = $100`.

### 5.3 Semantics to flag

- **Volume is interpreted as shares**, not dollars. If the user has dollar-volume data, they must convert it before constructing the panel.
- **ADV uses the trailing `adv_lookback` bars and takes the median**, not the mean — robust to spikes. Default 20 bars.
- **NaN ADV (e.g. asset never traded) → ratio = 0 → cost = 0** for that asset. Silent zero — surface if the universe includes thin names.
- **sqrt impact scales sub-linearly** (the typical Almgren-style assumption). Doubling trade size → impact grows by `sqrt(2) ≈ 1.41×`, but total cost ≈ `2 × 1.41 = 2.83×`. The test at `costs_test.py:116–120` confirms this scaling.

---

## 6. `ShortBorrow`

```python
ShortBorrow(annual_bps, trading_days=252)
```

```python
self.daily_rate = annual_bps / 10_000 / trading_days

def trade_cost(self, trades, view):
    return 0.0                               # no per-trade borrow

def holding_cost(self, positions, view):
    shorts = positions.clip(upper=0.0).abs()  # extract only the negative side
    return float(shorts.sum() * self.daily_rate)
```
`source: backtest/costs/components.py:79–90`

- **Charged every bar** the position is held (it's a `holding_cost`), not just rebalance bars. `source: backtest/engine/engine.py:194–198`.
- **Only on shorts** (`positions.clip(upper=0.0)`). Long-only portfolios pay zero. Tested at `costs_test.py:128–139`.
- `trading_days=252` is the conversion factor. If the user is on weekly or monthly bars, this annualization is wrong — surface as a mismatch and pass a custom `trading_days` (`trading_days=52` for weekly, `12` for monthly). `source: backtest/costs/components.py:82`
- No per-asset rate. If the user needs differentiated borrow (hot stocks 50 bps, locates 800 bps), compose two `ShortBorrow` instances inside a `CompositeCostModel`, each with a different `annual_bps`, and split the positions across them — or write a custom `CostModel`.
- **Negative `annual_bps` is allowed and models a net rebate.** Passing `annual_bps=-50` makes `holding_cost` negative, so the engine's `cash -= hc` adds cash on shorts (roughly +0.5% per year). This approximates the real-world scenario where the rebate on the short-sale collateral exceeds the borrow fee — common for easy-to-borrow names. Use sparingly and only as a single-number net approximation: it ignores rate-environment dependence, mixes borrow fee and rebate into one parameter, and is wrong for hard-to-borrow names. Surface the assumption to the user before applying.

---

## 7. `CompositeCostModel`

```python
CompositeCostModel([model_a, model_b, ...])
```

```python
def trade_cost(self, trades, view):
    return sum(m.trade_cost(trades, view) for m in self.models)

def holding_cost(self, positions, view):
    return sum(m.holding_cost(positions, view) for m in self.models)
```
`source: backtest/costs/base.py:21–31`

- Simple additive sum — no interaction terms, no precedence.
- All component types may be mixed (commission + spread + impact + borrow).
- This is the canonical way to combine cost components; do not write a strategy that calls each cost model directly.

---

## 8. `LiquidityCap` — the orthogonal throttle

```python
LiquidityCap(cap_pct, adv_lookback=20)
```

**Important: this is *not* a `CostModel`.** It's a separate object the engine consumes as a distinct argument (`Engine(panel, strat, costs=..., liquidity=...)`).

```python
adv_shares    = view.volume.tail(adv_lookback).median()
adv_notional  = (adv_shares * view.prices.iloc[-1]).reindex(trades.index)
cap           = (cap_pct * adv_notional).fillna(inf)

over           = |trades| > cap
executed       = trades.copy()
executed[over] = sign(trades[over]) * cap[over]
unfilled       = trades - executed
return executed, unfilled
```
`source: backtest/costs/liquidity.py:22–39`

- `cap_pct` must be in `(0, 1]`. Else `ValueError`. `source: backtest/costs/liquidity.py:17–18`
- Returns `(executed, unfilled)` — both `pd.Series` of dollars. Engine uses `executed`; `unfilled` ends up in `BacktestResult.unfilled`.
- **Sign preserved** — large short orders get capped to the negative side, not flipped (`costs_test.py:176–180`).
- **NaN cap (no ADV for an asset) → inf cap → no throttling.** That's a deliberate passthrough but can hide a thin-name problem.
- **Volume requirement enforced at `Engine.__init__`.** If you pass `LiquidityCap` to an `Engine` whose panel lacks volume, construction raises `ValueError("LiquidityCap was supplied but the panel has no volume. ...")` immediately — you don't reach `.run()`. `source: backtest/engine/engine.py` (Engine constructor, after the `required_data` check).
- The `LiquidityCap.apply` method itself still does silent passthrough when handed a no-volume `view`, for direct/manual use. The engine just prevents the combination ever being built.

---

## 9. Volume requirements — at a glance

| Component | Needs `view.volume`? | What happens without it |
|---|---|---|
| `Commission(bps=...)` | No | n/a |
| `Commission(per_share=...)` | No (uses prices only) | n/a |
| `Spread` | No | n/a |
| `MarketImpact` | **Yes** | **Raises `ValueError`** at first `trade_cost` call (mid-run) |
| `ShortBorrow` | No | n/a |
| `LiquidityCap` | **Yes** | **Raises `ValueError`** at `Engine.__init__` (before any run) |

If the user has no volume DataFrame: either drop `MarketImpact` and `LiquidityCap`, or insist they provide volume. The engine catches `LiquidityCap` immediately; `MarketImpact` fails on the first rebalance. Either way, surface the choice up front — don't quietly drop components.

---

## 10. Common mismatches — surface these by default

Use the question shape from `PROTOCOL.md §3`. Engine-faithful default first.

| Spec says | Engine has | Question to ask |
|---|---|---|
| "Realistic costs" with no numbers | No defaults to fall back on. | Propose specific numbers (e.g. `Commission(bps=2) + Spread(half_bps=2) + MarketImpact(k=10, kind="sqrt") + ShortBorrow(annual_bps=300)`) and ask user to confirm. |
| "Use IB / brokerage commission schedule" | Only flat bps or flat per-share. | Approximate with one of the two; ask which closer matches the schedule, and surface the deviation. |
| Tiered commissions (cheaper above N shares) | Not supported. | Single rate average, **or** custom `CostModel` (subclass; ask before writing). |
| Per-asset borrow tiers | `ShortBorrow` is uniform. | One blended rate, **or** compose multiple `ShortBorrow` instances at the cost of complexity, **or** custom `CostModel`. |
| Bid-ask in absolute cents / dollars | `Spread.half_bps` is bps only. | Convert to bps at the typical price (caveat: bps drifts with price), **or** custom `CostModel`. |
| Per-asset **time-varying** half-spread (real bid-ask feed, or per-bar) | **`RealizedSpread` + `spread_source`** (§4b) — per-bar, PIT. Supersedes the old "constant per asset" limitation. | Follow §4b's source order: quotes → trade-rebuilt → missing. State what is done with missing cells. |
| Spread with no quotes and no trades (e.g. yfinance equities, candle-only venues) | Cost is **missing** by default. `spread_source.estimate(OHLC, method=…)` only if the user asks for it by name. | Surface it: get quotes or taker-side trades, use an explicit conservative constant, or (user's call) an OHLC estimate, which gets the level wrong (§4b). |
| Linear impact (no sqrt) | `MarketImpact(kind="linear")`. | Use `kind="linear"`. |
| Almgren-Chriss impact with permanent + temporary components | Single-term sqrt or linear only. | Single-term approximation, **or** custom `CostModel`. |
| Stock-borrow rebate (positive cash on hard-to-borrow shorts) | Not modeled. | Drop, **or** approximate as negative `annual_bps` (which becomes cash income — verify this is what the user wants). |
| Margin interest on leverage | Not modeled. | Add a custom `CostModel.holding_cost` that charges on `positions.sum() - equity` when negative, **or** acknowledge gross leverage cost is missing. |
| "Costs only on entry, not exit" | `trade_cost` runs on every executed dollar regardless of direction. | Cannot do without custom `CostModel`. Surface as out-of-scope. |
| `LiquidityCap` set but no volume DataFrame on panel | `Engine.__init__` raises `ValueError` immediately (§8). | Provide volume, **or** drop `LiquidityCap`. There is no in-between. |
| MarketImpact with weekly / monthly data | `_TRADING_DAYS=252` is in `ShortBorrow`, not `MarketImpact` — impact itself doesn't annualize. But `adv_lookback=20` bars means ~5 months on weekly, ~20 months on monthly. | Reduce `adv_lookback` to a sensible window for the data frequency. |
| Want to disable `LiquidityCap` for a comparison | Pass `liquidity=None` to `Engine`. | Confirm comparison is intentional. |

---

## 11. Minimal valid cell — Stage 3

This is the shape of Stage 3 (configure costs + liquidity). Adapt the numbers to the user's spec.

```python
from backtest.costs import (
    Commission, Spread, MarketImpact, ShortBorrow,
    CompositeCostModel, LiquidityCap,
)

costs = CompositeCostModel([
    Commission(bps=2),                                      # 2 bps commission
    Spread(half_bps=2),                                     # 2 bps half-spread
    MarketImpact(k=10, kind="sqrt", adv_lookback=20),       # sqrt impact, 20-bar ADV
    ShortBorrow(annual_bps=300, trading_days=252),          # 3% annual borrow on shorts
])

liq = LiquidityCap(cap_pct=0.10, adv_lookback=20)           # 10% of ADV cap

# Quick sanity: print what we configured.
print("Cost components:", [type(m).__name__ for m in costs.models])
print(f"LiquidityCap: cap_pct={liq.cap_pct}, adv_lookback={liq.adv_lookback}")
print(f"Panel has volume: {panel.has_field('volume')}")  # MUST be True if MarketImpact or LiquidityCap is used
```

Two important constructions to flag for the user before writing the cell:

1. **`MarketImpact` requires volume** — `Engine.run()` will raise mid-loop if the panel doesn't have it.
2. **`LiquidityCap` requires volume** — `Engine.__init__` will raise immediately if the panel doesn't have it.

The `has_field('volume')` print at the bottom is a pre-flight check: it catches both issues *before* you try to construct the engine in Stage 4, so the user can fix Stage 1 without seeing an error stack first.

If `panel.has_field('volume')` is `False` and the user wants to keep costs as designed, this is a hard stop — Stage 1 (data) needs to be redone with volume.

---

## 12. Validation checklist (after the cell runs)

After the user pastes the output:

- [ ] **`Cost components` print** lists exactly what you expected. No surprise additions, no missing components.
- [ ] **`Panel has volume`** is `True` if `MarketImpact` or `LiquidityCap` is in the config. If `False`, **stop** — Stage 1 needs volume.
- [ ] **No `ValueError`** raised. The two common ones: `MarketImpact` without volume, `LiquidityCap` with `cap_pct ∉ (0, 1]`.

The real validation of cost magnitude happens after Stage 4 (the engine run). At that point, check:

- [ ] `result.costs.sum() / result.equity_curve.iloc[0]` is in a plausible range (rough order: 5–50 bps/year for a low-turnover strategy with these settings, more for high-turnover).
- [ ] `result.costs > 0` on rebalance bars (assuming the strategy actually trades).
- [ ] `result.unfilled.abs().sum().sum() > 0` only if `LiquidityCap` actually capped something. If it's zero with `LiquidityCap` enabled, either (a) trades were always small enough — fine, or (b) the cap is silently inert (no volume — §8) — bad.

---

## 13. What NOT to do

- **Do not skip Stage 3.** Costs are mandatory (`PROTOCOL.md §6`). If the user hasn't given numbers, propose specific values and ask.
- **Do not pass `costs=None` to `Engine.run()`.** The engine accepts it; PROTOCOL forbids it.
- **Do not invent a "default" cost preset.** There isn't one. Each spec needs explicit numbers from the user, or you propose and confirm.
- **Do not combine costs by calling them directly from the strategy.** Compose them with `CompositeCostModel` and let the engine call them.
- **Do not use `MarketImpact` without verifying the panel has volume.** It will raise mid-run.
- **Do not use `LiquidityCap` without verifying the panel has volume.** The engine refuses to build — fix Stage 1 first.
- **Do not treat `LiquidityCap` as a `CostModel`.** It's a separate parameter to `Engine`, not part of `CompositeCostModel`.
- **Do not assume `_TRADING_DAYS=252` is right** for non-daily data. Adjust `trading_days` in `ShortBorrow`.
- **Do not pass `LiquidityCap(cap_pct=0)` or `cap_pct > 1`.** Both raise `ValueError`.
- **Do not interpret cost components per-asset.** They return a single float — total dollar cost for the bar.
- **Do not double-count trades.** `trade_cost` is called on the *executed* trades after liquidity throttling, so partial fills are already accounted for. Don't model an extra "missed-trade slippage" cost unless explicitly asked.
- **Do not subclass `CostModel` without asking.** New cost types are an engine extension; propose via the `PROTOCOL §7` three-option pattern.
- **Do not silently pick a spread source.** Follow §4b's order (quotes → trade-rebuilt → missing), say which cells use which source (`resolve` labels), and never fall back to an OHLC estimate without the user asking for it by name.
- **Do not run `RealizedSpread` without `CostCoverage` on the same frame.** `RealizedSpread` charges NaN as zero. A `FETCH DATA` warning means fetching the data, not silencing the warning.
- **Do not use `RealizedSpread` with an OHLC estimate at intraday frequency.** It gets the level wrong; intraday needs real quotes or the trade-rebuilt spread. Surface this.
