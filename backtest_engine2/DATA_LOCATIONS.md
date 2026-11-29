# Where the data lives

`backtest_engine2/data/` is gitignored and holds ~24 GB. Most of it is local and stays
local. This file records the parts that do **not** live in the repo, so that a backtest
that needs them can find them without guesswork.

Keep this file updated. If data moves and this file does not change, the data is lost in
practice even though the bytes still exist somewhere.

---

## 2026-10-05 — the WHOLE `backtest_engine2/data/` folder now lives on D:

**STATUS: DONE — moved and verified 2026-10-05.** `backtest_engine2/data` is now an NTFS
**junction** → `D:\trading_data\backtest_engine2_data\` (17,242 files, 7.39 GB). Code paths are
unchanged; reads and writes go through the junction. Catalog, per-file manifests and the move
procedure: `D:\trading_data\README.md`. The live strategy tasks (BTC_045, US500_023, US500_023_v2)
were paused by the user for the swap and confirmed ticking through D: afterwards.
Also moved the same day: the MT5 FTMO-Demo history cache (10.3 GB) and eda-routine `data/` +
`_release_assets/` — see the D: catalog. If D: is not attached, `data/` resolves to nothing:
plug the drive in before running anything.

---

## hf_cache — US equity minute bars (17.5 GiB)

**STATUS: DONE — moved and verified 2026-08-24.**

All 916 `*_1min.parquet` files are on Google Drive and have been removed from local disk.
The 1,388 `*_daily.parquet` files remain at `data/hf_cache/` (203 MB). Local `hf_cache/`
went from 17.5 GiB to 203 MB; C: went from 2.8 GB free to ~6.5 GB.

Verification actually performed, not assumed:

- Every one of the 916 deletions required Google's stored `md5Checksum` to equal the md5
  in `hf_cache_manifest.tsv`. No file was deleted on any weaker basis. Zero mismatches.
- Post-move spot check on 2026-08-24: four files pulled back from the Drive mounts and
  hashed with **sha256** (the stronger column) against the manifest — 4/4 exact, sizes
  exact. Sample: `GH`, `CHTR` (I:), `INTC`, `REGN` (J:).
- File counts and totals on the mounts match the manifest exactly:
  `I:` 361 files / 7.10 GiB, `J:` 555 files / 10.24 GiB.

### What it is

2,304 parquet files of US equity OHLCV bars, pulled from the **HF Data Library** API
(`api.hfdatalibrary.com`) — a paid service, key in `.hf_api_key`. Downloaded 2026-06-30
to 2026-07-03 by `opening_range_breakout.ipynb`, which is the only file in the repo that
reads this directory.

Each file is one ticker's full history. `AAPL_1min.parquet` is 2,245,065 rows spanning
2002-12-30 to 2026-06-29, columns `datetime, Open, High, Low, Close, Volume, source`.

| set | files | size | where it lives |
|---|---|---|---|
| `*_daily.parquet` | 1,388 | 0.19 GiB | **stays local** at `data/hf_cache/` — too small to be worth moving |
| `*_1min.parquet`, ticker **A–G** | 361 | 7.10 GiB (7.62 GB) | Google Drive **`I:`** — `My Drive/backtest_data/hf_cache_1min/` |
| `*_1min.parquet`, ticker **H–Z** | 555 | 10.24 GiB (11.00 GB) | Google Drive **`J:`** — `My Drive/backtest_data/hf_cache_1min/` |

**The rule: first letter of the ticker. A–G is on `I:`, H–Z is on `J:`.** `AAPL_1min.parquet`
is on `I:`; `MSFT_1min.parquet` is on `J:`.

Do **not** restate this as "alphabetical by filename" — that is a different and wrong rule.
Raw filename sort puts `GSKY_1min.parquet` *before* `GSK_1min.parquet`, because `Y` (0x59)
sorts below `_` (0x5F). The split is on the **ticker**, not the filename.

`hf_cache_manifest.tsv` is the authority. Every file has its group in column 4, so when in
doubt, grep the manifest rather than reasoning about letters:

```bash
grep '^MSFT_1min.parquet' hf_cache_manifest.tsv    # -> ...  J
```

No file is ever split. A 17 GiB dataset is 2,304 separate whole parquets, each
independently readable, so splitting the *set* required cutting nothing.

Note `orb_features_1min.parquet` (41 MB) groups to `J:` (lowercase `o` → `O`). It is
**derived**, not downloaded — the notebook rebuilds it from the raw bars.

`I:` also holds unrelated personal work; `J:` is a dedicated empty account. The shares are
deliberately uneven so the account with less confirmed headroom carries less.

### To use it

**Copy from the Drive letters — do not reach for rclone.** As of 2026-08-24 `rclone.exe`
is blocked on this machine by a Windows Application Control policy ("An Application Control
policy has blocked this file"), so every rclone command fails. It was only ever the
transfer tool; the data does not depend on it.

```
I:\My Drive\backtest_data\hf_cache_1min\     tickers A-G
J:\My Drive\backtest_data\hf_cache_1min\     tickers H-Z
```

Those are Google Drive for Desktop mounts and behave like normal folders — copy what you
need into `data/hf_cache/`. Beware: **the free/used figures Explorer shows for `I:` and
`J:` are fabricated** (every mount reports a hardcoded 15 GiB, and an empty account still
claims ~12 GB used). Only the browser, at one.google.com/storage, reports real quota.

Restore whichever group you need into `data/hf_cache/` and run as normal. The notebook is
cache-first and does not care how the file got there:

```python
cache_fp = CACHE_DIR / f"{ticker}_{timeframe}.parquet"
if cache_fp.exists():
    return pd.read_parquet(cache_fp)
# ...otherwise re-fetch from the API and re-cache
```

If you only need a handful of tickers, copy just those files back. Nothing requires the
full set to be present.

### To verify it

`hf_cache_manifest.tsv` (tracked, sits beside this file) holds the sha256, byte size and
group of all 2,304 files as they existed locally before the move. After restoring, check
a file against it before trusting a backtest result:

```bash
sha256sum data/hf_cache/AAPL_1min.parquet
grep '^AAPL_1min.parquet' hf_cache_manifest.tsv
```

Column 3 is sha256, column 5 is md5. sha256 is the one to trust for a restored file; md5
exists only because Google stores an md5 per uploaded file, which is what made
delete-after-verify possible without downloading 17 GiB back.

### If it is lost entirely

It is a **cache, not a primary source**. Delete anything and the notebook re-downloads it
from the API on next use, provided `.hf_api_key` still authorises. The full catalogue is
~2,300 sequential HTTP requests and roughly 18 GB of transfer — an unattended overnight
job, not a disaster. This is the reason the split is acceptable risk at all.

---

## What must never move

These live in `data/` alongside the historical bars and are **operational live-trading
state**, written every 60 seconds by the two US500 tick tasks:

```
overnight_status.txt          overnight_v2_status.txt
overnight_live_tick.out       overnight_live_v2_tick.out
overnight_live_tick_state.json
overnight_live_v2_tick_state.json
overnight_live_log.parquet    overnight_live_v2_log.parquet
```

About 3.5 MB in total. `pa/config/config.json` points `trading.data_dir` at this
directory, and the morning brief, the strat watchdog and the trading report all read it.
Putting any of it behind a sync client — which would touch files a trading process holds
open and appends to every minute — risks corrupting the record of whether a position is
open. Leave it on local disk.

## Everything else in data/

Roughly 6 GB across `mt5_quote_ticks`, `duka_mim`, `_cache`, `ftmo_crypto_1s` and the
`duka_*_days` / `binance_*` sets. All actively used and small enough not to be worth
relocating. Two worth a look if space gets tight again:

- `mt5_quote_ticks` (1004 MB) — no file in the repo references it by name.
- `_cache` (726 MB) — cold since 2026-06-04, named like derived output.

Neither has been confirmed safe to delete.
