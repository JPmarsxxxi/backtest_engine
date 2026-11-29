# x105 EXPLORE/CONFIRM split — declared once, cell_01, never revised

Declared via `G.declare_split` (writes the machine record to `HYGIENE.jsonl`); this file is the
human-readable pointer to it, not a second declaration.

| slice | dates | rows | usable rows (both split cols) | usable % |
|---|---|---|---|---|
| EXPLORE | 2020-09-01 → 2021-12-31 | 139,755 | 139,344 | 99.71 |
| CONFIRM | 2023-01-01 → 2023-03-19 | 22,177 | 22,176 | 100.00 |

Split columns: `count_long_short_ratio`, `sum_toptrader_long_short_ratio` (BTC). Coverage source:
`HYGIENE.jsonl` (cell_00). CONFIRM is declared here but **not opened** until cell_12 (C3.10). ETH
withheld entirely until cell_12. Basis: `step_1b_decomposition_report.md` §"EXPLORE/CONFIRM split".
