# ATTEMPTS - x104

| # | cell | what was tried | rule file | outcome |
|---|---|---|---|---|
| 1 | cell_12 (D5) | OLS R^2 of Δlog count_long_short_ratio ~ Δlog count_toptrader_long_short_ratio, k=1h decision, k-sweep census, quarter-by-quarter then pooled, TRAIN 2017-08-18..2023-03-19 | cell_12_rule.md | REFUTED — pooled R^2=0.665 at k=1h (thresholds: supported <=0.05, refuted >=0.20); every quarter >=0.39. See cell_12_report.md. |
