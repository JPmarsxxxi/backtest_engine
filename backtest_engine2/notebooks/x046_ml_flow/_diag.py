# why are 95,831 of 411,211 rows invalid? warm-up should cost ~2,880.
na = X.isna().sum().sort_values(ascending=False)
print("NaN count per feature (top 10):")
print(na.head(10).to_string())
print("\nzeros in raw metrics columns:")
for c in ["sum_open_interest", "sum_open_interest_value", "v", "tbv",
          "count_long_short_ratio", "sum_toptrader_long_short_ratio"]:
    s = d[c]
    print("  {:<32} zeros {:>7,}   NaN {:>7,}   first_valid {}".format(
        c, int((s == 0).sum()), int(s.isna().sum()),
        str(d.t[s.replace(0, np.nan).first_valid_index()])[:16] if s.replace(0, np.nan).first_valid_index() is not None else "-"))
worst = na.index[0]
bad = X[worst].isna()
print("\nwhen is `{}` NaN?  {:,} rows".format(worst, int(bad.sum())))
print(d.t[bad].dt.to_period("M").value_counts().sort_index().head(14).to_string())
