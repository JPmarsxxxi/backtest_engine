st = (age > 600) & live
by_h = st.sum(axis=1).groupby(grid.hour).sum()
print("bars with last quote > 10 min old, by UTC hour (bar end):", {h: int(n) for h, n in by_h.items() if n > 0})
ny = grid.tz_localize("UTC").tz_convert(NY)
by_ny = st.sum(axis=1).groupby(ny.hour).sum()
print("same, by New York hour:", {h: int(n) for h, n in by_ny.items() if n > 0})
print("total stale (>10 min) live coin-bars:", int(st.sum().sum()), "| of which at 17:00 NY:", int(st[ny.hour == 17].sum().sum()))
jan = spread_bp.loc["2022-01"].where(live.loc["2022-01"]).median(); feb = spread_bp.loc["2022-02":"2022-03"].where(live.loc["2022-02":"2022-03"]).median()
print("tick spread median, Jan 2022 vs Feb-Mar 2022:", pd.DataFrame({"Jan": jan, "Feb-Mar": feb}).round(1).T.to_string())
