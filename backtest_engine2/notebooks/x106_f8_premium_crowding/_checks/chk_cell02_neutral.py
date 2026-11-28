for n, w in W.items():
    g = w.abs().sum(axis=1); net = w.sum(axis=1)
    print(f"[{n}] hours |net| > 1e-9: {int((net.abs() > 1e-9).sum())} | gross on active hours: {g[g > 0].min():.6f} - {g.max():.6f}")
t = pd.Timestamp("2022-01-04 01:00")
print(pd.DataFrame({"f004": feat.loc[t], "w_top3": W["top3"].loc[t]}).round(4).T.to_string(), " <-", t)
