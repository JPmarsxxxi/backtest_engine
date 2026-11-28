for name, w in W.items():
    n = w.sum(axis=1); bad = n[n.abs() > 1e-9]
    print(name, "bars |net|>1e-9:", len(bad), "| max", round(n.abs().max(), 6))
    for t in bad.index[:3]:
        print("  ", t, "stale:", stale.loc[t][stale.loc[t]].index.tolist(), "price NaN:", prices2.loc[t][prices2.loc[t].isna()].index.tolist(), "w:", w.loc[t].round(3).to_dict())
