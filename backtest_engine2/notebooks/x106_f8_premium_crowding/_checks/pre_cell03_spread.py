SP = {}
for c in COINS:
    d = hourly(G.load(f"{D}/primary/validated_{c}USD.parquet", NB, "pre_cell03",
        declare=decl(f"{c}USD validated hourly price", "FTMO CFD hourly mid (2022+)", {"ftmo_spread_bp": "other", "source": "other"}),
        use=["ftmo_spread_bp", "source"]))
    SP[c] = d["ftmo_spread_bp"].where(d["source"] == "ftmo_mid")
SP = pd.DataFrame(SP)
SP = SP.set_axis(SP.index + BAR).reindex(grid)
tgt_rt = {"BTC": 18.9, "ETH": 25.4, "LTC": 36.5, "ADA": 46, "DOGE": 46, "DOT": 46, "XRP": 68.6}
out = pd.DataFrame({"panel spread median (full, bp)": SP.median(), "p90": SP.quantile(.9),
                    "TARGET RT total": pd.Series(tgt_rt), "TARGET implied spread RT (minus 6.5 comm, 8.2 swap)": pd.Series(tgt_rt) - 14.7})
print(out.round(1).to_string())
hr = SP.groupby(SP.index.hour).median().median(axis=1)
print("\nmedian across coins by UTC hour (bar end):", hr.round(1).to_dict())
