# the caveat I flagged: the nulls are PRE-swap. Where does the post-swap Sharpe actually sit?
POST = 0.72   # account-level, after swap, clean window (logged Cell 8 value)
print(f"{'null':<18}{'p(pre-swap 1.263)':>20}{'p(post-swap 0.72)':>20}")
for g in ("block_bootstrap", "permutation"):
    s = MC[g]["sh"]
    print(f"{g:<18}{1-(s < real_sh).mean():>20.4f}{1-(s < POST).mean():>20.4f}")
