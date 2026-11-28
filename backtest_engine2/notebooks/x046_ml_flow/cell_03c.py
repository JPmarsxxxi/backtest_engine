# === #046 Cell 3c — is the DIRECTIONAL half significant once label overlap is paid for? ===
# Half 2 gave AUC 0.559 and a 52.96% hit rate on 16,883 predicted-side rows. But consecutive rows
# share up to 143 of their 144 bars, so 16,883 is not 16,883 observations. Two honest tests:
#   (1) uniqueness-weighted effective n
#   (2) a BLOCK bootstrap over contiguous time blocks, which needs no independence assumption
import numpy as np, pandas as pd

cls = list(best["rf"].classes_)
pp, side, conf = best["pp"], np.array(cls)[best["pp"].argmax(1)], best["pp"].max(1)
uva, fva = uniq[va], fwd[va]
tva = t[va]

for thr in (0.0, 0.40):
    m = (side != 0) & (conf >= thr) & (np.sign(fva) != 0)
    hit = (np.sign(fva[m]) == side[m]).astype(float)
    n_raw = int(m.sum())
    n_eff = uva[m].sum() / uva[m].mean() * uva[m].mean()      # = sum of uniqueness = effective count
    n_eff = float(uva[m].sum())
    p_w = float(np.average(hit, weights=uva[m]))
    se = np.sqrt(0.25 / n_eff)
    # block bootstrap: 20 contiguous time blocks, resample blocks with replacement
    idx = np.where(m)[0]
    blocks = np.array_split(idx, 20)
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(4000):
        pick = rng.integers(0, len(blocks), len(blocks))
        vals = np.concatenate([hit[np.searchsorted(idx, blocks[b])] for b in pick])
        bs.append(vals.mean())
    bs = np.array(bs)
    print("conf >= {:.2f}:  raw n {:>7,}   EFFECTIVE n {:>7.0f}  (uniqueness-weighted)".format(
        thr, n_raw, n_eff))
    print("   hit rate {:.4f} (weighted {:.4f})   vs coin flip 0.50".format(hit.mean(), p_w))
    print("   z on effective n = {:+.2f}   ->  {}".format(
        (p_w - 0.5) / se, "SIGNIFICANT" if abs((p_w - 0.5) / se) > 1.96 else "NOT significant"))
    print("   block bootstrap 95% CI [{:.4f}, {:.4f}]   P(hit>0.5) = {:.3f}   ->  {}\n".format(
        np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs > 0.5).mean(),
        "excludes 0.50" if np.percentile(bs, 2.5) > 0.5 else "INCLUDES 0.50"))

# the same test on the economic series actually traded (non-overlapping, so no overlap problem)
vidx = np.where(va)[0]
for thr in (0.0, 0.40):
    busy, rows = -1, []
    for i, gi in enumerate(vidx):
        if side[i] == 0 or conf[i] < thr or gi <= busy:
            continue
        e = tend[gi]
        rows.append((lcp[e] - lcp[gi]) * 1e4 * side[i]
                    - (COMM_RT + SPREAD_RT + SWAP_NIGHT * (cum_r[e] - cum_r[gi])))
        busy = e
    nb = np.array(rows)
    rng = np.random.default_rng(2)
    bsm = np.array([rng.choice(nb, len(nb), replace=True).mean() for _ in range(4000)])
    print("NON-OVERLAPPING trades @conf>={:.2f}: n={:,}  net {:+.2f} bp  "
          "95% CI [{:+.2f}, {:+.2f}]  P(net>0)={:.3f}".format(
              thr, len(nb), nb.mean(), np.percentile(bsm, 2.5), np.percentile(bsm, 97.5),
              (bsm > 0).mean()))
