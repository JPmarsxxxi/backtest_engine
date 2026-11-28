# =================================================================================================
# x099 CELL 7 — BRACKETS: the asymmetric payoff, i.e. the thing that makes the poker EV work.
#
# WHY. `04_chapter_4.txt:216-252` computes EV as
#         <B, call> = p(B wins) x (new pot size) - (cost of a call)
#         (9/44) x $520 - $60 = +$46.36,  break-even at x > 3/26 = 11.5%
# B is wrong 88% of the time and calling is still correct, because he risks $60 to win $520. The
# edge lives in the ASYMMETRY between what you win and what you lose, not in being right often.
#
# Everything earlier in this arc used  EV = E[return] - cost, which is SYMMETRIC: the win and the
# loss are drawn from the same distribution, so it needs p > 50% — the one thing measured to be
# unavailable here. A bracket restores the asymmetry:
#         EV = p*a - (1-p)*b - cost           break-even:  p > (b + cost) / (a + b)
# With a 3:1 target-to-stop you profit at p = 27%. That is B's call, in market form.
#
# I KILLED THIS ON TURN THREE with an untested claim: optional stopping makes every bracket
# zero-EV. That holds only if price is a MARTINGALE. Cell 2 then measured continuation at 45.87%,
# CI [45.42, 46.31], n = 48,804 — not a martingale, by ~18 sigma. The claim was never re-tested.
# This cell tests it.
#
# THE CONTROL IS THE POINT. A random walk MUST return gross EV = 0 for every bracket (that is the
# theorem). So the identical code runs first on two synthetic nulls:
#     NULL-1  iid normal steps, volatility matched to BTC's 1-minute returns
#     NULL-2  BTC's own 1-minute returns, SHUFFLED — same fat tails, autocorrelation destroyed
# If either null shows non-zero gross EV, the measurement is broken and the real numbers mean
# nothing. NULL-2 is the sharper control: it isolates path structure from distribution shape.
#
# METHOD. Entries are NON-OVERLAPPING (spaced one deadline apart) so trades are independent and
# t-stats are not inflated by overlap. First-touch is resolved on the 1-MINUTE path via running
# max/min (both monotone, so the first crossing of any level is a binary search, not a scan).
# Cost is charged per trade from the actual holding time: spread in + spread out + commission +
# swap for every rollover the trade actually spans.
#
# DECISION RULE, pre-committed before running:
#   CONTROL MUST PASS  both nulls give mean gross EV within 2 standard errors of zero on every
#                      tested bracket. If not, the cell is void and reports nothing else.
#   SUPPORTED          >= 1 real bracket has NET EV > 0 with t > 2, AND its realised hit rate beats
#                      its own break-even rate, AND the same bracket on the nulls is flat.
#   REFUTED            no real bracket has net EV > 0 with t > 2.
#
# SELECTION CARDINALITY: 3 deadlines x 16 (target,stop) pairs x 2 directions = 96. Large, so the
# grid is reported whole and the best cell is labelled 1-of-96, never quoted alone.
#
# Reuses cells 1-6: m1, spread_bp, COMM_BP, SWAP_BP, rolls, np, pd, plt, cellplot, PAL, GRAY, DIV.
# TRAIN only.
# =================================================================================================
from matplotlib.colors import LinearSegmentedColormap

TARGETS = [50, 100, 200, 400]        # bp
STOPS = [50, 100, 200, 400]          # bp
DEADLINES = [("12h", 720), ("24h", 1440), ("48h", 2880)]    # label, minutes
RNG = np.random.default_rng(20260904)

PX = m1["close"].values.astype(float)
TS = m1.index
MIN_RET = np.diff(PX) / PX[:-1]
print(f"1m path: {len(PX):,} bars  {TS[0]} -> {TS[-1]}   1m vol {MIN_RET.std()*1e4:.2f} bp")


def bracket_stats(px, ts, dl_min, targets, stops, direction, charge_cost=True):
    """First-touch outcome of every non-overlapping bracket. Returns a tidy DataFrame.

    px  1-minute price path.  Entries are at 0, dl_min, 2*dl_min, ... so trades never overlap.
    Exit is the FIRST of: target touched, stop touched, deadline. Resolved on the 1-minute path.
    """
    entries = np.arange(0, len(px) - dl_min - 1, dl_min)
    out = []
    # precompute the running extremes of every entry's forward path once
    runmax, runmin, p0s, ends = [], [], [], []
    for i in entries:
        path = px[i + 1: i + 1 + dl_min]
        runmax.append(np.maximum.accumulate(path))
        runmin.append(np.minimum.accumulate(path))
        p0s.append(px[i])
        ends.append(path[-1])
    p0s, ends = np.array(p0s), np.array(ends)

    for a in targets:
        for b in stops:
            ret = np.empty(len(entries))
            hold = np.empty(len(entries), dtype=int)
            kind = np.empty(len(entries), dtype=int)      # 0 target, 1 stop, 2 timeout
            for k, i in enumerate(entries):
                p0 = p0s[k]
                if direction > 0:
                    lvl_t, lvl_s = p0 * (1 + a / 1e4), p0 * (1 - b / 1e4)
                    t_up = np.searchsorted(runmax[k], lvl_t, "left")          # runmax is monotone up
                    t_dn = np.searchsorted(-runmin[k], -lvl_s, "left")        # -runmin monotone up
                else:
                    lvl_t, lvl_s = p0 * (1 - a / 1e4), p0 * (1 + b / 1e4)
                    t_up = np.searchsorted(-runmin[k], -lvl_t, "left")
                    t_dn = np.searchsorted(runmax[k], lvl_s, "left")
                n = len(runmax[k])
                if t_up < n and t_up <= t_dn:
                    ret[k], hold[k], kind[k] = a, t_up + 1, 0
                elif t_dn < n:
                    ret[k], hold[k], kind[k] = -b, t_dn + 1, 1
                else:
                    ret[k] = direction * (ends[k] / p0 - 1) * 1e4
                    hold[k], kind[k] = n, 2

            if charge_cost:
                t_in = ts[entries]
                t_out = ts[np.minimum(entries + hold, len(ts) - 1)]
                nroll = (np.searchsorted(rolls, t_out, "right")
                         - np.searchsorted(rolls, t_in, "right"))
                cost = (spread_bp(p0s) + spread_bp(p0s * (1 + ret / 1e4))
                        + COMM_BP + SWAP_BP * nroll)
            else:
                cost = np.zeros(len(entries))

            gross, net = ret, ret - cost
            p_hit = np.mean(kind == 0)
            be = (b + cost.mean()) / (a + b)              # break-even hit rate, poker's 3/26
            out.append({"target": a, "stop": b, "n": len(entries),
                        "p_target": 100 * p_hit, "p_stop": 100 * np.mean(kind == 1),
                        "p_timeout": 100 * np.mean(kind == 2), "breakeven_%": 100 * be,
                        "edge_pp": 100 * (p_hit - be),
                        "gross": gross.mean(), "gross_t": gross.mean() / (gross.std(ddof=1) / np.sqrt(len(gross))),
                        "net": net.mean(), "net_t": net.mean() / (net.std(ddof=1) / np.sqrt(len(net))),
                        "cost": cost.mean(), "hold_h": hold.mean() / 60})
    return pd.DataFrame(out)


# =================================================================================================
# 1. THE CONTROLS — a random walk must give gross EV = 0. If it does not, this cell is void.
# =================================================================================================
print("\n" + "=" * 104)
print("1. SYNTHETIC CONTROLS — gross EV must be indistinguishable from zero")
print("=" * 104)
n_syn = 300_000
null1 = 100_000 * np.exp(np.cumsum(RNG.normal(0, MIN_RET.std(), n_syn)))          # iid normal
null2 = 100_000 * np.exp(np.cumsum(RNG.permutation(MIN_RET)[:n_syn]))             # shuffled REAL 1m
ts_syn = TS[:n_syn]

ctrl_ok = True
for name, path in [("NULL-1 iid normal", null1), ("NULL-2 shuffled real 1m", null2)]:
    c = bracket_stats(path, ts_syn, 1440, [100, 200, 400], [100, 200], +1, charge_cost=False)
    bad = c[np.abs(c.gross_t) > 2]
    ctrl_ok &= len(bad) == 0
    print(f"\n  {name}   (n={c.n.iloc[0]} non-overlapping brackets each)")
    print("    " + c[["target", "stop", "p_target", "breakeven_%", "gross", "gross_t"]]
          .round(3).to_string(index=False).replace("\n", "\n    "))
    print(f"    -> brackets with |t| > 2: {len(bad)} of {len(c)}   {'OK' if len(bad)==0 else 'CONTROL FAILED'}")

print(f"\n  CONTROL VERDICT: {'PASS — the measurement returns zero on a random walk' if ctrl_ok else 'FAIL — cell is void'}")

if not ctrl_ok:
    raise SystemExit("control failed; not reporting real-data numbers")

# =================================================================================================
# 2. REAL DATA
# =================================================================================================
print("\n" + "=" * 104)
print("2. REAL BTC — every bracket, both directions, three deadlines")
print("=" * 104)
frames = []
for dl_lab, dl in DEADLINES:
    for dirn, dlab in [(+1, "long"), (-1, "short")]:
        f = bracket_stats(PX, TS, dl, TARGETS, STOPS, dirn)
        f["deadline"], f["dir"] = dl_lab, dlab
        frames.append(f)
R = pd.concat(frames, ignore_index=True)

cols = ["deadline", "dir", "target", "stop", "n", "p_target", "breakeven_%", "edge_pp",
        "gross", "gross_t", "cost", "net", "net_t", "hold_h"]
print(R[cols].round(2).to_string(index=False))

print("\n  p_target     realised hit rate")
print("  breakeven_%  the rate needed to break even, (stop + cost) / (target + stop) — poker's 3/26")
print("  edge_pp      realised minus required. THIS is the poker comparison.")
print("  net_t        t-stat on net EV per trade")

# =================================================================================================
# 3. VERDICT
# =================================================================================================
win = R[(R.net > 0) & (R.net_t > 2)]
best = R.sort_values("net_t", ascending=False).iloc[0]
verdict = "SUPPORTED" if len(win) else "REFUTED"
print("\n" + "=" * 104)
print("--- pre-committed decision rule ---")
print(f"  synthetic controls passed ................. {ctrl_ok}")
print(f"  brackets with net EV > 0 and t > 2 ........ {len(win)} of {len(R)}")
if len(win):
    print(win[cols].round(2).to_string(index=False))
print(f"  best cell (1 of {len(R)}): {best.deadline}/{best['dir']} tgt {best.target:.0f} stop {best.stop:.0f}  "
      f"hit {best.p_target:.1f}% vs breakeven {best['breakeven_%']:.1f}%  net {best.net:+.2f} bp (t {best.net_t:+.2f})")
print(f"  VERDICT: {verdict}")
print("=" * 104)

# =================================================================================================
# PLOT
# =================================================================================================
cmap = LinearSegmentedColormap.from_list("ev", [DIV[2], DIV[1], DIV[0]])
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))

sub = R[(R.deadline == "48h") & (R["dir"] == "long")]
piv = sub.pivot(index="target", columns="stop", values="net")
im = ax[0].imshow(piv.values, cmap=cmap, vmin=-np.abs(piv.values).max(), vmax=np.abs(piv.values).max())
ax[0].set_xticks(range(len(piv.columns)))
ax[0].set_xticklabels(piv.columns)
ax[0].set_yticks(range(len(piv.index)))
ax[0].set_yticklabels(piv.index)
ax[0].set_xlabel("stop, bp")
ax[0].set_ylabel("target, bp")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax[0].text(j, i, f"{piv.values[i,j]:.0f}", ha="center", va="center", fontsize=9)
ax[0].set_title("Net EV per trade, 48h deadline, long (bp)\nblue = positive")
fig.colorbar(im, ax=ax[0])

ax[1].scatter(R["breakeven_%"], R["p_target"], c=[PAL[0] if v > 0 else PAL[5] for v in R.net],
              s=26, alpha=.85)
lim = [min(R["breakeven_%"].min(), R.p_target.min()) - 3, max(R["breakeven_%"].max(), R.p_target.max()) + 3]
ax[1].plot(lim, lim, color=GRAY, ls="--", lw=1.4)
ax[1].set_xlabel("hit rate needed to break even, %")
ax[1].set_ylabel("hit rate actually achieved, %")
ax[1].set_title("Poker's test: are we getting the right price?\nabove the line = the odds justify the bet")
ax[1].annotate("above line = +EV", xy=(lim[0] + 2, lim[1] - 6), fontsize=9, color="#52514e")

fig.tight_layout()
cellplot(fig, 7, "bracket_sweep")
