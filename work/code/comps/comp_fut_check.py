"""Calibration of the comp outlook ranges, no look-ahead: targets N = 2008..2021 (500+ min in N and N+1), comps' futures only
from seasons <= N. Checks (a) out-of-rotation share (<250 min in N+k) predicted vs actual, (b) for those still playing, where the
actual year1->yk change falls in the comps' range: share below q10 / q25 / q50 / q75 / q90 (ideal .10 .25 .50 .75 .90)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/code/comps"); from comp_fut import load, outlook
A, meas, mins = load()
rows = []
for N in range(2008, 2022):
    R = outlook(A, meas, mins, N, upto=N)
    T = A[(A.season == N) & A.act.notna() & (A.min_next >= 500)].set_index("player")
    for pid, fut in R.items():
        if pid not in T.index: continue
        y1 = T.act[pid]
        for f in fut:
            if f is None: continue
            s = N + f["k"]; m = mins.get((pid, s), 0)
            out = m < 250; chg = np.nan if out else meas[(pid, s)] - y1
            rows.append(dict(N=N, k=f["k"], age=T.age_next[pid], p_out=1 - f["alive"], out=out, chg=chg, **{f"q{i}": v for i, v in enumerate(f["q"])}, c=f["c"]))
X = pd.DataFrame(rows); print(len(X), "player x horizon rows")
for k, g in X.groupby("k"):
    s = g[~g.out]
    print(f"k={k} (year {k}): n {len(g)}  out of rotation predicted {g.p_out.mean():.3f} actual {g.out.mean():.3f} | "
          + " ".join(f"<q{q}: {(s.chg < s[f'q{i}']).mean():.2f}" for i, q in enumerate([10, 25, 50, 75, 90]))
          + f" | 10-90 width {np.mean(s.q4 - s.q0):.2f}")
X["ab"] = pd.cut(X.age, [0, 24, 28, 31, 99], labels=["<=24", "25-28", "29-31", "32+"])
print("\nby age (all horizons): predicted out / actual out | share inside 10-90 band | below median")
for a, g in X.groupby("ab", observed=True):
    s = g[~g.out]; print(f"  {a:6s} n {len(g):5d} out {g.p_out.mean():.2f}/{g.out.mean():.2f}  in band {((s.chg >= s.q0) & (s.chg <= s.q4)).mean():.2f}  below median {(s.chg < s.q2).mean():.2f}")
X["pb"] = pd.qcut(X.p_out, 5, duplicates="drop")
print("\nout-of-rotation calibration by predicted fifth:"); print(X.groupby("pb", observed=True).agg(pred=("p_out", "mean"), act=("out", "mean"), n=("out", "size")).round(3).to_string())
# out-of-rotation recalibration: logit(p_adj) = a + b * logit(p) [+ horizon], fit on all rows, checked across halves
import statsmodels.api as sm
lg = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99)))
X["lp"] = lg(X.p_out)
for nm, fit_on, test_on in (("all", X.N >= 0, X.N >= 0), ("fit<2015 -> test>=2015", X.N < 2015, X.N >= 2015), ("fit>=2015 -> test<2015", X.N >= 2015, X.N < 2015)):
    Xf = sm.add_constant(X.loc[fit_on, ["lp"]].assign(k3=(X.k == 3).astype(float), k4=(X.k == 4).astype(float)))
    m = sm.Logit(X.loc[fit_on, "out"].astype(float), Xf).fit(disp=0)
    Xt = sm.add_constant(X.loc[test_on, ["lp"]].assign(k3=(X.k == 3).astype(float), k4=(X.k == 4).astype(float)), has_constant="add")
    pa = m.predict(Xt); y = X.loc[test_on, "out"].astype(float)
    bs = lambda p: ((p - y) ** 2).mean()
    print(nm, "coefs", m.params.round(3).to_dict(), "| test Brier raw %.4f adj %.4f | mean pred %.3f act %.3f" % (bs(X.loc[test_on, "p_out"]), bs(pa), pa.mean(), y.mean()))
