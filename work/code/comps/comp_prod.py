"""Production comps for the 2026-27 projection (shipped 2026-12-01, user executive call; backtest note in RESEARCH_LOG
'PLAYER COMPS'). For every player with 500+ min in 2025-26: the 50 nearest past player-seasons at the same age (+-1) on
the profile used in comp_test.py, pool = seasons <= 2024 (next season known). Writes data/comps_2026.json:
  cp   comp 'type' term, rating units (post-slope): shrunk kernel mean of comps' residuals vs a per-age-group
       a + b*window fit (the part of what comps did next that age + regression to the mean don't explain);
       added on top of the age curve in project.py
  top  5 closest distinct OTHER players [name, season, age next season, window rating then, measured next season, weight share, closeness]
  all  all 50 comp seasons in profile-distance order [name, season, age next, window then, measured next, weight share, own season 0/1, closeness 0-100]
       (weight share = kernel weight / sum: similarity x next-season minutes; 2026-12-07)
  fut  [[k, change vs year 1, share of comps still playing 250+ min, n comps with data]] for k = 2, 3, 4
       (2027-28 .. 2029-30): kernel-weighted mean of comps' measured change from their year 1 to year k, among those
       still playing; shrunk toward 0 by n_eff/(n_eff+10). Display only (career chart)."""
import json, numpy as np, pandas as pd
D = "/home/claude/data"; K, SHR, N = 50, 50.0, 2025
A = pd.read_parquet(f"{D}/comps_frame.parquet")
A = A[A.age_next.notna()].copy(); A["delta"] = A.act - A.win; A["trend"] = A.trend.fillna(0)
for c in ["height_in", "weight_lb", "usg_pct", "fg3a_rate", "mpg", "gp"]: A[c] = A[c].fillna(A[c].median())
BINS = [0, 21.99, 23.99, 25.99, 27.99, 29.99, 31.99, 33.99, 35.99, 99]; LAB = ["<=21","22-23","24-25","26-27","28-29","30-31","32-33","34-35","36+"]
A["bin"] = pd.cut(A.age_next, BINS, labels=LAB)
G = [c for c in A.columns if c.startswith("w_")]
PROF = ["win", "win_box_o", "win_box_d", "lw"] + G + ["height_in", "usg_pct", "fg3a_rate", "mpg", "trend", "nseasons", "min_win"]
FW = dict(win=3.0, win_box_o=1.5, win_box_d=1.5, lw=1.0, height_in=1.0, usg_pct=1.0, fg3a_rate=0.7, mpg=1.0, trend=1.0,
          nseasons=1.0, min_win=0.7, **{g: 0.5 for g in G})
P = A[(A.season <= N - 1) & A.act.notna() & (A.min_next >= 500)].copy(); T = A[A.season == N].copy()
for b, p in P.groupby("bin", observed=True):
    w = p.min_next.to_numpy(); X = np.c_[np.ones(len(p)), p.win]
    cf = np.linalg.lstsq(X * np.sqrt(w)[:, None], p.act * np.sqrt(w), rcond=None)[0]
    P.loc[p.index, "r2"] = p.act - (cf[0] + cf[1] * p.win)
ME = pd.read_parquet(f"{D}/comps_meas.parquet").set_index(["player", "season"])
meas, mins = ME.meas.to_dict(), ME["min"].to_dict()
mu, sd = P[PROF].mean(), P[PROF].std(); fw = pd.Series(FW)[PROF]
Zp = ((P[PROF] - mu) / sd * fw).to_numpy(); Zt = ((T[PROF] - mu) / sd * fw).to_numpy()
pa, pw, pr2 = P.age_next.to_numpy(), P.min_next.to_numpy(), P.r2.to_numpy()
pp, ps_, pn, pwin, pact = P.player.to_numpy(), P.season.to_numpy(), P.name.to_numpy(), P.win.to_numpy(), P.act.to_numpy()
out = {}
for i, (z, a, pid) in enumerate(zip(Zt, T.age_next.to_numpy(), T.player.to_numpy())):
    ok = np.flatnonzero(np.abs(pa - a) <= 1.0)
    d2 = ((Zp[ok] - z) ** 2).sum(1); j = ok[np.argsort(d2)[:K]]; dj = np.sort(d2)[:K]
    kw = np.exp(-dj / (np.median(dj) + 1e-9)) * pw[j] + 1e-12
    neff = kw.sum() ** 2 / (kw ** 2).sum()
    cp = float(np.average(pr2[j], weights=kw) * neff / (neff + SHR))
    top, seen = [], set()
    for jj in j:   # display order = profile distance (NOT kernel weight, which includes next-season minutes and favours risers; fixed 2026-12-01)
        if pp[jj] in seen or pp[jj] == pid: continue   # display: other players only (own past seasons still count in cp/fut)
        seen.add(pp[jj]); top.append([str(pn[jj]), int(ps_[jj]), round(float(pa[jj]), 1), round(float(pwin[jj]), 2), round(float(pact[jj]), 2)])
        if len(top) == 5: break
    wsh = kw / kw.sum()   # each comp season's share of the weighted average (2026-12-07, display)
    allc = [[str(pn[jj]), int(ps_[jj]), round(float(pa[jj]), 1), round(float(pwin[jj]), 2), round(float(pact[jj]), 2),
             round(float(wsh[q]), 4), int(pp[jj] == pid), float(dj[q])] for q, jj in enumerate(j)]   # all 50, profile-distance order; [6] own season; [7] d2 -> closeness below
    for t_ in top: t_.append(next(c[5] for c in allc if c[0] == t_[0] and c[1] == t_[1]))
    out[str(int(pid))] = {"cp": round(cp, 3), "top": top, "all": allc, "fut": []}
# closeness score (2026-12-07, display): 100 x 2^(-d / M), d = profile distance (sqrt d2), M = median d over every player's 50 comps -> 100 identical profile,
# 50 = a typical comp distance league-wide, comparable across players (unlike the kernel, which uses each player's own median)
MD = float(np.median([np.sqrt(c[7]) for v in out.values() for c in v["all"]]))
for v in out.values():
    for c in v["all"]: c[7] = int(round(100 * 2 ** (-np.sqrt(c[7]) / MD)))
    for t_ in v["top"]: t_.append(next(c[7] for c in v["all"] if c[0] == t_[0] and c[1] == t_[1]))
print("closeness M (median distance) %.2f" % MD)
# 3-season outlook with outcome ranges (comp_fut.py, 2026-12-02; calibration in comp_fut_check.py): fut = [k, center, alive_raw, n,
# q10, q25, q50, q75, q90 (change vs year 1, among comps still playing), p_out (chance <250 min that season, recalibrated)]
import sys; sys.path.insert(0, "/home/claude/code/comps"); from comp_fut import load, outlook
_A, _me, _mi = load(); FUT = outlook(_A, _me, _mi, N, upto=2025)
RECAL = dict(const=0.077, lp=0.829, k3=0.156, k4=0.271)   # logit(p_out) recalibration, fit 2008-21 (comps under-predict dropouts ~5 pts)
def p_adj(p, k):
    p = min(max(p, .01), .99); x = RECAL["const"] + RECAL["lp"] * np.log(p / (1 - p)) + (RECAL["k3"] if k == 3 else 0) + (RECAL["k4"] if k == 4 else 0)
    return 1 / (1 + np.exp(-x))
for pid, v in out.items():
    v["fut"] = [None if f is None else [f["k"], round(float(f["c"]), 2), round(float(f["alive"]), 2), f["n"]] + [round(float(q), 2) for q in f["q"]]
                + [round(float(p_adj(1 - f["alive"], f["k"])), 3)] for f in FUT.get(int(pid), FUT.get(float(pid), []))] or [None, None, None]
json.dump(out, open(f"{D}/comps_2026.json", "w"), separators=(",", ":"))
cps = pd.Series({k: v["cp"] for k, v in out.items()})
print(len(out), "players; cp sd %.3f range %.2f..%.2f" % (cps.std(), cps.min(), cps.max()))
nm = T.set_index(T.player.astype(int).astype(str)).name
for k in ["1629029", "1628983", "1641705", "203999", "2544"]:
    if k in out: print(nm.get(k), json.dumps(out[k]))
