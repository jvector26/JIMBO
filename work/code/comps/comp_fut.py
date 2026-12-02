"""Comp-based multi-season outlook (2026-12-02). For target players in season N (500+ min), the 50 nearest comps (same as
comp_prod.py: same age +-1, pool seasons <= N-1 with next season known, kernel x next-season minutes weights). For k = 2, 3, 4
seasons ahead of N (year 1 = N+1): among comps whose season s+k is already played (s+k <= upto), the weighted share still playing
250+ min ('alive'), and the weighted distribution of their measured change from year 1 to year k among those still playing.
Returns center (shrunk mean, n_eff/(n_eff+10), as shipped 12-01) and q10/q25/q50/q75/q90 shifted so their mean matches center."""
import numpy as np, pandas as pd
D = "/home/claude/data"; K = 50
BINS = [0, 21.99, 23.99, 25.99, 27.99, 29.99, 31.99, 33.99, 35.99, 99]; LAB = ["<=21","22-23","24-25","26-27","28-29","30-31","32-33","34-35","36+"]
def load():
    A = pd.read_parquet(f"{D}/comps_frame.parquet")
    A = A[A.age_next.notna()].copy(); A["delta"] = A.act - A.win; A["trend"] = A.trend.fillna(0)
    for c in ["height_in", "weight_lb", "usg_pct", "fg3a_rate", "mpg", "gp"]: A[c] = A[c].fillna(A[c].median())
    A["bin"] = pd.cut(A.age_next, BINS, labels=LAB)
    ME = pd.read_parquet(f"{D}/comps_meas.parquet").set_index(["player", "season"])
    return A, ME.meas.to_dict(), ME["min"].to_dict()
def wq(x, w, qs):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, c, x)
QS = [0.1, 0.25, 0.5, 0.75, 0.9]
def outlook(A, meas, mins, N, upto, min_n=5):
    G = [c for c in A.columns if c.startswith("w_")]
    PROF = ["win", "win_box_o", "win_box_d", "lw"] + G + ["height_in", "usg_pct", "fg3a_rate", "mpg", "trend", "nseasons", "min_win"]
    FW = dict(win=3.0, win_box_o=1.5, win_box_d=1.5, lw=1.0, height_in=1.0, usg_pct=1.0, fg3a_rate=0.7, mpg=1.0, trend=1.0,
              nseasons=1.0, min_win=0.7, **{g: 0.5 for g in G})
    P = A[(A.season <= N - 1) & A.act.notna() & (A.min_next >= 500)]; T = A[A.season == N]
    mu, sd = P[PROF].mean(), P[PROF].std(); fw = pd.Series(FW)[PROF]
    Zp = ((P[PROF] - mu) / sd * fw).to_numpy(); Zt = ((T[PROF] - mu) / sd * fw).to_numpy()
    pa, pw, pp, ps_, pact = P.age_next.to_numpy(), P.min_next.to_numpy(), P.player.to_numpy(), P.season.to_numpy(), P.act.to_numpy()
    res = {}
    for z, a, pid in zip(Zt, T.age_next.to_numpy(), T.player.to_numpy()):
        ok = np.flatnonzero(np.abs(pa - a) <= 1.0)
        d2 = ((Zp[ok] - z) ** 2).sum(1); o = np.argsort(d2)[:K]; j = ok[o]; dj = d2[o]
        kw = np.exp(-dj / (np.median(dj) + 1e-9)) * pw[j] + 1e-12
        fut = []
        for k in (2, 3, 4):
            ch, cw, alive, tot = [], [], 0.0, 0.0
            for jj, w_ in zip(j, kw):
                s = ps_[jj] + k
                if s > upto: continue
                tot += w_
                if mins.get((pp[jj], s), 0) >= 250:
                    alive += w_; ch.append(meas[(pp[jj], s)] - pact[jj]); cw.append(w_)
            if len(ch) < min_n: fut.append(None); continue
            cw = np.array(cw); ch = np.array(ch); ne = cw.sum() ** 2 / (cw ** 2).sum()
            m = np.average(ch, weights=cw); c = m * ne / (ne + 10)
            fut.append(dict(k=k, c=c, alive=alive / tot, n=len(ch), q=wq(ch, cw, QS) - m + c))
        res[pid] = fut
    return res
