"""Comps test: predict next-season measured rating (act) for player-seasons N=2003..2024, using only seasons <= N-1
to fit/choose comps. Models (all predict act = win + delta):
 M0 no aging | M1 production bins (aging.csv; shape fit on full sample = small leak in its favour)
 M2 per-bin a + b*win refit on past seasons (age curve + mean reversion)
 M3 kNN comps (same age +-1, nearest on profile) -> mean comp delta
 M4 M2 + kNN comps on M2 residuals (shrunk) | M5 ridge regression on the same profile features + age interactions
Scored minutes(next)-weighted RMSE; season-level paired differences vs M2 and M1."""
import sys, numpy as np, pandas as pd
D = "/home/claude/data"
A = pd.read_parquet(f"{D}/comps_frame.parquet")
A = A[A.age_next.notna()].copy()
A["delta"] = A.act - A.win
A["trend"] = A.trend.fillna(0)
for c in ["height_in", "weight_lb", "usg_pct", "fg3a_rate", "mpg", "gp"]: A[c] = A[c].fillna(A[c].median())
BINS = [0, 21.99, 23.99, 25.99, 27.99, 29.99, 31.99, 33.99, 35.99, 99]; LAB = ["<=21","22-23","24-25","26-27","28-29","30-31","32-33","34-35","36+"]
A["bin"] = pd.cut(A.age_next, BINS, labels=LAB)
aging = pd.read_csv(f"{D}/aging.csv").set_index("bin").adj
A["m1"] = A.win + A.bin.map(aging).astype(float)
ALL = A.copy(); A = A[A.act.notna() & (A.min_next >= 500)].copy()
G = [c for c in A.columns if c.startswith("w_")]
PROF = ["win", "win_box_o", "win_box_d", "lw"] + G + ["height_in", "usg_pct", "fg3a_rate", "mpg", "trend", "nseasons", "min_win"]
FW = dict(win=3.0, win_box_o=1.5, win_box_d=1.5, lw=1.0, height_in=1.0, usg_pct=1.0, fg3a_rate=0.7, mpg=1.0, trend=1.0,
          nseasons=1.0, min_win=0.7, **{g: 0.5 for g in G})
K = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SHR = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0   # M4: shrink comp residual mean by n_eff/(n_eff+SHR)
out = []
for N in range(2003, 2026):
    P = A[A.season <= N - 1]; T = ALL[ALL.season == N].copy()
    # M2 per-bin regression on the past
    for b, t in T.groupby("bin", observed=True):
        p = P[P.bin == b]; w = p.min_next.to_numpy()
        X = np.c_[np.ones(len(p)), p.win]; cf = np.linalg.lstsq(X * np.sqrt(w)[:, None], p.act * np.sqrt(w), rcond=None)[0]
        T.loc[t.index, "m2"] = cf[0] + cf[1] * t.win
        P.loc[p.index, "m2fit"] = cf[0] + cf[1] * p.win
    P = P.copy(); P["r2"] = P.act - P.m2fit
    mu, sd = P[PROF].mean(), P[PROF].std()
    Zp = ((P[PROF] - mu) / sd * pd.Series(FW)[PROF]).to_numpy(); Zt = ((T[PROF] - mu) / sd * pd.Series(FW)[PROF]).to_numpy()
    pa, pdl, pr2, pw = P.age_next.to_numpy(), P.delta.to_numpy(), P.r2.to_numpy(), P.min_next.to_numpy()
    m3, m4, sp = [], [], []
    for i, (z, a) in enumerate(zip(Zt, T.age_next.to_numpy())):
        ok = np.abs(pa - a) <= 1.0
        d2 = ((Zp[ok] - z) ** 2).sum(1); k = min(K, ok.sum()); j = np.argpartition(d2, k - 1)[:k]
        h = np.median(d2[j]) + 1e-9; kw = np.exp(-d2[j] / h) * pw[ok][j] + 1e-12
        m3.append(np.average(pdl[ok][j], weights=kw)); neff = kw.sum() ** 2 / (kw ** 2).sum()
        m4.append(np.average(pr2[ok][j], weights=kw) * neff / (neff + SHR))
        sp.append(np.sqrt(np.average((pdl[ok][j] - m3[-1]) ** 2, weights=kw)))
    T["m3"] = T.win + np.array(m3); T["m4"] = T.m2 + np.array(m4); T["comp_sd"] = sp
    # M5 ridge: delta ~ bin dummies + profile + profile x (age-27)
    def design(df):
        z = (df[PROF] - mu) / sd; ac = (df.age_next - 27) / 4
        return np.c_[pd.get_dummies(df.bin).reindex(columns=LAB, fill_value=0).to_numpy(float), z.to_numpy(), z.to_numpy() * ac.to_numpy()[:, None]]
    Xp, Xt = design(P), design(T); w = P.min_next.to_numpy(); lam = 2000.0
    pen = np.r_[np.zeros(len(LAB)), np.ones(Xp.shape[1] - len(LAB))] * lam
    cf = np.linalg.solve((Xp * w[:, None]).T @ Xp + np.diag(pen), (Xp * w[:, None]).T @ P.delta.to_numpy())
    T["m5"] = T.win + Xt @ cf
    T["m0"] = T.win
    out.append(T)
R = pd.concat(out)
R.to_parquet(f"{D}/comps_results_K{K}.parquet" if SHR == 50 else f"{D}/comps_results_K{K}_S{int(SHR)}.parquet")
R = R[R.act.notna() & (R.min_next >= 500)]
M = ["m0", "m1", "m2", "m3", "m4", "m5"]
NM = dict(m0="no aging", m1="current age bins", m2="bins+mean reversion (past refit)", m3="comps alone", m4="bins+MR + comps", m5="ridge on profile")
def rmse(df, m): return np.sqrt(np.average((df.act - df[m]) ** 2, weights=df.min_next))
print(f"K={K}  n={len(R)} player-seasons, {R.season.nunique()} seasons (targets {R.season.min()+1}-{R.season.max()+1})")
for m in M:
    s = R.groupby("season").apply(lambda d: np.average((d.act - d[m]) ** 2, weights=d.min_next))
    out_ = []
    for base in ("m1", "m2"):
        b = R.groupby("season").apply(lambda d: np.average((d.act - d[base]) ** 2, weights=d.min_next))
        dd = s - b; t = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))) if dd.std() > 0 else 0
        out_.append(f"vs {base}: {dd.mean():+.4f} t {t:+.1f} better {int((dd<0).sum())}/{len(dd)}")
    h1 = rmse(R[R.season < 2014], m); h2 = rmse(R[R.season >= 2014], m)
    print(f"  {m} {NM[m]:34s} RMSE {rmse(R, m):.4f} (halves {h1:.4f}/{h2:.4f})  MSE " + " | ".join(out_))
