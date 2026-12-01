import numpy as np, pandas as pd
exec(open("/home/claude/code/comps/comp_test.py").read().split("K = int")[0])
P = A[A.season <= 2024]
print("per-bin act = a + b*win (all seasons):")
for b, p in P.groupby("bin", observed=True):
    w = p.min_next.to_numpy(); X = np.c_[np.ones(len(p)), p.win]
    cf = np.linalg.lstsq(X * np.sqrt(w)[:, None], p.act * np.sqrt(w), rcond=None)[0]; print(f"  {b:6s} n={len(p):5d} a {cf[0]:+.2f} b {cf[1]:.2f}")
mu, sd = P[PROF].mean(), P[PROF].std()
z = (P[PROF] - mu) / sd; ac = ((P.age_next - 27) / 4).to_numpy()[:, None]
X = np.c_[pd.get_dummies(P.bin).reindex(columns=LAB, fill_value=0).to_numpy(float), z.to_numpy(), z.to_numpy() * ac]
w = P.min_next.to_numpy(); pen = np.r_[np.zeros(len(LAB)), np.ones(X.shape[1] - len(LAB))] * 2000
cf = np.linalg.solve((X * w[:, None]).T @ X + np.diag(pen), (X * w[:, None]).T @ P.delta.to_numpy())
print("ridge: per 1 sd of feature, change in next-season delta (main | x per 4 yrs older)")
for i, f in enumerate(PROF): print(f"  {f:18s} {cf[len(LAB)+i]:+.3f} | {cf[len(LAB)+len(PROF)+i]:+.3f}   (sd {sd[f]:.3g})")
print("bin intercepts", dict(zip(LAB, np.round(cf[:len(LAB)], 2))))
