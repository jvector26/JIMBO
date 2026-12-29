"""Expected turnovers per 100 for a player's role (display only): TOV - lg = b1 x (load - lg) + b2 x (AST - lg); load = FGA + .44 FTA per 100.
TOV is left out of load on purpose (otherwise sloppy players would raise their own expectation)."""
import numpy as np, pandas as pd, json
f = pd.read_parquet("/home/claude/data/features.parquet"); f = f[f.poss_off >= 1500].copy(); k = (f.poss_off + 300) / f.poss_off
f["load"] = (f.o_3vol + f.o_rimvol + f.o_midvol + .44 * f.o_ftvol) * k; f["ast"] = f.o_ast * k; f["tov"] = f.o_tov * k
def fit(q):
    X = np.c_[np.ones(len(q)), q.load, q.ast]; b = np.linalg.lstsq(X, q.tov, rcond=None)[0]; r = q.tov - X @ b; return b, 1 - r.var() / q.tov.var(), r
for lo, hi in [(2013, 2016), (2017, 2020), (2021, 2025), (2025, 2025)]:
    q = f[f.season.between(lo, hi)]; b, r2, _ = fit(q); print(lo, hi, len(q), "a %.3f load %.3f ast %.3f R2 %.2f" % (*b, r2))
q = f[f.season.between(2021, 2025)].copy(); b, r2, r = fit(q); q["res"] = r
print("resid by load quintile", q.groupby(pd.qcut(q.load, 5)).res.mean().round(2).tolist(), "by ast", q.groupby(pd.qcut(q.ast, 5)).res.mean().round(2).tolist())
print("corr resid with total TOV %.2f; big men proxy (top 20%% OREB) mean resid %.2f; rest %.2f" % (np.corrcoef(q.res, q.tov)[0, 1], q.res[q.o_oreb > q.o_oreb.quantile(.8)].mean(), q.res[q.o_oreb <= q.o_oreb.quantile(.8)].mean()))
z = q[["season", "player", "res"]]; m = z.merge(z.assign(season=z.season - 1), on=["season", "player"]); print("year to year r %.2f" % m[["res_x", "res_y"]].corr().iloc[0, 1])
t = q[q.season == 2025].sort_values("res"); print(t[["name", "tov", "load", "ast", "res"]].round(1).head(8).to_string()); print(t[["name", "tov", "load", "ast", "res"]].round(1).tail(8).to_string())
