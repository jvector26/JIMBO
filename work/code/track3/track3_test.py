"""Hustle leftovers (session 67). See PREREG.md. Usage: python3 code/track3/track3_test.py /path/to/hustle.csv"""
import sys, numpy as np, pandas as pd
D = "/home/claude/data"
f = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "poss_off", "poss_def", "min"]]
h = pd.read_csv(sys.argv[1]); h["season"] = h.year - 1
h["spd_def_x_min"] = h.AVG_SPEED_DEF * h.MIN  # minute-weighted for traded-player sums
h = h.groupby(["season", "PLAYER_ID"]).sum(numeric_only=True).reset_index().rename(columns={"PLAYER_ID": "player"})
H = h[["season", "player"]].assign(scr=h.SCREEN_ASSISTS, scrpts=h.SCREEN_AST_PTS, olb=h.OFF_LOOSE_BALLS_RECOVERED,
        obox=h.OFF_BOXOUTS, mi=h.DIST_MILES, mid=h.DIST_MILES_DEF, mio=h.DIST_MILES_OFF, spdd=h.spd_def_x_min, hmin=h.MIN)
x = f[f.season >= 2015].merge(H, on=["season", "player"], how="left")
have = x.season.between(2017, 2025) & x.hmin.notna()
cols = []
for c, den, ks in [("scr", "poss_off", (1000, 3000)), ("scrpts", "poss_off", (1000, 3000)), ("olb", "poss_off", (1000, 3000)),
                   ("obox", "poss_off", (1000, 3000)), ("mi", "hmin", (500, 1500)), ("mid", "hmin", (500, 1500)),
                   ("mio", "hmin", (500, 1500)), ("spdd", "hmin", (500, 1500))]:
    q = x[have]; lg = q.groupby("season")[c].sum() / q.groupby("season")[den].sum()
    sc = 100 if den != "hmin" else (48 if c != "spdd" else 1)
    for k in ks:
        v = (x[c] - x.season.map(lg) * x[den]) / (x[den] + k) * sc
        x[f"{c}_{k}"] = v.where(have); cols.append(f"{c}_{k}")
gm = pd.read_parquet(f"{D}/games_all.parquet"); GM = pd.read_parquet(f"{D}/game_minutes.parquet"); out = []
for N in range(2017, 2025):
    w = x[x.season.between(N - 2, N)].copy(); w["wt0"] = w.poss_def * w.season.map({N - 2: .3, N - 1: .6, N: 1.})
    V = {}
    for c in cols:
        ok = w[c].notna(); ww = w.wt0.where(ok, 0)
        V[c] = (w[c].fillna(0) * ww).groupby(w.player).sum() / ww.groupby(w.player).sum().replace(0, np.nan)
    V = pd.DataFrame(V).fillna(0)
    pg = GM[GM.season == N + 1]; g = gm[gm.season == N + 1][["game", "home_team", "away_team"]]
    t = V.reindex(pg.player).fillna(0).mul(pg["min"].values / 48, axis=0)
    t.index = pd.MultiIndex.from_arrays([pg.game, pg.team]); t = t.groupby(level=[0, 1]).sum()
    hk = pd.MultiIndex.from_arrays([g.game, g.home_team]); ak = pd.MultiIndex.from_arrays([g.game, g.away_team])
    dd = pd.DataFrame(t.reindex(hk).to_numpy() - t.reindex(ak).to_numpy(), columns=cols); dd["game"] = g.game.values; out.append(dd)
B = pd.read_parquet(f"{D}/backtest_components.parquet").merge(pd.read_parquet(f"{D}/bt_split.parquet"), on=["game", "home_team", "away_team"])
B = B.merge(pd.concat(out), on="game", how="inner").dropna(subset=cols)
F = [c for c in B.columns if c.startswith("f:")]
base = (B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d).to_numpy()
y = B.margin.values; seas = B.season.values; A1 = seas <= 2021
print(f"games {len(y)}, seasons {seas.min()}-{seas.max()} (2018-21 n={A1.sum()}, 2022-25 n={(~A1).sum()})")
def sqerr(X):
    X = np.c_[np.ones(len(y)), X]; e = np.empty(len(y))
    for s in np.unique(seas):
        tr, te = seas != s, seas == s; b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e[te] = (y[te] - X[te] @ b) ** 2
    return e
def co(X, m):
    X = np.c_[np.ones(len(y)), X][m]; yy = y[m]; ss = seas[m]; b = np.linalg.lstsq(X, yy, rcond=None)[0]; r = yy - X @ b
    Xi = np.linalg.inv(X.T @ X); meat = sum(np.outer(X[ss == s].T @ r[ss == s], X[ss == s].T @ r[ss == s]) for s in np.unique(ss))
    return b, b / np.sqrt(np.diag(Xi @ meat @ Xi))
e0 = sqerr(base[:, None]); print(f"base LOSO {np.sqrt(e0.mean()):.4f}")
R = []
for c in cols:
    X1 = np.c_[base, B[c].values]; e1 = sqerr(X1); b, t = co(X1, np.ones(len(y), bool)); _, t1 = co(X1, A1); _, t2 = co(X1, ~A1)
    ds = np.array([(e1 - e0)[seas == s].mean() for s in np.unique(seas)])
    R.append((c, np.sqrt(e1.mean()) - np.sqrt(e0.mean()), b[2], t[2], t1[2], t2[2], ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))), f"{(ds < 0).sum()}/{len(ds)}"))
R = pd.DataFrame(R, columns=["term", "dLOSO", "coef", "t", "t_18-21", "t_22-25", "paired_t", "seas_better"])
pd.set_option("display.width", 200); print(R.round(4).to_string(index=False)); R.to_csv("/home/claude/code/track3/results.csv", index=False)
fe = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "o_oreb", "o_ast", "d_dreb"]]
q = x[have & (x.poss_off >= 1500)].merge(fe, on=["season", "player"])
print(q[["scr_1000", "olb_1000", "obox_1000", "mi_500", "mid_500", "spdd_500", "o_oreb", "o_ast"]].corr().round(2).to_string())

# --- after results: the two secondaries that pass the letter, on top of today's hustle term, then preseason inputs ---
hu = pd.read_csv(sys.argv[1]); hu["season"] = hu.year - 1
hu = hu.groupby(["season", "PLAYER_ID"]).sum(numeric_only=True).reset_index().rename(columns={"PLAYER_ID": "player"})
z = f[f.season >= 2015].merge(hu[["season", "player", "DEF_LOOSE_BALLS_RECOVERED", "CONTESTED_SHOTS_3PT"]], on=["season", "player"], how="left")
hv = z.season.between(2017, 2025)
for c, k, nm in [("DEF_LOOSE_BALLS_RECOVERED", 1000, "lbr"), ("CONTESTED_SHOTS_3PT", 3000, "c3")]:
    z[c] = z[c].fillna(0); lg = z[hv].groupby("season")[c].sum() / z[hv].groupby("season").poss_def.sum()
    z[nm] = ((z[c] - z.season.map(lg) * z.poss_def) / (z.poss_def + k) * 100).where(hv)
z["hustle"] = 1.74 * z.lbr + 0.253 * z.c3; x["hustle"] = z.hustle.values
out = []
for N in range(2017, 2025):
    w = x[x.season.between(N - 2, N)].copy(); w["wt0"] = w.poss_def * w.season.map({N - 2: .3, N - 1: .6, N: 1.})
    ok = w.hustle.notna(); ww = w.wt0.where(ok, 0)
    v = (w.hustle.fillna(0) * ww).groupby(w.player).sum() / ww.groupby(w.player).sum().replace(0, np.nan)
    pg = GM[GM.season == N + 1]; g = gm[gm.season == N + 1][["game", "home_team", "away_team"]]
    t = (pg.player.map(v).fillna(0) * pg["min"] / 48).groupby([pg.game, pg.team]).sum()
    out.append(pd.DataFrame({"game": g.game.values, "hus": t.reindex(pd.MultiIndex.from_arrays([g.game, g.home_team])).values
                             - t.reindex(pd.MultiIndex.from_arrays([g.game, g.away_team])).values}))
B = B.merge(pd.concat(out), on="game"); assert len(B) == len(y)
X0 = np.c_[base, B.hus.values]; eH = sqerr(X0); print(f"\nON TOP OF HUSTLE (base+hustle LOSO {np.sqrt(eH.mean()):.4f})")
for c in ["olb_3000", "spdd_1500", "mi_1500"]:
    X1 = np.c_[X0, B[c].values]; e1 = sqerr(X1); b, t = co(X1, np.ones(len(y), bool)); _, t1 = co(X1, A1); _, t2 = co(X1, ~A1)
    ds = np.array([(e1 - eH)[seas == s].mean() for s in np.unique(seas)])
    print(f"{c:10s} dLOSO {np.sqrt(e1.mean()) - np.sqrt(eH.mean()):+.4f} coef {b[3]:.3f} t {t[3]:.2f} ({t1[3]:.2f} / {t2[3]:.2f}) paired t {ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))):.2f}")
x.to_parquet("/tmp/track3_x.parquet")
pd.DataFrame({"season": seas, "margin": y, "base": base, **{c: B[c].values for c in ["olb_3000", "spdd_1500"]}}).to_parquet("/tmp/track3_games.parquet")
B[["game", "hus"] + cols].to_parquet("/tmp/G_track3.parquet")
