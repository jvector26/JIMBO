"""Deflections test (session 67). See PREREG.md. Usage: python3 code/defl/defl_test.py /path/to/hustle.csv"""
import sys, numpy as np, pandas as pd
D = "/home/claude/data"
f = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "poss_def", "d_stl"]]
h = pd.read_csv(sys.argv[1]); h["season"] = h.year - 1
h = h.groupby(["season", "PLAYER_ID"]).sum(numeric_only=True).reset_index().rename(columns={"PLAYER_ID": "player"})
H = h[["season", "player"]].assign(defl=h.DEFLECTIONS, cont3=h.CONTESTED_SHOTS_3PT, lbr=h.DEF_LOOSE_BALLS_RECOVERED)
x = f[f.season >= 2015].merge(H, on=["season", "player"], how="left")
have = x.season.between(2017, 2025)
for c in ["defl", "cont3", "lbr"]: x[c] = x[c].fillna(0)
# steals count up to a per-season constant x poss (removed by centring below)
x["dns"] = x.defl - x.d_stl * x.poss_def / 100
cols = []
for c in ["defl", "dns", "cont3", "lbr"]:
    lg = x[have].groupby("season")[c].sum() / x[have].groupby("season").poss_def.sum()
    for k in (1000, 3000):
        v = (x[c] - x.season.map(lg) * x.poss_def) / (x.poss_def + k) * 100
        x[f"{c}_{k}"] = v.where(have); cols.append(f"{c}_{k}")
gm = pd.read_parquet(f"{D}/games_all.parquet"); GM = pd.read_parquet(f"{D}/game_minutes.parquet")
out = []
for N in range(2017, 2025):
    w = x[x.season.between(N - 2, N)].copy(); w["wt0"] = w.poss_def * w.season.map({N - 2: .3, N - 1: .6, N: 1.})
    V = {}
    for c in cols:
        ok = w[c].notna(); ww = w.wt0.where(ok, 0)
        V[c] = (w[c].fillna(0) * ww).groupby(w.player).sum() / ww.groupby(w.player).sum().replace(0, np.nan)
    V = pd.DataFrame(V).fillna(0)
    pg = GM[GM.season == N + 1]
    g = gm[gm.season == N + 1][["game", "home_team", "away_team"]]
    t = V.reindex(pg.player).fillna(0).mul(pg["min"].values / 48, axis=0)
    t.index = pd.MultiIndex.from_arrays([pg.game, pg.team]); t = t.groupby(level=[0, 1]).sum()
    hk = pd.MultiIndex.from_arrays([g.game, g.home_team]); ak = pd.MultiIndex.from_arrays([g.game, g.away_team])
    dd = pd.DataFrame(t.reindex(hk).to_numpy() - t.reindex(ak).to_numpy(), columns=cols)
    dd["game"] = g.game.values; out.append(dd)
T = pd.concat(out)
B = pd.read_parquet(f"{D}/backtest_components.parquet").merge(pd.read_parquet(f"{D}/bt_split.parquet"), on=["game", "home_team", "away_team"])
B = B.merge(T, on="game", how="inner").dropna(subset=cols)
F = [c for c in B.columns if c.startswith("f:")]
base = (B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d).to_numpy()
y = B.margin.values; seas = B.season.values; A1 = seas <= 2021
print(f"games {len(y)}, seasons {seas.min()}-{seas.max()} (halves <=2021 n={A1.sum()}, later n={(~A1).sum()})")
def loso(X):
    X = np.c_[np.ones(len(y)), X]; e = []
    for s in np.unique(seas):
        tr, te = seas != s, seas == s; b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e.append((y[te] - X[te] @ b) ** 2)
    return np.sqrt(np.concatenate(e).mean())
def co(X, m):
    X = np.c_[np.ones(len(y)), X][m]; yy = y[m]; ss = seas[m]; b = np.linalg.lstsq(X, yy, rcond=None)[0]; r = yy - X @ b
    Xi = np.linalg.inv(X.T @ X); meat = sum(np.outer(X[ss == s].T @ r[ss == s], X[ss == s].T @ r[ss == s]) for s in np.unique(ss))
    return b, b / np.sqrt(np.diag(Xi @ meat @ Xi))
def paired(X0, X1):  # per-season dMSE, clustered t
    def sq(X):
        X = np.c_[np.ones(len(y)), X]; e = np.empty(len(y))
        for s in np.unique(seas):
            tr, te = seas != s, seas == s; b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e[te] = (y[te] - X[te] @ b) ** 2
        return e
    d = sq(X1) - sq(X0); ds = np.array([d[seas == s].mean() for s in np.unique(seas)])
    return ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))), (ds < 0).sum(), len(ds)
ALL = np.ones(len(y), bool)
rows = []
for k in (1000, 3000):
    hus = B[[f"lbr_1000", f"cont3_3000"]].values
    for lab, X0, extra in [("A defl alone", base[:, None], f"defl_{k}"), ("C non-steal defl alone", base[:, None], f"dns_{k}"),
                           ("B defl on top of hustle", np.c_[base, hus], f"defl_{k}"), ("C non-steal on top of hustle", np.c_[base, hus], f"dns_{k}")]:
        X1 = np.c_[X0, B[extra].values]; j = X1.shape[1]
        b, t = co(X1, ALL); _, t1 = co(X1, A1); _, t2 = co(X1, ~A1); pt, nb, ns = paired(X0, X1)
        rows.append((lab, k, loso(X1) - loso(X0), b[j], t[j], t1[j], t2[j], pt, f"{nb}/{ns}"))
R = pd.DataFrame(rows, columns=["test", "k", "dLOSO", "coef", "t", "t_2018-21", "t_2022-25", "paired_t", "seasons_better"])
print(pd.DataFrame({"base LOSO": [loso(base[:, None])], "base+hustle LOSO": [loso(np.c_[base, B[['lbr_1000', 'cont3_3000']].values])]}).round(4).to_string(index=False))
print(R.round(4).to_string(index=False))
w = x[x.season.between(2023, 2025)]
print("player-season corr (2017-25, poss_def>=1000):")
print(x[have & (x.poss_def >= 1000)][["defl_1000", "dns_1000", "lbr_1000", "cont3_3000", "d_stl"]].corr().round(2))
R.to_csv("/home/claude/code/defl/results.csv", index=False)
B[["game"] + cols].to_parquet("/tmp/G_defl.parquet")
