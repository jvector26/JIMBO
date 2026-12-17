"""Offensive tracking tests (session 67). See PREREG.md. Usage: python3 code/track2/track2_test.py /path/to/site_Data"""
import sys, numpy as np, pandas as pd
SD = sys.argv[1]; D = "/home/claude/data"
f = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "poss_off"]]
rows = []
for Y in range(2014, 2027):
    pa = pd.read_csv(f"{SD}/{Y}/player_tracking/passing.csv")
    dr = pd.read_csv(f"{SD}/{Y}/player_tracking/drives.csv")
    to = pd.read_csv(f"{SD}/{Y}/player_tracking/touches.csv")
    t = pa[["PLAYER_ID"]].assign(potast=pa.PotentialAST, astpts=pa["AST PTSCreated"], secast=pa.SecondaryAST, passes=pa.PassesMade)
    t = t.merge(dr[["PLAYER_ID"]].assign(drives=dr.DRIVES), on="PLAYER_ID", how="outer")
    # time of possession is minutes per game -> season minutes
    t = t.merge(to[["PLAYER_ID"]].assign(touches=to.TOUCHES, top=to["Time OfPoss"] * to.GP), on="PLAYER_ID", how="outer")
    B = {}
    for b in ("very_tight", "tight", "open", "wide_open"):
        s = pd.read_csv(f"{SD}/{Y}/player_shooting/{b}.csv").groupby("PLAYER_ID")[["3PM", "3PA"]].sum()
        B[b] = s
    allp = pd.concat(B, axis=1).fillna(0)
    m3 = sum(allp[(b, "3PM")] for b in B); a3 = sum(allp[(b, "3PA")] for b in B)
    exp3 = sum(allp[(b, "3PA")] * (allp[(b, "3PM")].sum() / allp[(b, "3PA")].sum()) for b in B)
    sh = pd.DataFrame({"PLAYER_ID": allp.index, "x3oe": (m3 - exp3).values,
                       "open3": (allp[("open", "3PA")] + allp[("wide_open", "3PA")]).values, "a3": a3.values})
    t = t.merge(sh, on="PLAYER_ID", how="outer")
    t["season"] = Y - 1; rows.append(t)
T = pd.concat(rows).rename(columns={"PLAYER_ID": "player"}).groupby(["season", "player"]).sum().reset_index()
x = f[f.season >= 2013].merge(T, on=["season", "player"], how="left")
have = x.season.between(2013, 2025)
RAW = ["potast", "astpts", "secast", "passes", "drives", "touches", "top", "x3oe"]
for c in RAW + ["open3", "a3"]: x[c] = x[c].fillna(0)
cols = []
for c in RAW:
    if c == "x3oe":  # already relative to league; just per 100 shrunk
        cen = x[c]
    else:
        lg = x[have].groupby("season")[c].sum() / x[have].groupby("season").poss_off.sum()
        cen = x[c] - x.season.map(lg) * x.poss_off
    for k in (1000, 3000):
        x[f"{c}_{k}"] = (cen / (x.poss_off + k) * 100).where(have); cols.append(f"{c}_{k}")
# open-3 share: (open3 - lg share x a3) / (a3 + k3) , k3 = 100 and 300 attempts, x 100 = pct points
for k in (100, 300):
    lg = x[have].groupby("season").open3.sum() / x[have].groupby("season").a3.sum()
    x[f"open3sh_{k}"] = ((x.open3 - x.season.map(lg) * x.a3) / (x.a3 + k) * 100).where(have); cols.append(f"open3sh_{k}")
gm = pd.read_parquet(f"{D}/games_all.parquet"); GM = pd.read_parquet(f"{D}/game_minutes.parquet")
out = []
for N in range(2014, 2025):
    w = x[x.season.between(N - 2, N)].copy(); w["wt0"] = w.poss_off * w.season.map({N - 2: .1, N - 1: .4, N: 1.})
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
TT = pd.concat(out)
B = pd.read_parquet(f"{D}/backtest_components.parquet").merge(pd.read_parquet(f"{D}/bt_split.parquet"), on=["game", "home_team", "away_team"])
n0 = len(B); B = B.merge(TT, on="game", how="inner").dropna(subset=cols)
F = [c for c in B.columns if c.startswith("f:")]
base = (B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d).to_numpy()
y = B.margin.values; seas = B.season.values; A1 = seas <= 2019
print(f"games {len(y)} of {n0}, seasons {seas.min()}-{seas.max()} (2015-19 n={A1.sum()}, 2020-25 n={(~A1).sum()})")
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
def test(lab, X0, extra, e_ref):
    X1 = np.c_[X0, B[extra].values]; j = X1.shape[1]; e1 = sqerr(X1)
    b, t = co(X1, np.ones(len(y), bool)); _, t1 = co(X1, A1); _, t2 = co(X1, ~A1)
    ds = np.array([(e1 - e_ref)[seas == s].mean() for s in np.unique(seas)])
    return (lab, extra, np.sqrt(e1.mean()) - np.sqrt(e_ref.mean()), b[j], t[j], t1[j], t2[j],
            ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))), f"{(ds < 0).sum()}/{len(ds)}")
R = []
for k in (1000, 3000):
    for c in ["potast", "astpts", "secast", "passes", "drives", "touches", "top", "x3oe"]:
        R.append(test(c, base[:, None], f"{c}_{k}", e0))
for k in (100, 300): R.append(test("open3sh", base[:, None], f"open3sh_{k}", e0))
# swap checks: box term gets its own free coefficient (base minus it, plus it as a column)
for box, new in [("f:o_ast", "potast_1000"), ("f:o_3eff", "x3oe_1000")]:
    X0 = np.c_[base - B[box].values, B[box].values]; eS = sqerr(X0)
    R.append(test(f"swap: {box} free", X0, new, eS))
R = pd.DataFrame(R, columns=["test", "term", "dLOSO", "coef", "t", "t_15-19", "t_20-25", "paired_t", "seas_better"])
pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
R.to_csv("/home/claude/code/track2/results.csv", index=False)
q = x[have & (x.poss_off >= 1500)]
print(q[["potast_1000", "astpts_1000", "drives_1000", "touches_1000", "top_1000", "x3oe_1000"]].corr().round(2))
x.to_parquet("/tmp/track2_x.parquet"); pd.DataFrame({"season": seas, "margin": y, "base": base, "open3sh_100": B.open3sh_100.values}).to_parquet("/tmp/track2_games.parquet")

# --- post hoc (after seeing results): is open-3 share just a fix to the 3PT volume/accuracy weights? ---
print("\nPOST HOC open-3 share controls")
R2 = []
for ctl in (["f:o_3vol"], ["f:o_3vol", "f:o_3eff"], ["f:o_3vol", "f:o_3eff", "f:o_unast", "f:o_ast"], ["f:d_stl", "f:d_pf", "f:d_oppxq", "f:d_blk", "f:d_opprim", "f:d_dreb"]):
    X0 = np.c_[base - B[ctl].sum(axis=1).values, B[ctl].values]; eS = sqerr(X0)
    R2.append(test("ctl " + "+".join(c[2:] for c in ctl), X0, "open3sh_100", eS))
X0 = np.c_[base - B[F].sum(axis=1).values, B[F].values]; R2.append(test("ctl all 18 box free", X0, "open3sh_100", sqerr(X0)))
print(pd.DataFrame(R2, columns=R.columns).round(4).to_string(index=False))
B[["game"] + cols].to_parquet("/tmp/G_track2.parquet")
