"""Rim deterrence / shots defended (session 67). See PREREG.md. Usage: python3 code/rimdet/rimdet_test.py /path/to/site_Data"""
import sys, numpy as np, pandas as pd
SD = sys.argv[1]; D = "/home/claude/data"
f = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "poss_def"]]
r = pd.read_csv(f"{SD}/rimfreq.csv").dropna(subset=["PLAYER_ID", "On", "Off"])
r["n"] = r.MinutesOn * r.MinutesOff / (r.MinutesOn + r.MinutesOff); r["dn"] = (r.On - r.Off) * r.n
r = r.groupby(["Year", "PLAYER_ID"])[["dn", "n"]].sum().reset_index()
r = pd.DataFrame({"season": r.Year - 1, "player": r.PLAYER_ID.astype(int), "d": r.dn / r.n.replace(0, np.nan), "n": r.n})
import re, unicodedata
def norm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n); return re.sub(r"[^a-z]", "", n)
ps = pd.read_parquet(f"{D}/player_seasons.parquet")[["season", "player", "name"]]; ps["key"] = ps.name.map(norm)
def dt(file, cname):
    t = pd.read_csv(f"{SD}/{file}")
    ids = ps.drop_duplicates(["season", "key"]).set_index(["season", "key"]).player   # root rimdfg.csv has no IDs before 2024-25
    miss = t.PLAYER_ID.isna()
    if miss.any():
        keys = list(zip(t.year[miss] - 1, t.PLAYER[miss].map(norm)))
        t.loc[miss, "PLAYER_ID"] = [ids.get(k, np.nan) for k in keys]
    print(f"{file}: {miss.sum()} rows without ID, {t.PLAYER_ID.isna().sum()} still unmatched after name match")
    t = t.dropna(subset=["PLAYER_ID"])
    t = t.groupby(["year", "PLAYER_ID"]).DFGA.sum().reset_index()
    return pd.DataFrame({"season": t.year - 1, "player": t.PLAYER_ID.astype(int), cname: t.DFGA})
x = f[f.season >= 2013].merge(r, on=["season", "player"], how="left").merge(dt("dfg.csv", "dfga"), on=["season", "player"], how="left") \
     .merge(dt("rimdfg.csv", "rdfga"), on=["season", "player"], how="left")
hv = x.season.between(2013, 2025); hr = x.season.between(2013, 2024)
cols = []
for k in (300, 1000):
    x[f"det_{k}"] = (-(x.d.fillna(0)) * 100 * x.n.fillna(0) / (x.n.fillna(0) + k)).where(hv); cols.append(f"det_{k}")
for c, have in [("dfga", hv), ("rdfga", hr)]:
    x[c] = x[c].fillna(0); lg = x[have].groupby("season")[c].sum() / x[have].groupby("season").poss_def.sum()
    for k in (1000, 3000):
        x[f"{c}_{k}"] = ((x[c] - x.season.map(lg) * x.poss_def) / (x.poss_def + k) * 100).where(have); cols.append(f"{c}_{k}")
gm = pd.read_parquet(f"{D}/games_all.parquet"); GM = pd.read_parquet(f"{D}/game_minutes.parquet"); out = []
for N in range(2014, 2025):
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
B = B.merge(pd.concat(out), on="game").dropna(subset=cols)
F = [c for c in B.columns if c.startswith("f:")]
B["base"] = B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d
def run(label, df, X0cols, terms, h1):
    y = df.margin.values; seas = df.season.values; A1 = seas <= h1
    def sqerr(X):
        X = np.c_[np.ones(len(y)), X]; e = np.empty(len(y))
        for s in np.unique(seas):
            tr, te = seas != s, seas == s; b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e[te] = (y[te] - X[te] @ b) ** 2
        return e
    def co(X, m):
        X = np.c_[np.ones(len(y)), X][m]; yy = y[m]; ss = seas[m]; b = np.linalg.lstsq(X, yy, rcond=None)[0]; rr = yy - X @ b
        Xi = np.linalg.inv(X.T @ X); meat = sum(np.outer(X[ss == s].T @ rr[ss == s], X[ss == s].T @ rr[ss == s]) for s in np.unique(ss))
        return b, b / np.sqrt(np.diag(Xi @ meat @ Xi))
    X0 = df[X0cols].values; e0 = sqerr(X0); R = []
    print(f"\n{label}: games {len(y)}, seasons {seas.min()}-{seas.max()}, comparison LOSO {np.sqrt(e0.mean()):.4f}")
    for c in terms:
        X1 = np.c_[X0, df[c].values]; e1 = sqerr(X1); j = X1.shape[1]
        b, t = co(X1, np.ones(len(y), bool)); _, t1 = co(X1, A1); _, t2 = co(X1, ~A1)
        ds = np.array([(e1 - e0)[seas == s].mean() for s in np.unique(seas)])
        R.append((c, np.sqrt(e1.mean()) - np.sqrt(e0.mean()), b[j], t[j], t1[j], t2[j], ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))), f"{(ds < 0).sum()}/{len(ds)}"))
    R = pd.DataFrame(R, columns=["term", "dLOSO", "coef", "t", f"t_to{h1}", "t_later", "paired_t", "seas_better"])
    pd.set_option("display.width", 200); print(R.round(4).to_string(index=False)); return R
R = run("FULL ERA on top of base", B, ["base"], cols, 2019); R.to_csv("/home/claude/code/rimdet/results.csv", index=False)
run("FULL ERA: deterrence on top of base + rim DFGA", B, ["base", "rdfga_1000"], ["det_300", "det_1000"], 2019)
G = pd.read_parquet("/tmp/G_track3.parquet")[["game", "hus"]]
run("HUSTLE ERA: on top of base + today's hustle", B.merge(G, on="game"), ["base", "hus"], ["det_300", "det_1000"], 2021)
fe = pd.read_parquet(f"{D}/features.parquet")[["season", "player", "d_blk", "d_opprim", "d_oppxq", "poss_def"]]
q = x[hv & (x.poss_def >= 1500)].merge(fe.drop(columns="poss_def"), on=["season", "player"])
print(q[["det_300", "dfga_1000", "rdfga_1000", "d_blk", "d_opprim", "d_oppxq"]].corr().round(2).to_string())
nx = x[["season", "player", "det_300"]].assign(season=x.season - 1)
p = x[hv & (x.n > 300)].merge(nx, on=["season", "player"], suffixes=("", "_n")).dropna()
print(f"year-to-year corr det_300: {p.det_300.corr(p.det_300_n):.2f} (n {len(p)})")
x.to_parquet("/tmp/rimdet_x.parquet")
pd.DataFrame({"season": B.season.values, "margin": B.margin.values, "base": B.base.values, "det_300": B.det_300.values}).to_parquet("/tmp/rimdet_games.parquet")
