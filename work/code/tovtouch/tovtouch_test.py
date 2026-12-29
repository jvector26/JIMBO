"""Turnovers vs touches (session 72). See PREREG.md. Usage: python3 code/tovtouch/tovtouch_test.py /path/to/site_Data"""
import sys, json, numpy as np, pandas as pd
SD = sys.argv[1]; D = "/home/claude/data"
W = json.load(open(f"{D}/weights_bt.json"))["Wo"]["o_tov"]
f = pd.read_parquet(f"{D}/features.parquet"); f = f[f.season >= 2013]
T = []
for Y in range(2014, 2027):
    t = pd.read_csv(f"{SD}/{Y}/player_tracking/touches.csv").groupby("PLAYER_ID").TOUCHES.sum()
    T.append(pd.DataFrame({"season": Y - 1, "player": t.index, "touches": t.values}))
x = f.merge(pd.concat(T), on=["season", "player"], how="left")
print("season-rows with 500+ poss and no touches:", int((x.touches.isna() & (x.poss_off > 500)).sum()))
x["touches"] = x.touches.fillna(0)
lg = x.groupby("season")[["touches", "poss_off"]].sum()
x["touch"] = (x.touches / x.poss_off * 100 - x.season.map(lg.touches / lg.poss_off * 100)) * x.poss_off / (x.poss_off + 300)
x["usg"] = x.o_3vol + x.o_rimvol + x.o_midvol + .44 * x.o_ftvol + x.o_tov
gm = pd.read_parquet(f"{D}/games_all.parquet"); GM = pd.read_parquet(f"{D}/game_minutes.parquet")
C0 = ["o_tov", "touch", "usg", "o_ast"]; out = []; last = None
for N in range(2014, 2025):
    w = x[x.season.between(N - 2, N)].copy(); w["w"] = w.poss_off * w.season.map({N - 2: .1, N - 1: .4, N: 1.})
    den = w.groupby("player").w.sum()
    V = pd.DataFrame({c: (w[c] * w.w).groupby(w.player).sum() / den for c in C0})
    pw = w.groupby("player").poss_off.sum(); reg = pw.reindex(V.index) >= 1500
    def split(cols):
        X = np.c_[np.ones(reg.sum()), V.loc[reg, cols].values]; b = np.linalg.lstsq(X, V.o_tov[reg].values, rcond=None)[0]
        fit = X @ b; r2 = 1 - ((V.o_tov[reg] - fit) ** 2).sum() / ((V.o_tov[reg] - V.o_tov[reg].mean()) ** 2).sum()
        return V[cols].values @ b[1:], b, r2
    et, b1, r1 = split(["touch"]); ea, b2, r2 = split(["touch", "o_ast"]); eu, b3, r3 = split(["usg"])
    q = V.touch < V.touch[reg].quantile(.30)
    A = pd.DataFrame({"tov": W * V.o_tov, "exp_touch": W * et, "exp_touch_ast": W * ea, "exp_usg": W * eu,
                      "tov_low": W * V.o_tov * q, "low": q.astype(float)}, index=V.index)
    # S2 turnovers per touch: absolute rates = un-shrunk centred rate + league level (2.7 TOV per 100 per player, approximate; features only keep centred rates)
    w["tovn"] = (w.o_tov * (w.poss_off + 300) / w.poss_off + 2.7) * w.poss_off / 100
    dec = w.season.map({N - 2: .1, N - 1: .4, N: 1.}); tn = (w.tovn * dec).groupby(w.player).sum(); tc = (w.touches * dec).groupby(w.player).sum()
    r_ = tn.sum() / tc.sum(); A["tov_per_touch"] = -((tn + 500 * r_) / (tc + 500) - r_).reindex(A.index) * 100
    last = (N + 1, b1[1], r1, r2, r3, np.corrcoef(V.touch[reg], V.o_tov[reg])[0, 1]); print("window for %d: slope tov/touch %.4f, R2 touches %.2f, touches+ast %.2f, usage %.2f" % last[:5])
    pg = GM[GM.season == N + 1]; g = gm[gm.season == N + 1][["game", "home_team", "away_team"]]
    t = A.reindex(pg.player).fillna(0).mul(pg["min"].values / 48, axis=0)
    t.index = pd.MultiIndex.from_arrays([pg.game, pg.team]); t = t.groupby(level=[0, 1]).sum()
    hk = pd.MultiIndex.from_arrays([g.game, g.home_team]); ak = pd.MultiIndex.from_arrays([g.game, g.away_team])
    dd = pd.DataFrame(t.reindex(hk).to_numpy() - t.reindex(ak).to_numpy(), columns=A.columns); dd["game"] = g.game.values; out.append(dd)
A = pd.concat(out); G = list(A.columns.drop("game"))
B = pd.read_parquet(f"{D}/backtest_components.parquet").merge(pd.read_parquet(f"{D}/bt_split.parquet"), on=["game", "home_team", "away_team"])
n0 = len(B); B = B.merge(A, on="game").dropna(subset=G)
F = [c for c in B.columns if c.startswith("f:")]
k = (B.tov * B["f:o_tov"]).sum() / (B.tov ** 2).sum(); print(f"rebuild check: corr with stored f:o_tov {np.corrcoef(B.tov, B['f:o_tov'])[0,1]:.5f}, scale {k:.4f}")
B[[c for c in G if c not in ('low', 'tov_per_touch')]] *= k
base = (B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d).to_numpy(); y = B.margin.values; seas = B.season.values; A1 = seas <= 2019; ALL = A1 | True
print(f"games {len(y)} of {n0}")
def sq(X):
    X = np.c_[np.ones(len(y)), X]; e = np.empty(len(y))
    for s in np.unique(seas):
        tr = seas != s; b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e[~tr] = (y[~tr] - X[~tr] @ b) ** 2
    return e
def co(X, m):
    X = np.c_[np.ones(len(y)), X][m]; yy = y[m]; ss = seas[m]; b = np.linalg.lstsq(X, yy, rcond=None)[0]; r = yy - X @ b
    Xi = np.linalg.inv(X.T @ X); M = sum(np.outer(X[ss == s].T @ r[ss == s], X[ss == s].T @ r[ss == s]) for s in np.unique(ss))
    return b, np.sqrt(np.diag(Xi @ M @ Xi))
def pair(e1, e0):
    d = np.array([(e1 - e0)[seas == s].mean() for s in np.unique(seas)]); return d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), int((d < 0).sum())
e0 = sq(base[:, None]); R0 = np.sqrt(e0.mean()); print(f"base LOSO {R0:.4f}"); rows = []
def add(lab, X0, c, eref):
    X = np.c_[X0, B[c].values]; e = sq(X); j = X.shape[1]; b, s = co(X, ALL); b1, s1 = co(X, A1); b2, s2 = co(X, ~A1); pt, nb = pair(e, eref)
    rows.append((lab, np.sqrt(e.mean()) - np.sqrt(eref.mean()), b[j] / b[1], s[j] / b[1], b[j] / s[j], b1[j] / s1[j], b2[j] / s2[j], pt, nb))
add("MAIN expected from touches", base[:, None], "exp_touch", e0)
add("S4 expected from touches+assists", base[:, None], "exp_touch_ast", e0)
add("S5 expected from usage", base[:, None], "exp_usg", e0)
add("S3 low-touch x ball security", np.c_[base, B.low.values], "tov_low", sq(np.c_[base, B.low.values]))
X1 = np.c_[base - B["f:o_tov"].values, B["f:o_tov"].values]; X2 = np.c_[base - B["f:o_tov"].values, B.tov_per_touch.values]; ea_, eb_ = sq(X1), sq(X2); pt, nb = pair(eb_, ea_)
b_, s_ = co(X2, ALL); print(f"S2 turnovers per touch instead of turnovers per 100 (both free): dLOSO {np.sqrt(eb_.mean())-np.sqrt(ea_.mean()):+.4f}, paired t {pt:+.1f}, better in {nb}/11 (own t {b_[2]/s_[2]:.1f})")
print(pd.DataFrame(rows, columns=["test", "dLOSO", "rel", "se", "t", "t_15-19", "t_20-25", "paired_t", "seas_better/11"]).round(4).to_string(index=False))
for lab, c in [("touches", "exp_touch"), ("touches+ast", "exp_touch_ast"), ("usage", "exp_usg")]:
    e = sq((base - B[c].values)[:, None]); pt, nb = pair(e, e0); print(f"S1 full swap, forgive all turnovers expected from {lab}: dLOSO {np.sqrt(e.mean())-R0:+.4f}, paired t {pt:+.1f}, better in {nb}/11")
e = sq((base - B["f:o_tov"].values)[:, None]); print(f"(for scale: drop ball security completely: {np.sqrt(e.mean())-R0:+.4f})")
