"""Check 2: joint shrinkage fit of all candidates (see PREREG.md). Needs /tmp/G_defl, G_track2, G_track3 parquet
(written by the last line of code/defl/defl_test.py, code/track2/track2_test.py, code/track3/track3_test.py)."""
import numpy as np, pandas as pd
D = "/home/claude/data"
B = pd.read_parquet(f"{D}/backtest_components.parquet").merge(pd.read_parquet(f"{D}/bt_split.parquet"), on=["game", "home_team", "away_team"])
F = [c for c in B.columns if c.startswith("f:")]
B["base"] = B[F].sum(axis=1) + B.unrated + .6 * B.res_o + .8 * B.res_d
T2 = ["potast_1000", "astpts_1000", "secast_1000", "passes_1000", "drives_1000", "touches_1000", "top_1000", "x3oe_1000", "open3sh_100"]
HU = ["defl_1000", "dns_1000", "scr_1000", "scrpts_1000", "olb_1000", "obox_1000", "mi_1500", "mid_1500", "mio_1500", "spdd_1500"]
G2 = pd.read_parquet("/tmp/G_track2.parquet")[["game"] + T2]
GH = pd.read_parquet("/tmp/G_defl.parquet")[["game", "defl_1000", "dns_1000"]].merge(
     pd.read_parquet("/tmp/G_track3.parquet")[["game", "hus", "scr_1000", "scrpts_1000", "olb_1000", "obox_1000", "mi_1500", "mid_1500", "mio_1500", "spdd_1500"]], on="game")
LAMS = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 1e4, 3e4, 1e5, 1e9]

def fit(Xu, Xp, y, lam):
    """OLS on [1, Xu] + ridge (lam per obs-scaled) on standardized Xp. Returns predictor."""
    mu, sd = Xp.mean(0), Xp.std(0); Z = (Xp - mu) / sd
    X = np.c_[np.ones(len(y)), Xu, Z]; P = np.zeros(X.shape[1]); P[1 + Xu.shape[1]:] = lam
    b = np.linalg.solve(X.T @ X + np.diag(P), X.T @ y)
    return lambda Xu2, Xp2: np.c_[np.ones(len(Xu2)), Xu2, (Xp2 - mu) / sd] @ b, b[1 + Xu.shape[1]:] / sd

def run(label, df, unpen, cand):
    y = df.margin.values; seas = df.season.values; Xu = df[unpen].values; Xp = df[cand].values
    e0 = np.empty(len(y)); e1 = np.empty(len(y)); picked = []
    for s in np.unique(seas):
        tr, te = seas != s, seas == s
        X0 = np.c_[np.ones(tr.sum()), Xu[tr]]; b0 = np.linalg.lstsq(X0, y[tr], rcond=None)[0]
        e0[te] = (y[te] - np.c_[np.ones(te.sum()), Xu[te]] @ b0) ** 2
        # inner LOSO for lambda
        st = seas[tr]; best = None
        for lam in LAMS:
            se = 0.0
            for s2 in np.unique(st):
                a, v = st != s2, st == s2
                pr, _ = fit(Xu[tr][a], Xp[tr][a], y[tr][a], lam); se += ((y[tr][v] - pr(Xu[tr][v], Xp[tr][v])) ** 2).sum()
            if best is None or se < best[0]: best = (se, lam)
        pr, _ = fit(Xu[tr], Xp[tr], y[tr], best[1]); e1[te] = (y[te] - pr(Xu[te], Xp[te])) ** 2; picked.append(best[1])
    ds = np.array([(e1 - e0)[seas == s].mean() for s in np.unique(seas)])
    t = ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds)))
    print(f"\n{label}: games {len(y)}, seasons {seas.min()}-{seas.max()}")
    print(f"  comparison LOSO {np.sqrt(e0.mean()):.4f}  bundle LOSO {np.sqrt(e1.mean()):.4f}  diff {np.sqrt(e1.mean()) - np.sqrt(e0.mean()):+.4f}"
          f"  paired t {t:+.2f}  better in {(ds < 0).sum()}/{len(ds)} seasons  penalty picked per fold {[int(l) if l < 1e9 else 'inf' for l in picked]}")
    lam = pd.Series(picked).median(); _, w = fit(Xu, Xp, y, lam)
    sd = df[cand].std().values
    print(f"  full-data fit at median penalty {lam:g}: effect of +1 sd (game margin pts):")
    print("  " + ", ".join(f"{c.rsplit('_', 1)[0]} {v:+.3f}" for c, v in sorted(zip(cand, w * sd), key=lambda z: -abs(z[1]))))

full = B.merge(G2, on="game").dropna(subset=T2)
run("FULL ERA: tracking candidates on top of base", full, ["base"], T2)
hz = B.merge(G2, on="game").merge(GH, on="game").dropna(subset=T2 + HU + ["hus"])
run("HUSTLE ERA: all 19 candidates on top of base + today's hustle term", hz, ["base", "hus"], T2 + HU)
