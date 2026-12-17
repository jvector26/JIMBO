"""Preseason team backtest for the open-3 share term (step 3 of the bar). Writes data/o3_pre_P_{S} / o3_pre_T_{S};
score with: python3 code/age_eval.py o3_ . Coefficient per season fit on game-backtest seasons != S (no look-ahead into S)."""
import shutil, numpy as np, pandas as pd
D = "/home/claude/data"
x = pd.read_parquet("/tmp/track2_x.parquet")   # from track2_test.py
G = pd.read_parquet("/tmp/track2_games.parquet")  # y, base, open3sh_100, season per game
def coef(excl):
    m = G.season.values != excl; X = np.c_[np.ones(m.sum()), G.base.values[m], G.open3sh_100.values[m]]
    return np.linalg.lstsq(X, G.margin.values[m], rcond=None)[0][2]
for S in range(2014, 2026):
    N = S - 1; w = x[x.season.between(N - 2, N)].copy(); w["wt0"] = w.poss_off * w.season.map({N - 2: .1, N - 1: .4, N: 1.})
    ok = w.open3sh_100.notna(); ww = w.wt0.where(ok, 0)
    v = (w.open3sh_100.fillna(0) * ww).groupby(w.player).sum() / ww.groupby(w.player).sum().replace(0, np.nan)
    P = pd.read_parquet(f"{D}/pre_P_{S}.parquet"); c = coef(S)
    add = P.player.map(v).fillna(0) * c * np.where(P.kind == "vet", 1, 0)
    P["rating"] = P.rating + add; P.to_parquet(f"{D}/o3_pre_P_{S}.parquet")
    shutil.copy(f"{D}/pre_T_{S}.parquet", f"{D}/o3_pre_T_{S}.parquet")
    print(S, f"coef {c:.4f}", f"add sd {add[P.kind=='vet'].std():.2f} range {add.min():+.2f}..{add.max():+.2f}", P.kind.value_counts().to_dict())
