"""K x shrink grid, team level (2026-12-07). Variant of comp_apply.py cmpBC_ (production bins + (m4 - m2)) for one
results file from comp_test.py K SHR. argv: results_file tag. Then: python3 code/comps/age_eval_dump.py tag (writes /tmp/ae_tag.parquet)."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
D = "/home/claude/data"; RF, tag = sys.argv[1], sys.argv[2]
R = pd.read_parquet(f"{D}/{RF}")
SLOPE = float(pd.read_csv(f"{D}/calib.csv", index_col=0)["0"]["slope"])
aging = pd.read_csv(f"{D}/aging.csv").set_index("bin").adj
ps = pd.read_parquet(f"{D}/player_seasons.parquet")
BINS = [0, 21.99, 23.99, 25.99, 27.99, 29.99, 31.99, 33.99, 35.99, 99]; LAB = list(aging.index)
R["ag"] = R.bin.map(aging).astype(float) * SLOPE
term = R.ag + (R.m4 - R.m2)
tm = pd.Series(term.to_numpy(), index=pd.MultiIndex.from_arrays([R.season + 1, R.player]))
for S in range(2014, 2026):
    P = pd.read_parquet(f"{D}/pre_P_{S}.parquet"); T = pd.read_parquet(f"{D}/pre_T_{S}.parquet").set_index("team")
    last = ps[ps.season < S].sort_values("season").groupby("player").last()
    age = P.player.map(last.age) + (S - P.player.map(last.season))
    ag = pd.cut(age, BINS, labels=LAB).map(aging).astype(float).fillna(0) * SLOPE
    new = pd.Series([tm.get((S, p), np.nan) for p in P.player], index=P.index)
    use = (P.kind == "vet") & new.notna()
    P.loc[use, "rating"] = P.rating[use] - ag[use] + new[use]
    pace = (T.margin / T.net).mean() * 100
    net = (P.rating * P.min_proj / 3936).groupby(P.team).sum(); net -= net.mean()
    T["net"] = net; T["margin"] = net * pace / 100; T["model_wpct"] = norm.cdf(T.margin / 12.8)
    P.to_parquet(f"{D}/{tag}pre_P_{S}.parquet", index=False); T.reset_index().to_parquet(f"{D}/{tag}pre_T_{S}.parquet", index=False)
