"""Write preseason-backtest variants (BT_TAG prefixes) that swap each vet's age bin for a comps/regression delta.
rating_new = rating_prod - SLOPE*ag_bin + SLOPE*(variant term). Frame deltas are already in x-slope units, so divide by SLOPE
inside. Vets without a frame row (min<500 in N) keep the production bin. Minutes, rookies, newcomers unchanged."""
import numpy as np, pandas as pd
from scipy.stats import norm
D = "/home/claude/data"
R = pd.read_parquet(f"{D}/comps_results_K50.parquet")
SLOPE = float(pd.read_csv(f"{D}/calib.csv", index_col=0)["0"]["slope"])
aging = pd.read_csv(f"{D}/aging.csv").set_index("bin").adj
ps = pd.read_parquet(f"{D}/player_seasons.parquet")
BINS = [0, 21.99, 23.99, 25.99, 27.99, 29.99, 31.99, 33.99, 35.99, 99]; LAB = list(aging.index)
R["ag"] = R.bin.map(aging).astype(float) * SLOPE   # production bin in rating units (frame 'win' includes slope)
VAR = {  # term replacing SLOPE*ag (in rating units)
    "cmpMR_": R.m2 - R.win,                 # age refit + mean reversion
    "cmpC_": R.m3 - R.win,                  # comps alone
    "cmpBC_": R.ag + (R.m4 - R.m2),         # production bins + comps type-residual only
    "cmpR_": R.m5 - R.win,                  # ridge on profile
    "cmpBC2_": R.ag + 0.5 * (R.m4 - R.m2),  # half weight
}
for tag, term in VAR.items():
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
    print(tag, "share of vet minutes replaced (2025):", round(float((P.min_proj * use).sum() / P.min_proj[P.kind == "vet"].sum()), 3))
