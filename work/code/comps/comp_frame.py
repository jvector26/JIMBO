"""Player-season frame for the comps test. Same construction as code/age_check.py (window rating = decayed 3-season box
+ 0.6 window lineup, x slope; 'act' = next season box + 0.6 single-season lineup), plus comp features.
Writes data/comps_frame.parquet (all player-seasons with min>=500 in N; act/min_next NaN if no next season)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/code")
from features import COMPONENTS
D = "/home/claude/data"
F = [f for fs in COMPONENTS.values() for f in fs]; OFF = [f for f in F if f.startswith("o_")]
W = json.load(open(f"{D}/weights_prod.json")); Wa = {**W["Wo"], **W["Wd"]}
SLOPE = float(pd.read_csv(f"{D}/calib.csv", index_col=0)["0"]["slope"])
fe = pd.read_parquet(f"{D}/features.parquet"); fe = fe[fe["min"] > 0].copy()
for x in F:
    wt = fe.poss_off if x in OFF else fe.poss_def
    fe[x] = fe[x] * 0.5 * Wa[x]
    fe[x] -= (fe[x] * wt).groupby(fe.season).transform("sum") / wt.groupby(fe.season).transform("sum")
G = {g: fs for g, fs in COMPONENTS.items()}
for g, fs in G.items(): fe["g_" + g] = fe[fs].sum(axis=1)
fe["box_o"] = fe[OFF].sum(axis=1); fe["box_d"] = fe[[f for f in F if f not in OFF]].sum(axis=1); fe["box"] = fe.box_o + fe.box_d
LH = pd.read_parquet(f"{D}/lineup_hist.parquet"); LH["lw"] = LH.win_o + LH.win_d; LH["l1"] = LH.one_o + LH.one_d
fe = fe.merge(LH[["season", "player", "lw", "l1"]], on=["season", "player"], how="left")
ps = pd.read_parquet(f"{D}/player_seasons.parquet")[["season", "player", "height_in", "weight_lb", "usg_pct", "fg3a_rate", "mpg", "gp"]]
fe = fe.merge(ps, on=["season", "player"], how="left")
gcols = ["g_" + g for g in G]
rows = []
for N in range(1996, 2026):
    cur = fe[fe.season == N].set_index("player")
    acc = {c: 0 for c in ["bo", "bd", "wo", "wd"] + gcols}
    for lag, dec in ((0, 1.0), (1, 0.6), (2, 0.3)):
        p = fe[fe.season == N - lag].set_index("player").reindex(cur.index)
        po, pd_ = (p.poss_off * dec).fillna(0), (p.poss_def * dec).fillna(0)
        acc["bo"] += (p.box_o.fillna(0) * po); acc["bd"] += (p.box_d.fillna(0) * pd_)
        acc["wo"] += po; acc["wd"] += pd_
        for g in G:
            w_ = po if G[g][0].startswith("o_") else pd_
            acc["g_" + g] += p["g_" + g].fillna(0) * w_
    out = pd.DataFrame(index=cur.index)
    out["season"] = N; out["name"] = cur.name; out["age_next"] = cur.age + 1; out["min_win"] = cur["min"]
    out["win_box_o"] = acc["bo"] / np.maximum(acc["wo"], 1); out["win_box_d"] = acc["bd"] / np.maximum(acc["wd"], 1)
    for g in G:
        out["w_" + g] = acc["g_" + g] / np.maximum(acc["wo"] if G[g][0].startswith("o_") else acc["wd"], 1)
    out["lw"] = cur.lw.fillna(0)
    out["win"] = SLOPE * (out.win_box_o + out.win_box_d + 0.6 * out.lw)
    prev = fe[fe.season == N - 1].set_index("player").reindex(cur.index)
    out["trend"] = cur.box - prev.box            # last-season change in box (NaN if no N-1)
    out["min_prev"] = prev["min"].fillna(0)
    out["nseasons"] = sum(fe[fe.season == N - l].set_index("player")["min"].reindex(cur.index).notna().astype(int) for l in (0, 1, 2))
    for c in ["height_in", "weight_lb", "usg_pct", "fg3a_rate", "mpg", "gp"]: out[c] = cur[c]
    nxt = fe[fe.season == N + 1].set_index("player").reindex(cur.index)
    out["act"] = nxt.box + 0.6 * nxt.l1.fillna(0); out["min_next"] = nxt["min"]
    rows.append(out.reset_index())
A = pd.concat(rows, ignore_index=True)
A = A[A.min_win >= 500].copy()
A.to_parquet(f"{D}/comps_frame.parquet")
# measured single-season rating (same as act) for every player-season, for multi-year comp trajectories
fe.assign(meas=fe.box + 0.6 * fe.l1.fillna(0))[["season", "player", "min", "meas"]].to_parquet(f"{D}/comps_meas.parquet")
print(A.shape, A.act.notna().sum(), "slope", SLOPE)
print(A[["height_in", "usg_pct", "trend"]].isna().mean())
