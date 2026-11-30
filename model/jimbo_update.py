"""JIMBO in-season update (method M4 from code/inseason_bt.py, chosen 2026-09-19):
  1) box update: season-to-date features (features.py recipe) added to each player's decayed N-2..N window at
     weight 1.0 per possession; rating += SLOPE * (new_box - hist_box). No-history players: prior = 2000 poss.
  2) RAPM toward prior: ridge on season-to-date stint net ratings (luck-adjusted, garbage time dropped), player
     deltas shrunk to 0 with LAM 6000.
  3) team offsets: ridge on past-game residuals, lam_t 80 games.
Backtest (2014-25): game RMSE -0.10 @10 games, -0.25 @30, -0.38 @55 vs preseason-only."""
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import spsolve

OFF_FEATS = ["o_3eff", "o_3vol", "o_rimeff", "o_rimvol", "o_mideff", "o_midvol", "o_fteff", "o_ftvol", "o_unast",
             "o_ast", "o_tov", "o_oreb"]
DEF_FEATS = ["d_dreb", "d_blk", "d_opprim", "d_stl", "d_pf", "d_oppxq"]
TOT = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
       "rim_fgm", "rim_fga", "mid_fgm", "mid_fga", "astd_fgm"]


def box_of(df, Wo, Wd):
    return df[OFF_FEATS].to_numpy() @ Wo[OFF_FEATS].values + df[DEF_FEATS].to_numpy() @ Wd[DEF_FEATS].values


def partial_features(pg, st, shrink=True):
    """features.py recipe on season-to-date totals (pg: player-games, st: stints).
    shrink=False (display only, app season views): raw rates, no pull toward league average."""
    tot = pg.groupby("player")[TOT].sum()
    out = []
    for me, op in (("A", "B"), ("B", "A")):
        x = pd.DataFrame({
            "lineup": st[f"lineup{me}"].values,
            "poss_off": (st[f"fg2a{me}"] + st[f"fg3a{me}"] - st[f"oreb{me}"] + st[f"tov{me}"] + 0.44 * st[f"fta{me}"]).values,
            "poss_def": (st[f"fg2a{op}"] + st[f"fg3a{op}"] - st[f"oreb{op}"] + st[f"tov{op}"] + 0.44 * st[f"fta{op}"]).values,
            "opp_rim_a": st[f"za1{op}"].values, "opp_rim_m": st[f"rim_m{op}"].values,
            "opp_mid_a": (st[f"za2{op}"] + st[f"za3{op}"]).values, "opp_3_a": (st[f"za4{op}"] + st[f"za5{op}"] + st[f"za6{op}"]).values})
        x["player"] = x.pop("lineup").str.split("-")
        x = x.explode("player"); x = x[x.player != ""]; x["player"] = x.player.astype(np.int64)
        out.append(x.groupby("player").sum())
    oc = pd.concat(out).groupby(level=0).sum()
    f = tot.join(oc, how="inner"); f = f[(f.poss_off > 0) & (f.poss_def > 0)].copy()
    L = f[["fg3m", "fg3a", "rim_fgm", "rim_fga", "mid_fgm", "mid_fga", "ftm", "fta"]].sum()
    p3, prim, pmid, pft = L.fg3m / L.fg3a, L.rim_fgm / L.rim_fga, L.mid_fgm / L.mid_fga, L.ftm / L.fta
    sh = (lambda m, a, p, k: (m + k * p) / (a + k)) if shrink else (lambda m, a, p, k: (m / a.where(a > 0)).fillna(p))
    po, pd_ = f.poss_off / 100, f.poss_def / 100
    f["o_3vol"] = f.fg3a / po; f["o_3eff"] = f.o_3vol * 3 * (sh(f.fg3m, f.fg3a, p3, 250) - p3)
    f["o_rimvol"] = f.rim_fga / po; f["o_rimeff"] = f.o_rimvol * 2 * (sh(f.rim_fgm, f.rim_fga, prim, 100) - prim)
    f["o_midvol"] = f.mid_fga / po; f["o_mideff"] = f.o_midvol * 2 * (sh(f.mid_fgm, f.mid_fga, pmid, 150) - pmid)
    f["o_ftvol"] = f.fta / po; f["o_fteff"] = f.o_ftvol * (sh(f.ftm, f.fta, pft, 75) - pft)
    f["o_unast"] = (f.fgm - f.astd_fgm) / po; f["o_ast"] = f.ast / po; f["o_tov"] = f.tov / po; f["o_oreb"] = f.oreb / po
    f["d_dreb"] = f.dreb / pd_; f["d_blk"] = f.blk / pd_; f["d_stl"] = f.stl / pd_; f["d_pf"] = f.pf / pd_
    f["d_opprim"] = (f.opp_rim_a / pd_) * 2 * (sh(f.opp_rim_m, f.opp_rim_a, prim, 400) - prim)
    ofga = f.opp_rim_a + f.opp_mid_a + f.opp_3_a
    f["d_oppxq"] = (f.opp_rim_a * 2 * prim + f.opp_mid_a * 2 * pmid + f.opp_3_a * 3 * p3) / ofga * ofga / pd_
    for c in OFF_FEATS + DEF_FEATS:
        w = f.poss_off if c.startswith("o_") else f.poss_def
        f[c] = ((f[c] - (f[c] * w).sum() / w.sum()) * ((w / (w + 300)) if shrink else 1.0)).fillna(0.0)
    return f


def game_scores(pg, st, Wo, Wd, SL):
    """Box game score (display only, 2026-11-23): each player-game's box line through the model's feature weights, in
    POINTS added to the margin vs an average player in the same possessions. Count form of partial_features(shrink=False):
    every feature rate there is 100*X/poss, so a game's part is SL*W*(X_game - league_rate*poss_game/100), with the league
    rates and centring from the season to date. Summing a player's games gives exactly his season box rating (raw,
    offense per off. possession, defense per def. possession) times those possessions / 100.
    Returns DataFrame indexed (player, game) with columns o, d (points)."""
    keys = ["player", "game"]
    tot = pg.groupby(keys)[TOT].sum()
    out = []
    for me, op in (("A", "B"), ("B", "A")):
        x = pd.DataFrame({
            "game": st.game.values, "lineup": st[f"lineup{me}"].values,
            "poss_off": (st[f"fg2a{me}"] + st[f"fg3a{me}"] - st[f"oreb{me}"] + st[f"tov{me}"] + 0.44 * st[f"fta{me}"]).values,
            "poss_def": (st[f"fg2a{op}"] + st[f"fg3a{op}"] - st[f"oreb{op}"] + st[f"tov{op}"] + 0.44 * st[f"fta{op}"]).values,
            "opp_rim_a": st[f"za1{op}"].values, "opp_rim_m": st[f"rim_m{op}"].values,
            "opp_mid_a": (st[f"za2{op}"] + st[f"za3{op}"]).values, "opp_3_a": (st[f"za4{op}"] + st[f"za5{op}"] + st[f"za6{op}"]).values})
        x["player"] = x.pop("lineup").str.split("-")
        x = x.explode("player"); x = x[x.player != ""]; x["player"] = x.player.astype(np.int64)
        out.append(x.groupby(keys).sum())
    oc = pd.concat(out).groupby(level=[0, 1]).sum()
    g = tot.join(oc, how="inner")
    # same player set as partial_features: season possessions > 0 on both ends
    ps = g.groupby(level=0)[["poss_off", "poss_def"]].sum()
    g = g[g.index.get_level_values(0).isin(ps[(ps.poss_off > 0) & (ps.poss_def > 0)].index)].copy()
    L = g[["fg3m", "fg3a", "rim_fgm", "rim_fga", "mid_fgm", "mid_fga", "ftm", "fta"]].sum()
    p3, prim, pmid, pft = L.fg3m / L.fg3a, L.rim_fgm / L.rim_fga, L.mid_fgm / L.mid_fga, L.ftm / L.fta
    X = pd.DataFrame(index=g.index)
    X["o_3vol"] = g.fg3a; X["o_3eff"] = 3 * (g.fg3m - p3 * g.fg3a)
    X["o_rimvol"] = g.rim_fga; X["o_rimeff"] = 2 * (g.rim_fgm - prim * g.rim_fga)
    X["o_midvol"] = g.mid_fga; X["o_mideff"] = 2 * (g.mid_fgm - pmid * g.mid_fga)
    X["o_ftvol"] = g.fta; X["o_fteff"] = g.ftm - pft * g.fta
    X["o_unast"] = g.fgm - g.astd_fgm; X["o_ast"] = g.ast; X["o_tov"] = g.tov; X["o_oreb"] = g.oreb
    X["d_dreb"] = g.dreb; X["d_blk"] = g.blk; X["d_stl"] = g.stl; X["d_pf"] = g.pf
    X["d_opprim"] = 2 * (g.opp_rim_m - prim * g.opp_rim_a)
    X["d_oppxq"] = g.opp_rim_a * 2 * prim + g.opp_mid_a * 2 * pmid + g.opp_3_a * 3 * p3
    res = pd.DataFrame(index=g.index)
    for side, feats, W, poss in (("o", OFF_FEATS, Wo, g.poss_off), ("d", DEF_FEATS, Wd, g.poss_def)):
        v = 0.0
        for c in feats:
            m = X[c].sum() / poss.sum()                    # league possession-weighted mean rate / 100
            v = v + W[c] * (X[c] - m * poss)
        res[side] = SL * v
    return res


def stint_rows(st, home_team_of_game):
    m = st.margin_start.abs()
    st = st[~(((st.t_start >= 2160) & (m >= 20)) | ((st.t_start >= 2520) & (m >= 15)))]
    st = st[(st.lineupA.str.count("-") == 4) & (st.lineupB.str.count("-") == 4)]
    pa = st.fg2aA + st.fg3aA - st.orebA + st.tovA + 0.44 * st.ftaA
    pb = st.fg2aB + st.fg3aB - st.orebB + st.tovB + 0.44 * st.ftaB
    poss = ((pa + pb) / 2).to_numpy()
    net = (2 * st.fg2mA + 3 * st.x3A + st.xftA - 2 * st.fg2mB - 3 * st.x3B - st.xftB).to_numpy()
    k = poss > 0.5
    A = st.lineupA.str.split("-", expand=True).astype(np.int64).to_numpy()[k]
    B = st.lineupB.str.split("-", expand=True).astype(np.int64).to_numpy()[k]
    homeA = np.where(st.teamA.to_numpy() == st.game.map(home_team_of_game).to_numpy(), 1.0, -1.0)[k]
    return A, B, 100 * net[k] / poss[k], poss[k], homeA


def rapm_delta(A, B, y, w, homeA, prior, lam):
    players = np.unique(np.concatenate([A.ravel(), B.ravel()]))
    idx = pd.Index(players); n = len(y); P = len(players)
    rows = np.repeat(np.arange(n), 5)
    X = sp.csr_matrix((np.r_[np.ones(5 * n), -np.ones(5 * n)], (np.r_[rows, rows], np.r_[idx.get_indexer(A.ravel()), idx.get_indexer(B.ravel())])), shape=(n, P))
    r = y - X @ prior.reindex(players).to_numpy()
    X = sp.hstack([X, sp.csr_matrix(homeA[:, None])]).tocsr()
    Xw = X.multiply(w[:, None]).tocsr()
    beta = spsolve(sp.csc_matrix((X.T @ Xw) + sp.diags(np.r_[np.full(P, lam), 1e-6])), Xw.T @ r)
    return pd.Series(beta[:P], index=players), beta[P]


def team_offsets(past, lam_t):
    teams = pd.Index(np.unique(np.r_[past.home, past.away])); n = len(past)
    X = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)],
                       np.r_[teams.get_indexer(past.home), teams.get_indexer(past.away)])), shape=(n, len(teams)))
    return pd.Series(spsolve(sp.csc_matrix(X.T @ X + lam_t * sp.eye(len(teams))), X.T @ (past.margin - past.pred).to_numpy()), index=teams)


def update_ratings(prior, hist, pg, st, games, cfg):
    """prior: Series player -> preseason rating (post-slope). hist: DataFrame (index player) with OFF/DEF window
    sums and wo, wd (decayed possessions). pg/st/games: season to date (games: game, home, away, margin).
    Returns (ratings Series, detail DataFrame)."""
    SL, Wo, Wd = cfg["slope"], pd.Series(cfg["Wo"]), pd.Series(cfg["Wd"])
    r = prior.copy()
    det = pd.DataFrame(index=prior.index); det["prior"] = prior; det["box_delta"] = 0.0; det["rapm_delta"] = 0.0
    if len(games) < cfg.get("min_games", 15):
        return r, det
    fnow = partial_features(pg[pg["min"] > 0], st)
    ids = fnow.index
    missing = ids.difference(r.index)
    if len(missing):  # appeared but not in the state: newcomer value
        r = pd.concat([r, pd.Series(SL * cfg["unrated"], index=missing)])
        det = det.reindex(r.index); det.loc[missing, "prior"] = SL * cfg["unrated"]; det = det.fillna(0.0)
    H = hist.reindex(ids)
    woh, wdh = H.wo.fillna(0), H.wd.fillna(0)
    avg = pd.concat([H[OFF_FEATS].div(woh.replace(0, np.nan), axis=0), H[DEF_FEATS].div(wdh.replace(0, np.nan), axis=0)], axis=1).fillna(0)
    hist_box = pd.Series(box_of(avg, Wo, Wd), index=ids)
    nohist = woh < 1
    hist_box[nohist] = (r.reindex(ids) / SL)[nohist]
    woh = woh.where(~nohist, cfg["H0"]); wdh = wdh.where(~nohist, cfg["H0"])
    cur_box = pd.Series(box_of(fnow, Wo, Wd), index=ids)
    wc = cfg["dS"] * (fnow.poss_off + fnow.poss_def) / 2; wh = (woh + wdh) / 2
    bd = SL * ((hist_box * wh + cur_box * wc) / (wh + wc) - hist_box)
    r = r.add(bd, fill_value=0); det.loc[ids, "box_delta"] = bd
    # display only (2026-11-22): the same box change split into offense / defense (box_of is linear, so bdo + bdd = bd).
    # No-history players have no O/D history: their prior box is split evenly between the two sides.
    hO = pd.Series(avg[OFF_FEATS].to_numpy() @ Wo[OFF_FEATS].values, index=ids); hD = hist_box - hO
    hO[nohist] = hist_box[nohist] / 2; hD[nohist] = hist_box[nohist] / 2
    cO = pd.Series(fnow[OFF_FEATS].to_numpy() @ Wo[OFF_FEATS].values, index=ids); cD = cur_box - cO
    det["box_delta_o"] = 0.0; det["box_delta_d"] = 0.0
    det.loc[ids, "box_delta_o"] = SL * ((hO * wh + cO * wc) / (wh + wc) - hO)
    det.loc[ids, "box_delta_d"] = SL * ((hD * wh + cD * wc) / (wh + wc) - hD)
    A, B, y, w, hA = stint_rows(st, games.set_index("game").home_id)
    pr = r.reindex(np.unique(np.r_[A.ravel(), B.ravel()])).fillna(SL * cfg["unrated"])
    dl, _ = rapm_delta(A, B, y, w, hA, pr, cfg["lam"])
    r = r.add(dl, fill_value=0); det = det.reindex(r.index).fillna(0.0); det.loc[dl.index, "rapm_delta"] = dl
    det["poss"] = ((fnow.poss_off + fnow.poss_def) / 2).reindex(det.index).fillna(0)
    return r, det


def team_adjusted_pa(st, b, team_margin, lam, home_of_game=None):
    """Season points added with the team adjustment split by opponent-adjusted on/off (display only; 2026-11-29).
    b: Series player -> season box rating (per 100, centred). team_margin: Series team id -> actual total margin.
    home_of_game: Series game -> home team id (optional home-court term).
    One league-wide ridge over stints: y = 100 x (A margin - (box points of A's five - box points of B's five)) / poss,
    on +1 for A's players, -1 for B's players, unpenalised team intercepts (+A, -B) and home court, weight poss,
    lam = the in-season RAPM penalty. So beta = how much better a team's unexplained margin is with him on than with
    his teammates, controlling for who is on the floor for the other side. Credit = box + beta x his poss / 100;
    whatever is left of the team's leftover (actual - box sum) is shared by poss, so every roster still sums to its
    real margin. lam -> inf gives the old even split by possessions."""
    pa_ = st.fg2aA + st.fg3aA - st.orebA + st.tovA + 0.44 * st.ftaA
    pb_ = st.fg2aB + st.fg3aB - st.orebB + st.tovB + 0.44 * st.ftaB
    p = ((pa_ + pb_) / 2).to_numpy(float)
    LA = st.lineupA.str.split("-").apply(lambda L: [int(x) for x in L if x])
    LB = st.lineupB.str.split("-").apply(lambda L: [int(x) for x in L if x])
    bs = lambda L: sum(b.get(i, 0.0) for i in L)
    r = (st.ptsA - st.ptsB).to_numpy(float) - (LA.apply(bs) - LB.apply(bs)).to_numpy(float) * p / 100
    tA, tB = st.teamA.to_numpy(), st.teamB.to_numpy()
    # possessions per (player, team), both sides
    long = pd.concat([pd.DataFrame({"pl": LA, "team": tA, "p": p}), pd.DataFrame({"pl": LB, "team": tB, "p": p})]).explode("pl")
    long = long[long.pl.notna()]; long["pl"] = long.pl.astype(np.int64)
    pt = long.groupby(["pl", "team"]).p.sum()
    players = pd.Index(np.unique(long.pl)); teams = pd.Index(np.unique(np.r_[tA, tB])); P, T, n = len(players), len(teams), len(st)
    nA, nB = LA.str.len().to_numpy(), LB.str.len().to_numpy()
    rA, rB = np.repeat(np.arange(n), nA), np.repeat(np.arange(n), nB)
    cA = players.get_indexer(np.concatenate(LA.to_numpy()).astype(np.int64)); cB = players.get_indexer(np.concatenate(LB.to_numpy()).astype(np.int64))
    hm = np.zeros(n)
    if home_of_game is not None:
        hm = np.where(tA == st.game.map(home_of_game).to_numpy(), 1.0, -1.0)
    X = sp.csr_matrix((np.r_[np.ones(len(rA)), -np.ones(len(rB)), np.ones(n), -np.ones(n), hm],
                       (np.r_[rA, rB, np.arange(n), np.arange(n), np.arange(n)],
                        np.r_[cA, cB, P + teams.get_indexer(tA), P + teams.get_indexer(tB), np.full(n, P + T)])), shape=(n, P + T + 1))
    k = p > 0.5; w = np.where(k, p, 0.0); y = np.where(k, 100 * r / np.where(k, p, 1), 0.0)
    Xw = X.multiply(w[:, None]).tocsr()
    pen = np.r_[np.full(P, lam), np.full(T, 1e-6), 1e-6]
    pen[P] = 1.0   # team intercepts are only identified up to a constant: pin the first lightly
    beta = pd.Series(spsolve(sp.csc_matrix(X.T @ Xw + sp.diags(pen)), Xw.T @ y)[:P], index=players)
    out = {}
    for t in teams:
        ptt = pt.xs(t, level=1)
        bx = b.reindex(ptt.index).fillna(0.0) * ptt / 100
        cr = beta.reindex(ptt.index).fillna(0.0) * ptt / 100
        left = float(team_margin.get(t, 0.0)) - bx.sum() - cr.sum()
        for p_, v in (bx + cr + left * ptt / ptt.sum()).items(): out[p_] = out.get(p_, 0.0) + float(v)
    return out
