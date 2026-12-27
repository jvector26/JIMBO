"""JIMBO nightly update: parse season-to-date games -> update ratings (M4) -> rest-of-season minutes (injuries,
usage, user overrides) -> team strengths -> simulate the rest of the season on the real schedule -> site/data JSON.

  python pipeline/nightly.py --season 2026 [--asof 2026-11-15] [--sims 10000]
Replay/testing: --state state/2025_replay --parsed DIR --schedule-from-parsed (uses DIR/games_{S}.parquet as schedule)
"""
import argparse, datetime as dt, glob, json, os, re, sys, unicodedata, numpy as np, pandas as pd
from scipy.stats import norm
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model")); sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import jimbo_update as U, jimbo_sim as SIM

ap = argparse.ArgumentParser()
ap.add_argument("--season", type=int, default=2026); ap.add_argument("--asof")
ap.add_argument("--state"); ap.add_argument("--parsed"); ap.add_argument("--schedule-from-parsed", action="store_true")
ap.add_argument("--sims", type=int, default=10000); ap.add_argument("--out", default=os.path.join(ROOT, "site", "data"))
ap.add_argument("--no-history", action="store_true")
a = ap.parse_args()
S = a.season
st_dir = a.state or os.path.join(ROOT, "state", str(S))
cfg = json.load(open(os.path.join(st_dir, "config.json")))
PL = pd.read_parquet(os.path.join(st_dir, "players.parquet"))
H = pd.read_parquet(os.path.join(st_dir, "hist_box.parquet"))
TP = pd.read_csv(os.path.join(st_dir, "teams_pre.csv"), index_col=0)
live = os.path.join(ROOT, "live", str(S))
et_now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours=4)
asof = a.asof or et_now.strftime("%Y-%m-%d")        # games dated before asof are complete
asof_i = int(asof.replace("-", ""))
SIG, HCA, SL = cfg["sig"], cfg["hca"], cfg["slope"]
HCA = SIM.HCA if SIM.B2B["beta"] else HCA   # back-to-backs (session 37): re-centred home court from model/b2b.json

def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s); return re.sub(r"[^a-z]", "", s)

# ------------------------------------------------------------------ schedule + results
if a.schedule_from_parsed:
    g = pd.read_parquet(os.path.join(a.parsed, f"games_{S}.parquet"))
    sched = pd.DataFrame({"game": g.game, "date": g.date.astype(int), "home": g.htm, "away": g.vtm,
                          "home_pts": g.home_pts, "away_pts": g.away_pts, "status": 3})   # parsed games are all final
else:
    s0 = pd.read_csv(os.path.join(live, "schedule.csv"), dtype={"gameId": str})
    s0 = s0[s0.kind == "reg"]
    sched = pd.DataFrame({"game": s0.game, "date": s0.date_et.str.replace("-", "").astype(int), "home": s0.home,
                          "away": s0.away, "home_pts": s0.home_pts, "away_pts": s0.away_pts, "time_utc": s0.time_utc,
                          "status": s0.status})
done = (sched.date < asof_i) & (sched.status == 3)   # final only: a late game still live after midnight ET (status 2, 0-0) is not a result
B2B_H, B2B_A = SIM.b2b_flags(sched)          # session 37: 1 = team also played the day before
def b2b_adj(g_):  # home-side margin change for one game id
    return -SIM.B2B["beta"] * (B2B_H.get(g_, 0) - B2B_A.get(g_, 0))
# parsed season-to-date play-by-play
pg = st = games = None
parsed = a.parsed or os.path.join(ROOT, "state", "season_parse")
if not a.parsed and os.path.isdir(os.path.join(live, "pbp")) and len(os.listdir(os.path.join(live, "pbp"))):
    import parse_live
    parse_live.parse(S, parsed)
if os.path.exists(os.path.join(parsed, f"games_{S}.parquet")):
    gm = pd.read_parquet(os.path.join(parsed, f"games_{S}.parquet"))
    gm = gm[gm.date < asof_i]
    pg = pd.read_parquet(os.path.join(parsed, f"player_games_{S}.parquet")); pg = pg[pg.game.isin(gm.game)]
    st = pd.read_parquet(os.path.join(parsed, f"stints_{S}.parquet")); st = st[st.game.isin(gm.game)]
    games = pd.DataFrame({"game": gm.game, "date": gm.date, "home": gm.htm, "away": gm.vtm, "home_id": gm.home_team,
                          "margin": gm.home_pts - gm.away_pts})
    abbr_of = pd.concat([gm.set_index("home_team").htm, gm.set_index("away_team").vtm]).groupby(level=0).first()
n_done = int(done.sum()); n_parsed = 0 if games is None else len(games)
print(f"asof {asof}: {n_done} games final in schedule, {n_parsed} parsed")
# results from the schedule (authoritative for W/L; parsed games carry the same scores)
res = sched[done & sched.home_pts.notna()]
wins = pd.Series(0, index=SIM.TEAMS); losses = pd.Series(0, index=SIM.TEAMS)
for h_, a_, hp, ap_ in zip(res.home, res.away, res.home_pts, res.away_pts):
    if hp > ap_: wins[h_] += 1; losses[a_] += 1
    else: wins[a_] += 1; losses[h_] += 1
played = wins + losses
rem = sched[~done & sched.home.isin(SIM.TEAMS) & sched.away.isin(SIM.TEAMS)]   # TBD (NBA Cup) slots filled in the sim
# ------------------------------------------------------------------ depth chart (preseason roles; session 15)
# Re-apply the latest RealGM chart dated before the opener (live/{S}/depth, pipeline/depth_fetch.py): players on another
# team's chart move there, rostered players on no chart go to FA (released), everyone's preseason minutes =
# _tier model a[_tier] + b[_tier]*m0 (model/depth_chart.py), team allocation to 19,680. Same rules as the sandbox
# (code/depth_apply.py + project.py), so the chart the state was built with reproduces the state's min_proj.
# After the opener the last pre-opener chart stays in force (the backtested 'late' snapshot); games then take over.
DEPTH = {"chart": None, "moved": [], "dropped": [], "added": [], "user_tiers": [], "auto_tiers": []}
# user role overrides (overrides.json players[key].d = S/R/L/N, set in the app's Edit screen) replace the chart tier
_OVD = {k: o["d"] for k, o in (json.load(open(os.path.join(ROOT, "overrides.json"))).get("players", {}).items()
                              if os.path.exists(os.path.join(ROOT, "overrides.json")) else []) if o.get("d") in ("S", "R", "L", "N")}
_OVT = {k: o["t"] for k, o in (json.load(open(os.path.join(ROOT, "overrides.json"))).get("players", {}).items()
                              if os.path.exists(os.path.join(ROOT, "overrides.json")) else []) if isinstance(o.get("t"), str)}
PL = PL.copy(); PL["tier_chart"] = PL.get("tier")
_DC = cfg.get("depth")
# a bad chart must never stop the nightly (2026-09-30: duplicate match crashed two runs) -> fall back to state minutes
_PL_pre_depth = PL.copy()
try:
    if _DC and "m0" in PL and os.path.isdir(os.path.join(live, "depth")):
        import depth_chart as DCH
        _first = int(sched.date.min()) if len(sched) else 99999999
        _cut = min(asof_i, _first)   # the opening-day chart counts (2026-10-20: the 10-19 evening chart still had Kevin Porter Jr., waived that night)
        _fs = [f for f in sorted(glob.glob(os.path.join(live, "depth", "realgm_*.html.gz"))) if int(os.path.basename(f)[7:15]) <= _cut]
        if _fs:
            _R = DCH.load_chart(_fs[-1], S)
            if len(_R):
                _R = DCH.match(_R, PL[["key", "name", "team"]].assign(name=PL["name"].fillna("")))
                _sz = _R.groupby("team").size(); _good = set(_sz[_sz >= _DC["min_team_players"]].index)
                _Rg = _R[_R.team.isin(_good)]; _on = _Rg.dropna(subset=["key"]).set_index("key"); _ex = set(_DC["exempt"])
                PL = PL.copy()
                for i_, k_, t_ in zip(PL.index, PL.key, PL.team):
                    if k_ in _ex: continue
                    if k_ in _on.index:
                        if _on.team[k_] != t_ and (t_ == "FA" or t_ in _good):
                            (DEPTH["added"] if t_ == "FA" else DEPTH["moved"]).append([PL.at[i_, "name"], t_, _on.team[k_]]); PL.at[i_, "team"] = _on.team[k_]
                    elif t_ in _good:
                        DEPTH["dropped"].append([PL.at[i_, "name"], t_]); PL.at[i_, "team"] = "FA"
                _ros = PL.team.isin(_good)
                _tier = DCH.tiers(PL[_ros], _Rg, _ex)
                PL.loc[_ros, "tier_chart"] = _tier.values
                for i_ in _tier.index:   # user role overrides beat the chart (and exempt X)
                    d_ = _OVD.get(PL.at[i_, "key"])
                    if d_: DEPTH["user_tiers"].append([PL.at[i_, "name"], PL.at[i_, "team"], _tier[i_], d_]); _tier[i_] = d_
                # always five starters per team (user 2026-10-09; same rule as the app engine's balanceRoles)
                for i_, d_ in DCH.balance_starters(PL.loc[_ros], PL.loc[_ros, "tier_chart"], _OVD, _OVT).items():
                    DEPTH["auto_tiers"].append([PL.at[i_, "name"], PL.at[i_, "team"], _tier[i_], d_]); _tier[i_] = d_
                _w = pd.Series(DCH.want(PL.loc[_ros, "m0"].fillna(0), _tier, _DC["coef"]), index=_tier.index)
                _nl = PL.loc[_ros, "newc"].fillna(False).astype(bool) & (_tier == "L")
                _w[_nl] = _DC["newc_L"]; _w[_tier == "X"] = PL.loc[_tier.index[_tier == "X"], "m0"].fillna(0)
                PL.loc[_ros, "tier"] = _tier.values
                PL.loc[_ros, "min_proj"] = _w.groupby(PL.loc[_ros, "team"]).transform(lambda x: DCH.allocate(x)).values
                PL.loc[PL.team == "FA", ["tier", "tier_chart"]] = None
                DEPTH["chart"] = os.path.basename(_fs[-1])[7:15]
                print(f"depth chart {DEPTH['chart']}: {len(_good)} teams, moved {len(DEPTH['moved'])}, added {len(DEPTH['added'])}, "
                      f"dropped {len(DEPTH['dropped'])}", DEPTH["moved"][:10], DEPTH["added"][:10], DEPTH["dropped"][:10])
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"WARNING depth chart skipped: {e!r}")
    PL = _PL_pre_depth; DEPTH = {"chart": None, "moved": [], "dropped": [], "added": [], "user_tiers": [], "auto_tiers": [], "error": repr(e)[:200]}
# rookies/newcomers without an NBA id in the state (key "n:<name>|<team>") get their id from the box scores the first time they
# play (2026-10-21: Aday Mara was counted twice, once at his college prior and once as an unnamed -4.5 newcomer). Match on
# normalized name + team, else name alone when unique. The key stays the same, so user overrides keep working.
_bx = sorted(__import__("glob").glob(os.path.join(live, "box", "*.csv.gz")))
if _bx and PL.player.isna().any():
    _B = pd.concat([pd.read_csv(f, usecols=["player", "name", "abbr"]) for f in _bx]).drop_duplicates("player")
    _B["k"] = _B.name.map(norm_name); _B = _B[~_B.player.isin(PL.player.dropna())]
    _byt = {(k_, t_): p_ for k_, t_, p_ in zip(_B.k, _B.abbr, _B.player)}
    _cnt = _B.k.value_counts(); _byn = {k_: p_ for k_, p_ in zip(_B.k, _B.player) if _cnt[k_] == 1}
    _filled = []
    for i_ in PL.index[PL.player.isna()]:
        k_ = norm_name(PL.at[i_, "name"]); p_ = _byt.get((k_, PL.at[i_, "team"]), _byn.get(k_))
        if p_ is not None and p_ not in set(PL.player.dropna()):
            PL.at[i_, "player"] = int(p_); _filled.append(PL.at[i_, "name"])
    if _filled: print(f"ids from box scores: {len(_filled)}", _filled[:12])
# ------------------------------------------------------------------ ratings
prior = PL.dropna(subset=["player"]).drop_duplicates("player").set_index("player").rating_pre
prior.index = prior.index.astype(np.int64)
if games is not None and len(games):
    r, det = U.update_ratings(prior, H, pg, st, games, cfg)
else:
    r, det = prior.copy(), pd.DataFrame({"prior": prior, "box_delta": 0.0, "box_delta_o": 0.0, "box_delta_d": 0.0, "rapm_delta": 0.0, "poss": 0.0})
pace = cfg["pace"]
if st is not None and games is not None and len(games) >= 60:
    pa = sum(st[f"fg2a{z}"] + st[f"fg3a{z}"] - st[f"oreb{z}"] + st[f"tov{z}"] + 0.44 * st[f"fta{z}"] for z in "AB")
    pace = float(pa.sum() / 2 / st.game.nunique())
# team offsets from past-game residuals (predicted with current ratings and the minutes actually played)
off = pd.Series(0.0, index=SIM.TEAMS)
if games is not None and len(games) >= cfg["min_games"]:
    x = pg[pg["min"] > 0].merge(games[["game", "home_id"]], on="game")
    x["side"] = np.where(x.team == x.home_id, 1.0, -1.0)
    x["ws"] = 5 * x["min"] / x.groupby(["game", "team"])["min"].transform("sum") * x.side
    pr = (x.ws * x.player.map(r).fillna(SL * cfg["unrated"])).groupby(x.game).sum()
    past = games.assign(pred=games.game.map(pr).fillna(0) * pace / 100 + HCA + games.game.map(b2b_adj))
    off = U.team_offsets(past, cfg["lam_t"]).reindex(SIM.TEAMS).fillna(0)
# ------------------------------------------------------------------ rosters, minutes, injuries
P = PL.copy()
P["pid"] = P.player.fillna(-1).astype(np.int64)
P["rating"] = P.pid.map(r).where(P.pid >= 0, P.rating_pre).fillna(P.rating_pre)
gp = pd.Series(dtype=float); smin = pd.Series(dtype=float)
if pg is not None and len(pg):
    q = pg[pg["min"] > 0].sort_values("date")
    gp = q.groupby("player").size(); smin = q.groupby("player")["min"].sum()
    last_team = q.groupby("player").team.last().map(abbr_of)
    P["team"] = P.pid.map(last_team).fillna(P.team)
    newp = last_team.index.difference(P.pid)            # played this season but not in the state
    if len(newp):
        try:                                            # names from the box scores (session 71); also used to match injuries
            _bn = pd.concat([pd.read_csv(f, usecols=["game", "player", "name"]) for f in sorted(glob.glob(os.path.join(live, "box", "*.csv.gz")))])
            _bn = _bn.dropna(subset=["name"]).sort_values("game").drop_duplicates("player", keep="last").set_index("player").name
        except Exception as e:
            print(f"WARNING signing names skipped: {e!r}"); _bn = pd.Series(dtype=object)
        P = pd.concat([P, pd.DataFrame({"key": ["p%d" % p for p in newp], "player": newp, "pid": newp, "name": _bn.reindex(newp).fillna("").values,
                                        "team": last_team[newp].values, "rating": r.reindex(newp).fillna(SL * cfg["unrated"]).values,
                                        "rating_pre": SL * cfg["unrated"], "mpg_pre": 10.0, "avail_pre": .6,
                                        "pos_est": 3.0, "hustle": 0.0})], ignore_index=True)
P["gp"] = P.pid.map(gp).fillna(0)
# current team (session 70, pipeline/rosters.py): ESPN roster > latest box listing (played or not, today's finals too) > last game
# played. A failure keeps the last-played team, so it can never stop the nightly.
JOINED, ROSTER_LOG = {}, {"source": "last game played"}
if pg is not None and len(pg) and not a.schedule_from_parsed:
    try:
        import rosters as RO
        _upto = asof_i - 1 if a.asof else asof_i     # replays never see that day's games
        _rf = os.path.join(live, "rosters_hist", f"{asof_i}.csv.gz") if a.asof else os.path.join(live, "rosters.csv")
        _es, _why = RO.load_espn(_rf, asof_i)
        _opening = set(PL.key[PL.team != "FA"])
        _tm, JOINED, ROSTER_LOG = RO.assign(P.assign(rostered=P.key.isin(_opening))[["pid", "name", "team", "rostered", "gp"]],
                                            RO.box_listings(live, dict(zip(sched.game, sched.date)), _upto), _es, _upto)
        P["team"] = _tm; ROSTER_LOG["source"] = "espn" if _es is not None else f"box scores (espn: {_why})"
        print("rosters:", ROSTER_LOG)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"WARNING roster update skipped: {e!r}"); JOINED = {}
P["mpg_season"] = (P.pid.map(smin) / P.gp).fillna(0)
k = cfg.get("mpg_k", 10); P["mpg_est"] = (k * P.mpg_pre.fillna(10) + P.gp * P.mpg_season) / (k + P.gp)
# expected minutes per team game (backtested rule, code/inseason_minutes.py -> data/inseason.json, session 5):
#   m = w*(RW*last10 + (1-RW)*season_to_date) + (1-w)*preseason, w = n/(n+K), n = team games since joining, DNPs count 0;
#   (optional, off by default: no injury-report entry but absent K_STREAK+ straight -> x0.5); team rescaled to 240 per game.
K_MIN, RW, K_STREAK = cfg.get("min_k", 5), cfg.get("min_rec", 0.5), cfg.get("min_streak", 999)  # streak fallback off: hurt player minutes in 9-season replay; injury reports cover absences
P["hdnp"] = 0.0; P["n_tm"] = 0.0; P["std_tg"] = 0.0; P["l10_tg"] = 0.0; P["streak"] = 0.0; P["np_c"] = 0.0; P["std_p"] = 0.0; P["l5_p"] = 0.0
if pg is not None and len(pg) and games is not None and len(games):
    tgm = pd.concat([games[["game", "date", "home"]].rename(columns={"home": "t"}),
                     games[["game", "date", "away"]].rename(columns={"away": "t"})]).sort_values(["date", "game"])
    tgm["k"] = tgm.groupby("t").cumcount(ascending=False)          # 0 = team's most recent game
    xq = q.assign(t=q.team.map(abbr_of)).merge(tgm[["game", "t", "k"]], on=["game", "t"])
    xq = xq[xq.t == xq.player.map(last_team)]                      # current team only
    rows_ = {}
    for p_, xp in xq.groupby("player"):
        n_ = int(xp.k.max()) + 1; mk = xp.groupby("k")["min"].sum(); n10 = min(10, n_)
        pl_ = mk[mk > 0].sort_index()                                # played games only, most recent first
        rows_[p_] = (n_, mk.sum() / n_, mk[mk.index < n10].sum() / n10, float(mk.index.min()),
                     len(pl_), pl_.mean() if len(pl_) else 0.0, pl_.iloc[:5].mean() if len(pl_) else 0.0)
    R_ = pd.DataFrame.from_dict(rows_, orient="index", columns=["n", "std", "l10", "streak", "np", "std_p", "l5_p"])
    hit = P.pid.isin(R_.index)
    moved = hit & (P.team != P.pid.map(last_team))   # on a new team, no game counted there yet: keep his usage on the old team till then
    for c_, cc in (("n_tm", "n"), ("std_tg", "std"), ("l10_tg", "l10"), ("streak", "streak"), ("np_c", "np"), ("std_p", "std_p"), ("l5_p", "l5_p")):
        P.loc[hit, c_] = P.loc[hit, "pid"].map(R_[cc]).values
    ngm = tgm.groupby("t").size()
    P.loc[~hit, "streak"] = P.loc[~hit, "team"].map(ngm).fillna(0).values   # on a roster, not appeared yet
    # healthy DNPs for tonight's minutes (2026-10-28, user request: Cormac Ryan 24 min tonight with 0 games): team games since
    # joining (never appeared: all of his team's games) that he missed with no injury-report listing that day (any status) and
    # no injury DNP in the box. Box scores list active players only, so inactive-but-healthy games count too.
    _inj_d = {}
    for _d in tgm.date.unique():
        _f = os.path.join(live, "injuries_hist", f"{int(_d)}.csv.gz")
        _inj_d[int(_d)] = set(pd.read_csv(_f).name.map(norm_name)) if os.path.exists(_f) else None
    _dnd = set()
    for _f in sorted(__import__("glob").glob(os.path.join(live, "box", "*.csv.gz"))):
        _b = pd.read_csv(_f, usecols=["game", "player", "not_playing"])
        _dnd |= set(zip(_b.game[_b.not_playing.fillna("").str.contains("INJ")], _b.player[_b.not_playing.fillna("").str.contains("INJ")]))
    _played = set(zip(xq.player[xq["min"] > 0], xq.game[xq["min"] > 0]))
    _tg = {t_: g_ for t_, g_ in tgm.groupby("t")}
    P["hdnp"] = 0.0; _open_t = dict(zip(PL.key, PL.team))
    for i_ in P.index:
        t_ = P.at[i_, "team"]
        if t_ == "FA" or t_ not in _tg: continue
        if moved[i_]: t_ = last_team[P.at[i_, "pid"]]
        n_ = int(P.at[i_, "n_tm"]) if hit[i_] else int(ngm.get(t_, 0)); pid_ = int(P.at[i_, "pid"]); nm_ = norm_name(str(P.at[i_, "name"]))
        g_ = _tg[t_]; g_ = g_[g_.k < n_]
        if not hit[i_] and t_ != _open_t.get(P.at[i_, "key"]):   # joined in season: only games since he was first listed there
            g_ = g_[g_.date >= JOINED.get(pid_, 99999999)]
        c_ = 0
        for gid_, d_ in zip(g_.game, g_.date):
            if (pid_, gid_) in _played or (gid_, pid_) in _dnd: continue
            L_ = _inj_d.get(int(d_))
            if L_ is None or nm_ in L_: continue      # no report saved that day, or listed: not a healthy DNP
            c_ += 1
        P.at[i_, "hdnp"] = c_
MIN_ALLOC = cfg.get("min_alloc", "rescale")   # 9-season replay: rescale best (trim = worse player minutes early, teams equal)
if MIN_ALLOC == "rescale":   # prior = preseason ALLOCATED minutes; team rescaled to 240 (as inseason_minutes.py)
    pre_tg = (P.min_proj / 82).where(P.min_proj.notna(), P.std_tg) if "min_proj" in P else P.std_tg
    fa0 = PL.set_index("key").team.reindex(P.key).values == "FA"   # free agents (if signed): their unconstrained projection
    pre_tg = pre_tg.where(~fa0, (P.mpg_pre * P.avail_pre).where(P.mpg_pre.notna(), pre_tg))
else:                        # prior = preseason WANTED minutes (before the roster trim); allocate() trims/scales later,
    pre_tg = (P.mpg_pre * P.avail_pre).where(P.mpg_pre.notna(), P.std_tg)   # so day 0 = old nightly (injured -> next man up)
w_ = P.n_tm / (P.n_tm + K_MIN)
P["m_tg"] = w_ * (RW * P.l10_tg + (1 - RW) * P.std_tg) + (1 - w_) * pre_tg.fillna(0)   # FA zeroed after team overrides
tg = P.team.map(played).fillna(0)
# availability (games he plays / team games) for the app's minutes-when-playing and po_delta. 2026-10-29 (session 38, Giannis
# 37.5 min): it must match the m_tg blend above, which already moves availability at n/(n+K_MIN). The old k=20 rule kept av low
# while m_tg rose for healthy players, so min_rem/(games x av) exploded (21 players at 36+). Consistent: same weight, observed
# availability = games played / team games since joining (never appeared: preseason). cfg avail_rule "k20" = old rule.
if cfg.get("avail_rule", "consistent") == "k20":
    P["avail"] = ((cfg.get("avail_k", 20) * P.avail_pre.fillna(.7) + P.gp) / (cfg.get("avail_k", 20) + tg)).clip(0, 1)
else:
    P["avail"] = ((K_MIN * P.avail_pre.fillna(.7) + P.np_c) / (K_MIN + P.n_tm)).clip(0, 1)
# user overrides (dashboard settings, migrated to overrides.json)
ovf = os.path.join(ROOT, "overrides.json")
OV = json.load(open(ovf)).get("players", {}) if os.path.exists(ovf) else {}
for kk, o in OV.items():
    m = P.key == kk
    if not m.any(): continue
    if "t" in o: P.loc[m, "team"] = o["t"]
    if "r" in o: P.loc[m, "rating"] = float(o["r"])
# injuries (ESPN): games missed from now
inj_f = os.path.join(live, "injuries.csv")
if a.asof and os.path.exists(os.path.join(live, "injuries_hist", f"{asof_i}.csv.gz")):   # replays: that day's report
    inj_f = os.path.join(live, "injuries_hist", f"{asof_i}.csv.gz")
P["status"] = ""; P["miss"] = 0.0; P["inj"] = ""; P["ret"] = ""; P["ib"] = ""; P["iu"] = ""; P["side_"] = ""
_INJ_WORDS = ["ACL", "MCL", "Achilles", "meniscus", "concussion", "rotator cuff", "hamstring", "quadriceps", "adductor", "groin",
              "calf", "soleus", "knee", "ankle", "foot", "toe", "heel", "hip", "back", "oblique", "abdominal", "shoulder", "elbow",
              "wrist", "hand", "thumb", "finger", "forearm", "leg", "thigh", "neck", "rib", "face", "nose", "eye", "illness",
              "mononucleosis", "personal", "suspension", "rest"]
def inj_part(c):   # '(knee)' right after the name, else the first known word in the note; one word only goes to the site
    import re
    if not isinstance(c, str): return ""
    mm = re.match(r"[^(]{0,60}?\(([^)]{2,30})\)", c)
    # body part only: skip stat lines like '(4-9 FG, 3-7 3Pt)' from game-recap notes (2026-12-05); 'ankle, elbow' -> 'ankle'
    if mm and re.fullmatch(r"[A-Za-z][A-Za-z '/,-]*", mm.group(1)): return re.split(r"[/,]", mm.group(1))[0].strip()
    lo = c.lower(); hits = [(lo.find(w.lower()), w) for w in _INJ_WORDS if re.search(r"\b" + re.escape(w.lower()) + r"\b", lo)]
    return min(hits)[1] if hits else ""
G_rem = (82 - played).clip(lower=0).astype(int)   # includes TBD Cup-week games
if os.path.exists(inj_f) and not a.schedule_from_parsed:
    I = pd.read_csv(inj_f); I["k"] = I.name.map(norm_name)
    P["k"] = P.name.map(norm_name)
    for _, row in I.iterrows():
        m = P.k == row.k
        if not m.any(): continue
        t = P.loc[m, "team"].iloc[0]
        stt = str(row.status); cm = str(row.get("comment", "")).lower()
        if stt.lower().startswith("out") or "suspen" in stt.lower():
            rd = pd.to_datetime(row.get("return_date"), errors="coerce")
            if pd.notna(rd):   # an explicit return date beats comment text (old notes say 'remainder of the season')
                rdi = int(rd.strftime("%Y%m%d"))
                miss = int((((rem.home == t) | (rem.away == t)) & (rem.date < rdi)).sum())
            elif "season" in cm and ("out for the season" in cm or "rest of the season" in cm or "remainder" in cm):
                miss = G_rem.get(t, 0)
            else:
                miss = cfg["out_default_games"]
        elif "day" in stt.lower():
            miss = 0.5
        else:
            miss = 0
        P.loc[m, "status"] = stt; P.loc[m, "miss"] = min(miss, G_rem.get(t, 0))
        # game-page detail: injury type/side and expected return (factual fields only, no report text)
        det_ = " ".join(str(x) for x in (row.get("detail"), row.get("side")) if pd.notna(x) and str(x).strip() and str(x) != "nan")
        rd_ = pd.to_datetime(row.get("return_date"), errors="coerce")
        P.loc[m, "inj"] = det_; P.loc[m, "ret"] = rd_.strftime("%Y-%m-%d") if pd.notna(rd_) else ""
        # player card (2026-10-29): body part / ailment as a single word from the note, and the report date (still no report text)
        P.loc[m, "ib"] = inj_part(row.get("comment")); P.loc[m, "side_"] = str(row.get("side")) if pd.notna(row.get("side")) else ""
        ud_ = pd.to_datetime(row.get("date"), errors="coerce", utc=True)
        P.loc[m, "iu"] = ud_.tz_convert("America/New_York").strftime("%Y-%m-%d") if pd.notna(ud_) else ""
P["g_rem"] = P.team.map(G_rem).fillna(0)
P.loc[(P.status.fillna("") == "") & (P.streak >= K_STREAK), "m_tg"] *= 0.5
P["m_tg"] = P.m_tg.where(P.team != "FA", 0)
P["m_raw"] = P.m_tg   # before the team rescale (the app redoes the rescale after its own team moves)
if MIN_ALLOC == "rescale":
    P["m_tg"] = (P.m_tg * 240 / P.groupby("team").m_tg.transform("sum").replace(0, np.nan)).fillna(0).where(P.team != "FA", 0)
P["min_want"] = ((P.g_rem - P.miss).clip(lower=0) * P.m_tg).where(P.team != "FA", 0)
for kk, o in OV.items():   # minutes overrides: season games g (of 82) and mpg -> rest-of-season share
    m = P.key == kk
    if m.any() and ("g" in o or "mpg" in o):
        gr = P.loc[m, "g_rem"].iloc[0]
        g_ = o.get("g", 82 * P.loc[m, "avail"].iloc[0]); mp = o.get("mpg", P.loc[m, "mpg_est"].iloc[0])
        P.loc[m, "min_want"] = g_ / 82 * gr * mp; P.loc[m, "locked"] = True
P["locked"] = P.get("locked", False)
P["locked"] = P["locked"].fillna(False).astype(bool)

def allocate(df, budget, cap):
    lock = df.locked; mins = df.min_want.clip(upper=cap).copy()
    free_b = budget - mins[lock].sum(); fr = ~lock
    if free_b <= 0: mins[fr] = 0; return mins
    tot = mins[fr].sum()
    if tot > free_b:  # trim from the bottom of the rotation
        excess = tot - free_b
        for i in mins[fr].sort_values().index:
            cut = min(excess, mins[i]); mins[i] -= cut; excess -= cut
            if excess <= 0: break
    elif tot > 0:
        for _ in range(10):
            room = mins[fr & (mins < cap)].sum(); fixed = mins[fr & (mins >= cap)].sum()
            if room <= 0: break
            f = (free_b - fixed) / room; mins[fr & (mins < cap)] = (mins[fr & (mins < cap)] * f).clip(upper=cap)
    return mins
P["min_rem"] = 0.0
for t in SIM.TEAMS:
    m = P.team == t
    if G_rem[t] > 0 and m.any():
        P.loc[m, "min_rem"] = allocate(P[m], 240 * G_rem[t], 3000 / 82 * G_rem[t])   # cap as project.py
# ------------------------------------------------------------------ team strengths
net = pd.Series({t: (P.rating[P.team == t] * P.min_rem[P.team == t]).sum() / max(48 * G_rem[t], 1) for t in SIM.TEAMS})
if (G_rem == 0).all():
    net[:] = 0
net = net - net.mean()
model_m = net * pace / 100 + off
gap0 = TP.blend_margin_pre - TP.model_margin_pre
decay = cfg["gap_k"] / (cfg["gap_k"] + played)
fc_m = model_m + gap0.reindex(SIM.TEAMS).fillna(0) * decay
fc_m = fc_m - fc_m.mean()
avg_played = float(played.mean())
tau = np.interp(avg_played, [0, 41, 70, 82], [cfg["tau_pre"], cfg["tau_mid"], cfg["tau_late"], cfg["tau_late"]])
# playoff strength (session 21): stars play more and the rotation shortens in the playoffs -> per-team change in strength
# from playoff-shaped minutes (model/po.json), added in play-in and playoff games; playoff series home court po.json hca_po
pdelta = SIM.po_delta(P.team, P.rating, P.min_rem, (P.g_rem - P.miss).clip(lower=0) * P.avail, G_rem, pace).reindex(SIM.TEAMS).fillna(0)
remA = np.array([[SIM.IDX[h], SIM.IDX[w]] for h, w in zip(rem.home, rem.away)], int).reshape(-1, 2)
remB = np.array([b2b_adj(g_) for g_ in rem.game], float)
out = {}
for mode, mg in (("forecast", fc_m), ("model", model_m - model_m.mean())):
    W, TRUE, rng = SIM.simulate_rest(mg.reindex(SIM.TEAMS).to_numpy(), tau, remA, wins.to_numpy(), played.to_numpy(), a.sims, adj=remB)
    post = SIM.postseason(W, TRUE, rng, pdelta.to_numpy(), SIM.PO["hca_po"])
    out[mode] = dict(mean=W.mean(0), p10=np.percentile(W, 10, 0), p90=np.percentile(W, 90, 0), **post,
                     over=np.array([(W[:, i] > TP.line.get(t, 99)).mean() for i, t in enumerate(SIM.TEAMS)]))
# ------------------------------------------------------------------ today's games
# tonight's minutes (session 13, code/game_minutes_active_score.py): minutes WHEN PLAYING, not season averages with missed
# games baked in. c = w*(0.5*last5 played + 0.5*season played) + (1-w)*preseason mpg when playing, w = np/(np+GK), np = games
# played for the current team; preseason prior = mpg when playing WITHOUT the age multiplier (better calibrated). Injury report: out 0, day-to-day x0.5; team trimmed to 240 from the bottom of the rotation
# (scaled up if short). Backtest 2014-25: game margin RMSE 13.265 -> 13.225 (t -3.0, both halves), player-game min RMSE 7.53 -> 7.08.
# 2026-10-28 (user request after Cormac Ryan / Kel'el Ware on the MIL card; replay in tools/tonight_minutes_replay.py):
#  (a) healthy DNPs count as 0-minute games in the blend: w = (np + hdnp)/(np + hdnp + K), observed = played-minutes x np/(np + hdnp);
#  (b) the prior is capped at his preseason ALLOCATED minutes when playing, min_proj/(82 x avail_pre) (depth chart + roster trim:
#      Ryan's raw 23.6 -> 0);  (d) the 240 trim cuts in order of m_pk = tonight's minutes x chance he plays (below), not tonight's
#      size ("c" = order by season minutes per team game, kept for replays). Replay of the 8 game nights 10-20..10-27 (56 games):
#      player-game minutes RMSE 8.43 -> 7.13 (t -7.2), margin RMSE 15.06 -> 15.03 (noise at 56 games).
_GV = os.environ.get("JIMBO_GAME_VARIANT", cfg.get("game_variant", "abd"))
GK = cfg.get("game_k", 5)
_nav = P.np_c + (P.hdnp if "a" in _GV else 0)
_wg = _nav / (_nav + GK)
_obs = ((0.5 * P.l5_p + 0.5 * P.std_p) * (P.np_c / _nav.replace(0, np.nan))).fillna(0)
_pre_c = (P.mpg_wp if "mpg_wp" in P else P.mpg_pre).fillna(P.mpg_pre).fillna(10.0).clip(0, 40)
if "b" in _GV and "min_proj" in P:
    _alloc = P.min_proj / (82 * P.avail_pre.clip(lower=0.3))
    _pre_c = _pre_c.where(_alloc.isna(), np.minimum(_pre_c, _alloc.fillna(0)))
P["m_c"] = (_wg * _obs + (1 - _wg) * _pre_c).where(P.team != "FA", 0).fillna(0)
# trim order (d): expected minutes counting the chance he plays at all, p = (np + K x avail_pre)/(np + hdnp + K)
P["m_pk"] = P.m_c * ((P.np_c + GK * P.avail_pre.fillna(.7)) / (_nav + GK)).clip(0, 1)
P["c_lock"] = False
for kk, o in OV.items():   # user edits: g = 0 -> not playing; mpg -> his minutes when playing (kept by the trim)
    m = P.key == kk
    if m.any() and o.get("g", None) == 0: P.loc[m, "m_c"] = 0.0
    elif m.any() and "mpg" in o: P.loc[m, "m_c"] = float(o["mpg"]); P.loc[m, "c_lock"] = True
def trim240(per, lock=None, total=240.0, key=None):
    """Bottom-trim the rotation to 240 (lowest key cut first: season minutes per team game, ties by size); scale up if short.
    Edited (locked) players keep their minutes unless the edits alone exceed 240."""
    per = per.clip(lower=0).astype(float); lock = pd.Series(False, index=per.index) if lock is None else lock.reindex(per.index).fillna(False).astype(bool)
    L = per[lock].sum(); out = per.copy()
    if L >= total:
        out[lock] = per[lock] * total / L if L > 0 else 0; out[~lock] = 0; return out
    R = total - L; fr = per[~lock]; U = fr.sum()
    if U <= 0: return out
    if U < R: out[~lock] = (fr * R / U).clip(upper=48); return out
    ex = U - R
    order = (pd.DataFrame({"k": key.reindex(fr.index).fillna(0), "v": fr}).sort_values(["k", "v"]).index if key is not None
             else fr.sort_values().index)
    for i in order:
        cut = min(ex, out[i]); out[i] -= cut; ex -= cut
        if ex <= 0: break
    return out
def tonight_minutes(t):
    """Expected minutes tonight: out = 0; each day-to-day player plays (full minutes) with prob 0.5 -> average the trimmed
    rotation over those scenarios (a DTD star is not treated as a 17-minute bench player)."""
    m = (P.team == t)
    st = P.status.fillna("").str.lower()[m]
    lk = P.c_lock[m]
    base = P.m_c[m].where(lk | ~(st.str.startswith("out") | st.str.contains("suspen")), 0.0)
    dtd = list(base.index[st.str.contains("day") & (base > 0) & ~lk])[:8]
    key = (P.m_tg[m] if "c" in _GV else P.m_pk[m] if "d" in _GV else None)
    if not dtd: return trim240(base, lk, key=key)
    acc = base * 0.0
    for mask in range(1 << len(dtd)):
        b = base.copy()
        for j, i in enumerate(dtd):
            if not (mask >> j) & 1: b[i] = 0.0
        acc += trim240(b, lk, key=key)
    return acc / (1 << len(dtd))
def game_strength(t):
    per = tonight_minutes(t)
    if per.sum() <= 0: return 0.0
    return float((P.rating[per.index] * per).sum() / 48)
game_day = asof_i
if not (sched.date == asof_i).any() and (sched.date > asof_i).any():
    game_day = int(sched.date[sched.date > asof_i].min())   # no games today: show the next game day
_EA = {"SA": "SAS", "GS": "GSW", "NY": "NYK", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}   # ESPN -> NBA tricodes (older odds files)
def read_odds(day):
    f_ = os.path.join(live, "odds", f"{day}.csv")
    od = pd.read_csv(f_) if os.path.exists(f_) else pd.DataFrame(columns=["home", "away", "spread", "details", "over_under", "home_ml", "away_ml"])
    od["home"] = od.home.replace(_EA); od["away"] = od.away.replace(_EA)
    od["details"] = od.details.map(lambda x: " ".join(_EA.get(w, w) for w in x.split(" ")) if isinstance(x, str) else x)
    return od
netm = {t: game_strength(t) for t in SIM.TEAMS}
if os.environ.get("JIMBO_DUMP_TONIGHT"):   # replay/debug: expected minutes tonight for every rostered player
    os.makedirs(a.out, exist_ok=True)
    pd.concat([tonight_minutes(t).rename("tn") for t in SIM.TEAMS]).to_frame().join(P[["pid", "name", "team", "m_c", "m_tg", "hdnp", "np_c"]]).to_csv(os.path.join(a.out, "tonight_min.csv"))
nm_mean = np.mean(list(netm.values()))
def day_games(day):
    """Game cards for one day. Later days (2026-10-29, user request: Tonight tab steps forward 3 game days) use the same
    team strengths as tonight (today's expected rotations and injury report); only rest and the posted line differ."""
    OD = read_odds(day)
    out_ = []
    for _, gg in sched[(sched.date == day) & sched.home.notna() & sched.away.notna()].iterrows():   # skip TBD games (NBA Cup knockouts before teams are set)
        mh =(netm[gg.home] - nm_mean) * pace / 100 + off[gg.home] + gap0.get(gg.home, 0) * decay[gg.home]
        ma = (netm[gg.away] - nm_mean) * pace / 100 + off[gg.away] + gap0.get(gg.away, 0) * decay[gg.away]
        rs_ = b2b_adj(gg.game)                  # back-to-back adjustment, home side
        sp_ = mh - ma + HCA + rs_
        o = OD[(OD.home == gg.home) & (OD.away == gg.away)]
        def _rest(t):   # days since the team's previous game (None = no earlier game this season)
            prev = sched[((sched.home == t) | (sched.away == t)) & (sched.date < day)].date
            if not len(prev): return None
            return int((pd.Timestamp(str(day)) - pd.Timestamp(str(int(prev.max())))).days)
        mt = res[((res.home == gg.home) & (res.away == gg.away)) | ((res.home == gg.away) & (res.away == gg.home))].sort_values("date")
        out_.append({"rest_h": _rest(gg.home), "rest_a": _rest(gg.away),
                     "meet": [[int(d), h_, a_, int(hp), int(ap_)] for d, h_, a_, hp, ap_ in zip(mt.date, mt.home, mt.away, mt.home_pts, mt.away_pts)],
                     "game": int(gg.game), "time_utc": gg.get("time_utc"), "home": gg.home, "away": gg.away,
                     "margin": round(float(sp_), 1), "rs": round(float(rs_), 2), "b2b": [int(B2B_H.get(gg.game, 0)), int(B2B_A.get(gg.game, 0))], "p_home": round(float(norm.cdf(sp_ / SIG)), 3),
                     "line": (o.details.iloc[0] if len(o) else None), "total": (float(o.over_under.iloc[0]) if len(o) and pd.notna(o.over_under.iloc[0]) else None)})
    return out_
tonight = day_games(game_day)
upcoming = [{"day": int(d_), "games": day_games(int(d_))} for d_ in sorted(sched.date[sched.date > game_day].unique())[:3]]
# ------------------------------------------------------------------ JIMBO vs Vegas log (session 29, user request 2026-10-22)
# live/{S}/pregame.csv keeps, per game, the LAST pre-tip JIMBO home margin and DraftKings home line seen by any run whose
# clock time is before tip (a run after tip never overwrites; a missing line keeps the last one seen). Written only on
# live runs (no --asof). vegas.json = those rows joined with final scores, scored on the "vs Vegas" tab.
def home_line(det, home, away):
    """ESPN details ('TOR -10.5', 'EVEN') -> home margin implied by the line."""
    if not isinstance(det, str): return None
    m_ = re.match(r"^\s*([A-Z]{2,4})\s*([+-]?\d+(?:\.\d+)?)\s*$", det)
    if m_:
        v = float(m_.group(2))
        return -v if m_.group(1) == home else (v if m_.group(1) == away else None)
    return 0.0 if det.strip().upper() in ("EVEN", "PK", "PICK", "PICK'EM") else None
pg_f = os.path.join(live, "pregame.csv")
PG_COLS = ["game", "date", "time_utc", "home", "away", "model", "p_home", "line", "line_txt", "run_utc"]
PGL = pd.read_csv(pg_f) if os.path.exists(pg_f) else pd.DataFrame(columns=PG_COLS)
if not a.asof:
    now_u = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for g_ in tonight:
        tip = pd.to_datetime(g_["time_utc"], utc=True, errors="coerce") if isinstance(g_["time_utc"], str) else pd.NaT
        if pd.isna(tip):
            if game_day <= int(et_now.strftime("%Y%m%d")): continue      # no tip time: only log games on a later day
        elif tip.tz_localize(None) <= now_u: continue                     # already tipped: keep the earlier record
        ln, ltxt = home_line(g_["line"], g_["home"], g_["away"]), g_["line"]
        prev = PGL[PGL.game == g_["game"]]
        if ln is None and len(prev) and pd.notna(prev.line.iloc[0]): ln, ltxt = float(prev.line.iloc[0]), prev.line_txt.iloc[0]
        row = {"game": g_["game"], "date": game_day, "time_utc": g_["time_utc"], "home": g_["home"], "away": g_["away"],
               "model": g_["margin"], "p_home": g_["p_home"], "line": ln, "line_txt": ltxt, "run_utc": now_u.strftime("%Y-%m-%dT%H:%MZ")}
        PGL = pd.concat([PGL[PGL.game != g_["game"]], pd.DataFrame([row])], ignore_index=True)
    PGL.sort_values(["date", "time_utc", "game"]).to_csv(pg_f, index=False)
fin = {int(g_): (int(hp) - int(ap_)) for g_, hp, ap_ in zip(res.game, res.home_pts, res.away_pts)}
fpts = {int(g_): [int(hp), int(ap_)] for g_, hp, ap_ in zip(res.game, res.home_pts, res.away_pts)}
# rows: [date, home, away, JIMBO home margin, line home margin, final home margin, home pts, away pts, game, JIMBO p_home]
# (fields 6-9 added 2026-10-29 for the Tonight tab's past days; the vs Vegas tab reads 0-5)
vegas = {"asof": asof, "games": [[int(r_.date), r_.home, r_.away, float(r_.model), (None if pd.isna(r_.line) else float(r_.line)), fin[int(r_.game)],
                                  *fpts[int(r_.game)], int(r_.game), (None if pd.isna(r_.p_home) else float(r_.p_home))]
                                 for r_ in PGL.sort_values(["date", "time_utc", "game"]).itertuples() if int(r_.game) in fin]}
# ------------------------------------------------------------------ write
os.makedirs(a.out, exist_ok=True)
json.dump(vegas, open(os.path.join(a.out, "vegas.json"), "w"), separators=(",", ":"), allow_nan=False)
F, M = out["forecast"], out["model"]
teams = []
def last10(t):   # [date, opponent, 'H'/'A', team pts, opp pts], newest last
    r_ = res[(res.home == t) | (res.away == t)].sort_values("date").tail(10)
    return [[int(d), (a_ if h_ == t else h_), ("H" if h_ == t else "A"), int(hp if h_ == t else ap_), int(ap_ if h_ == t else hp)]
            for d, h_, a_, hp, ap_ in zip(r_.date, r_.home, r_.away, r_.home_pts, r_.away_pts)]
for i, t in enumerate(SIM.TEAMS):
    teams.append({"t": t, "conf": SIM.conf_of[t], "w": int(wins[t]), "l": int(losses[t]),
                  "proj_w": round(float(F["mean"][i]), 1), "p10": int(F["p10"][i]), "p90": int(F["p90"][i]),
                  "model_w": round(float(M["mean"][i]), 1), "line": (None if pd.isna(TP.line.get(t)) else float(TP.line[t])),
                  "pre_w": round(float(TP.blend_w_pre.get(t, np.nan)), 1),
                  **{k: round(float(F[k][i]), 4) for k in ["playoffs", "playin", "top6", "seed1", "r2", "cf", "finals", "title", "over"]},
                  "margin": round(float(fc_m[t]), 2), "model_margin": round(float(model_m[t]), 2), "offset": round(float(off[t]), 2),
                  "g_rem": int(G_rem[t]), "gp": int(played[t]), "gap": round(float(gap0.get(t, 0)), 3),
                  "dec": round(float(decay[t]), 4), "pd": round(float(pdelta[t]), 2), "l10": last10(t)})
# season-to-date performance (display only, 2026-10-26: app "This season" views). Season rating = this season's box
# score alone, RAW (user call 2026-10-26: pure 2026-27, no pull toward league average or any prior), through the model's
# feature weights x slope, centered so the possession-weighted league average is 0. Lineup results are not in it.
# Points added (page) = season rating x possessions / 100. sb = season totals [pts, reb, ast].
SR, SXL = {}, None
try:
    if pg is not None and st is not None and len(pg):
        _q = pg[pg["min"] > 0]
        _f = U.partial_features(_q, st, shrink=False)
        _b = pd.Series(SL * U.box_of(_f, pd.Series(cfg["Wo"]), pd.Series(cfg["Wd"])), index=_f.index)
        _ps = (_f.poss_off + _f.poss_def) / 2
        _b = _b - (_b * _ps).sum() / _ps.sum()
        _t = _q.groupby("player")[["pts", "oreb", "dreb", "ast"]].sum()
        # Team-adjusted points added (2026-11-16, user: "a more realistic wins added"). The box score explains only ~60% of
        # team margins; each team's leftover (actual total margin minus its players' box points added) is shared out so every
        # roster sums to its real margin. Since 2026-11-29 (user: split it by on/off) the leftover follows each player's
        # on/off in the stint residuals (one league-wide ridge, opponents on the floor controlled, team intercepts + home
        # court, lam = in-season RAPM penalty), not possessions alone. Traded players: credited per team from that team's stints.
        _PA = {}
        try:
            _tm = pd.concat([pd.Series(gm.home_pts.values - gm.away_pts.values, index=gm.home_team.values),
                             pd.Series(gm.away_pts.values - gm.home_pts.values, index=gm.away_team.values)]).groupby(level=0).sum()
            _PA = U.team_adjusted_pa(st, _b, _tm, float(cfg["lam"]), gm.set_index("game").home_team)
        except Exception as e:
            print(f"WARNING team-adjusted points added skipped: {e!r}")
        # season rating breakdown (display only, 2026-11-29: player page "This season" > What's in his season rating).
        # sc = each feature's points per 100 (SL x W x raw centred feature, model feature order); they sum to sr + SXL.k
        # (the league re-centring of _b above, the same for everyone). sx = season counts in SX_COLS order (on-court
        # opponent rim / shot-quality as the centred feature values). SXL = league per-100 rates + percentages.
        _W = {**cfg["Wo"], **cfg["Wd"]}
        _FE = ["o_3eff", "o_3vol", "o_rimeff", "o_rimvol", "o_mideff", "o_midvol", "o_fteff", "o_ftvol", "o_unast", "o_ast",
               "o_tov", "o_oreb", "d_dreb", "d_blk", "d_opprim", "d_stl", "d_pf", "d_oppxq"]
        _SC = pd.DataFrame({c: SL * _W[c] * _f[c] for c in _FE})
        SX_COLS = ["fg3m", "fg3a", "rim_fgm", "rim_fga", "mid_fgm", "mid_fga", "ftm", "fta", "fgm", "astd_fgm", "ast", "tov",
                   "oreb", "dreb", "blk", "stl", "pf", "poss_off", "poss_def", "d_opprim", "d_oppxq", "fga", "pts", "min", "pm", "gp", "gs"]
        _xt = _q.groupby("player").agg(pts=("pts", "sum"), min=("min", "sum"), pm=("pm", "sum"), gp=("game", "nunique"), gs=("started", "sum"))
        _fx = _f.join(_xt, how="left")   # totals for the same games as the rating (the app's game log can run one night ahead)
        _lo, _ld = _f.poss_off.sum() / 100, _f.poss_def.sum() / 100
        SXL = {"cols": SX_COLS, "feats": _FE, "k": round(float((_b - SL * U.box_of(_f, pd.Series(cfg["Wo"]), pd.Series(cfg["Wd"]))).iloc[0]), 3),
               "lg": {**{c: round(float(_f[c].sum() / (_ld if c in ("dreb", "blk", "stl", "pf") else _lo)), 3)
                         for c in SX_COLS[:17]},
                      "p3": round(float(_f.fg3m.sum() / _f.fg3a.sum()), 4), "prim": round(float(_f.rim_fgm.sum() / _f.rim_fga.sum()), 4),
                      "pmid": round(float(_f.mid_fgm.sum() / _f.mid_fga.sum()), 4), "pft": round(float(_f.ftm.sum() / _f.fta.sum()), 4)}}
        for _p in _b.index:
            _tt = _t.loc[_p] if _p in _t.index else None
            SR[int(_p)] = {"sr": round(float(_b[_p]), 2), "sp": round(float(_ps[_p])),
                           "sc": [round(float(v), 2) for v in _SC.loc[_p].values],
                           "sx": [round(float(_fx.at[_p, c]), 1) if c in ("d_opprim", "d_oppxq") else int(round(float(_fx.at[_p, c]))) for c in SX_COLS],
                           **({"pa": round(float(_PA[_p]), 1)} if _p in _PA else {}),
                           **({"sb": [int(_tt.pts), int(_tt.oreb + _tt.dreb), int(_tt.ast)]} if _tt is not None else {})}
except Exception as e:
    print(f"WARNING season rating skipped: {e!r}")
# this season's rating update, split for the app's five ratings (display only, 2026-11-22): u = [box O, box D, lineup net].
# Lineup stays net: the in-season RAPM fits one number per player. Skipped when a user edit sets the rating.
UD = {}
for _p, _d in det.reindex(columns=["box_delta_o", "box_delta_d", "rapm_delta"]).fillna(0.0).iterrows():
    if abs(_d).sum() > 1e-9: UD[int(_p)] = {"u": [round(float(_d.box_delta_o), 2), round(float(_d.box_delta_d), 2), round(float(_d.rapm_delta), 2)]}
# released players stay in the file as FA even with 0 games: the app falls back to the preseason team for anyone missing (session 70)
_keep = set(PL.key[PL.team != "FA"])
pl = P[(P.team != "FA") | (P.gp > 0) | P.key.isin(_keep)].copy()
pl["rating_delta"] = pl.rating - pl.rating_pre
players = [{"k": row.key, "n": row["name"], "t": row.team, "pos": round(float(row.pos_est), 2) if pd.notna(row.pos_est) else 3.0,
            "r": round(float(row.rating), 2), "r_pre": round(float(row.rating_pre), 2), "gp": int(row.gp),
            **({"id": int(row.pid)} if row.pid >= 0 and not str(row.key).startswith("p") else {}),   # NBA id for name-keyed players (app game log)
            **SR.get(int(row.pid), {}),                                                         # season rating / possessions / totals
            **UD.get(int(row.pid), {}),                                                         # this season's update split: box O / box D / lineup (net), display only
            "mpg": round(float(row.mpg_season), 1), "min_rem": round(float(row.min_rem)), "status": row.status or "",
            # app fields: pre-allocation minutes wanted, mpg estimate, availability, games out
            "mw": round(float(row.min_want)), "me": round(float(row.mpg_est), 2), "mg": round(float(row.m_tg), 3), "mr": round(float(row.m_raw), 3), "mc": round(float(row.m_c), 2), "mk": round(float(row.m_pk), 2), "av": round(float(row.avail), 3),
            "miss": round(float(row.miss), 1), **({"inj": row.inj, "ret": row.ret, "ib": row.ib, "is": row.side_, "iu": row.iu} if row.status else {}),
            **({"dt": row.tier} if isinstance(row.get("tier"), str) else {}),              # role tier used (chart or user)
            **({"dc": row.tier_chart} if isinstance(row.get("tier_chart"), str) else {})}   # chart tier
           for _, row in pl.sort_values("rating", ascending=False).iterrows()]   # every rostered player (injured ones carry their status to the app)
latest = {"asof": asof, "season": S, "games_final": n_done, "games_parsed": n_parsed, "pace": round(pace, 1), "tau": round(float(tau), 2),
          "teams": teams, "players": players, "tonight": tonight, "upcoming": upcoming, "sims": a.sims,
          **({"sxl": SXL} if SXL else {}), "game_day": f"{str(game_day)[:4]}-{str(game_day)[4:6]}-{str(game_day)[6:]}", "depth": DEPTH,
          "cfg": {"gap_k": cfg["gap_k"], "sig": SIG, "hca": HCA, "hca_po": SIM.PO["hca_po"], "b2b": SIM.B2B["beta"]},
          "rem": [f"{h}-{w}" for h, w in zip(rem.home, rem.away)],   # remaining schedule (TBD Cup slots not included)
          "rosters": ROSTER_LOG,
          "rem_rs": [round(float(x), 2) for x in remB],                # back-to-back adjustment per remaining game (home side)
          "generated_utc": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%MZ")}
def _finite(o):   # browsers reject NaN/Infinity in JSON (2026-10-06 outage): write them as null
    if isinstance(o, float): return o if np.isfinite(o) else None
    if isinstance(o, dict): return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_finite(v) for v in o]
    return o
latest = _finite(latest)
json.dump(latest, open(os.path.join(a.out, "latest.json"), "w"), separators=(",", ":"), allow_nan=False)
if not a.no_history:
    hf = os.path.join(a.out, "history.json")
    hist = json.load(open(hf)) if os.path.exists(hf) else {}
    hist[asof] = {t["t"]: [t["proj_w"], t["playoffs"], t["title"], t["w"], t["l"]] for t in teams}
    json.dump(_finite(hist), open(hf, "w"), separators=(",", ":"), allow_nan=False)
tb = pd.DataFrame(teams).set_index("t").sort_values("proj_w", ascending=False)
print(tb[["w", "l", "proj_w", "model_w", "pre_w", "playoffs", "title", "offset"]].head(8).to_string())
print(f"pace {pace:.1f} tau {tau:.2f}; players out: {(P.status.str.lower().str.startswith('out')).sum()}; overrides {len(OV)}")
