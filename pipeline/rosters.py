"""Current team of every player, in season (session 70, 2026-12-26; user: Gary Trent Jr. still a Buck after signing with POR).

Before this, a player's team was the team he last PLAYED for (games before today), so moves showed a day late, players who
moved without playing never moved, and released players kept minutes. Now, in this order:
  1. ESPN roster (live/{S}/rosters.csv, nba_fetch.py rosters, every run), only when the file is complete and fresh;
  2. the latest box score that lists him, played or not, today's finals included;
  3. the old rule (last game played, else the opening roster).
A box score beats ESPN when ESPN still has him on the team he was listed with BEFORE that box (ESPN lagging a move).
On no ESPN roster -> FA, unless the team's ESPN list looks bad or its unmatched names could be him (spelling).
Teams only: ratings do not depend on this.
"""
import glob, os
import pandas as pd
from depth_chart import ALIAS, norm

MIN_ROSTER, MAX_ROSTER, MIN_OVERLAP, MAX_AGE_DAYS = 12, 24, 0.6, 3


def nk(s):
    k = norm(s); return ALIAS.get(k, k)


def _last(s):
    w = [norm(x) for x in str(s).split()]; w = [x for x in w if x]
    return w[-1] if w else ""


def box_listings(live, games_date, upto):
    """One row per player x game he was listed in (status ACTIVE/INACTIVE), games dated <= upto, oldest first."""
    fs = sorted(glob.glob(os.path.join(live, "box", "*.csv.gz")))
    if not fs: return pd.DataFrame(columns=["game", "player", "name", "abbr", "date"])
    B = pd.concat([pd.read_csv(f, usecols=["game", "player", "name", "abbr"]) for f in fs])
    B["date"] = B.game.map(games_date); B = B[B.date.notna() & (B.date <= upto)]
    return B.sort_values(["date", "game"], kind="stable")


def load_espn(path, asof_i):
    """(rosters, reason). rosters is None when the file is missing, stale or incomplete."""
    if not os.path.exists(path): return None, "no file"
    R = pd.read_csv(path)
    if R.team.nunique() != 30: return None, f"{R.team.nunique()} teams"
    age = (pd.Timestamp(str(asof_i)) - pd.Timestamp(str(R.fetched.iloc[0]))).days
    if age > MAX_AGE_DAYS: return None, f"{age} days old"
    R["nk"] = R.name.map(nk); return R, "ok"


def assign(P, boxes, espn, upto):
    """P: DataFrame [pid, name, team (old rule), rostered (on an opening roster), gp]. Returns (team Series, joined, log).
    joined: {pid: date of his first box listing with his current team since he was last with another}."""
    team = P.team.copy(); log = {"moved": [], "released": [], "skipped": [], "unmatched": [], "bad_teams": []}
    seq = {int(p): (list(g.abbr), list(g.date), g.name.iloc[-1]) for p, g in boxes.groupby("player")}
    prev, joined = {}, {}
    for p, (ab, d, _) in seq.items():
        i = len(ab) - 1
        while i > 0 and ab[i - 1] == ab[-1]: i -= 1
        joined[p] = int(d[i]); prev[p] = ab[i - 1] if i else None
    for i in P.index:                                                  # 2. box listing
        s = seq.get(int(P.at[i, "pid"]))
        if s and (P.at[i, "rostered"] or P.at[i, "gp"] > 0): team[i] = s[0][-1]   # others: see the ESPN rule below
    nm = pd.Series([P.at[i, "name"] or (seq.get(int(P.at[i, "pid"])) or ("", "", ""))[2] for i in P.index], index=P.index)
    if espn is not None:
        key = nm.map(nk); free = set(P.index[key != ""]); hit = {}
        rows = list(espn.itertuples())
        for r_ in rows:                                                # exact name; ties -> same team, then who has played
            c = [i for i in free if key[i] == r_.nk]
            if c:
                c.sort(key=lambda i: (team[i] != r_.team, -P.at[i, "gp"], str(i))); hit[r_.Index] = c[0]; free.discard(c[0])
        for r_ in rows:                                                # spelling: unique last name on the same team
            if r_.Index in hit: continue
            c = [i for i in free if team[i] == r_.team and _last(nm[i]) == _last(r_.name)]
            if len(c) == 1: hit[r_.Index] = c[0]; free.discard(c[0])
            else: log["unmatched"].append([r_.name, r_.team])
        on = {hit[r_.Index]: r_.team for r_ in rows if r_.Index in hit}
        size = espn.groupby("team").size(); loose = {}
        for n_, t_ in log["unmatched"]: loose.setdefault(t_, []).append(n_)
        good = set()
        for t_ in size.index:
            mine = [i for i in P.index if team[i] == t_ and P.at[i, "gp"] > 0]
            ov = sum(on.get(i) == t_ for i in mine) / max(len(mine), 1)
            (good.add(t_) if MIN_ROSTER <= size[t_] <= MAX_ROSTER and ov >= MIN_OVERLAP else log["bad_teams"].append([t_, int(size[t_]), round(ov, 2)]))
        for i in P.index:
            pid, t0 = int(P.at[i, "pid"]), team[i]
            if i in on:
                t1 = on[i]
                if t1 == t0 or t1 not in good: continue
                if t1 == prev.get(pid): log["skipped"].append([nm[i], t0, t1, "box newer than ESPN"]); continue
                if not P.at[i, "rostered"] and P.at[i, "gp"] == 0:     # no usable minutes prior (camp and two-way players): wait for his first game
                    continue
                team[i] = t1; joined.pop(pid, None)
            elif t0 != "FA" and t0 in good:
                like = [n_ for n_ in loose.get(t0, []) if _last(n_) == _last(nm[i]) or norm(str(n_).split()[0]) == norm((str(nm[i]).split() or [""])[0])]
                new_ = pid in prev and prev[pid] and (pd.Timestamp(str(upto)) - pd.Timestamp(str(joined.get(pid, 0) or 20000101))).days <= 3
                if new_: log["skipped"].append([nm[i], t0, "FA", "just joined per box score"]); continue
                if like or not nm[i]: log["skipped"].append([nm[i] or str(pid), t0, "FA", f"maybe {like}"]); continue
                team[i] = "FA"; joined.pop(pid, None)
    for i in P.index:
        a_, b_ = P.at[i, "team"], team[i]
        if a_ != b_: log["released" if b_ == "FA" else "moved"].append([nm[i], a_, b_])
    return team, joined, log
