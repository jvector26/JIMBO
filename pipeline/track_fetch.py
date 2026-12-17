"""Fetch NBA.com player defense-tracking tables from stats.nba.com on a GitHub runner (session 67 probe).

Tables (per season, regular season, totals):
  rim6   leaguedashptdefend DefenseCategory='Less Than 6Ft'  -> DFGM, DFGA, FREQ, DFG%, normal FG%, DIFF (same table as the
         gabriel1200 mirror's {Y}/defense/rimdfg.csv used in session 10)
  ptdef  leaguedashptstats PtMeasureType=Defense            -> DEF_RIM_FGM, DEF_RIM_FGA (tracking 'rim protection')
Writes work/data/tracking/{table}_{season}.csv (season = start year) and appends to work/data/tracking/fetch_log.txt.
Never fails the job: every outcome goes to the log so it can be read from the sandbox after the commit.

Usage: python pipeline/track_fetch.py 2013 2026
"""
import os, sys, time, datetime as dt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "work", "data", "tracking")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
HDR = {"User-Agent": UA, "Accept": "application/json, text/plain, */*", "Referer": "https://www.nba.com/",
       "Origin": "https://www.nba.com", "x-nba-stats-origin": "stats", "x-nba-stats-token": "true",
       "Accept-Language": "en-US,en;q=0.9"}
BASE = "https://stats.nba.com/stats/"


def label(s):
    return f"{s}-{str(s + 1)[-2:]}"


def url(table, s):
    common = (f"Season={label(s)}&SeasonType=Regular%20Season&PerMode=Totals&LeagueID=00&PlayerOrTeam=Player"
              "&College=&Conference=&Country=&DateFrom=&DateTo=&Division=&DraftPick=&DraftYear=&GameScope=&GameSegment="
              "&Height=&LastNGames=0&Location=&Month=0&OpponentTeamID=0&Outcome=&PORound=0&Period=0&PlayerExperience="
              "&PlayerPosition=&SeasonSegment=&StarterBench=&TeamID=0&VsConference=&VsDivision=&Weight=")
    if table == "rim6":
        return BASE + "leaguedashptdefend?DefenseCategory=Less%20Than%206Ft&" + common
    return BASE + "leaguedashptstats?PtMeasureType=Defense&" + common


def get(u, log):
    from curl_cffi import requests as creq
    import requests
    last = None
    for i in range(3):
        for how in ("chrome", "plain"):
            try:
                t0 = time.time()
                if how == "chrome":
                    r = creq.get(u, headers=HDR, impersonate="chrome", timeout=45)
                else:
                    r = requests.get(u, headers=HDR, timeout=45)
                if r.status_code == 200:
                    return r.json(), f"{how} 200 {time.time() - t0:.1f}s"
                last = f"{how} HTTP {r.status_code} {time.time() - t0:.1f}s"
            except Exception as e:  # noqa
                last = f"{how} {type(e).__name__} {str(e)[:120]}"
        time.sleep(3 * (i + 1))
    return None, last


def main():
    s0, s1 = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(OUT, exist_ok=True)
    lines = [f"== run {dt.datetime.utcnow():%Y-%m-%d %H:%M} UTC seasons {s0}-{s1}"]
    for s in range(s1, s0 - 1, -1):  # newest first: the season we need most
        for table in ("rim6", "ptdef"):
            js, how = get(url(table, s), lines)
            if js is None:
                lines.append(f"{table} {label(s)}: FAILED ({how})")
                if s == s1 and table == "rim6":  # first call failed: runner blocked, don't hammer
                    lines.append("first call failed -> stopping")
                    s0 = s1 + 1
                    break
                continue
            rs = js["resultSets"][0] if "resultSets" in js else js["resultSet"]
            df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
            df.to_csv(os.path.join(OUT, f"{table}_{s}.csv"), index=False)
            lines.append(f"{table} {label(s)}: {len(df)} rows ({how})")
            time.sleep(1.5)
        if s < s0:
            break
    with open(os.path.join(OUT, "fetch_log.txt"), "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
