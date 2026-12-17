# Rim deterrence + shots defended (session 67, 2026-12-17) - written BEFORE any result
Context: our own stats.nba.com fetch from a GitHub runner times out (work/data/tracking/fetch_log.txt), but the
gabriel1200/site_Data ROOT files are current through 2026-27 and update daily:
  rimfreq.csv: opponent rim-attempt share (share of opponent FGA at the rim) with the player ON vs OFF court, per team row.
  dfg.csv:     all shots defended (DFGM/DFGA), every season incl. 2026-27.
  rimdfg.csv:  shots defended at the rim (< 6 ft), stops at 2024-25 (the session-10 pass; NOT usable live).
Year = season END year. Traded players: rows combined.
Features (full research bar: games 2015-25, halves 2015-19 / 2020-25, window N-2..N decay .3/.6/1 weighted by def poss,
game diffs with actual minutes, base = box + unrated + .6 res_o + .8 res_d, added with a free coefficient):
 PRIMARY  rim deterrence = -(On - Off) in pct points, shrunk n/(n+k), n = MinOn*MinOff/(MinOn+MinOff), k = 300 (primary)
          and 1000 minutes. Expected sign +. (The user's backlog idea: rim attempts deterred, not just missed.)
 Secondary: all shots defended (DFGA per 100 def poss, centred, k 1000/3000; no sign predicted);
          rim DFGA per 100 (replication of session 10 on today's base; reference only, can't run live).
 Also reported: rim deterrence on top of today's hustle term (2018-25) and on top of rim DFGA.
Pass: lower LOSO, season-clustered t > 2.5, same sign both halves; paired LOSO t reported. Then preseason team backtest.
No model change without the user's OK.
