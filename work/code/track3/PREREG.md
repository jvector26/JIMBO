# Hustle leftovers (session 67, 2026-12-17) - written BEFORE any result
User: run the rest of the untested NBA.com list: screen assists, offensive loose balls / box outs, distance/speed.
Data: gabriel1200/site_Data hustle.csv (fresh pull 2026-12-17), seasons 2017-18..2025-26 -> games 2018-19..2025-26
(9,516), halves 2018-21 / 2022-25. Same construction as code/track_bt.py / code/defl/: per 100 poss (OFF poss for offensive
stats, DEF poss for defensive), season-centred, shrunk poss/(poss+k), k 1000 (primary) / 3000, window N-2..N decay .3/.6/1
(hustle convention), game diffs with actual minutes. Distance/speed: miles per 48 min and average speed, centred, shrunk
min/(min+k), k 500 / 1500 minutes.
Base = box + unrated + 0.6 res_o + 0.8 res_d; each term added with a free coefficient.
 PRIMARY: SCREEN ASSISTS (+).
 Secondary: screen assist points (+); offensive loose balls recovered (+); offensive box outs (no sign predicted);
 miles per 48 overall / on defense / on offense (no sign predicted); average speed on defense (no sign predicted).
Pass: lower LOSO, season-clustered t > 2.5, same sign in both halves; paired LOSO t reported. Then preseason team backtest
only on a pass (hustle-era seasons). No model change without the user's OK.
