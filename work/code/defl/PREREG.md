# Deflections test (session 67, 2026-12-17) - written BEFORE any result
Question (user): do deflections belong in the defensive rating?
History: session 10 tested deflections alone (k1000): t 2.1, failed. Not tested on top of today's hustle term,
nor as non-steal deflections (steals are already in the box part as d_stl).
Data: NBA.com hustle via gabriel1200/site_Data hustle.csv (fresh pull 2026-12-17). Same construction as code/track_bt.py:
per 100 def poss, season-centred, shrunk poss/(poss+k), window N-2..N decay .3/.6/1, game diffs in N+1 with actual minutes
(data/game_minutes.parquet). Games 2018-19..2025-26 (hustle era), halves 2018-21 / 2022-25.
Base = box + 0.6 res_o + 0.8 res_d (+ unrated), as in track_score.py.
Variants (k = 1000 and 3000):
  A  deflections alone (replication)
  B  deflections on top of loose balls + 3PT contests (today's hustle term)   <- the one that decides
  C  non-steal deflections (deflections - steals) alone and on top of lbr+cont3
Expected sign: positive (more deflections -> better team margin).
Pass (research bar): lower LOSO than the comparison model, season-clustered t > 2.5, same sign in both halves.
Then (only if B or C passes) preseason team backtest. No model change without user OK.
