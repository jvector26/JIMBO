# Turnovers vs touches (session 72, 2026-12-29) - written BEFORE any result
User: "ball security just penalizes high usage dudes and helps guys who never touch the ball. Shouldn't we adjust turnovers/100 for usage or touches?"
Known before starting: the usage version of this split was run in Sept (code/tov_bt.py): excess and usage-explained turnovers cost the same
(rel 0.00), high-usage interaction t 0.7. Touches ADDED as a separate input failed 2026-12-17 (code/track2). New here: the split on touches.
Data: NBA.com touches (github.com/gabriel1200/site_Data, {Y}/player_tracking/touches.csv, Y = season end year, 2013-14 on), per 100 off
possessions, season-centred, shrunk poss/(poss+300) like the box features. Window N-2..N, box decay (.1,.4,1) x possessions.
Games 2015-16..2025-26 with actual minutes. Base = box + unrated + 0.6 res_o + 0.8 res_d (LOSO about 13.4553).
Split, fitted per window on players with 1500+ window possessions, no look-ahead: turnovers = a + b x touches + rest.
  EXPECTED = W x b x touches (centred); EXCESS = W x o_tov - EXPECTED. They sum to today's ball-security term.
MAIN TEST: add EXPECTED to the base with a free coefficient. The user's idea predicts NEGATIVE (turnovers that come with touches are
  over-charged). 0 = priced right. -1 = forgive them completely.
Pass = lower LOSO, season-clustered t < -2.5, negative in both 2015-19 and 2020-25. Paired LOSO t also reported.
Secondary (reported, weaker evidence):
 S1 full swap: ball security = EXCESS only (no free coefficient beyond the usual base slope) vs base LOSO.
 S2 turnovers per touch (shrunk, 500 touches) in place of o_tov, free coefficient, vs o_tov with a free coefficient.
 S3 low-touch players (bottom 30% of regulars): ball security x low-touch flag, free coefficient (user's idea: negative, their credit is unearned).
 S4 main test with the split on touches + assists.
 S5 main test with the split on usage (repeat of September on today's base).
Only on a pass: preseason team backtest. No model change without the user's OK.
