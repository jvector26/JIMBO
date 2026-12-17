# Offensive tracking tests (session 67, 2026-12-17) - written BEFORE any result
User picked 1-3 from the untested list: passing tracking, drives/touches, shooting by closest-defender distance.
Data: NBA.com tracking via github.com/gabriel1200/site_Data, {Y}/player_tracking/{passing,drives,touches}.csv and
{Y}/player_shooting/{very_tight,tight,open,wide_open}.csv; Y = season END year; season totals, one row per player.
Seasons 2013-14..2025-26 available (and 2026-27 to date, updated daily) -> FULL research bar: games 2015-16..2025-26,
halves 2015-19 / 2020-25.
Construction (same as code/track_bt.py except window decay): counts per 100 OFF possessions (features.parquet poss_off),
season-centred, shrunk poss/(poss+k), k = 1000 (primary) and 3000; window N-2..N with the BOX decay (.1,.4,1);
game diffs in N+1 = sum(value x min/48) home - away with actual minutes (data/game_minutes.parquet).
Base = box + unrated + 0.6 res_o + 0.8 res_d (code/track_score.py convention). Each term is ADDED with a free coefficient.
Tests (primary in CAPS; the rest are secondary, reported but a pass there is weaker evidence, ~12 looks total):
 1 Passing: POTENTIAL ASSISTS (+). Secondary: assist points created (+), secondary assists (+), passes made (none predicted).
   Also a swap check: potential assists with the box assist term (f:o_ast) given a free coefficient too.
 2 Drives/touches: DRIVES (+). Secondary: touches, time of possession (no sign predicted; session-50 lead says heavy
   ball use may be over-rated -> if anything negative).
 3 Defender distance: 3PT MAKES OVER EXPECTATION GIVEN DEFENDER DISTANCE (+): 3PM - sum over the 4 buckets of
   3PA_bucket x league 3P%_bucket (season). Secondary: share of 3PA that are open/wide-open (no sign predicted);
   swap check with f:o_3eff given a free coefficient.
Pass (research bar): lower LOSO, season-clustered t > 2.5, same sign in 2015-19 and 2020-25; paired LOSO t reported.
Then (only on a pass) preseason team backtest. No model change without the user's OK.
