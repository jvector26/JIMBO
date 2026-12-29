# JIMBO handoff: current state (read this first)
JIMBO = judgment-induced model for basketball outcomes. NBA 2026-27 player ratings, minutes, team win totals, playoff odds,
game odds, nightly in-season updates. Updated 2026-12-02 (session 64: player page -> This season | Rating; session 62: player comps shipped + comps/outlook display; session 60: wins added team share by on/off; session 59: box score page; session 58: box game score; session 57: five ratings; session 56: sliders-moved notice; session 55: Box wins vs proj column; session 54: DTD what-if toggles on the game page; session 50: four fundamentals tests, all fail; session 48: learning-speed check; session 47: historical lines test; session 38: consistent availability; session 35: matchups tab removed, injury box; session 34: NO MORE ZIP; everything lives in the repo, sandbox tree in work/). 
Full history of every test and decision: RESEARCH_LOG.md (1,650 lines; don't read it whole:
`grep -n "^## " RESEARCH_LOG.md`, then read the section you need).
Design spec (Claude Doc): https://claude.ai/code/artifact/e5eebcf8-5649-4c33-b974-23aa18e5c675
To start a chat: say "continue JIMBO". Claude attaches jvector26/JIMBO, runs work/setup.sh, reads this file (repo CLAUDE.md says the same).
The claude.ai project doc HANDOFF-3.md only points here; this file is the one source.

## SESSION 72 (2026-12-29, user: ball security punishes high usage / flatters non-handlers; "Both!") -- TEST FAILS, DISPLAY SHIPPED
Touches split fails the bar (t -1.9, right sign in both halves, paired t -0.3; RESEARCH_LOG "TURNOVERS VS TOUCHES"; retest after 2026-27). Model unchanged.
Display: bar renamed **Turnover cost** (key still ball_security); new line **Ball security for his role** = expected - actual TOV per 100, expected =
league + .080 x (FGA+.44FTA vs lg) + .190 x (AST vs lg) (code/tovtouch/role_fit.py: 2021-25, 1500+ poss, R2 .62, y2y r .74). Not in the rating.
Shown under the bars on This season (rank among 500+ poss) and in the Turnover cost drill-down on Rating (last season, 1500+ poss).
Known lean: top offensive rebounders (mostly bigs) run ~0.35 worse than expected (offensive fouls, screens).
Code: tools/turnover_role_patch.py (applied to site AND template; do not reapply). Test: work/code/tests/turnover_role_test.py SITE_DIR. "Build 12-29".

## SESSION 71 (2026-12-27, user: players shown as "p1642578") -- BUG FIX
Players who first play after the opener are added by nightly.py with key p<id>; their name was hardcoded blank, so the app showed the key and
injury-report matching (by name) could never hit them. Now the name comes from the latest box score. Fixed: John Ukomadu WAS, Zack Austin CLE,
Tyreke Key TOR, Jonas Aidoo UTA. No rating or minutes changes. Their position is still the 3.0 (SF) placeholder.

## SESSION 70 (2026-12-26, user: "How are we picking up roster changes? Gary Trent Jr ... still showing a buck" -> "let's do this fix") -- SHIPPED
In season a player's team used to be the team he last PLAYED for (games before today): moves a day late, non-playing movers never moved,
released players kept minutes. Now pipeline/rosters.py, every run: ESPN rosters (nba_fetch.py rosters -> live/2026/rosters.csv + rosters_hist/)
> latest box score listing him, played or not, today's finals included > old rule. Safeguards: ESPN file must have all 30 teams (else the old
file is kept, usable for 3 days); a team's list needs 12-24 names and 60% overlap; box beats ESPN when ESPN shows his previous team or nothing within
3 days of joining; a possible spelling match is never released. Unrostered-at-opener players with 0 games are NOT added until they play (their
preseason minutes are inflated camp/two-way numbers). Released = FA, kept in latest.json (the app falls back to the preseason team for anyone missing).
Movers keep their old-team usage until a game for the new team counts; then the old rule applies (n restarts, preseason role prior): backlog item
"traded players' minutes prior" is still open and now visible (Trent: ~12 -> ~22 min/game prior). Ratings untouched. Log: latest.json "rosters".
First run: moved Trent MIL>POR, Nnaji DEN>LAC, McCullar NYK>TOR; released 10 (Plumlee, Oweh, Terry, Bradley, ...). Biggest win changes POR -1.2, OKC +0.8, MIL +0.6.
Test: python3 work/code/tests/rosters_test.py.

## SESSION 69 (2026-12-22) -- PROJ WINS ADDED COLUMN SHIPPED (display only) + 3PT CALIBRATION RESEARCH (nothing changed)
Players tab > Projection: **Proj wins added** replaces the Season column and is the DEFAULT SORT (was Overall). User: "projected player rating
adjusted for workload, shown as wins". = r.tot x r.min / 48 x pace / 100 / 36.7 (projWins; r.min = minutes left in season, vs an AVERAGE player,
same points per win as Wins added). Recomputes with sliders / edits. Chosen by Claude, not confirmed by user: rest-of-season minutes, so injured stars
drop (Kawhi 89 min left = #120). User rejected a replacement baseline and a points-per-game version.
USER RULE: keep a PURE season rating and a PURE forecast rating; no blended / "steadied" rating (offered, declined). No season stats in Projection.
Code: tools/proj_wins_patch.py (applied to site AND template; do not reapply). Test: work/code/tests/proj_wins_test.py SITE_DIR OUTDIR. "Build 12-22".
3PT research (Bones Hyland): RESEARCH_LOG "3PT CALIBRATION"; code/three/ (steady.py + lib3.py = the declined steadied rating, illustration only).

## SESSION 67 (2026-12-17, user: do we use deflections? "let's check it") -- RESEARCH ONLY, NOTHING CHANGED
Deflections retest fails (RESEARCH_LOG "DEFLECTIONS RETEST"; code/defl/). Mostly steals (corr .89); nothing left on top of
the hustle term. Not in the model; no retest needed unless a new angle comes up.
Then (user picked 1-3 of the untested NBA.com list): passing tracking, drives/touches, defender-distance shooting -> all fail
(RESEARCH_LOG "OFFENSIVE TRACKING"; code/track2/). Then the rest (screen assists, off loose balls / box outs, distance/speed) -> all fail (RESEARCH_LOG "HUSTLE LEFTOVERS"; code/track3/).
The whole NBA.com hustle + tracking list is now tested (only rim DFGA passed, still blocked: no 2025-26 data in the mirror).
Follow-ups (user: too black and white?): open-3 preseason veto not beyond chance (t +1.0); joint ridge bundle of all
candidates fails (full era -0.0128 LOSO, paired t -1.5; hustle era worse). Open-3 share = retest after 2026-27. Fetching rim DFGA
ourselves FAILS: stats.nba.com times out from GitHub runners (pipeline/track_fetch.py kept, workflow removed). Rim deterrence
(mirror rimfreq.csv on/off, current) tested instead: fails (RESEARCH_LOG "RIM DATA FETCH"; code/rimdet/). Rim DFGA replication
still a narrow pass (t 2.55), still no current source.

## SESSION 66 (2026-12-15, user: filter the Players tab on rookies; approved plan "ship it") -- DISPLAY ONLY, SHIPPED
Players tab filter row gets a **Rookies** toggle (#rkf, aria-pressed; black when on). Works in Projection, This season and Top games,
stacks with team / position / search (name search included). Turning it on sets the minutes filter to Any (restored on turning it off
if left at Any). Rookie = isRook(p): no seasons in D.hist and not a returner (p.rt), same rule as nbaPast on the player page;
in-season signings (seasonPrep, note 'joined in season') count only if unrated: p.nr = r_pre equals the most common r_pre (the flat
unrated value, -4.53 now). 12-15: 76 rookies (73 preseason + 3 nameless call-ups shown by key, e.g. p1643113 CLE); Omier/Broome/Lovering
correctly excluded. Code: tools/rookie_filter_patch.py (applied to site/index.html AND work/code/dash_v2.html; do not reapply).
sw.js jimbo-f6ad4d1df9, footnote "Build 12-15". Test: work/code/tests/rookie_filter_test.py SITE_DIR (phone + desktop, no errors/overflow).

## SESSION 65 (2026-12-05, scheduled refresh failed 3x; user: "Try again? What happened?" -> "Fix and rerun") -- BUG FIX, gh ba35090
- nightly.py day_games() crashed KeyError: nan: NBA Cup semifinals 2026-12-08 sit in schedule.csv as kind=reg with home/away blank (TBD),
  and 12-08 entered the 3-day upcoming window. Fix: skip rows with missing home/away in day_games(). Run 47547638397 + deploy OK, asof 2026-12-05.
- Dec 8 shows 0 games in upcoming until the semifinal teams are set. Also 22601227 (12-10, PHI vs blank) is a TBD Cup consolation game.

## SESSION 64 (2026-12-02, user: Projection and Career tabs "all jumbled up"; approved plan "ship it") -- DISPLAY ONLY, SHIPPED
Player page tabs This season | Projection | Career -> **This season | Rating** (pvTab 'season' | 'rating'; default season if gp>0).
Header (all tabs): Overall (rank), Season rating (in season, ZP sr; sub = rank by points added), Adds to team (.cards.pvhc).
Rating tab order: cards (box off/def, lineup off/def, minutes left) + fivenote -> Strengths and weaknesses (own section .pvsk) ->
Rating by season chart (#pvChart; Show = Total / Offense vs defense / Lineup effect, plus the picked skill; Age adjustment and the
11 per-skill options removed from the menu; pvMode resets to 'all' on a new player) -> Comps (one section: Closest comps + Next three
seasons, .cmpblk h4s; outlook now always shown when data exists, not tied to the chart mode) -> folded <details class="pvsec pvfold">:
How the 2026-27 rating is built, Season by season (table, columns follow Show), Where the rookie baseline comes from.
Fold state pvFold (cleared per player, survives re-renders; capture 'toggle' listener). Skill drill-down (projection bars) has
"See <skill> by season" (data-pvmode) -> sets pvMode, re-renders, scrolls to #pvChart. Claude.ai dashboard (SEASON false) = header + Rating, no tabs.
Code: tools/player_page_restructure_patch.py (applied to site/index.html AND work/code/dash_v2.html; do not reapply). sw.js jimbo-7ca3e2fe63,
footnote "Build 12-02". Tests: work/code/tests/player_page_test.py URL OUTDIR (new; tabs, section order, fold survives re-render,
see-by-season, phone + desktop, no errors/overflow); comps_view_test + skill_drill_test updated to the Rating tab / h4 comps headers.
All clean, plus season_collapse, box_score, wx tests. Claude.ai artifact NOT republished.

## SESSION 63 (2026-12-01, user: "What's in his season rating" is unwieldy; collapse it like strengths and weaknesses, drill-down for detail) -- DISPLAY ONLY
This season > "What's in his season rating" is now: Offense / Defense (+ league re-centering if >= 0.005) totals line, then one bar per skill
(11, best to worst, same .skr/.skf look as Strengths and weaknesses), tap a bar -> per-stat table (His season per 100 + count, League, Pts) +
only the notes that apply to that skill (accuracy / non-rim volume / on-court rows). Short section note. Drawers are pre-rendered <li class="skd sbx"
data-sskd hidden>; skToggle handles data-ssk (just flips hidden); open set pvSeaSkOpen (cleared on player change, survives re-renders).
Code: tools/season_collapse_patch.py (applied to site/index.html AND work/code/dash_v2.html; do not reapply). sw.js hand-bumped jimbo-7b85f3a555,
footnote "Build 12-01". Tests: work/code/tests/season_collapse_test.py SITE_DIR (new; bars sum to sr, open/close, no overflow phone+desktop);
skill_drill_test.py now uses .sk:visible / .skd[data-skd] (the season pane's hidden .sk came first). Both clean. season_breakdown_test.py is
obsolete (looks for the old .sbx table).

## SESSION 65 (2026-12-07, user: how is AD's comp term +0.17 built; why 50 comps) -- RESEARCH ONLY, model unchanged
AD trace: cp = shrunk weighted mean of 50 comps' residuals; weight = exp(-d2/median d2) x comp's NEXT-season minutes; simple mean +0.045,
similarity-only +0.122, minutes-only +0.247, both +0.366, x n_eff/(n_eff+50) = 0.466 -> +0.171 (reproduced exactly). Flag (not acted on):
next-season-minutes weighting is outcome-side (corr with residual .48 in AD's comps) -> favours comps who stayed healthy.
K x SHR grid (RESEARCH_LOG "COMPS: K x SHRINK GRID"): nothing beats shipped 50/50 (best K50/S10 8.567 vs 8.581, t -0.9/-1.0). Kept.
SHIPPED same session (display only, model unchanged): Closest comps table gets a Weight column (season's share of the kernel weights =
similarity x next-season minutes) + note "These 5 carry X% of the weight" + "All 50 comps" drill-down (profile-distance order, his own
earlier seasons shaded with *, "Show top 5" back; pvCmpAll resets per player; redraws #pvCmp only). Age column hidden on phones (hide-s) to fit.
comp_prod.py writes top[...,weight] + all [name, s, age, before, then, weight, own] (cp/top/fut verified identical, 377 players);
build_dashboard.py packs cmp[k].all compact (name idx into top-level cmpn, weight per mille, 1 dp); payload 2.36 -> 2.93 MB (gzip 1.42 -> 1.59).
Payload = live dash.json + new cmp/cmpn only (chain rerun pinned DEPTH_DATE=20261020 differed only in meta.py_sim jitter, so spliced).
Tests: comps_view_test (now clicks the drill-down; AD added), player_page, skill_drill, test_dashboard.js, ui_edit_test_db clean.
+ Closeness column (same session): 100 x 2^(-d / M), d = profile distance, M = median distance over every player's 50 comps (2.88)
-> 100 identical, 50 typical comp, comparable across players (role players' best comps ~55-65; Wemby's 14-30, unique). Display only (the
kernel weight still uses each player's own median d2). comp_prod all[7] / top[6]; payload row [.., own, closeness]. Phones: Change column
hidden too (hide-s) and short names capped at 6.2em with ellipsis so the table fits an iPhone 13 (SE still scrolls sideways a little).
Rank-number variant tried and dropped (user wanted a score, not a rank). Also fixed: the first push's work/dashboard.html carried the old
template around the new payload; now rebuilt from the current template (site was always fine; it builds from code/dash_v2.html).
iPhone SE: comps table scrolls sideways ~50 px (was ~40). season_breakdown_test is STALE (fails on the live site too: looks for
the old 'season' tab removed in session 64) -- fix or retire. Artifact not republished.

## SESSION 62 (2026-12-01, user: comps question -> "start investigating" -> "executive call to ship this anyway" + comps in player view + 3-season outlook in Career) -- MODEL CHANGE SHIPPED (user call, fails the bar)
PLAYER COMPS added to the 2026-27 projection on top of the age curve. Test (RESEARCH_LOG "PLAYER COMPS"): preseason backtest 8.614 -> 8.581,
both halves, 7/11 seasons, t -1.5/-1.7 (< 2.5 bar); user shipped it anyway as a judgment call. Mean reversion / comps-alone / ridge variants all WORSE.
Code: code/comps/comp_frame.py (-> data/comps_frame.parquet + comps_meas.parquet, not tracked, ~5 s from features) -> code/comps/comp_prod.py
(-> data/comps_2026.json, TRACKED, git add -f). Per player with 500+ min in 2025-26: 50 nearest past player-seasons at age +-1 (profile: window
rating, box o/d, lineup, 11 skill groups, height, usage, 3PA rate, mpg, minutes, trend, seasons; pool seasons <= 2024); cp = shrunk kernel mean
of comps' residual vs a per-age-group a + b x window fit (n_eff/(n_eff+50)); rating units (post-slope). project.py: rec["comp"] = cp, aging =
SLOPE x bin + cp, off/def +cp/2 (env COMPS=0 = off). cp sd 0.15, range -0.39..+0.50 (Luka +0.50, SGA +0.43, K. George +0.35; Fleming -0.39,
Coward -0.36, Eason -0.35). Preseason team wins moved <= 0.8 (NYK -0.8, PHI/LAL +0.6); nightly forecasts moved <= 0.3.
Payload: players[].ag = age bin only (pre-slope), players[].cp = comp term (pre-slope); top-level cmp {k: {top: [[name, season s, age next,
window then, measured s+1] x5 OTHER players], fut: [[k, change vs year 1, share still playing 250+ min, n] for 2027-28..2029-30]}}.
Page (code/dash_v2.html + site): engine ag = SL x (p.ag x S.age + p.cp) (age slider does NOT scale cp); preBox adds cp; Projection tab build
table splits "Age adjustment" and "Player comps" rows; new "Closest comps" section (compsHTML; phone short names/labels); Career chart chartSVG(...,
fut): grey dashed outlook bars '28-'30 in All / Offense-vs-defense modes = today's model rating (r.mtot) + comps' measured change from their year 1
(survivors only, shrunk n_eff/(n_eff+10)) + note listing values and survival shares. Display only, not part of the model. LeBron etc. with <5
comps per year get no bars. Rebuilt chain pinned DEPTH_DATE=20261020, state/2026, app (sw jimbo-<payload hash>). Tests: code/tests/
comps_view_test.py URL OUTDIR (new; phone + desktop clean), season_breakdown_test, skill_drill_test, test_dashboard.js, ui_edit_test_db all clean.
Artifact (claude.ai preseason dashboard) NOT republished. Rebuild comps each summer (pool +1 season).
FIX same day (user asked why Kel'el Ware's 5 shown comps all rose ~2): the top 5 were ordered by kernel weight, which includes the comp's
NEXT-season minutes, so risers were shown first (mean shown change +0.29 -> 0.00 after fix). Now ordered by profile distance; cp/fut unchanged.
Ware: 50 comps changed +0.79 on average vs +0.62 expected from age group + pull to average -> +0.17 extra, shrunk x0.47 (n_eff 44) -> cp +0.08.
SESSION 62b (2026-12-02, user: "show the three-year projection as more of a probabilistic analysis") -- DISPLAY ONLY, model unchanged.
code/comps/comp_fut.py outlook(): per player and horizon k = 2..4, comps' year-1 -> year-k change distribution (weighted q10/25/50/75/90
among comps still playing 250+ min, shifted so the mean = the shipped shrunk center) + share still playing. comp_prod.py now writes
fut = [k, center, alive_raw, n, q10, q25, q50, q75, q90, p_out]; p_out = recalibrated chance of <250 min (logit: 0.077 + 0.829 logit(p)
+ 0.156 [k=3] + 0.271 [k=4]; comps under-predict dropouts ~5 pts). cp/top/center verified identical to the 12-01 file.
Calibration (comp_fut_check.py, N 2008-21, no look-ahead, 11,661 rows): survivors below q10/q25/q50/q75/q90 = .09-.11/.24-.27/.50/.74-.75/.90
at every horizon; in 10-90 band 77-80% at every age group; still .79-.80 when year 1 is a preseason estimate instead of actual.
Out-of-rotation recal beats raw out-of-sample both directions (Brier .1490 -> .1438, .1396 -> .1374).
Page: Career chart future slots = light band q10-q90 + dark band q25-q75 + hollow dot at median (base = r.mtot); new outlookHTML table
"Next three seasons, from his comps" (Bad 10% / Below 25% / Typical / Above 75% / Great 90% / Out; 25/75 hidden on phones).
Year-4 percentiles rest on fewer comps and can be lumpy (e.g. Eason's 2029-30 low end above 2028-29's).

## SESSION 61 (2026-11-29, user: "under This Season, add all the box and counting stats that contribute to the season rating") -- DISPLAY ONLY
Player page > This season gets two sections after "Season rating, night by night": "What's in his season rating" (all 18 box features
grouped by skill, Offense/Defense subtotals: his season number + count, league number, points per 100; rows sum to sr give or take
rounding, max 0.03) and "Season totals" (G/GS, MIN, PTS, TS%, FG, 3P, rim, non-rim 2s, FT, unassisted makes, AST, TOV, OREB, DREB, STL,
BLK, PF, +/-, possessions). Data: nightly.py writes players[].sc (SL x W x raw centred feature, model order) + .sx (counts, sxl.cols
order; totals over the SAME games as sr) + top-level sxl {cols, feats, k (league re-centring, ~0.002), lg (league per-100 + pcts)}.
latest.json 205 -> 290 KB. Found: gamelog.json can run one night ahead of sr (gamelog includes games ON the asof date, the rating
uses date < asof), so totals come from sx, not the game log; the note says so when they differ. Code: tools/season_breakdown_patch.py
(applied to site/index.html AND work/code/dash_v2.html; do not reapply; classes sbx/sbf/sbh/sb1/stot -- NOT skf, which is the skill-bar
fill). sw.js jimbo-0091c876157, footnote "Build 11-29c". Test work/code/tests/season_breakdown_test.py SITE_DIR (needs a latest.json with sc).

## SESSION 60 (2026-11-29, user: "How is Jaden McDaniels third in wins added?") -- TEAM SHARE BY ON/OFF, gh 027c5dc
Diagnosis: not a bug. McDaniels 51.3 pts = box 32.5 (season box +2.39; his 0.18 is the overall rating with preseason lineup parts)
+ 18.8 team share (MIN leftover +1.38 per 100 player-poss, 3rd; he has the 4th-most poss, Edwards 271). Box-only he was 14th.
Change (user picked "split the residual by on/off"): model/jimbo_update.team_adjusted_pa(st, b, team_margin, lam). Stint-side residual
= actual margin - own five's box points (b x poss / 100); per team, ridge of residual per 100 (weight poss) on its players + an
unpenalised team intercept, lam = cfg lam (6000, the in-season RAPM penalty). Credit = box + beta x poss/100, rest of the team's
leftover by poss -> rosters still sum to real margin (max team diff vs old 0.4 = rounding). Traded players credited per team from
that team's stints (old code split by seconds). lam -> inf = old even split. nightly.py calls it; sNote text updated in site/index.html
+ work/code/dash_v2.html; sw.js jimbo-0091c876155, footnote "Build 11-29". wx_test clean.
RESULT (11-29 data): McDaniels does NOT drop: 51.3 -> 56.5, still #3. MIN is +8.6/100 better (residual) with him on than off; Bones
Hyland -17.1 on/off, 33.3 -> 26.4. Top: Wemby 121.7 -> 137.0, Luka 84.8, McDaniels 56.5, Towns 47.0 -> 55.1, Flagg 44.0 -> 53.5;
Sengun 47.9 -> 46.1, SGA 49.2 -> 44.5, Tatum 47.3 -> 40.5. corr old/new .98, sd change 3.5 pts. lam 2000 moves much more (Caruso,
Dyson Daniels, P. George up). Not tested vs outcomes (display only). Opponent quality is not adjusted in the stint residuals.

SAME NIGHT (user: "adjust for opponent on/off"): team_adjusted_pa is now ONE league-wide ridge: stint y = 100 x (A margin - (A box
- B box) x poss/100) / poss, +1 A players, -1 B players, unpenalised team intercepts (+A/-B) + home court, lam 6000. Barely moves:
corr .999 with the own-team version, sd 0.7 pts. McDaniels 57.9 (#3), Wemby 138.8, Luka 84.4, Towns 54.1, Tatum 43.3. sw.js
jimbo-0091c876156, footnote "Build 11-29b".

## SESSION 59 (2026-11-24, user request, display only) -- BOX SCORE PAGE: tap a final on a past Tonight day
Tonight tab > step back to a past day > tap any final ("Box score ›") -> both teams' box scores, away then home: MIN PTS REB AST STL BLK
TO FG 3P FT PF +/- GS (GS = box game score, session 58). Default sort minutes, most first; tapping a header sorts BOTH tables, tap again
reverses (sideways scroll kept). Team totals row + FG/3P/FT %, "Didn't play" list with reasons, S = starter, JIMBO / line / final strip
under the score. Name column sticky; full names on desktop, "F. Last" on phones. Tap a player = his page with that game open; Back returns.
Data: pipeline/season_log.py now writes gamelog.json col "pf" (personal fouls = max "(n PF)" in play-by-play foul text; team mean 21.7)
appended AFTER gsd, plus "n": {player_id: name} for every boxed player (63 played players had no name in dash/latest). gamelog.json
committed once by hand with pf + names (gso/gsd carried over); the nightly rebuilds it from here.
Code: tools/box_score_patch.py (applied to site/index.html AND work/code/dash_v2.html; do not reapply): openBox()/renderBox()/bxIndex(),
shares the #gv overlay (bxKey; closeGame, popstate, Escape, bottom nav handle it). sw.js jimbo-0091c876154, footnote "Build 11-24".
Test work/code/tests/box_score_test.py SITE_DIR (iPhone 13 + desktop: no page errors, no page overflow; game_score_test still clean).

## SESSION 58 (2026-11-23, user request, display only) -- BOX GAME SCORE: game log column, Players "Top games", Tonight "Last night's best"
Game score = one game's box line through the model's feature weights x slope, in POINTS added to the margin vs an average player in the
same possessions; offense (gso) and defense (gsd). Count form of partial_features(shrink=False): each feature rate there is 100*X/poss, so a
game's part is SL*W*(X_game - league_rate*poss_game/100), league rates + centring from the season to date (old games shift slightly each night).
Shooting = makes above league rate on his attempts. Exact check (11-23): a player's games sum to his raw season box O/D rating x off/def
possessions / 100 (max diff 3e-5); vs the nightly sr x sp / 100 corr 0.99996, mean |diff| 0.07 pts (sp averages the two possession counts).
Lineup part not included. Single-game sd 2.3 pts (2.8 at 20+ min). Season best 11-23: Wembanyama vs DAL 11-04 +16.8 (O +10.6, D +6.2).
Code: model/jimbo_update.game_scores(); pipeline/season_log.py appends cols gso, gsd to every played gamelog.json row (reads
state/season_parse parquet written by nightly.py in the same job; try/except, null if missing). App via tools/game_score_patch.py (applied to
site/index.html AND work/code/dash_v2.html, do not reapply): player-page game log GS column + Game score / GS offense / GS defense in the
tap-open detail; Players tab third view "Top games" (#gTbl, gameScores()/renderTopGames(), header sort Off / Def / Game score, tap again to
reverse, team filter = team he played for that night, row tap opens his page with that game open); Tonight tab bestNightHTML(): "Last night's
best" (top 5, latest night in gamelog) on the Tonight view, "Best games that night" on past days. gamelog.json now also loads on Tonight
(seasLoad -> seasAfter repaints). sw.js jimbo-0091c876153, footnote "Build 11-23". Test work/code/tests/game_score_test.py SITE_DIR
(iPhone 13 + desktop: no page errors, no overflow). gamelog.json 315 -> 365 KB.

## SESSION 57 (2026-11-22, user request, display only) -- FIVE RATINGS, SHIPPED gh 0eee1af
Every player summary shows Overall, Box offense, Box defense, Lineup offense, Lineup defense (player page cards, Players >
Projection table columns Box O / Box D / Lin O / Lin D, team roster on wide screens). Box parts include this season's box update,
split O/D by the nightly (latest.json players[].u = [box O, box D, lineup net]); lineup parts are preseason; this season's lineup
update stays one net number, shown in the "Overall also includes" line with age and league re-centering. Ratings unchanged.
Code: model/jimbo_update.py (box_delta_o/_d), pipeline/nightly.py (u field), tools/five_ratings_patch.py (already applied to
site/index.html + work/code/dash_v2.html; do not reapply). sw.js jimbo-0091c876152, "Build 11-22". Nightly dispatched after push:
474 of 527 players carry u; Wembanyama u = [+0.28, +0.03, +1.51]. Left alone: This season leaderboard, game page, Career tab.
Push note: the first add_repo push attempt in a session can be refused by the session's permission check; retrying after the
user explicitly asks to fix it worked (2026-11-22).

## SESSION 56 (2026-11-20, user request, display only) -- SLIDERS-MOVED NOTICE
Why: user saw MIL-POR card "POR by 11.5" but the vs Vegas log had 12.2. Not backdating: the app's Tonight cards apply saved sliders,
the nightly never reads sliders. overrides.json has off_rebounding 0.2 + def_rebounding 0.2 since 11-06 (user did not know). With
them at 1 the app cards match the logged margins exactly (11-18, 11-19 replays). User: keep the design, just make it visible.
Shipped: yellow banner under the header on every tab ("Sliders moved: ... Forecasts and Tonight cards use them; the vs Vegas record
uses the default model. Show sliders" -> opens Model settings) + "your sliders" tag on Tonight card JIMBO lines. Hidden at defaults.
Code: slMoved()/renderSlWarn() next to renderSetSum; applied to site/index.html AND code/dash_v2.html by tools/slider_warn_patch.py
(do not reapply). sw.js jimbo-0091c876151, footnote "Build 11-20". Phone + desktop: no page errors, no overflow.
Sliders themselves NOT changed (still rebounding 0.2). Project note: claude/tonight_card_vs_log_2026-11-20.md.

## SESSION 55 (2026-11-17, user request, display only) -- BOX WINS VS PROJ column on the Players "This season" leaderboard (app only)
Column "Box vs proj" (after Wins added; also on the player-page summary line as "Box wins vs proj"). Value = (season box rating sr -
preseason box rating) x his possessions sp / 100 / PPW (36.7). Preseason box = M.slope x (sum of dash.json p.f + p.ag) + p.rt: box part
of the projection with age + returner adjustments, NO lineup part, NO hustle (sr has neither), default weights (not the sliders).
Re-centred client-side so the possession-weighted gap over everyone with a value is 0. Rookies / anyone without p.f (p.fx, in-season
signings) = blank (user picked option a). Grey = not qualified (srQual: 15+ min/g, half the team's games); sorting by it lists qualified only.
Why box-to-box (user agreed after a bias check on 11-17 data): full preseason rating x poss vs team-adjusted points added had slope 0.69
(0.53 within team), stars -0.8/100, C -0.76/100, league offset +372 pts: the preseason lineup part vs the even per-possession team share
don't match. Box vs box: slope 1.05, buckets -0.04..+0.36/100, positions -0.08..+0.32/100. Rookies as a group: sr -1.33 vs formula -2.87.
Does NOT add up with Wins added (no team adjustment). 11-17 top: Wemby +1.0, D. Mitchell +0.9, Curry +0.9, Luka +0.9; bottom Buzelis -0.7.
FIX same day (user): season leaderboard headers now reverse on a second tap (sAsc; blanks stay last); sort arrow shows ▴ when ascending (also Projection view). sw.js jimbo-0091c876150, footnote "Build 11-17b".
Phone fit: GP column now hidden on phones (hide-s) and .stab cells 3px padding / 15px numbers under 430px (table was 34 px too wide).
Code: preBox()/wxOf() next to PA in code/dash_v2.html (template) and site/index.html; test code/tests/wx_test.py SITE_DIR (iPhone 13 +
desktop: no page errors, no overflow). sw.js hand-bumped jimbo-0091c87614f, footnote 'Build 11-17'. claude.ai dashboard unaffected (SEASON false).

## SESSION 54 (2026-11-16, user request, display only) -- DAY-TO-DAY WHAT-IF TOGGLES on the game page (app only)
Game page gets a "Day-to-day players" section (below Expected rotations, above Context; moved same day at user request, sw 14e, 'Build 11-16b'): each DTD player has In / 50-50 / Out buttons plus a
swing line "PHI win chance: 48% if he plays (31 min) · 46% if he sits · swing 2 pts" (other DTD players held as set). In = his
minutes when playing (z.mc), same as the existing "plays" scenario; Out = 0. Toggles redraw the whole game page (header, waterfall,
rotations). Page-only state GVF, never saved, cleared when the game page closes or switches game; Tonight cards and the pregame
vs Vegas log keep the 50-50 number. Code: gameStrength(force)/tonightGames(list,day,force)/allGames(force), rot entries carry dk
(is DTD), dtdHTML(g). Applied to site/index.html AND code/dash_v2.html by tools/dtd_toggle_patch.py (do not reapply).
sw.js jimbo-0091c87614d, footnote 'Build 11-16'. iPhone 13 + desktop: no page errors, no overflow, cards unchanged after toggling.
Found, NOT changed: Embiid 11-16 swing only 0.6 pts of margin: rated +1.0 now, and with him out PHI's healthy pool is under 240 so
trim240 scales everyone up (Maxey 36 -> 41 min) instead of filling from the bench. Same scale-up applies inside the 50-50 average.

## SESSION 53 (2026-11-16, user request, display only) -- WINS ADDED column on the Players "This season" leaderboard (app only)
Wins added = points added / PPW, PPW = 36.7 = points of season margin per win (team seasons 2023-24..2025-26, wins above .500 regressed
on total margin through the origin; 90% boot 35.4-38.1). Rises with scoring: 2014-15 ~30-31, 2014-24 pooled 33.9. Same baseline as points
added (AVERAGE player; user explicitly does not want replacement level). Sortable (same order as points added), also on the player
page summary line, explained in sNote. Constant PPW sits next to sSort in site/index.html AND code/dash_v2.html (template patched too).
Wemby 11-16: +82.6 pts -> +2.3 wins. iPhone 13 + desktop: no overflow, no page errors. sw.js jimbo-0091c87614a. Recompute PPW each summer.
SAME SESSION, user ("a more realistic wins added"; MIL players summed -3.3 wins at 1-13): TEAM ADJUSTMENT. Box points added explain only ~60%
of team margins (all 30 teams: actual = 1.62 x box sum, corr .84). nightly.py now writes per-player "pa" = box points added + share of the
team's leftover (actual total margin - its players' box sum) by possessions for that team (traded players split by seconds). Rosters sum to
real margin (MIL -5.2 wins). App: Points added + Wins added use pa (fallback sr*sp/100); Season rating stays box-only. Sharing by possessions
spreads the leftover evenly, not to who earned it (Wemby 2.3 -> 2.5; Giannis 1.2 -> 0.9). sw.js jimbo-0091c87614b.
BUG FIX same session: position filter 'C' returned nobody (one-letter value was read as a group code G/W/B); now 'GWB'.includes(pf). sw.js jimbo-0091c87614c.

## SESSION 52 (2026-11-15, user request, display only) -- ROLLING 7-DAY ATS CHART on the vs Vegas tab (app only)
New chart "Against the spread, last 7 days" after the t-stat chart + its note, before calibration. Per game day: games in the trailing 7
calendar days pooled (w/(w+l), vgStats rule: pushes and JIMBO = line excluded). Magenta = all games; faint magenta = gap 3+ (from 5
decisions); ink = season so far; solid 50% reference. NO 52.4% break-even line (user: does not bet, Vegas is the yardstick).
vgChart series now take op (opacity). First read: Nov 8-14 31-18 (63%), gap 3+ 13-5; season 96-91 (51%). sw.js hand-bumped jimbo-0091c87613b.

## SESSION 51 (2026-11-13, user: calibration chart 30-40% bucket, 3 of 29 home wins: important or noise?) -- RESEARCH ONLY, NOTHING CHANGED
RESEARCH_LOG "CALIBRATION CHART: THE 30-40% BUCKET"; code/calib/. Real (p ~.002, ~.02 after 10 buckets) but NOT a JIMBO flaw: spread over 17 home
teams, and the line said 33% on the same 29 games. Both JIMBO and the line are too timid this season (margin slope 1.23 / 1.24; favourites crushing).
History (preseason ratings, first 175 games 2014-25): 30-40% bucket 84/226 = 37% vs 36% said; no season near 3/29. RECHECK live_slope.py ~game 400.

## SESSION 50 (2026-11-11, user picked 4 ideas from a brainstorm: young-player drift, hole in the lineup, transition, garbage time) -- RESEARCH ONLY, NOTHING CHANGED
RESEARCH_LOG "FOUR FUNDAMENTALS TESTS"; code/fund/ (PREREG.md with expected signs was committed before any result). ALL FOUR FAIL THE BAR.
Garbage time out of the box stats: +0.0035 (worse, t +1.4). Transition (own volume, on-court offense, on-court defense): offense has the WRONG sign
(t -2.6 / -2.5), defense right sign but LOSO -0.003 (paired t -0.5); opponent transition frequency allowed is the best variant (coef t -3.4 both halves,
LOSO -0.009, paired t -1.5). Hole in the lineup: lead-handler coverage +1.7 pts (t 2.9) but halves +0.2/+4.9 and paired t -1.0; rim protector nothing;
most of the raw effect is the known depleted-team / over-rated-replacement finding. Within-season drift for rookies / second-years: none (pregame +0.0009;
rookie drift -1.2, wrong sign). LEAD (post hoc, needs a pre-defined test): shot-creation / usage burden (handler coverage at the 70th pct survives the
depleted-team control, +2.8 t 5.7 both halves; ball-security coverage NEGATIVE t -6.8) -> test "usage sum of tonight's active players vs 100%".
The brainstorm list also had, untested: G League / overseas prior for call-ups, opponent-adjusted in-season box, live-ball vs dead-ball turnovers,
assists by shot type, B2B x age and minutes-load fatigue, game-specific spread for win probability, coaching (B3).

## SESSION 49 (2026-11-11, user: OKC-POR showed final 0-0) -- BUG FIX, gh fc3dfc2
pipeline/nightly.py: done = date < asof AND status == 3. A late tip still live after midnight ET (status 2, 0-0 in the schedule
feed) had been logged as a 0-0 result (vegas.json/Tonight results) and credited a phantom away W / home L. Dispatched nightly;
POR 123-103 OKC now correct.

## SESSION 48 (2026-11-10, user: "speed of learning from this season's games may be uncalibrated, let's investigate") -- RESEARCH ONLY, NOTHING CHANGED
RESEARCH_LOG "IN-SEASON LEARNING SPEED"; code/learnspeed/ (ls_preds.py grid, ls_score1-3.py). Answer: it IS calibrated. 2014-25, next-game
predictions from daily checkpoints, actual and pregame (trailing) minutes. Slope on the in-season update ~1 overall and in every stage
(0.92-1.27, se ~.1); RAPM lam 6000 and box weight 1 are the optimum of a 4 x 6 grid (lam 3000 +0.007, 12000 +0.024); recency decay,
stage-varying lam, other no-history prior weights, team-offset lam 20-320: all worse or flat. Same for rest-of-season from checkpoints
10-55. The games 10-25 gap to the line (+0.21) is not learning speed (faster is worse there). One lead, FAILS the bar: rated players
with a thin record (< 3,000 decayed poss) have update slope 1.5-1.8 (t 3.8-5.0), but halving their RAPM penalty gives -0.013 (t -2.5)
with actual minutes and only -0.0055 (t -1.5) with pregame minutes, ~0 in 2014-19. "Learning speed" is off the lead list.

## SESSION 47 (2026-11-09, user asked for a critique of the approach, then "go" on item 1) -- RESEARCH ONLY, NOTHING CHANGED
Critique (project doc claude/approach_critique_and_lines_test_2026-11-09.md): effort is on rating tweaks worth 0.003-0.03 while minutes
(0.5) and the line are barely tested; backtest reused for many tests; binary bar; incumbents never tested; roster-age patch; moving live target.
Item 1 done, first pass: historical game lines 2011-25 from two public GitHub sources (code/lines/fetch_lines.sh; data not in the repo).
RESEARCH_LOG "HISTORICAL GAME LINES". Weight on JIMBO vs the line (0 = nothing, 0.5 = equal): research-bar predictions (preseason
ratings) +0.10 (t 1.8); in-season M4 + offsets with actual minutes +0.32 (t 7.8); with trailing minutes (blind to tonight's
absences) +0.24 (t 7.4, both halves, 12/12 seasons; true close 2014-21 +0.225). Line still has lower raw error in every cut.
LINES BAR built (code/lines/lines_bar.py; RESEARCH_LOG "LINES BAR"): blend score = LOSO RMSE of line + JIMBO, candidate vs base.
Line alone 12.878; with JIMBO 12.849 (trailing minutes) = all JIMBO adds beyond the line. It comes from the in-season player updates
(-0.016, t -2.9) and preseason ratings (-0.012, t -1.7); team offsets and knowing who played add ~0 once the line is in.
Re-scored near-misses: Elo input, w_off 0.4, neff shrink, and the production judgment shrink all < 0.004, |t| < 2: none registers.
USER DIRECTION 2026-11-09: he does not bet and does not want a model that adds signal on top of Vegas. The line is a YARDSTICK only.
Goal = ground-up first-principles forecast. DECISION: headline forecast = PURE JIMBO, Vegas shown beside it as the yardstick.
SHIPPED 2026-11-09 evening (user "ship the design changes to make JIMBO the headline"): blend.json w_model 1, w_vegas 0, w_age 0,
tau_blend = tau_model 3.0117 (old values kept in blend.json prev_vegas_blend). Roster-age term dropped: tested on the model alone
first (coef +0.08 wins/yr, LOSO 8.640 -> 8.662, worse), so nothing replaces it. Template dash_v2.html: PURE flag (= blend.json wm 1 and
wa 0; restoring the old blend.json restores the old page): forecast column "JIMBO", Model and Age adj columns hidden, "Line" -> "Vegas",
"JIMBO vs Vegas", model-vs-Vegas slider and model-alone outline/ring removed, tonight game page drops the "Forecast blend" row,
legend + "How it works" rewritten. overrides.json sliders.bm -> 1.0. Chain rebuilt pinned DEPTH_DATE=20261020 (state/2026 changed only
config.json tau_pre and teams_pre.csv; gap0 now <= 0.02 = league re-centering only). Nightly forecasts moved up to 4 wins
(WAS -3.9, IND -3.7, PHI -3.6 ... GSW +2.9). The team wins-over-time chart shows the step on 11-10; the vs Vegas log's JIMBO margins
before 11-10 include the old preseason Vegas term (gap0 x 20/(20+g), now ~0). In-season standings still show no Vegas column (as
before; game-level yardstick = vs Vegas tab + tonight cards). DO NOT run refit_blend.py into production without re-applying the pure values.
GAP MAP done (RESEARCH_LOG "GAP MAP", code/lines/gap_map.py): standalone gap to the line 0.24 = back-to-back ~20% (already in production)
+ who plays tonight ~40% + ~40% remainder, of which 71% sits in games with thin-history players (rookies/newcomers 25%+ of minutes or
fresh acquisitions 10%+), mostly late-season bad teams. With known rosters and minutes JIMBO is level with the line (+0.04, se .03).
Not the gap: team-level persistent misses, compression, first 10 games. The blend score (lines_bar.py) is now a side diagnostic only.
THIN-HISTORY / LOW-SEASON-MINUTES PENALTY (RESEARCH_LOG "THIN-HISTORY PLAYERS" + "LOW-SEASON-MINUTES PENALTY"; code/lines/thin_*.py):
NOTHING APPLIED. First pass looked very strong (-0.045 LOSO, t -3.5) but about HALF was an artifact: tonight's minutes are partly caused
by the score (low-minute players play more when a game goes badly). Clean version (first-half minute shares): -0.023, t -2.0, wrong sign
in 2015-19 -> fails the bar. Robust in every version: players NOT on an opening roster (call-ups, late signings) are rated ~3 pts/100 too
high (t > 5), other low-minute players ~1; no rust effect for established players back from 5+ games out. Options put to the user:
(a) leave, retest after 2026-27; (b) judgment call: lower the off-roster flat value by ~3; (c) redo the unrated/rookie calibration with
first-half shares. OPTION (c) DONE (RESEARCH_LOG "RE-CALIBRATION WITH CLEAN MINUTES", code/lines/recal_*.py): refit slope / unrated / rookie mapping with
clean minutes (2SLS, first-half instrument). Game-level values move (slope +7.5%, unrated -4.2 -> -3.4, rookies ~17% less negative;
unrated splits into opening-roster -2.2 vs joined-later -6.5; thin vets extra -1.5) but the preseason team backtest does not want any
of it (current 8.614; slope stretch 8.630, newcomers 8.651, rookies 8.628, thin vets 8.598 = noise). KEEP the production values.
Only standing judgment option: value for players who join after opening night ~2 lower (in-season only).
LESSON: the research bar's actual full-game minutes are endogenous for bench/fringe players; re-check any
low-minute-player test with first-half or pregame shares (thin_clean.py shows how).
Other leads: availability / tonight's minutes; B2B in the research harness; pure-JIMBO headline build.

## SESSION 46 (2026-11-06, user request, display only) -- PLAYERS TAB REBUILT, SHIPPED gh eda9410, artifact v45
Projection table columns now: # · Player · Age · Min left (Proj min preseason) · Off · Def · Rating · Season (pure 2026-27 sr; app in
season only, hidden via .ptab.nosz otherwise) · Top skill · Worst skill · What it's made of · Edit. D-reb / Stops columns, the
'Defense vs position' dropdown and the dead expand-row code (openP never set) removed. Every column with a value sorts; click again
reverses. Top/worst skill pool (user pick): box-score components + loose balls (hustle) + lineup_o / lineup_d, from r.parts
(perimeter_def includes the 3PT-contest part, as on the skill bars); rookies/newcomers (fx) show '–'. Worst skill: first click = most
negative first. Season column: small samples (under 15 min/g or under half the team's games, same rule as the leaderboard) greyed and
always sorted after qualified players. Phones: Age/Off/Def/skill columns hidden but shown as a line under the name; in season the
Edit column is hidden on phones (player page has Edit; the artifact keeps it, so ui_edit_test_db still taps it). Kept (user): Edit
buttons, rank arrows; 'Projection | This season' switch unchanged. Note: in season the rank arrows compare with the preseason
ranking even at default sliders (pre-existing). Payload unchanged (6cdbe22146); sw.js hand-bumped jimbo-6cdbe22146b; footnote
'Build 11-06'. test_dashboard.js + ui_edit_test_db.py pass; iPhone 13 + desktop no page errors, no overflow.

## SESSION 45 (2026-11-06) -- FOUL-DRAWING REWEIGHT SHIPPED (user "do the 0.75 / 1.75. Build it")
RESEARCH_LOG "INPUT SIGNAL AUDIT", "FOUL-DRAWING REWEIGHT" (+ APPLIED note). FT volume x0.75, FT accuracy x1.75 baked into
weights_prod.json AND weights_bt.json (originals *_pre_ft.json; note key; REFIT_W rerun must reapply, like dreb). Caches moved to the
new baseline: backtest_components.parquet (f:o_ftvol/f:o_fteff scaled, lineup_impact) + bt_split.parquet (res from ft_refit 0.75_1.75;
old copies *_pre_ft.parquet). bt_split_ratings.parquet NOT regenerated (research-only file; stale for ft). New game LOSO base 13.4553
(was 13.4633). Preseason: model 8.614 (was 8.643), blend LOSO 8.129 (8.139); blend.json w_model .383 / w_vegas .617 / w_age -.578,
tau_blend 2.745, tau_model 3.012 (2.65 x tau_cal); blend_curve.json regenerated. production.py -> ratings_2025; chain run with
DEPTH_DATE=20261020; state/2026 rebuilt (cfg Wo); app rebuilt; artifact v44. overrides.json sliders.bm set to the new default .383
(it held the old default .373). Also picked up: dash.json meta.hca now 2.06 (session 40 had not rebuilt the preseason payload).
Effects: Giannis 5.78 -> 5.00 (#5 -> #8), Zion -.41, Cisse -.38, Luka -.33; preseason model wins MIA -.7 ... BOS +.4; in-season
forecasts move <= 0.2 wins. Judgment-shrink baselines (13.4635, 8.631/8.144) are stale: rerun if needed.
Side lead (not tested properly): w_off 0.4 beats 0.6 by ~.009-.014 LOSO in both weightings.
Also answered: app sliders are synced to overrides.json but nightly.py ignores them (only player edits feed vs Vegas).

## SESSION 44 (2026-11-03, user idea: Elo model) -- TESTED, NOTHING APPLIED (awaiting user)
RESEARCH_LOG "ELO-STYLE MODELS". Against the production in-season setup (M4 ratings refit nightly + ridge team offsets, 2014-25):
Elo alone is far worse than JIMBO; residual Elo instead of the ridge layer -0.005 (t -2.84, trivial); plain points Elo as a third
input -0.021 (t -2.70, 10/12 seasons, halves -.037/-.007; weights M4 .80, offsets .36, Elo .27). Next if wanted: nightly replay
with projected minutes. Stints/player_games 2013-25 were rebuilt this session (sandbox only).

## SESSION 43 (2026-11-03, user: "closer only 41% of 107 games vs Vegas") -- DIAGNOSIS ONLY, NOTHING CHANGED
RESEARCH_LOG "VS VEGAS AT 107 GAMES". Fair null for "closer" with JIMBO's gap sizes is ~47% (not 50%); 41% is p ~.1 vs that.
No team or timing pattern; info slope -0.33 +- 0.51. Lead for a real answer: game backtest vs historical closing lines (needs a lines file).

## SESSION 42 (2026-11-02, user: "Clingan top 5? model is broken") -- TEST FAILS BAR, NOTHING APPLIED
Clingan 6.25 breakdown and test in RESEARCH_LOG "DEFENSIVE ON/OFF-HEAVY RATINGS". Players whose rating leans on defensive on/off
are NOT overstated in the game backtest (Clingan-like group +0.18 t +1.8; extreme tail res_d>1.5 -0.41 t -1.7, ~-0.23 for him).
Running pipeline/nightly.py locally rewrites live/2026/pregame.csv: git checkout it afterwards, never commit it.

## SESSION 41 (2026-11-01, user request, display only) -- SHIPPED gh 18113da
Standings in season (SEASON only; preseason artifact unchanged): columns Record, Forecast, Model, Off rtg, Def rtg, Age adj, Playoffs
(Off/Def now shown on phones). Line, Forecast vs line, Over line, Title, Net rtg, Avg age hidden in season (only:()=>!SEASON); strip
drops the line marker and the legend its 'Betting line' entry. The preseason line lives in the team view: poPath adds
'Preseason line X · over Y%' (Title still there); win histogram keeps its line marker. User: no need to update the season win-total
line nightly (it stays the fixed preseason win_totals_2026.csv). sw.js jimbo-a008254001, footnote 'Build 11-01'. Phone + desktop, no errors.

## SESSION 40 (2026-11-01, user question: gap vs Vegas) -- HOME COURT 2.54 -> 2.0 SHIPPED (user judgment call 'Ship 2.0')
vs Vegas 88 games: gap = noise + JIMBO home +0.94 vs line. Home-court test fails the t bar (RESEARCH_LOG "HOME COURT: RECENCY /
LEVEL"), but 2.54 was never game-tested (1996-2025 RAPM intercept); 2015-25 games fit ~2.0, 2021-25 1.87. Applied as JUDGMENT:
model/b2b.json hca 2.0 (net of B2B; nightly, play-in, rest-of-season sim); base constants 2.6 -> 2.06 (jimbo_sim.py fallback with
JIMBO_B2B=0, state config, build_state.py, preseason simulate.py). Playoff series hca_po 4.0 unchanged. Local nightly: spreads -0.54,
wins +-0.2, JSON ok. Retest the level after 2026-27.

## SESSION 39 (2026-10-31, user request, display only) -- SHIPPED
vs Vegas calibration chart (2nd request same day): "Does a 70% call win 70% of the time?" section above the game log (vgCalib in template +
site/index.html). Home win chance in 10% buckets, x = mean chance in bucket, y = home win rate, dot size ~ sqrt(games), Wilson 95% bars,
dashed diagonal; JIMBO = vegas.json p_home (field 9), line = Phi(line/sig) (same sig 12.8); Brier tile JIMBO vs line (81 games: .200 vs .198);
tap a bucket for counts (touch: readout set on click, not pointer events, sticky until a pointerdown elsewhere; mouse keeps hover; same for the two line charts; long-press selection off; user reported the pointer version still vanished on his iPhone). sw.js now fetches same-origin files with cache no-cache (index used to sit in the 10-min Pages HTTP cache). Footnote shows "Build 10-31c" as a visible version check. Not folded to favorite (keeps home bias visible). sw.js jimbo-a008254000. Phone + desktop, no page errors, no overflow.
vs Vegas game log: new ATS column = team JIMBO sided with vs the line (JIMBO margin > line -> home side), "TEAM ✓" covered (pwin),
"TEAM ✗" didn't (ploss), "TEAM push", "–" when JIMBO = line; same rule as vgStats w/l, column totals = the ATS tile (39-41 on 10-30).
Phone table padding 4->2px, font 13->12px so six columns fit an iPhone 13 (344px) without side scroll. Template + site/index.html,
build_app.py output = live index.html; sw.js jimbo-a008253997 (hand bump). Checked phone + desktop, no page errors.

## SESSION 38 (2026-10-29, user question: Giannis 37.5 min/game) -- SHIPPED (user OK)
Bug: app min-when-playing (and po_delta) = min_rem/(games x av), but av moved at n/(n+20) while m_tg moves at n/(n+5): healthy fragile stars
got 37-42 min. Fix (pipeline/nightly.py): av = (K_MIN avail_pre + games played)/(K_MIN + team games since joining), consistent with m_tg.
Ratings, minutes, wins unchanged; playoff term <= 0.28 pts. Replay test (code/season_avail_test.py, RESEARCH_LOG "SEASON MINUTES:
AVAILABILITY DOUBLE COUNT"): a slow-availability split of the minutes rule itself is WORSE for teams (t +2.5), so model minutes kept;
note it runs ~9% high per team game for fragile players on a healthy run (21.3 vs 19.5 actual). Possible later angle: preseason
allocation inflates min-when-playing for low-availability stars (Giannis prior 34.4 vs raw 29.0); test with the preseason backtest.

## SESSION 38 (2026-10-29, user report "ATL B2B not adjusted") -- display fix SHIPPED
Not a model bug: CLE@ATL both teams on night 2 (ATL lost to MIA, CLE beat WAS on 10-28), b2b [1,1], net rs 0. The game page hid the
Back-to-back row whenever rs = 0. Now shown whenever either flag is set; both-sides text "Both teams on the second night ... cancels
out", net 0.0 (rs||0 avoids -0.0). site/index.html + work/code/dash_v2.html (template synced), sw.js jimbo-a008253996.
Checked phone + desktop: ATL 0.0 row, NOP -2.0 row, POR no row, no page errors.

## SESSION 37 (2026-10-29, user question: back-to-backs) -- SHIPPED (user "ship 1")
Second night of a back-to-back (team played the day before) = -2.0 points to that team's game margin; home court re-centred 2.6 -> 2.54
(model/b2b.json; env JIMBO_B2B=0 = off). Applied in: nightly tonight + upcoming cards (fields rs = home-side change, b2b = [home, away]
flags), past-game predictions for team offsets, rest-of-season sim (SIM.simulate_rest adj=; latest.json rem_rs aligned with rem;
TBD Cup fills 0), play-in via SIM.HCA. App: in season D.meta.hca = SZ.cfg.hca; page sim uses REMA; tonightGames adds g.rs; game
page waterfall "Back-to-back" row; context/How-it-works text updated. Playoff series (hca_po 4.0) and the preseason dashboard /
simulate.py untouched. Evidence: RESEARCH_LOG "BACK-TO-BACKS" (total -2.2 t -12.6; fatigue -1.7 research bar LOSO -0.027 t -4.2).
Effect on 10-29: SAC@NOP NOP 8.0 -> 5.9 (line -6.5); season wins -0.3 (CHI) .. +0.3 (SAC). sw.js jimbo-a008253995 (hand bump).
Tests: local nightly on/off, phone + desktop playwright (cards = nightly margins, page sim vs nightly max 0.55, closer than without),
skill drill passes, no page errors. OPEN (option 2, not done): night-2 sit chance for 30+ mpg / 30+ age players in tonight's minutes
(then beta toward 1.7).

## SESSION 36 (2026-10-29, user request, display + pipeline data only) -- SHIPPED gh 803d9a8
Tonight tab day stepper: ‹ › arrows step back through every game day so far and forward up to 3 GAME days; "Back to tonight" link.
- Past days ("Results"): from vegas.json rows, which now carry [.., home pts, away pts, game id, JIMBO p_home] (fields 6-9; vs Vegas
  tab still reads 0-5). Card = final score (winner bold), JIMBO pre-tip margin + win chance, line, final margin, who was closer
  (miss vs miss), whether JIMBO's side vs the line covered; day summary (closer X of N, side W-L, average miss) via vgStats.
  Not tappable (idea: tap -> box score from gamelog.json).
- Future days ("Coming up"): nightly.py day_games(day) builds cards for game_day (= tonight) and latest.json "upcoming"
  [{day, games}] for the next 3 game days, same team strengths as tonight (today's rotations + injury report; injured players'
  return dates are NOT applied to later days), own rest + odds/{day}.csv. The page recomputes spreads client-side
  (tonightGames(list, day)), so user edits apply; game page opens for any of these days (allGames()).
- Workflow fetches ESPN odds for today+1..+3 (ESPN usually posts ~1 day ahead; "No line yet" otherwise).
sw.js jimbo-a008253994 (hand bump). Tested: playwright phone + desktop, every day back to 10-20, no overflow, no page errors; skill drill passes.

## SESSION 35 (2026-10-29, user requests, display only) -- SHIPPED
1. Head to head / Matchups tab REMOVED (user: "I don't use it, and won't"): tab, panel, bottom-nav button, renderH2H and its CSS
   gone from code/dash_v2.html (also leaves the claude.ai artifact at its next rebuild; v43 still has it).
2. Player card injury box (app, SEASON only, injCard()): under the name for anyone on the ESPN report: status, side + body part +
   type ("Out · left knee inflammation"), expected back date + about N games (z.miss), "Out for the season" when ret > 2027-04-20
   (ESPN's Jul 1 placeholder), reported date. Same wording (injWhat) on the game-page rotation note and the This-season tab.
   nightly.py: new per-player fields ib (body part: '(knee)' after the name, else first known word in the note), is (side),
   iu (report date, ET). Still NO ESPN comment text on the public site (session 13 rule). Ratings/minutes unchanged.
   sw.js cache jimbo-a008253993 (hand bump: payload unchanged).

## SESSION 34 (2026-10-29, housekeeping) -- read first
ZIP RETIRED: the sandbox tree (code/, data/, raw/, dashboard.html, this file, RESEARCH_LOG.md, rebuild scripts) is now
work/ in the repo; work/setup.sh links it into /home/claude, so edits land in the repo: commit + push them (git pull --rebase first).
work/.gitignore ignores data/* and raw/*: tracked files update normally, but a NEW production input needs `git add -f`;
research outputs and the big rebuildable data stay out (as before). The repo is public: nothing private goes in work/.
End-of-session housekeeping = update this file (+ RESEARCH_LOG.md) and push. Project doc HANDOFF-3.md is now just a pointer here.
TEMPLATE SYNCED. Sessions 29-33 had no zip, so they patched only the built site/index.html and left diffs in repo tools/.
code/dash_v2.html + code/appsrc/app.js now carry all seven, applied in order: vegas_tab, wins_chart, season_tab,
season_leaders, season_pure, rookie_note, tonight_trim. Proof: build_app.py output = live site/index.html byte for byte
(repo b0e3db2), dash.json identical (version 2e949ae8f1). The tools/*_template.patch files in the repo are now HISTORY ONLY:
do not apply them again. Only remaining build difference: live sw.js cache name was hand-bumped (jimbo-a008253992); a fresh
build_app.py writes jimbo-<payload hash>. Bump it by hand (or change the payload) whenever index.html changes without a
payload change, or phones keep the old page.
Tests: code/tests/skill_drill_test.py clicks the Projection/Career player tabs first (session 31 note); all test scripts now use
plain p.chromium.launch() (sandbox browser path changes between images). Skill drill (phone + desktop) and test_dashboard.js pass.
What sessions 27-33 did (full notes: RESEARCH_LOG bottom + project docs claude/*.md):
- s27 10-19 college BPM vs rookie prior: nothing applied (2nd-round/UDFA BPM prior is a backlog lead).
- s28 10-20 opening night: final pre-opener rebuild, odds fixes, artifact v43 (below).
- s29 10-22 "vs Vegas" app tab (pipeline logs live/2026/pregame.csv, site/data/vegas.json).
- s30 10-23 team-view wins chart starts at opening night.
- s31 10-26 player page tabs This season | Projection | Career + Players-tab season leaderboard. USER RULE: "This season" views
  are pure 2026-27 numbers, no shrink/prior. s32 10-27 rookie-note fix (Haliburton).
- s33 10-28 tonight's minutes fix (healthy DNPs count, prior cap, trim by minutes x chance he plays; JIMBO_GAME_VARIANT "abd").
OWED (from s33): 2014-25 replay of the tonight rule including non-appearing players (needs player_games + pre_P_{S});
season-minutes rule still treats never-appeared healthy players as 100% prior (same fix (a) could apply; needs inseason_minutes.py replay).

## SESSION 28 (2026-10-20, opening night) -- read first
Shipped with user OK (gh 1eea2da, nightly 437df06 verified; artifact v42; then v43 below): FINAL PRE-OPENER REBUILD (chart 20261019, Duren de-exempted:
data/depth_config.json exempt = {}), state/2026 rebuilt, app rebuilt. Reason it mattered: nightly forecast = model margin + FIXED preseason gap
(teams_pre), so the camp cuts had moved forecasts 1:1 instead of through the 0.373 blend (TOR 50.1 -> 47.8, OKC 65.4 -> 63.9, DAL 33.2 -> 34.8...).
The old note "the rebuild only moves pre_w" was wrong. Same lesson for any future preseason-state change.
Odds fix: nba_fetch.fetch_odds maps ESPN SA/GS/NY/NO/UTAH/WSH to tricodes and merges with the day's earlier file (ESPN drops odds at tip);
nightly maps older files too. Two extra cron slots (16:29, 22:11 UTC): scheduled runs were landing 3-7 h late.
Later same night: the 10-19 chart (fetched ~7 pm ET) still had Kevin Porter Jr. (waived 10-19 evening). Fix (gh d357361 + rebuild): --until 2026-10-20,
nightly _cut = first game date (opening-day chart counts), fetched realgm_20261020 (dropped KPJ, Pedulla, Knecht, Clayton, Peavy, Brea, Flagler,
Powell, Huntley; Timme -> PHX), state rebuilt on it, artifact v43. MIL 28.1 -> 26.8. So decision (a) was NOT moot: the chart needs a run after the cuts settle.
Depth chart: fetching stopped 10-20 (--until), and nightly only ever uses a chart dated on/before the first game (_cut), so in season roles come
from actual minutes (w = n/(n+5)), ESPN injuries, teams from box scores (last team played for), user edits.
User cleared his 7 role edits + reset sliders in the app on 10-19 (his action). Branch pending/opening-night-2026-10-20 still on GitHub
(proxy blocks branch deletes; harmless, user can delete). Details: project doc claude/opening_night_check_2026-10-20.md.

## ONE CODE TREE (since 2026-10-18)
The 2026-10-07 fork (session 21 playoffs vs session 22 shrink) and session 23's built-page-only role patch are RECONCILED in this
zip: it has shrink + playoffs + roles + sepposs research code. The old warnings (apply_addon.py, patch_dash_roles.py, "never run
build_dashboard.py from 10-06c") no longer apply; do not apply old add-ons on top. Proof: with the depth chart pinned to
20261007 (DEPTH_DATE=20261007 python3 code/depth_apply.py), the chain reproduces the live dash.json (0 player-field differences,
meta.po and shrink included) and build_app.py reproduces the live site/index.html. Details: RESEARCH_LOG "CLEANUP".
Re-verified 2026-10-18 evening (session 26) on the 2026-10-18c zip: code/dash_v2.html now also carries the Clingan display
regroup (commit 6658eb2, artifact v39) and "Forecast vs line" (c2e5e0b, artifact v40) and the team-view postseason line (9631394, v41); build_app.py output = live site/index.html
except the dash.json?v= version hash (py_sim Monte Carlo noise only). RULE: change code/dash_v2.html first, then build; never
patch only the built pages (if forced to, write the exact edit into the handoff so the template gets it).
Convention: simulate.py's sim_2026.csv / meta.py_sim = series home court 4.0, NO po_delta (baseline for test_dashboard.js);
the page and nightly add po_delta (model/po.json, weight 0.5) on top.

## Where the season stands (2026-10-29)
In season since 10-20 (NBA Cup group play from 10-30). Nightly runs on GitHub Actions (cron slots drift 3-7 h late; dispatch by
hand if latest.json asof is stale). Depth chart frozen at the opening-day chart (realgm_20261020); roles now come from actual
minutes, ESPN injuries and user edits. The pre-opener plan (decisions a-c) is done; (d) five-starter rule in project.py stays open, low value.

## User and working style
- Knows basketball well; test his intuitions against data and report honestly, including when he's right. Bar for any
  model change: see "Research bar". Never change the model without his OK; report a failed test plainly.
- Can't run code; Claude runs everything. Usually on his phone: short answers, lead with the result.
- Does NOT want to be quizzed about player roles (he edits in the app). Doesn't want public models (EPM/DARKO/LEBRON)
  used as training targets. Doesn't bet; win-total comparisons are paper only.

## Setup (each new chat)
1. add_repo (jvector26/JIMBO, push), clone to /home/claude/jimbo, `bash /home/claude/jimbo/work/setup.sh` (links work/* into /home/claude,
   /home/claude/gh -> the repo, installs pyarrow + statsmodels). Work from /home/claude as always.
2. (old step: separate clone at /home/claude/gh; now the same repo via the link.)
3. Pushing: call add_repo (owner jvector26, repo JIMBO, access push); the Claude GitHub App is installed on the repo
   (2026-10-06), so the session's git proxy supplies credentials: no token needed (add_repo also wants a clone at
   /home/claude/jimbo for register_repo_root; pushing from /home/claude/gh works too). `git pull --rebase` first (nightly bot
   commits twice a day). Dispatch the nightly with REST (GraphQL is blocked, so `gh workflow run` fails):
   `gh api -X POST repos/jvector26/JIMBO/actions/workflows/nightly.yml/dispatches -f ref=main`.
   The gh API also needs add_repo first (otherwise HTTP 403 "GitHub access to this repository is not enabled").
4. Big rebuildable data is NOT in the repo: stints_{y}, player_games_{y}, player_games_all. `bash rebuild_git.sh 2012 2025` (rebuild.sh's github raw downloads are blocked now; rebuild_git.sh
   needs `GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --no-checkout https://github.com/shufinskiy/nba_data
   /home/claude/shufinskiy/nba_data` first)
   (~15 s/season, foreground only; background jobs get killed) when a test needs stint- or player-game-level data.
   player_games_all: build_seasons.py FIRST BLOCK only (running it whole rewrites player_seasons without bio columns).
   data/sep_poss.parquet (sepposs research) regenerates from stints in ~1 min (code/sepposs/sep_poss.py).
5. Deliverables back to the user: SendUserFile limit is 30 MB. No zip to send any more: push to the repo instead.
6. Artifact read returns the page inside a hosting wrapper (an extra doctype/head at the top and "</body></html>" at the
   end); strip it (keep from `<!doctype html>\n<html lang="en">`) before republishing an edited copy.

## Where things live
- Published dashboard (claude.ai artifact, preseason view, db capability for saved edits):
  https://claude.ai/artifact/CfaYAX9qHUugsMpMjvLVLf  -> rebuild: build_dashboard.py -> dashboard.html -> publish same URL. Now v44.
  Preseason view only: the in-season features (vs Vegas, This season tabs, tonight cards) live in the phone app.
- Phone app (PWA): https://jvector26.github.io/JIMBO/ from repo site/ (pages.yml deploys after each nightly / site push).
- Nightly pipeline (GitHub Actions, repo .github/workflows/nightly.yml, 10:17 + 20:43 UTC; moved off :00 on 2026-10-08
  because GitHub delayed top-of-hour crons 3-7 h; scheduled runs are best-effort, so if latest.json asof is stale, just dispatch):
  ON-TIME RUNS COME FROM A CLAUDE SCHEDULED TASK, not GitHub's cron: "JIMBO nightly refresh" (created 2026-10-27) dispatches nightly.yml
  via REST and checks the deploy. Slots since 2026-11-10 (Central): 12:15 am, 6:15 am, 10:15 am, 1:15 pm, 5:15 pm, 8:15 pm
  (10:15/1:15 added for weekend + holiday day games: 45 of the 140 remaining game days tip before 5:15 pm CT, 38 of them Sat/Sun;
  8:15 pm added for late tips: 207 remaining games tip after 8:15 pm CT). GitHub's four cron slots stay as a late backup.
  Not covered: 2027-01-17 9:30 am CT tip (only the 6:15 am run precedes it).
  nba_fetch (schedule, pbp, box, injuries ESPN, odds ESPN, RealGM depth chart until the --until date) -> pipeline/nightly.py
  (M4 in-season ratings, minutes rule, team offsets, rest-of-season sim) -> site/data/latest.json + history.json. Repo state/2026/ =
  preseason model packaged by pipeline/build_state.py (SANDBOX ONLY; rebuild + push whenever projections change).
- User edits: app -> overrides.json in the repo (players {key: t, g, mpg, r, d}); artifact -> db doc settings/current.
  Keys "p<player_id>" or "n:<name>|<team>".
- Standings columns (session 26, user request 2026-10-18): "Forecast vs line" = forecast minus line (includes the roster-age term,
  follows the model-vs-Vegas slider), colored at |gap| >= 2; replaced "Model vs line" (model alone minus line, colored at >= 3).
  Sort key still 'edge'. Model, Line and Age adj columns unchanged. User declined baking the age term into the model column.
- Team view postseason line (session 26, user request 2026-10-18; app 9631394, artifact v41): poPath() inside the .roster block
  shows Top-6 seed (acc.top6), Play-in (acc.pin = finished 7th-10th), Makes playoffs (acc.po = top 6 + play-in winners), Title,
  all from the page sim already computed. "Playoffs" everywhere means the 8-team bracket, not reaching the play-in.
- Skill drill-down (session 25, user request 2026-10-18; artifact v38 + app commit e20ef20, model data = 10-07 build): in the
  player view, tap a skill bar -> per-stat table: projection contribution (slope x f x slider weight; rows sum to the bar),
  2025-26 contribution (hist.v), 2025-26 actual stat with league average (payload hist[k].raw + meta.raw, from player_seasons +
  features poss). Since 6658eb2 / v39 (Clingan question): the 3PT-contest part of hustle (p.hb[1]) shows under perimeter defense
  (its own row, projection only) and the hustle bar is loose balls only; ratings unchanged. Open rows survive re-renders
  (pvSkOpen). Test: code/tests/skill_drill_test.py <dashboard.html or http URL of a built site> OUTDIR.
- Roles UI (session 23): Team view shows the CURRENT role: plain = chart default, bold purple = user's role edit, bold italic magenta
  "(auto)" = moved to keep five starters. Rule (page engine balanceRoles/assignRoles; nightly model/depth_chart.py balance_starters,
  logged as DEPTH.auto_tiers): user roles kept; short of 5 -> best non-starter by chart (R, then L, then N; most m0) moves up to S; over 5 ->
  chart starter with the fewest m0 moves to R; exempt X fills a slot when the chart lists < 5. project.py (sandbox) does NOT have it.

## Production chain (verified 2026-10-18; build_app re-verified 2026-10-29 from work/)
cd /home/claude:  code/depth_apply.py (latest gh/live/2026/depth chart -> data/rosters_2026.csv; DEPTH_DATE=YYYYMMDD pins a chart)
-> code/project.py -> code/newcomer_pos.py -> code/simulate.py -> code/build_dashboard.py -> node code/test_dashboard.js
+ python3 code/ui_edit_test_db.py /home/claude/dashboard.html (ABSOLUTE path; preinstalled playwright chromium) -> (cd gh && python3 pipeline/build_state.py 2026) -> local nightly check
(python3 pipeline/nightly.py --out /tmp/x, then node JSON.parse /tmp/x/latest.json: browsers reject NaN/Infinity) -> code/build_app.py
-> commit/push gh -> dispatch nightly -> republish the artifact from dashboard.html. Whole chain runs in ~20 s.
Sanity values: Ajay Mitchell rating 3.70 (shrink on); test_dashboard "max |model wins - project.py|" ~0.001; py_sim diff vs page sim: wins <= 0.4, title <= 0.01.
Ratings refit (rare): code/production.py (needs stints 2023-2025) -> ratings_2025.parquet. After changes to preseason
modelling: preseason_backtest.py (needs stints + player_games 2011-2025) -> score_preseason.py -> minutes_age_fix.py ->
refit_blend.py (this order: score_preseason rewrites preseason_backtest.parquet) -> regenerate blend_curve.json.
Quirk: simulate.py is not fully deterministic despite seed=7 (schedule graph draws), so p10/p90 can shift by 1 and means
by ~0.03 wins between runs. The dashboard pins its schedule in data/dash_sched_2026.json (keep that file).

## The model in one screen
- Ratings = points per 100 possessions vs average. Box part: 18 features in 12 components (three_pt, rim_finishing,
  pullup_mid, foul_drawing, self_creation, playmaking, ball_security, off_rebounding, def_rebounding, rim_protection,
  perimeter_def) with weights W learned from stint outcomes (weights_prod.json; backtest W weights_bt.json = 1996-2013);
  def_rebounding weight halved; FT volume x0.75 / FT accuracy x1.75 (2026-11-06) (all baked into both weight files). Window = 3 seasons; box decay (.1,.4,1), lineup residual decay
  (.3,.6,1). Lineup residual (ridge RAPM toward the box prior, lam 2000) counts 0.6 on offense, 0.8 on defense.
  JUDGMENT SHRINK (user call 2026-10-07): residual x m, m = 1 - (1/3) x clip(1 - poss_window/10,000, 0, 1), symmetric,
  everyone (code/lineup_shrink.py, hooked right after ratings_2025 loads in project.py and build_dashboard.py; env
  LINEUP_SHRINK_A=0 = off, comparisons only). Cost: game LOSO +0.006, preseason model 8.643 -> 8.631, blend 8.139 -> 8.144.
  3PT accuracy uses a career-to-date + FT% talent prior (shooting.py, 1.5x). Hustle term (loose balls + 3PT contests,
  hustle_2026.csv) added to defense. d_oppxq / d_opprim are RAW on-court opponent shot profile (team-context heavy,
  kept on purpose: teammate-adjusted versions and mover discounts both predicted worse).
- Projection: slope 1.0501 x rating + age curve (data/aging.csv: <=21 +0.88 ... 36+ -0.83) + player comps term (data/comps_2026.json, session 62) + returner -0.35 for players
  back from a missed season; rookies from college stats (rookie_value.json, ncaa_scores.parquet, capped) or pick+age;
  other newcomers -4.31 (calib.csv).
- Minutes: learned model + age multipliers + recalibration (min_recal.json) + RealGM depth-chart tiers (depth_tier.json);
  team total 19,680, bottom-trim when crowded, cap 3,000. Always five starters. In season: nightly
  blends toward actual usage (w = n/(n+5)), ESPN injuries, user overrides; tonight's minutes use the game-level rule (DTD = 50% scenarios).
- Team: net = sum(rating x min)/3936 zero-summed; margin = net x pace/100; wins via sim (game p = Phi((dm + 2.6)/12.8)).
  Playoffs (2026-10-07): play-in + series use playoff strength = margin + 0.5 x playoff-minutes change (model/po.json,
  clipped to the 2014-25 range) and series home court 4.0 (play-in 2.6). Same code in nightly, simulate.py, app/dashboard JS.
- Forecast = JIMBO ALONE since 2026-11-09 (blend.json w_model 1, w_vegas 0, w_age 0; Vegas = yardstick only). Old blend, kept for reference:
  41 + 0.383(model-41) + 0.617(Vegas-41) - 0.578(roster age - avg);
  tau 2.745 (model alone 3.01; = fitted x tau_cal 1.1365, replay-calibrated 2026-10-06). Vegas lines data/win_totals_2026.csv (BetMGM ~Sep 11). Dashboard has a model-vs-Vegas slider.
  The age term is fitted on the blend (it corrects a bias Vegas and the model share), so it stays outside the model column;
  possible later test: a model-only roster-age term in the preseason backtest, then refit the blend (user: "fine as is" for now).

## Research bar (how every proposed change is tested)
1. Game backtest: each season 2015-16..2025-26, ratings from the prior 3 seasons only, predict every game with ACTUAL
   minutes; leave-one-season-out fit; score = RMSE of margin. Files: data/backtest_components.parquet (per-feature game
   diffs) + data/bt_split.parquet (res_o/res_d). Base = box + 0.6 res_o + 0.8 res_d = LOSO 13.4553 (13.4633 before the 2026-11-06 FT reweight)
   (code/bt_split_score.py; helper patterns in code/wcal.py, code/mover_context.py). Player minutes per game for new
   diffs: data/game_minutes.parquet (2014-2025, slim) or rebuild player_games. With the judgment shrink the game
   baseline is 13.4635 (code/lineup_port_bt.py harness; no shrink 13.4577).
2. Pass = lower LOSO, season-clustered t > 2.5, same sign in 2015-19 and 2020-25.
3. Then the preseason team backtest: each October 2014-25 projected from prior data + opening rosters
   (data/pre_P_{S}, pre_T_{S}); code/age_eval.py [TAG] scores it: model 8.614 wins RMSE, Vegas 8.440, blend LOSO 8.129 (since 2026-11-06 FT reweight; was 8.643/8.139)
   (with judgment shrink: model 8.631, blend 8.144).

## Already tested and REJECTED or neutral (don't redo without a new angle; details in RESEARCH_LOG)
Market biases (big markets, close-game luck, star moves, playoff runs) | contract year (rating and minutes) |
young-player development beyond age bins | team-specific uncertainty | seller/tank signals | tank season down-weighting |
teammate-adjusted defensive sub-outcomes | charges/off fouls drawn, foul types, block zones | position-interacted
defensive weights | guards' rim-protection penalty (positional baseline, kept) | shift-sign model | bigs over-rating
(Clingan), heavier offensive ridge for small samples | flatter window decay | category weights (all confirmed) |
crowded-roster minutes rule alternatives | lineup portability for young/movers | young x rating age bump (suggestive,
retest after 2026-27) | chemistry/familiarity; new-team penalty -0.46/mover (fails halves, retest after 2026-27) |
mover discount on raw opponent shot profile (2026-10-06, Peyton Watson question) | team halo in lineup residuals (2026-10-06,
Ajay Mitchell; movers' halo -0.54 t -1.2, flips by half, recent era -1.16 t -2.2: retest after 2026-27) | thin-sample
high-lineup leverage in team forecasts (no forecast bias; they out-play projected minutes 1.11x) | diminishing returns (real for DREB and
self-creation at lineup level, not added to team projections) | rim DFG% / defended FG% (noise) | separated-possessions
shrink for stapled teammates (2026-10-15; beats total poss at every setting, both halves, but game -0.003, t ~2.0;
direct test neff t 2.50, 2015-19 t 0.3 / 2020-25 t 4.1; preseason flat; 2026 effect max 0.18: retest neff after 2026-27) |
defensive on/off-heavy ratings (2026-11-02, Clingan; tail res_d>1.5 t -1.7, lean group +, retest tail after 2026-27) | contested-3 for centers (2026-10-18, Clingan +0.44; centers' coef -0.03 vs non-centers +0.27, difference t -0.7, fails halves;
user: leave it; retest after 2026-27) | home court recency/level (2026-11-01; level set to 2.0 by user judgment; recency variants = constant; 2.1 vs 2.54 t -2.24, 2.0 t -1.94, all from
2020-25; JIMBO home +0.94 vs DK line on 88 games; retest level after 2026-27).
Hustle leftovers (2026-12-17, session 67; joint ridge bundle of all of these fails too, open-3 share retest after 2026-27): screen assists, off box outs worse; off loose balls / def speed pass vs plain base but t 2.1 / 2.3 on top of hustle |
Turnovers adjusted for touches or usage (2026-12-29, session 72: touches t -1.9, paired -0.3; retest touches after 2026-27) |
Offensive tracking (2026-12-17, session 67): potential assists / assist pts / secondary assists, drives, touches, time of possession, 3PM over
defender-distance expectation all fail; open-3 share passes game level (t 3.9, secondary) but preseason worse (8.614 -> 8.669) |
Deflections (2026-12-17, session 67: alone t 1.9, non-steal t 1.9, on top of lbr+cont3 t 0.5 and LOSO worse) |
Session 50 (2026-11-11): garbage time out of box stats (wrong sign) | transition own volume / on-court offense / on-court defense (offense wrong sign; opp transition
frequency allowed t -3.4 but paired LOSO t -1.5) | hole-in-lineup coverage of lead handlers / rim protectors (handler fails halves; rim nothing) |
within-season drift for rookies / second-years (none).
APPLIED over time: always-five-starters role rule (user call, 2026-10-09), thin-sample lineup shrink (judgment, 2026-10-07), playoff minutes (half weight, 2026-10-07), lineup 0.6/0.8 split, dreb 0.5x, box decay (.1,.4,1), age-curve refit, slope refit, 3PT talent prior,
college rookie prior, returner -0.35, hustle term, minutes recal, depth-chart tiers, game-level tonight minutes.

## Backlog
**vs Vegas scoring rounded to X.5** (user idea 2026-12-23: "I might want to come back to this"; NOT approved to build yet).
Vegas lines are always X.5, so a 0.2-point gap is not a real disagreement. Idea: on the vs Vegas tab, round JIMBO's margin to the nearest
X.5 before scoring closer / ATS, and show ties. Scoring display only; forecasts would not change. Tested on 437 games (through 12-22):
closer 192-239-6 -> 163-191-83, ATS 212-221-4 -> 186-176-75. Whole-number margins were rounded toward the line (rule open).
Rerun from the repo root: python3 work/code/lines/round_half.py. Detail: project doc claude/round_to_half_vs_vegas_2026-12-23.md.

Done at opener: camp-invitee cleanup is handled by the daily RealGM chart (87 players dropped on the
10-18 chart); LAL (19 on chart) and MEM (20) still list more than 15 + 3 two-way, so cuts there are pending. Watch depth fetch
(live/2026/depth/fetch_log.txt; manual fallback: web_fetch the RealGM page, save as realgm_YYYYMMDD.html.gz).
After the opener: opening-week check (first real games parse, results lock, NBA-Cup TBD fill, tonight cards vs ESPN lines); check the cron
times (10:17 / 20:43 UTC) fire close to schedule, else an external trigger that dispatches via REST.
Later: in-playoffs sim (po_delta is 0 once G_rem = 0; needs real playoff bracket + results) | FantasyPros archived minutes test | tier for tonight's minutes; L-tier newcomer value 250 (untested) | forecast
response to chart/override changes (nightly moves 1:1; blend logic says ~0.37) | thin-roster scale-up of camp players |
line-movement history | pre-tip run for late injuries | sim in a Web Worker | in-season hustle refresh | push
notifications | coaching effect (B3) | split 3PT bar into volume vs accuracy (UI) | college prior for 2nd-round/undrafted and
2nd/3rd-year players | talent 3P% in stint luck adjustment | team-margin concavity | position-specific spacing/rim/OREB
weights | NCAA stage A+B refit together (never A alone: rerunning ncaa_model.py alone shifts cscores up to 0.66) |
app edge case: role edit + team move in one edit | rest/travel/altitude for game odds | teammate-fit interactions in the
lineup residual (untested beyond DREB / self-creation diminishing returns) | usage / shot-creation burden of tonight's active players (session 50 lead; define before testing) | rim deterrence on defense (session 58, user, Wemby vs Giannis game scores: d_opprim pays per opponent rim miss so it scales with rim attempts allowed; deterred shots only reach d_oppxq's shot-mix part, weight 0.14/xpt, ~0.3 pt that night; d_oppxq also mixes in shot VOLUME = second chances, -2.3 for Wemby 11-04. Idea: on-court opponent rim-attempt rate vs those opponents' usual rate, and/or split d_oppxq into mix vs volume; run against the research bar) | G League / overseas prior for call-ups | opponent-adjusted
in-season box | live-ball vs dead-ball turnovers | assists by shot type | B2B x age, minutes-load fatigue | game-specific spread for win probability | model-only
roster-age term (see blend note; after the opener) | retest after 2026-27:
sepposs neff shrink, team halo, new-team penalty, young x rating bump, judgment shrink (does it help on 2026-27 preseason ratings?), contested-3 for centers.
Restored 2026-10-18 from MASTER BACKLOG (RESEARCH_LOG) details that the short list had dropped: alloc_test.py minutes floor 0.25
option (ties on teams, better player minutes; offered with item 8) | non-college rookie scale (x1.16-1.26 hint, with NCAA refit) |
better same-day lineups (pipeline-dependent, with rest/travel) | display-only 'vs position' baselines for player-view component bars
(offered session 17, Jrue Holiday question) | B3 coaching effect has a written plan in its RESEARCH_LOG section.

## What is in work/ and what is not
In: all code except backup copies; data the production chain, build_state, the research bar and rebuilds read (parquet zstd).
Slimmed: game_minutes.parquet, data/ncaa/player_box_*. Not in (regenerate from their script after rebuild_git.sh): stints_{y},
player_games_*, research outputs of finished tests (*_bt.parquet, defsub*, bigs_*, chem_*, tank_* ...), game_minutes_active.parquet,
ncaa_player_seasons.parquet (ncaa_build.py from hoopR raw files), sep_poss.parquet. code/make_core.py (old zip builder) is obsolete.
code/clingan_c3_test.py was never saved (session 25); the test is described in RESEARCH_LOG.
