# Two follow-up checks (session 67, 2026-12-17) - written BEFORE any result
User asked whether the bar is too black-and-white; agreed to two checks.
CHECK 1 - is the preseason veto on open-3 share beyond chance? Regenerate the open-3 preseason variant (code/track2/
open3_preseason.py), score with the same code as age_eval.py, then a paired by-season comparison of team squared errors
(model with min fix, and blend LOSO): mean difference, season-clustered t, seasons worse. Veto is "real" if t > 2 (worse).
CHECK 2 - joint shrinkage fit of ALL candidates tested today (one bundle, one look):
 hustle era (games 2018-25): deflections, non-steal deflections, potential assists, assist pts, secondary assists, passes,
 drives, touches, time of possession, 3PM over defender-distance expectation, open-3 share, screen assists, screen assist
 pts, off loose balls, off box outs, miles, def miles, off miles, def speed (primary k each), on top of base + today's hustle.
 full era (games 2015-25): the tracking-only subset (passing, drives, touches, ToP, x3oe, open-3 share) on top of base.
 Ridge on standardized candidates; base (and hustle) unpenalized; penalty chosen by inner leave-one-season-out inside
 each outer fold (nested, no leakage). Score: outer LOSO RMSE vs base(+hustle), paired by-season t.
 Pass = lower LOSO with paired t < -2 (bundle-level; single look so no per-term bar). Report which terms carry the weight.
