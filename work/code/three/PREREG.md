# 3PT calibration tests (2026-12-22, session 69) -- written before results
Q (user, Bones Hyland): is the 3PT part of the rating over-extrapolated? Is its shape (linear in volume, volume x accuracy) right?
A. SHAPE, forecasting model. Game backtest 2015-25 (13,206 games, base LOSO 13.4553). One added term each, coef free:
   MAIN: hinge on window 3PA/100 above the 80th pct of rotation players (value should flatten -> negative).
   Secondary: hinge on total 3PT contribution (vol + acc) above its 80th pct; 3PT contribution of low-minute (<20 mpg window) players;
   accuracy x volume; separate free multipliers on o_3vol and o_3eff.
   Pass = lower LOSO, season-clustered t > 2.5, same sign 2015-19 / 2020-25.
B. SEASON RATING (raw, one-season). At a player's ~first 28 team games (min 400 poss, both spans), regress rest-of-season raw rate on
   first-span raw rate: slope per skill (1 = fully keeps). Also for hot starts: 3PT part >= +2.5.
C. SEASON RATING vs RESULTS. First-span raw season box split in 3PT vol / 3PT acc / everything else; predict rest-of-season game margins with
   actual minutes. Coefs show how much each point of raw rating is worth going forward; 3PT over-extrapolated if its coef < the rest's.
