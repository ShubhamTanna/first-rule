# Evidence and checks

All numbers come from SkillCorner's open data: 20 A-League 2024/25 matches, 2,696 turnovers (from minute 2;
turnovers that start with the ball already in the box are left out of the box-entry outcome) and 8,090 settled-defence
moments. Every test rule was written down before it was run (`docs/locked/`). A value counts as evidence only if it is
significant in a match-clustered test (p < 0.05: less than a 1 in 20 chance of a result this big by luck alone).

## Marginal Presser Value (after losing the ball)

What one change in a player's job is worth, per 100 turnovers (percentage points), with its 95% range and p-value, by
pitch third. Fitted with a regression of each outcome on the number of pressers and protectors, controlling for the
situation (ball position, players around the ball, carrier speed, dribble, the nearest defender's time and position,
phase of play, score), with errors clustered by match (`scripts/fit_values.py`).

| Pitch third | Change | Ball won back within 5 s: pts [95% range] / p | Opponent box entry within 10 s: pts [95% range] / p |
|---|---|---|---|
| Attacking third | 1st presser, instead of a protector | +8.2 [-2.8, +19.2] | 0.143 | -0.9 [-4.3, +2.5] | 0.603 |
| Attacking third | 2nd presser, instead of a protector | +7.0 [-0.8, +14.9] | 0.080 | +0.9 [-0.3, +2.1] | 0.148 |
| Attacking third | 3rd presser, instead of a protector | +1.4 [-6.9, +9.8] | 0.738 | +0.4 [-1.9, +2.6] | 0.747 |
| Attacking third | One more player getting back, instead of out of the play | +4.7 [+1.2, +8.1] | 0.008 | -1.5 [-2.6, -0.5] | 0.005 |
| Middle third | 1st presser, instead of a protector | +2.8 [-7.7, +13.3] | 0.601 | +3.7 [-5.5, +13.0] | 0.431 |
| Middle third | 2nd presser, instead of a protector | +10.6 [+5.0, +16.2] | <0.001 | -0.7 [-6.1, +4.7] | 0.806 |
| Middle third | 3rd presser, instead of a protector | +4.2 [-2.9, +11.4] | 0.244 | +1.6 [-4.7, +7.9] | 0.619 |
| Middle third | One more player getting back, instead of out of the play | -2.1 [-5.2, +1.0] | 0.183 | -2.3 [-4.8, +0.1] | 0.062 |
| Own third | 1st presser, instead of a protector | +2.3 [-16.9, +21.5] | 0.813 | +0.1 [-40.3, +40.5] | 0.996 |
| Own third | 2nd presser, instead of a protector | +10.1 [-4.3, +24.5] | 0.168 | +8.0 [-6.1, +22.1] | 0.267 |
| Own third | 3rd presser, instead of a protector | -4.4 [-15.7, +6.9] | 0.444 | +5.1 [-10.1, +20.2] | 0.512 |
| Own third | One more player getting back, instead of out of the play | -6.4 [-11.5, -1.4] | 0.013 | -7.1 [-12.0, -2.2] | 0.004 |

Rules the tool takes from the significant values only: attacking third, no pressing advice; players out of the play get back if they can; middle third, press with at least 2;
own third, no pressing advice; players out of the play get back if they can. The ideal adds the nearest players who can reach the ball carrier within 2 s, and sends
players out of the play back if, running straight back in their own channel, they can get goal-side of the ball
within 5 s (the ball moving towards goal at 2.75 m/s), so they spread across the width. A second, weaker check
(each value fitted again on 200 random half-samples of the matches, `stable_half_samples` in values.json) measures
stability, not performance on unseen matches.

**On matches the values were not fitted on** (`scripts/check_effect_sizes.py`, each match left out in turn): balls won
back are confirmed at about a third of the full-sample size (slope 0.35, 95% range 0.12 to
0.58), so the page shows won-back gains at that size. Box entries are not confirmed for single moments
(slope -0.13, range -0.52 to 0.26), so the page shows their direction in words only.

## Shape Gap (settled defence)

For each settled-defence moment, 80 moves are tried (the 5 defenders nearest the ball, 1.75 m or 3.5 m, 8
directions); each is scored by the danger of the pass: for every possible receiver, the chance he is picked, times the
chance the pass arrives, times the threat he would then have (own models from the provided data only,
`scripts/fit_shape_model.py`). Shape Gap is the best move's danger cut minus what tiny 0.3 to 0.6 m moves achieve.

**Real-match check**: each moment in the worst-positioned quarter is paired with the most similar moment in the
best-positioned quarter (same block, similar ball position and attackers); box entries within 10 s, 95% ranges from
resampling whole matches.
- With models that have not seen the match (`scripts/check_shape_gap_fair.py`, then `check_shape_gap.py --fair`):
  worse-positioned 23.7 vs better-positioned 21.9 box entries per 100 (difference +1.8,
  95% range -0.2 to +4.2, 2,023 pairs): the range just includes 0, so on its own this is not proven. Regression with
  the same situation controls: +1.01 box entries per 100 per standard deviation of Shape Gap [+0.35, +1.67], p = 0.003, so a bigger Shape Gap does go with more box entries, at a smaller size.
- With the shipped model, trained on all 20 matches (`scripts/check_shape_gap.py`): 26.3 vs 21.9
  (difference +4.4, 95% range +2.7 to +6.4, 2,023 pairs). It sees the matches it is checked on, so it flatters.

## Body-pose data (2 matches)

SkillCorner's pose data covers 2 of the 20 matches (1925299, 1996435), streamed into memory from Hugging Face
(`firstrule.pose`). Rules locked in `docs/locked/LOCKED_POSE_FINAL.json`; `scripts/check_pose.py`.

- **The passer's head gives the pass away: PASSED, used.** Adding where the passer's head points 0.5 s before the pass
  (one number, fitted on one match and tested on the other) names the real receiver first 51.5% ->
  60.8% and 50.2% -> 61.9%, with a better log-likelihood both ways
  (fitted strength 1.705 and 1.717). Shape Gap uses it in those 2 matches, and the page shows where the passer is looking.
- **Facing your own goal when the ball is lost: FAILED, not used.** Players already facing their own goal started their
  recovery run -0.18 s sooner (95% range -0.40 to +0.03, p = 0.098, 359 runs): not clear enough.

## Tested and dropped: recovery routes over the next seconds

An engine that replays the real next 3 s and gives each player getting back his best route (`firstrule.recovery`,
`scripts/check_recovery.py`, rule and two addenda locked before each run) passed its first two checks: worse recovery
11.1 vs better 6.2 box entries per 100 between 3 s and 10 s (+4.9 [+2.1, +7.7], 514 pairs), regression
p = 0.0004. It failed the two that decide whether it goes on the page: controlling for how dangerous the moment really
was and where the ball and attackers were at 3 s, the route gap predicts nothing (p = 0.23), and it does no better than
the dumb rule "everyone getting back drops 4 m" (p = 0.29). It was measuring exposure, not better routes, so the page
keeps the channel run.

## Whole-team view

A team's rate is called different from the league only with 50+ turnovers in that pitch area and a gap of at least
3.5 standard errors (about 195 comparisons: 13 teams x 3 areas x 5 fixes). No team passes: the common fixes are
league-wide.

## Known limits

- Goal and box lines use a 105 x 68 m pitch; the real pitches are 104 to 106 m long (up to 0.5 m off).
- The page shows positions at a single moment; real defenders and attackers react to each other.
