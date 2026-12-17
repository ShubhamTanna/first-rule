# Evidence and checks

All numbers come from SkillCorner's open data: 20 A-League 2024/25 matches, 2,717 turnovers (from minute 2)
and 8,090 settled-defence moments. Every test rule was written down before it was run (`docs/locked/`).

## Marginal Presser Value

What one change in a player's job is worth, per 100 turnovers (percentage points), by pitch third. Fitted with a
regression of each outcome on the number of pressers and protectors, controlling for the situation (ball position,
players around the ball, carrier speed, dribble, the nearest defender's time and position, phase of play, score), with errors clustered by match
(`scripts/fit_values.py`). **Held** is how often the value pointed the same way when fitted again on a random half of
the matches (200 random halves). The tool uses only values that held at least 90% of the time.

| Pitch third | Change | Ball won back within 5 s | Held | Opponent box entry within 10 s | Held |
|---|---|---|---|---|---|
| Attacking third | 1st presser, instead of a protector | +8.2 | 93% | +0.6 | 80% |
| Attacking third | 2nd presser, instead of a protector | +7.0 | 96% | +0.7 | 87% |
| Attacking third | 3rd presser, instead of a protector | +1.4 | 62% | +0.3 | 62% |
| Attacking third | One more protector, instead of out of play | – | – | -1.2 | 98% |
| Middle third | 1st presser, instead of a protector | +2.8 | 70% | +4.3 | 80% |
| Middle third | 2nd presser, instead of a protector | +10.6 | 100% | -0.5 | 56% |
| Middle third | 3rd presser, instead of a protector | +4.2 | 88% | +1.0 | 60% |
| Middle third | One more protector, instead of out of play | – | – | -2.6 | 97% |
| Own third | 1st presser, instead of a protector | +0.4 | 52% | +18.1 | 80% |
| Own third | 2nd presser, instead of a protector | +9.4 | 90% | +11.1 | 94% |
| Own third | 3rd presser, instead of a protector | -4.9 | 87% | +2.4 | 63% |
| Own third | One more protector, instead of out of play | – | – | -6.7 | 100% |

Rules the tool takes from this (pressers by third: Attacking third: at least 2, Middle third: at least 2, Own third: at least 1, at most 1): the ideal adds the nearest players who can reach the ball carrier
within 2 s until the minimum is met, removes pressers only above the maximum, and sends players out of the play
back if, running straight back in their own channel, they can get goal-side of the ball within 5 s (the ball
moving towards goal at 2.75 m/s). So players getting back spread across the width, covering the channels.

**On matches the values were not fitted on** (`scripts/check_effect_sizes.py`, each match left out in turn): turnovers
whose job split scored better did win the ball back more often, at about a third of the size above (slope 0.35,
95% range 0.13 to 0.57). For opponent box entries the values kept their direction on unseen halves, but scoring single
turnovers with them did not predict box entries on new matches (slope 0.06, range -0.28 to 0.41): not confirmed.

## Shape Gap

For each settled-defence moment, 80 moves are tried (the 5 defenders nearest the ball, 1.75 m or 3.5 m, 8
directions); each is scored by the danger of the pass: for every possible receiver, the chance he is picked, times the
chance the pass arrives, times the threat he would then have (own models, `scripts/fit_shape_model.py`). Shape Gap
is the best move's danger cut minus what tiny 0.3 to 0.6 m moves achieve, so it measures real gains, not noise.

**Real-match check** (`scripts/check_shape_gap.py`): each moment in the worst-positioned quarter is paired with the
most similar moment in the best-positioned quarter (same block, similar ball position and attackers). Worse-positioned
defences let the attack into the box 26.1 times per 100, better-positioned ones 22.4 (difference +3.7, 95% range
+2.0 to +5.6, 2,023 pairs, resampling whole matches). With each match scored by a model not trained on it
(exploration version): 18.2 vs 15.7.

## Whole-team view

A team's rate is called different from the league only with 50+ turnovers in that pitch area and a gap of at least
2 standard errors. Only Auckland FC passes (middle third: short of pressers in 23% of turnovers vs 30% for the league); for
the other teams the common fixes are league-wide.
