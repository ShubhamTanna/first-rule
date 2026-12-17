"""Write docs/EVIDENCE.md from the shipped values (values.json, pose_values.json) and the recorded check results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = json.loads((ROOT / "src/firstrule/values.json").read_text())
PV = json.loads((ROOT / "src/firstrule/pose_values.json").read_text())
C = json.loads((ROOT / "docs/checks.json").read_text())  # results of the slow checks, recorded by hand from their output
A = {"high": "Attacking third", "mid": "Middle third", "deep": "Own third"}
f = lambda v: ("+" if v > 0 else "") + f"{v:.1f}"
pp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
cell = lambda e: f"{f(e['pts'])} [{f(e['ci95'][0])}, {f(e['ci95'][1])}] | {pp(e['p'])}"
rows = []
for th in ["high", "mid", "deep"]:
    E = V["evidence"][th]
    for k, lab in [("presser_1", "1st presser, instead of a protector"), ("presser_2", "2nd presser, instead of a protector"), ("presser_3", "3rd presser, instead of a protector")]:
        rows.append(f"| {A[th]} | {lab} | {cell(E[k]['won_back'])} | {cell(E[k]['box_entry'])} |")
    rows.append(f"| {A[th]} | One more player getting back, instead of out of the play | {cell(E['protector']['won_back'])} | {cell(E['protector']['box_entry'])} |")
rule = lambda th: (f"press with at least {V['min_pressers'][th]}" if V["min_pressers"][th] else "no pressing advice") + \
    ("; players out of the play get back if they can" if V["get_back"][th] else "")
S, H = V["held_out_size"]["regain5"], V["held_out_size"]["box10"]
P1 = PV["P1"]; k1, k2 = [k for k in P1 if k.startswith("fit_")]
P2 = PV["P2"]
R, G, GF = C["recovery"], C["shape_gap"], C.get("shape_gap_fair")
md = f"""# Evidence and checks

All numbers come from SkillCorner's open data: 20 A-League 2024/25 matches, {V['n_turnovers']:,} turnovers (from minute 2;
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
""" + "\n".join(rows) + f"""

Rules the tool takes from the significant values only: attacking third, {rule('high')}; middle third, {rule('mid')};
own third, {rule('deep')}. The ideal adds the nearest players who can reach the ball carrier within 2 s, and sends
players out of the play back if, running straight back in their own channel, they can get goal-side of the ball
within 5 s (the ball moving towards goal at 2.75 m/s), so they spread across the width. A second, weaker check
(each value fitted again on 200 random half-samples of the matches, `stable_half_samples` in values.json) measures
stability, not performance on unseen matches.

**On matches the values were not fitted on** (`scripts/check_effect_sizes.py`, each match left out in turn): balls won
back are confirmed at about a third of the full-sample size (slope {S['slope']:.2f}, 95% range {S['ci95'][0]:.2f} to
{S['ci95'][1]:.2f}), so the page shows won-back gains at that size. Box entries are not confirmed for single moments
(slope {H['slope']:.2f}, range {H['ci95'][0]:.2f} to {H['ci95'][1]:.2f}), so the page shows their direction in words only.

## Shape Gap (settled defence)

For each settled-defence moment, 80 moves are tried (the 5 defenders nearest the ball, 1.75 m or 3.5 m, 8
directions); each is scored by the danger of the pass: for every possible receiver, the chance he is picked, times the
chance the pass arrives, times the threat he would then have (own models from the provided data only,
`scripts/fit_shape_model.py`). Shape Gap is the best move's danger cut minus what tiny 0.3 to 0.6 m moves achieve.

**Real-match check**: each moment in the worst-positioned quarter is paired with the most similar moment in the
best-positioned quarter (same block, similar ball position and attackers); box entries within 10 s, 95% ranges from
resampling whole matches.
""" + (f"""- With models that have not seen the match (`scripts/check_shape_gap_fair.py`, then `check_shape_gap.py --fair`):
  worse-positioned {GF['worse']} vs better-positioned {GF['better']} box entries per 100 (difference {GF['diff']},
  95% range {GF['ci']}, {GF['pairs']} pairs): the range just includes 0, so on its own this is not proven. Regression with
  the same situation controls: {GF['reg']}, so a bigger Shape Gap does go with more box entries, at a smaller size.
""" if GF else "") + f"""- With the shipped model, trained on all 20 matches (`scripts/check_shape_gap.py`): {G['worse']} vs {G['better']}
  (difference {G['diff']}, 95% range {G['ci']}, {G['pairs']} pairs). It sees the matches it is checked on, so it flatters.

## Body-pose data (2 matches)

SkillCorner's pose data covers 2 of the 20 matches (1925299, 1996435), streamed into memory from Hugging Face
(`firstrule.pose`). Rules locked in `docs/locked/LOCKED_POSE_FINAL.json`; `scripts/check_pose.py`.

- **The passer's head gives the pass away: PASSED, used.** Adding where the passer's head points 0.5 s before the pass
  (one number, fitted on one match and tested on the other) names the real receiver first {P1[k1]['receiver_first_plain_pct']}% ->
  {P1[k1]['receiver_first_head_pct']}% and {P1[k2]['receiver_first_plain_pct']}% -> {P1[k2]['receiver_first_head_pct']}%, with a better log-likelihood both ways
  (fitted strength {P1[k1]['beta']} and {P1[k2]['beta']}). Shape Gap uses it in those 2 matches, and the page shows where the passer is looking.
- **Facing your own goal when the ball is lost: FAILED, not used.** Players already facing their own goal started their
  recovery run {P2['start_diff_s']:+.2f} s sooner (95% range {P2['ci95'][0]:+.2f} to {P2['ci95'][1]:+.2f}, p = {P2['p']:.3f}, {P2['with_a_start']} runs): not clear enough.

## Tested and dropped: recovery routes over the next seconds

An engine that replays the real next 3 s and gives each player getting back his best route (`firstrule.recovery`,
`scripts/check_recovery.py`, rule and two addenda locked before each run) passed its first two checks: worse recovery
{R['worse']} vs better {R['better']} box entries per 100 between 3 s and 10 s ({R['diff']}, {R['pairs']} pairs), regression
p = {R['p']}. It failed the two that decide whether it goes on the page: controlling for how dangerous the moment really
was and where the ball and attackers were at 3 s, the route gap predicts nothing (p = {R['pA']}), and it does no better than
the dumb rule "everyone getting back drops 4 m" (p = {R['pB']}). It was measuring exposure, not better routes, so the page
keeps the channel run.

## Whole-team view

A team's rate is called different from the league only with 50+ turnovers in that pitch area and a gap of at least
3.5 standard errors (about 195 comparisons: 13 teams x 3 areas x 5 fixes). No team passes: the common fixes are
league-wide.

## Known limits

- Goal and box lines use a 105 x 68 m pitch; the real pitches are 104 to 106 m long (up to 0.5 m off).
- The page shows positions at a single moment; real defenders and attackers react to each other.
"""
(ROOT / "docs/EVIDENCE.md").write_text(md)
print("wrote docs/EVIDENCE.md")
