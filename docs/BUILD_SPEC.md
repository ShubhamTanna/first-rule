# Build spec

The single source of truth for what this project is and what the code must reproduce.

> **Current scope (from 2026-12-16):** a moment tool with two methods, Marginal Presser Value (turnovers) and Shape Gap
> (settled defence), plus a whole-team view. Sections 2 to 5 below record the earlier, broader plan (the 25-instruction
> playbook and team reports) and are kept as history; the dated sections at the end describe what was built.
Approved by Shubham Tanna on 2026-12-13. If anything in the code disagrees with this file, the code is wrong
or this file must be updated on purpose.

## 1. Identity

- **Title:** The First Rule of Losing the Ball
- **Subtitle:** Pricing Transition and Positioning Decisions with Tracking and Pose Data
- **Package:** `firstrule` (repo `ShubhamTanna/first-rule`)
- **Competition:** SkillCorner x PySport Analytics Cup 2.0, USA region, football. Deadline 2026-12-19 00:01 UTC.
- **Rules that shape the code:** only the SkillCorner data provided (no outside data or models trained on outside
  data); data loaded into memory from SkillCorner's GitHub (no shipping or downloading it); open-source licence with
  `LICENSE.md`; README of at most 1,000 words and at most 2 figures or tables in total; video of at most 3 minutes.

## 2. What the product is

Give it any SkillCorner match. It tells you what to do the moment you lose the ball, where every defender should stand
when you don't win it back, and how both should change with the score. Every answer is an instruction with an
evidence label.

**Users and moments** (tracking arrives after the match, so no live claims): head coach / assistant (post-match
review), opposition analyst (pre-match), coaches (training design), recruitment (scouting).

**Story order:** Act 1 "Lost it" (old Chapter 2), Act 2 "Didn't win it back" (old Chapter 1), Act 3 "The
scoreboard" (old Chapter 3). Body findings are placed inside the act where they happen, not as a separate layer.

**Positioning against last year's winner** (simulated annealing positional optimisation, now in DataballPy): last
year showed how to find a better position in one frame; we test whether better positions change what happens in real
matches, and we price what to do the moment the ball is lost.

**Tone:** proven findings are stated plainly and firmly; caveats only where evidence is thinner, once. No overselling
(e.g. "every defender" is true and allowed; "every decision" is not).

## 3. Evidence labels

- **PROVEN**: passes the locked test (held-out matches or similar real moments, CI excludes 0).
- **STRONG SIGNAL**: consistent direction, close to but not past the locked bar.
- **BODY DATA**: from the 2 matches with pose (1925299, 1996435). Always say so.
- **NO HARM FOUND / NO EFFECT FOUND**: a real result that is a "no".
- **COACH'S NOTE**: Shubham's football view; untested or not backed. Visually separate from data findings.

Numbers are reported per 100 (the accurate unit) and, next to it, per match for an average team
(per-100 figure x that team's average count of such situations per match), computed by the clean code.

## 4. The playbook (25 instructions)

Numbers below are the exploration results. Phase 2 re-runs every one from the clean package; only re-run numbers are
quoted publicly. Regains = won back within 5 s; box entries = opponent box entries within 10 s; per 100 turnovers
unless stated.

### Act 1: Lost it
1. Lost it in midfield: add a presser. PROTECT->PRESS +6.8 regains, no extra threat conceded. PROVEN.
2. Lost it in your own half: protect, don't press. Pressing +5.9 box entries conceded. PROVEN.
3. Lost it high: keep attackers up. Pulling one back: net -4.7 box entries for your own next attack. PROVEN.
4. Never leave a player out of the game. OUT->PROTECT -2.8 box entries conceded (-0.64 xT); OUT->PRESS +5.4 regains. PROVEN.
5. Know your habit: players out of the game per turnover, 1.0 to 1.6 by team, stable (reliability 0.67). PROVEN.
6. First defender, lost high or midfield: square-on 33% regains vs side-on 22%; side-on +5 m ground; turned away -22 regains. BODY DATA. Deep: too few cases (34).
7. The deeper you lose it, the fewer run back: caught players (upfield of the ball, not pressing; locked F2 definition) who never start a recovery run within 4 s: 38% overall; 31% high, 35% mid, 53% own half. PROVEN. (Corrected 2026-12-14: the earlier 41% and 31/38/61 came from a different sample.)
8. Striker: 54% never run back (+19 points vs wingers, 54% vs 35%; corrected 2026-12-16, re-checked on unseen half-splits: same direction 100%). PROVEN. One who stayed up is used as an outlet after a regain 7% vs 13% for those who ran back: STRONG SIGNAL only (the difference is not significant; corrected 2026-12-14).
9. Wingers start late: 1.3 s vs 0.7 s for midfielders. PROVEN.

### Act 2: Didn't win it back
10. Goal-side, not just tight: off-line marker -> receiver turns 55% vs 27%; team-supported threat +0.13. PROVEN. Box entries +3.1 per 100. STRONG SIGNAL.
11. Step up with confidence: step-up advice proven on ground, defenders bypassed, crosses. PROVEN. Drop-back advice: see 21.
12. Shape score: best 5-defender shape cuts danger from about a 4.2% to 2.4% chance of a shot (engine estimate; relative cut 34.3% vs 10.6% placebo, gap 22.5 points; single move 17.4% vs 5.6%, gap 10.7). Similar real moments: better-placed defence 15.7 vs 18.2 box entries per 100 moments. PROVEN. xT 2.75 vs 2.37, team-supported threat 0.82 vs 0.76, xG 1.23 vs 0.94: STRONG SIGNAL.
13. Positioning is a stable team trait (split-half reliability 0.59 / 0.61). PROVEN.
14. Read the passer's head: receiver named first 48% (engine) -> 57% (+ body) -> 59% (+ head), 0.5 s before the pass; passes to where he looked complete beyond expectation (89% vs 85%); no-look passes underperform. BODY DATA.

### Act 3: The scoreboard
15. Price of pressing by score: drawing +7.2 regains / -0.2 box entries; winning +5.3 / +1.1; losing +4.4 / +2.7. Teams do not change their job split with the score (rules out more than about 0.2 players), nor after being punished. PROVEN.
16. Winger losing dribbles high: +0.12 s later recovery start per earlier loss; no effect deep. PROVEN.
17. Last 30 minutes (true match minute 60+): winning +0.29 m/s faster back, PROVEN; losing -0.13, STRONG SIGNAL; first hour: no clear effect. (Corrected 2026-12-14 after the match-time fix; the old +0.26 / -0.17 was really second half vs first half.)
18. After conceding, no slowdown (+0.11 m/s, CI includes 0). NO HARM FOUND. (Corrected 2026-12-14: "faster" was not proven.)

### Added from the kept-out review
19. Block the lane: blocked lanes complete 52% vs open 99% (real passes). PROVEN.
20. Getting back is a choice, not speed: only 14% of caught players goal-side after 3 s; those who physically could get back make it 20% vs 13%. STRONG SIGNAL (below the 15-point bar).
21. Dropping off gives up ground, not chances: drop-back advice concedes ground but no extra xT, team-supported threat, box entries or xG. NO HARM FOUND.
22. Late in matches, runs go missing, not slower: caught players who never run back rise +1.0 point per 10 minutes [0.5, 1.5] (about +9 by full time), allowing for the score; start time and speed of those who run do not change. PROVEN. (Replaces "no fatigue effect", which used the faulty match time; re-run on all 20 matches 2026-12-14.)
23. Hands on head after losing it: about 0.5 s later start back. STRONG SIGNAL, BODY DATA.
24. Bigger gap from the best shape -> more team-supported threat conceded (p = 0.008). PROVEN.
25. (Folded into 10) off-line marker box entries +3.1 per 100. STRONG SIGNAL.

### Coach's notes (Shubham's view, labelled as such)
- Lost it in your own half: jockey side-on (untested, 34 cases).
- Square-on is high risk, high reward, and cheap upfield (consistent with the data).
- Side-on shows the attacker wide (tested, not shown).
- Strikers sit between the centre-backs for the long ball (tested, not shown).
- Teams drop deeper when a game turns chaotic (tested, not backed).
- Morale matters more than tactics in getting back (partly backed: 16, 17, 23).

### Tested, not shown (printed by the tool for transparency)
Head down after losing it (measurement contaminated by duels: excluded, not just unproven); raised arm (2% of cases);
scanning (9% scan twice or more); knee bend / ready stance; disguised passes; defender facing in settled defence;
pressers' facing.

### Known issue fixed in the build (2026-12-14)
The exploration scripts computed match time as (period - 1) x 45 + minute, but `minute` is already the match minute,
and they capped it at 60. That double-counted the first half and flattened everything after the hour. Affected:
Ch3 time control and the "hurt" windows (re-run: conclusions unchanged), the morale "last 30 minutes" split
(re-run: numbers above), the fatigue test (re-run: result changed, instruction 22). The clean package uses the match
minute directly.

### Report v1 (2026-12-14)
Product page: 11 screens (one turnover, your bill, lost it, didn't win it back, scoreboard dial, players, opponent,
training focus, league table, how we know, build on it). Built by `firstrule.report.build_report` from a results
file; v1's results file comes from the exploration runs via `scripts/interim/build_results_v1.py` and is replaced by
the clean engines in Phase 2. Shape moments use the threat engine's best single move (1.75 or 3.5 m steps).

## 5. Tool design (four layers)

**Layer 1, building blocks** (swappable, any SkillCorner match): `load_match`, `load_pose`; `time_to_reach`;
`pass_success`; `pass_choice(use_body=True)`; `danger`, `xg`, `xt`, `supported_threat` (own models, provided data
only; users can plug in their own); `facing`, `head_direction`.

**Layer 2, engines:** `best_shape(frame, defenders=5)` (moves, danger before/after, evidence label per move);
`find_turnovers(match)`; `assign_jobs(turnover)` (press / protect / out, with race clock); `price(change, area,
score)` (per 100 and per match); `recovery_runs(turnover)`; `first_defender_stance(turnover)`;
`read_the_passer(pass)`.

**Layer 3, reports:** `playbook(team)` (all instructions with the team's numbers vs league, labels, coach's notes,
tested-not-shown); `match_review(match, team)` (worst moments by cost, before/after pitch pictures);
`opposition_report(team)`; `training_focus(team)`; `player_card(player)`; `league_table()`.

**Layer 4, delivery:** install from GitHub; one command makes an HTML report for any match; pre-built reports for all
20 matches as web pages (check hosting fits the rules first); walkthrough notebook; extension hooks (own danger
measure, own press distance, any SkillCorner league); automatic checks pinning every headline number.

## 6. Method facts the code must keep

- Data pinned to SkillCorner opendata commit `4340d274572876239c154c90bc507a9b3250a656`; all 20 matches verified
  bit-identical to the exploration data (positions, ball, periods, possession flag, players, teams, sides, events).
- Attack direction from tracking (`attack_sign`), never from event coordinates (not reliably normalised).
- Regains from events, not the tracking possession flag (it flickers: 64% "regains" vs 26% real).
- Validation: leave-one-match-out; match bootstrap; cluster-robust SEs by match; placebo tiny moves (<= 0.3 m) as the
  noise floor; momentum controls in reality checks; matched pairs for similar moments.
- Reach: TAU 0.3 s, VMAX 7 m/s. Completion: monotone boosted trees with defender geometry. Selection: pointwise
  boosted model normalised within each pass. Engine for the build: the danger-fix version (value = highest location
  danger reached in 10 s while keeping the ball). Ch1 gap headline numbers were produced on the earlier engine
  (shot value) and the threat engine (10.3 / 21.5); Phase 2 re-runs them on the build engine.
- Own xG: monotone boosted trees, 526 shots / 64 goals, AUC 0.757, 62.6 predicted vs 64 real goals.
- Own xT: 16 x 12 grid, mirrored, value iteration on tracking-derived actions.
- Team-supported threat: expected xG in the next 15 s, Poisson boosted trees with support counts.
- Pose: 25 fps, pose frame = round(tracking frame x 2.5); streamed from Hugging Face
  (`SkillCorner/opendata-bodypose`), never written to disk.
- Turnovers: 3,048 total, 2,800 where the attacking team lost it; jobs press / protect / out; race clock primary ball
  speed 2.75 m/s, horizon 3 s.

## 7. Build phases

0 decisions (done) -> 1 clean package -> 2 re-run every headline number from the clean code, pinned as tests ->
3 visuals -> 4 notebook and README (Shubham writes the README) -> 5 video (Shubham's voice) -> 6 submission checks
(clean-environment run by a fresh Claude Code session that has not seen the build chat).

## Report v2 (2026-12-15)
- Named methods: **Transition Role Value (TRV)** (value of switching one player's role after a turnover, by pitch area and score) and **Shape Gap** (share of attacking danger one realistic defender move removes).
- Traditional analytics UI: Team + Match filters (team report or single-match report), 8 tabs: Summary, Turnovers, Settled defence, Game state, Players, Opponent, League, Method.
- Animated turnovers (0-5 s, scrub and pause), suggested-position toggle for settled moments, clickable area x score TRV grid, sortable player table.
- Featured turnovers before minute 2 are skipped (kick-off artefacts). Opponent implications are only given when the gap to the league is meaningful.
- Interim builder: scripts/interim/build_results_v2.py -> build/results_v2.json -> build_report().

## Report v3 Plan tab (2026-12-15)
- The first tab is a coaching plan: up to 3 briefs (cost first), each in six steps: what to do, why, what we saw, evidence, see it in your own match (actual vs suggested), check it next match. Strengths are listed under "Keep doing".
- A measure only becomes "Watch" if it is worth at least 0.1 regains or box entries per match, 1 recovery run per match or 0.5 pts of Shape Gap. In a single-match view a measure needs at least 10 cases.
- scripts/interim/build_briefs.py finds the clearest real example for each instruction per team and per team-match (build/briefs_v3.json, merged into the results as "briefs"). The suggested view applies the instruction to the real frame; it is not a simulation.

## Scope change (2026-12-16): one moment in, the ideal out
- The product is a moment tool, like last year's winner: input a match and a moment, output what happened next to the ideal.
  Mode 1 = turnover (who should press, who should protect). Mode 2 = settled defence (Shape Gap positions). A whole-team
  view is the same engine over every moment of a team, as one extra page at the end. The team report, tabs and briefs are dropped.
- Checks behind the change (scripts/checks): the "value missed" in a single turnover does not predict that turnover's outcome
  once the situation is controlled for (failed), so the tool never says what one turnover cost. Every TRV recommendation
  re-estimated on 200 random half-splits of the 20 matches points the same way on the unseen half 94-100% of the time.
- Presser-by-presser values (scripts/fit_values.py -> src/firstrule/values.json, 2,717 turnovers from minute 2):
  attacking third 1st +8.2 / 2nd +7.0 balls won back per 100, 3rd no clear effect; middle third 2nd presser +10.6 (100% of
  unseen halves); own third 2nd presser +11.1 opponent box entries (94%). Each protector instead of a player out of play:
  -1.2 / -2.6 / -6.7 box entries by third (97-100%).
- Ideal jobs rule: add the nearest players who can reach the carrier within 2.0 s up to min_pressers (2 / 2 / 1); remove
  pressers only above max_pressers (own third: 1); every out-of-play player who can get goal-side within 5 s protects.
  Expected changes are shown only when every value behind them held on at least 90% of unseen halves.
- Rules read 2026-12-16 (pysport.org): repo holds everything except the data, works out of the box, LICENSE.md;
  README <= 1,000 words and <= 2 figures/tables; video <= 3 min voiced by the entrant; only the provided data. Hosted demos
  are not mentioned: asked on Discord. Default delivery: pip install + a notebook that streams the data at run time.

## Mode 2 engine in the package (2026-12-16)
- src/firstrule/shape.py: pass-option features, xT grid, ball-holder threat, danger, the 16-move single-defender optimiser,
  settled_moments(match) and analyse_moment(match, "mm:ss"). Shape Gap = 100 x (placebo best - real best) / danger.
- scripts/fit_shape_model.py rebuilds every training table from raw data (shots + cross-fitted xG, xT actions, threat frames,
  pass menus) and fits one model on all 20 matches -> src/firstrule/shape_model.pkl (1.1 MB; scikit-learn 1.9 pinned).
- Checks: package tables identical to the exploration tables (16,055 passes, 526 shots, 25,647 actions, 62,651 frames);
  package danger with the exploration models identical to the stored values (max difference 0). Shipped model vs the
  out-of-match models used for validation: danger correlation 0.97, Shape Gap correlation 0.90, same defender 68%, same
  exact move 61%. The ideal move is not unique: several moves can be about as good.

## Step 4-5: moment picker and the tool page (2026-12-16)
- list_moments(match, team, kind): every turnover (from minute 2) and settled-defence moment in a match, 0.2 s per match.
- Organiser answers (Discord, 2026-12-16): a hosted demo page showing player positions for selected moments is fine;
  derived result files in the repo are fine; a GIF can be one of the two README figures if it shows exactly one thing; no MP4s
  or external videos in the README; panels (a, b) count as separate figures. Deadline: Saturday 19 December 2026, 08:00 UTC.
- site/: one page (pick a match, a moment type, a team; list of moments; one pitch that moves from what happened to the ideal;
  effect and evidence). Data: site/data/<match>.json from scripts/build_site_data.py (all 20 matches). Published to GitHub Pages
  by .github/workflows/pages.yml (enable once: Settings > Pages > Source: GitHub Actions).
- analyse_moment now reports the runner-up defender and flags "several moves do about as well" when another defender's best
  move is within 2 points of danger cut.
- README figures: docs/fig1_turnover.gif and docs/fig2_settled.gif (scripts/make_gifs.py), one pitch each, actual -> ideal.
- notebooks/try_it.ipynb: pip install from GitHub, list moments, both modes, one team's biggest improvements. Clean install checked.

## Step 6: whole-team view, trade-offs (2026-12-17)
- Trade-offs: 174 of 2,717 turnovers (6.4%), all in the own third, where the ideal drops the 2nd presser: fewer balls won
  back, fewer box entries. The page tags them, explains them in Output, and lets coaches sort by either outcome alone.
- site/team.html + site/data/teams.json (scripts/build_team_data.py, run after build_site_data.py). Counts of the moment
  results per defending team, by pitch third, beside the league: already ideal, short of pressers, too many pressers,
  players not getting back, trade-offs; average pressers actual -> ideal; average worth if every turnover were ideal;
  players most often asked to change (20+ turnovers on the pitch); settled-defence median cut and most frequent movers.
- A team cell is called different from the league only with 50+ turnovers and a gap of 2+ standard errors (league rate).
  Result: only Melbourne City (attacking third, players not getting back 19% vs 31%) and Auckland FC (middle third, short of
  pressers 23% vs 30%) differ beyond chance; for the rest the common fixes are league-wide. League: already ideal 37.3%;
  own third too many pressers 68.8%; players not getting back 45.5% of turnovers.

## Names and effect sizes (2026-12-17)
- The turnover method is named **Marginal Presser Value (MPV)**: the value of each extra presser by pitch third
  (marginal analysis); the ideal adds pressers while the next one still has proven value. The settled-defence method
  stays **Shape Gap**. Both names are on the page, the team page and the evidence table.
- Effect sizes: every value is estimated on all 20 matches. Its direction held on unseen halves (200 splits), but the
  held-out test of setup scores came in at about 0.4 of the predicted size, so the page says sizes may be smaller on
  new matches. The README must say the same.
- The page title is now the project title, "The First Rule of Losing the Ball".

## Step 7: cleanup and real-outcome checks rerun from the repo (2026-12-17)
- Removed the old team report (src/firstrule/report), the interim report builders and the interim check scripts,
  which read exploration files outside the repo. The playbook findings they re-checked are not part of the tool.
- scripts/check_effect_sizes.py (package turnover table, leave-one-match-out): balls won back slope 0.35 [0.13, 0.57];
  box entries 0.06 [-0.28, 0.41]. The page now says: balls won back confirmed at about a third of the size shown;
  box entries kept their direction on unseen halves but are not confirmed for single moments.
- scripts/check_shape_gap.py (shipped model, 8,090 moments, box rule stops at the defenders' regain as for turnovers):
  matched pairs 26.1 vs 22.4 box entries per 100, +3.7 [+2.0, +5.6]; regression +1.60 per standard deviation of
  Shape Gap [+1.02, +2.17]. The exploration version with out-of-match models: 18.2 vs 15.7. Both are on the page.
- The README figures (docs/fig1_turnover.gif, docs/fig2_settled.gif) were missing from git; now committed.

## Page rule (2026-12-17, Shubham)
- The page shows only what the tool says, in as few plain words as possible: per moment, What happened / The ideal /
  What it's worth (whole numbers, "in every 100 turnovers like this") / Why. No caveat sentences, no hidden detail
  panels. The data source is stated once in the header. Checks, caveats and the full evidence table live in
  docs/EVIDENCE.md (linked from the footer), scripts/README.md and the README.
- "Biggest gain" order: moments where the ideal wins the ball back more often first, then box-entry-only gains.

## Recovery runs in channels (2026-12-17)
- Bug found by Shubham: players asked to get back were all sent to the nearest reachable point on the single
  ball-to-goal line, so they met just behind the ball and the ideal looked like a swarm on the carrier.
- Fix: a player getting back runs straight back in his own channel, racing a ball that moves towards goal at
  2.75 m/s, until he is 1 m goal-side of it; the earliest point he makes within 5 s is his spot, and the same run
  decides whether he can get back. MPV values and press rules unchanged (they use the jobs, not the spots).
- Effect: ideal out of play 0.56 -> 0.17 per turnover; already ideal 37.3% -> 32.8%; in moments with 2+ players
  getting back the closest two targets are a median 10.8 m apart (2.3% under 2 m). Team view: players not getting
  back 52.9% of turnovers; only Auckland FC now differs from the league beyond chance.
- scripts/build_site_data.py --turnovers-only rebuilds turnovers and keeps settled moments. A stale non-editable
  copy of the package (installed from GitHub by the notebook's install cell) had been shadowing the repo; it matched
  the repo code at the time, so earlier results stand. Now installed editable.

## Next-seconds recovery engine (2026-12-17)
- src/firstrule/recovery.py, rule locked 13:15 UTC, addendum 13:28 UTC (coordination, real route as an option,
  same effort on every route: channel-run sprint for players asked to get back, real distance for players already
  goal-side). Prototype on one match changed the design twice (stacking; unlimited sprints winning) before any outcome
  was looked at.
- Locked test PASSED (scripts/check_recovery.py): worse vs better recovery 11.1 vs 7.2 box entries per 100 (3-10 s),
  +3.9 [+1.3, +6.2], 567 pairs; regression +1.74, p = 0.0005; +1.59, p = 0.0009 with MPV job counts as controls;
  recovery gap uncorrelated with the out-of-play count (0.00). Results cached in build/recovery (not in git).

## Fixes after the independent review (2026-12-17)
- Rules from significant values only (match-clustered tests of each switch): attacking third no pressing advice; middle
  third press with at least 2; own third no pressing advice; players out of the play get back in the attacking and own
  thirds (not shown in the middle third, p = 0.06). "Unseen half-splits" renamed half-sample stability.
- Box entries: turnovers starting with the ball in the box are left out; the 10 s window is inclusive. Added pressers
  get a spot 1.5 m from the carrier on their own line.
- Page: won back at the held-out size (x 0.35); box entries in words only. Team view: 3.5 standard errors (about 195
  comparisons); no team differs. Notebook uses %pip.
- Recovery engine rerun with addendum 2: primary and secondary passed again, checks A (exposure) and B (dumb rule)
  failed, so the replay is dropped; results kept in build/recovery_v2. Documented in docs/EVIDENCE.md.
- Pose (docs/locked/LOCKED_POSE_FINAL.json, scripts/check_pose.py): P1 passer's head PASSED (receiver named first
  51.5 -> 60.8% and 50.2 -> 61.9% on the held-out match; beta 1.71) and is used in Shape Gap for matches 1925299 and
  1996435, with the head arrow on the page; P2 body facing own goal FAILED (-0.18 s, p = 0.10), not used.
- docs/EVIDENCE.md is generated by scripts/write_evidence.py from values.json, pose_values.json and docs/checks.json.
