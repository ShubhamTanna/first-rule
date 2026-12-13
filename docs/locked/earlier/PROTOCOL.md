# Analysis protocol and locked hypotheses

The 20 matches were split by alternate match id into a discovery half and a confirmation half.
Hypotheses were explored on the discovery half only, written to the JSON files in this folder
(each has a `locked_at` timestamp), and only then tested on the confirmation half.

| File | Locked | What it contains |
|---|---|---|
| `LOCKED_HYPOTHESES.json` | 2026-12-05 06:53 UTC | H1-H3: goal-side angle, arrival time, distance |
| `LOCKED_COMBOS.json` | 2026-12-05 07:39 UTC | Combinations: goal-side x distance, goal-side x crowding, approach angle |
| `LOCKED_POSE.json` | 2026-12-05 | Body-pose measures: none met the locking rule on the discovery match |

The JSON files use the exploratory variable names. They map to the package names as follows:

| Exploratory name | Package name |
|---|---|
| `gs_angle` | `goal_side_angle` |
| `d0` | `distance` |
| `log_tta` | `log_time_to_arrive` |
| `ball_prog2` | `ball_prog_2s` |
| `n_opp5` | `opponents_within_5m` |
| `def_approach_angle` | `approach_angle` |
