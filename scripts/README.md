# Scripts

Everything the tool ships was produced by these scripts, in this order. Each one streams SkillCorner's open data
from GitHub into memory; nothing is downloaded to disk.

| Step | Script | What it makes |
|---|---|---|
| 1 | `fit_values.py [cache.pkl]` | `src/firstrule/values.json`: Marginal Presser Value by pitch third, with 200 half-split checks |
| 2 | `fit_shape_model.py` | `src/firstrule/shape_model.pkl`: the pass-option model behind Shape Gap |
| 2b | `check_recovery.py [workers]` | `build/recovery/`: the best route back for every turnover (and the locked test); read by step 3 |
| 3 | `build_site_data.py [workers]` | `site/data/<match>.json` and `index.json`: every turnover and settled moment, for the web page |
| 4 | `build_team_data.py` | `site/data/teams.json`: the whole-team view |
| 5 | `make_gifs.py`, `make_replay_gif.py` | `docs/fig2_settled.gif`, and `docs/fig1_turnover.gif` recorded from the page (run `make_replay_gif.py` after `make_gifs.py`) |

Checks on real outcomes (they change nothing, they print results; full results in `docs/EVIDENCE.md`):

| Script | What it checks | Result (2026-12-17) |
|---|---|---|
| `check_effect_sizes.py [cache.pkl]` | Are the turnover values the right size on matches they were not fitted on? (writes `held_out_size` into values.json) | Balls won back: slope 0.35 [0.12, 0.58], about a third of the full-sample size. Box entries: not confirmed |
| `check_shape_gap_fair.py`, then `check_shape_gap.py --fair` | With pass models that have not seen the match: do worse-positioned defences concede more box entries? | Regression +1.01 per standard deviation, p = 0.003; matched pairs 23.7 vs 21.9, +1.8 [-0.2, +4.2] |
| `check_shape_gap.py` | The same with the shipped model (trained on all 20 matches, so it flatters) | 26.3 vs 21.9, +4.4 [+2.7, +6.4] |
| `check_pose.py` | Locked pose tests on the two pose matches | Passer's head: PASSED (receiver named first about 51% -> 61% on the unseen match), used. Body facing own goal: FAILED (p = 0.10), not used |
| `check_recovery.py [workers]` | Locked test of the next-seconds recovery engine | FAILED its exposure and dumb-rule checks (p = 0.23, 0.29): not on the page |

`cache.pkl` is optional: pass the same path to `fit_values.py` and `check_effect_sizes.py` to build the turnover table once.
