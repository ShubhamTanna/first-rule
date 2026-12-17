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

Checks on real outcomes (they change nothing, they print results):

| Script | What it checks | Result (2026-12-17) |
|---|---|---|
| `check_effect_sizes.py [cache.pkl]` | Are the turnover values the right size on matches they were not fitted on? | Balls won back: slope 0.35 [0.13, 0.57], so confirmed at about a third of the size. Box entries: 0.06 [-0.28, 0.41], not confirmed for single moments. |
| `check_recovery.py [workers]` | Locked test of the next-seconds recovery engine: do turnovers whose players got back far from the engine's best routes concede more box entries between 3 s and 10 s? | PASS. 11.1 vs 7.2 box entries per 100 in 567 matched pairs, difference +3.9 [+1.3, +6.2]; regression +1.74 per standard deviation, p = 0.0005, and still +1.59 (p = 0.0009) after controlling for the MPV job counts |
| `check_shape_gap.py` | Do worse-positioned defences (bigger Shape Gap) concede more box entries in matched real moments? | 26.1 vs 22.4 per 100, difference +3.7 [+2.0, +5.6] over 2,023 pairs |

`cache.pkl` is optional: pass the same path to steps 1 and the first check to build the turnover table once.
Steps 2 and 3 take the longest (about an hour each on two CPU cores).
