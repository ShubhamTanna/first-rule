# The First Rule of Losing the Ball

*Pricing transition and positioning decisions with tracking and pose data*

SkillCorner x PySport Analytics Cup 2.0. **[Live tool](https://shubhamtanna.github.io/first-rule/)** · [Video](https://youtu.be/1lOk4QVbnIY) · [Evidence](docs/EVIDENCE.md) · [Notebook](https://colab.research.google.com/github/ShubhamTanna/first-rule/blob/main/notebooks/try_it.ipynb)

## The question

Every coach has a first rule for the moment the ball is lost: counter-press, or get back. I wanted to know whether the answer depends on where you lose it, priced in balls won back and box entries conceded. Then settled defence: what one player out of place costs.

**Bottom line: press with two in midfield, get back everywhere else.** 61% of the 2,696 turnovers in 20 A-League 2024/25 matches already had the right numbers; the tool shows the ideal, and its worth, for the rest.

## Method 1: Marginal Presser Value (after losing the ball)

Every outfield defender gets a job from the time he needs to reach the ball (0.3 s to react at his current speed, then 7 m/s; after Spearman, 2018): **press** (reaches the carrier within 1.5 s), **protect** (goal-side of the ball, or can get there within 3 s as it moves towards goal) or **out of play**.

Per pitch third, an OLS regression with errors clustered by match prices one more presser, or one more player getting back, against ball won back within 5 s and box entry conceded within 10 s. Controls: ball position, carrier speed and support, nearest defender, phase, score. Only effects with p < 0.05 become rules.

Per extra player, per 100 turnovers; balls won back at the size that held on unseen matches (0.35×; full sample in brackets), box entries as direction only:

- **Middle third:** a second presser instead of a protector wins the ball back about 4 more times (10.6 [5.0, 16.2], p = 0.0002); no clear box-entry effect.
- **Attacking third:** each player getting back instead of staying out of play wins it back about 2 more times (4.7 [1.2, 8.1], p = 0.008) and concedes fewer box entries (p = 0.005).
- **Own third:** each player getting back instead of staying out of play concedes fewer box entries (p = 0.004) but wins the ball back about 2 fewer times (6.4 [1.4, 11.5], p = 0.013). The tool follows the box entries.

![Figure 1](docs/fig1_turnover.gif)

*Figure 1. 25:38, Brisbane FC v Adelaide United. The ideal sends the 3 players out of the play straight back in their channels: 3 × 4.7 × 0.35 ≈ 5 more balls won back per 100 such turnovers.*

## Method 2: Shape Gap (settled defence)

For each of 8,090 settled moments (a pass against a set block), the tool tries 80 one-player moves (the 5 defenders nearest the ball × 1.75 m or 3.5 m × 8 directions) and scores each by the danger of the next pass:

danger = Σ over receivers of P(chosen) × P(completed) × threat

Choice and completion are gradient-boosted classifiers; threat is the xG the attacking team creates in the next 15 s from that receiver's position, from my own model on the 20 matches, using an expected-threat grid (Singh, 2018).

**Shape Gap** is the best move's danger cut minus the best cut from placebo moves of 0.3 m and 0.6 m over the same defenders and directions. Equal option counts remove best-of-80 luck, though not all that bigger moves add; hence the real-outcome test below.

In the two matches with SkillCorner body-pose data, the choice model also uses where the passer's head points half a second before the pass: something coordinate-only models, ghosting included (Le et al., 2017), cannot see.

![Figure 2](docs/fig2_settled.gif)

*Figure 2. 56:27, Brisbane FC in a low block. One defender moves 3.5 m and the danger of the next pass drops 68%, from 0.012 to 0.004 xG (Shape Gap 53%).*

## Does it hold up?

Each test was written down before it was run (`docs/locked/`); what failed was cut.

- **Turnover values on unseen matches** (leave-one-match-out): balls won back hold at 0.35× [0.12, 0.58]; box-entry sizes not confirmed.
- **Shape Gap against real outcomes**, with models that never saw the match: each standard deviation further from the best shape means 1.01 more box entries per 100 moments [0.35, 1.67], p = 0.003, with situation controls and errors clustered by match. The live tool uses the full-sample models.
- **Passer's head**, fitted on one pose match, tested on the other: the real receiver is ranked first 61% of the time instead of 51% (615 and 664 passes, both directions).
- **Cut:** press rules in the attacking and own thirds (not significant); a 3-second recovery-route engine (failed its controls); body facing own goal (p = 0.10); team-versus-league differences (none survive about 195 comparisons).

## Try it

```bash
pip install git+https://github.com/ShubhamTanna/first-rule
```

```python
import firstrule as fr

match = fr.load_match(1874553)
r = fr.analyse_turnover(match, "25:38")  # jobs, ideal_jobs, expected_change
m = fr.analyse_moment(match, "56:27")    # mover, danger_cut_pct, shape_gap_pct
```

To reproduce in a clean environment (Python 3.10+; internet needed, as data streams in):

```bash
git clone https://github.com/ShubhamTanna/first-rule && cd first-rule
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e . pytest && pytest
```

Full rebuild: [`scripts/README.md`](scripts/README.md).

**Data.** Only SkillCorner's open data, read into memory with `requests` from GitHub (tracking, events, phases) and Hugging Face (pose), both at pinned commits. Nothing is written to disk.

## Limits

- Observational: controls cannot rule out that part of an effect is the situation.
- 20 matches (20 clusters), one league, pose for two; per-third rules not corrected for multiple tests (the held-out check is the guard).
- Won back and box entries are not priced in one currency, so the own-third trade-off is a judgement.
- The ideal is judged at one moment; the attack's reaction is held at what happened.

MIT licence (`LICENSE.md`). Built with help from Claude (Anthropic) for code and review.

## References

- Le et al. (2017). Data-Driven Ghosting using Deep Imitation Learning.
- Singh (2018). Introducing Expected Threat (xT).
- Spearman (2018). Beyond Expected Goals.
