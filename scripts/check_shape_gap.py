"""Real-match check for Shape Gap: do worse-positioned defences concede more box entries?

For every settled-defence moment (site/data/<match>.json, from build_site_data.py) this takes the Shape Gap the
tool shows and works out from tracking whether the attack got the ball into the box within 10 seconds. Then:

  1. matched pairs: each moment in the worst-positioned quarter (biggest Shape Gap) is paired with the most similar
     moment in the best-positioned quarter (smallest gap), same block, similar ball position and attacking numbers;
     box entries per 100 are compared, with a 95% range from resampling whole matches (1,000 times);
  2. a regression of box entry on the gap with the same situation controls, errors clustered by match.

Note: the shipped pass model is trained on all 20 matches. The exploration version of this check scored each match
with a model not trained on it; it found 18.2 vs 15.7 box entries per 100 (worse vs better positioned).
The repo version's result is recorded in docs/BUILD_SPEC.md.

Run:  python scripts/check_shape_gap.py      (streams the 20 matches from SkillCorner's GitHub, about 5 minutes)
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.neighbors import NearestNeighbors

from firstrule.data import load_match
from firstrule.shape import settled_moments

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "site" / "data"
ST = ["ball_x", "ball_y", "att_ahead", "att_near_ahead", "att_ft", "att_box"]


def box_within_10s(match, f: int, sign: int, team: int) -> float:
    """1 if the attack gets the ball into the defending team's box within 10 s of frame f, before the defending
    team wins it back (same rule as for turnovers)."""
    pp = match.events[match.events.event_type == "player_possession"]
    regain = pp[(pp.team_id != team) & (pp.frame_start > f)].frame_start
    end = min(int(regain.min()) if len(regain) else f + 100, f + 100)
    valid, box = False, 0
    for k in range(f, max(min(end, match.n_frames - 1), f + 1), 5):
        b = match.ball[k] * sign
        if not np.isfinite(b).all() or (np.isfinite(match.pos[k, :, 0]) & (match.team_ids == team)).sum() < 5:
            continue
        valid = True
        if b[0] > 36 and abs(b[1]) < 20.16:
            box = 1
    return float(box) if valid else np.nan


def situation(m: dict) -> dict:
    bx, by = m["ball"]
    A = np.array([[p[4], p[5]] for p in m["pl"] if p[1]], dtype=float)
    A = A[np.argsort(np.hypot(A[:, 0] - bx, A[:, 1] - by))][1:]  # leave out the passer (attacker nearest the ball)
    ahead = A[:, 0] > bx
    return {"ball_x": bx, "ball_y": abs(by), "att_ahead": int(ahead.sum()),
            "att_near_ahead": int((ahead & (np.hypot(A[:, 0] - bx, A[:, 1] - by) < 20)).sum()),
            "att_ft": int((A[:, 0] > 17.5).sum()), "att_box": int(((A[:, 0] > 36) & (np.abs(A[:, 1]) < 20.16)).sum())}


def main():
    fair = None
    if "--fair" in sys.argv:  # gaps from models that have not seen the match (scripts/check_shape_gap_fair.py)
        fair = pickle.load(open(Path(__file__).resolve().parents[1] / "build" / "cache" / "shape_gap_fair.pkl", "rb"))
        print("using Shape Gap from models that have not seen the match")
    rows = []
    for e in json.load(open(DATA / "index.json")):
        mid = int(e["id"])
        site = {m["id"]: m for m in json.load(open(DATA / f"{mid}.json"))["settled"]}
        M = load_match(mid)
        for s in settled_moments(M).to_dict("records"):
            m = site.get(str(s["event_id"]))
            if m is None:
                continue
            y = box_within_10s(M, int(s["f"]), M.attack_sign(int(s["team"]), int(s["period"])), int(s["team"]))
            g = fair.get((mid, str(s["event_id"]))) if fair is not None else None
            if fair is not None and g is None:
                continue
            rows.append({"mid": mid, "gap": g["gap"] if g else m["gap"], "block": m["w"], "box10": y, **situation(m)})
        print(mid, len(rows), flush=True)
    O = pd.DataFrame(rows).dropna(subset=["box10"])
    print(f"\nmoments: {len(O)}; box entry within 10 s: {100 * O.box10.mean():.1f} per 100")

    q = pd.qcut(O.gap.rank(method="first"), 4, labels=False)
    worst, best = O[q == 3].reset_index(drop=True), O[q == 0].reset_index(drop=True)
    Z = O[ST].std()
    pairs = []
    for blk in O.block.unique():
        w, b = worst[worst.block == blk], best[best.block == blk]
        if len(w) and len(b):
            ix = NearestNeighbors(n_neighbors=1).fit((b[ST] / Z).values).kneighbors((w[ST] / Z).values)[1][:, 0]
            pairs += [(w.iloc[i], b.iloc[j]) for i, j in enumerate(ix)]
    diff = np.array([a.box10 - b.box10 for a, b in pairs])
    mids = np.array([a.mid for a, _ in pairs]); um = np.unique(mids); where = {m: np.where(mids == m)[0] for m in um}
    rng = np.random.default_rng(0)
    boot = [diff[np.concatenate([where[m] for m in rng.choice(um, len(um))])].mean() for _ in range(1000)]
    print(f"matched pairs: {len(pairs)}  worse-positioned {100 * np.mean([a.box10 for a, _ in pairs]):.1f} vs "
          f"better-positioned {100 * np.mean([b.box10 for _, b in pairs]):.1f} box entries per 100; "
          f"difference {100 * diff.mean():+.1f} [{100 * np.percentile(boot, 2.5):+.1f}, {100 * np.percentile(boot, 97.5):+.1f}]")

    O["gapz"] = (O.gap - O.gap.mean()) / O.gap.std()
    ctl = " + ball_x + I(ball_x**2) + ball_y + att_ahead + att_near_ahead + att_ft + att_box + C(block)"
    r = smf.ols("box10 ~ gapz" + ctl, data=O).fit(cov_type="cluster", cov_kwds={"groups": O.mid})
    lo, hi = r.conf_int().loc["gapz"]
    print(f"regression: one standard deviation more Shape Gap -> {100 * r.params['gapz']:+.2f} box entries per 100 "
          f"[{100 * lo:+.2f}, {100 * hi:+.2f}], p = {r.pvalues['gapz']:.3f}")


if __name__ == "__main__":
    main()
