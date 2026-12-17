"""Locked test for the next-seconds recovery engine (docs/locked/LOCKED_RECOVERY.json, with addendum 1).

Step 1 (slow, about an hour on two cores): run firstrule.recovery.recovery_runs on every turnover from minute 2 in all
20 matches, and work out from tracking whether the opponent got the ball into the box between 3 s and 10 s (stopping
when the team that lost the ball wins it back). Results are kept in build/recovery/<match>.pkl.
Step 2: the test. Primary: matched pairs, largest recovery-gap quarter vs the most similar turnover in the smallest
quarter (same pitch third; ball position, attackers ahead and near, players getting back), turnovers with a box entry in
the first 3 s left out, 95% range from resampling whole matches. Secondary: regression with the MPV situation controls.

Run:  python scripts/check_recovery.py [workers]
"""
from __future__ import annotations

import pickle
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from firstrule.data import list_matches, load_match  # noqa: E402
from firstrule.recovery import recovery_runs  # noqa: E402
from firstrule.shape import load_model  # noqa: E402
from firstrule.turnover import find_turnovers, turnover_table  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "build" / "recovery"


def box_between(match, t, a: int, b: int) -> float:
    """1 if the team that won the ball gets it into the other box between frames f+a and f+b, before a regain."""
    f, s, lost, won = int(t["frame"]), int(t["sign"]), int(t["team_lost"]), int(t["team_won"])
    pp = match.events[match.events.event_type == "player_possession"]
    regain = pp[(pp.team_id == lost) & (pp.frame_start > f)].frame_start
    end = min(int(regain.min()) if len(regain) else f + b, f + b, match.n_frames - 1)
    if end <= f + a:  # won back (or match over) before the window starts
        return np.nan
    valid, box = False, 0
    for k in range(f + a, end + 1, 5):
        if k >= match.n_frames:
            break
        x = match.ball[k] * s
        if not np.isfinite(x).all() or (np.isfinite(match.pos[k, :, 0]) & (match.team_ids == won)).sum() < 5:
            continue
        valid = True
        if x[0] > 36 and abs(x[1]) < 20.16:
            box = 1
    return float(box) if valid else np.nan


def one(mid: int):
    path = OUT / f"{mid}.pkl"
    if path.exists():
        return mid, "skipped"
    for attempt in range(4):
        try:
            M = load_match(mid); break
        except Exception as e:  # streaming occasionally drops
            print("retry", mid, type(e).__name__, flush=True)
    Mo = load_model()
    rows = []
    for t in find_turnovers(M).to_dict("records"):
        if t["minute"] < 2:
            continue
        r = recovery_runs(M, t, Mo)
        if r is None:
            continue
        f3 = min(int(t["frame"]) + 30, M.n_frames - 1); sg = int(t["sign"])
        b3 = M.ball[f3] * sg; A3 = M.pos[f3][(M.team_ids == int(t["team_won"]))] * sg
        rows.append({"mid": mid, "event_id": t["event_id"], "third": t["third"], "gap": r["recovery_gap"], "cut": r["team_cut_pct"],
                     "naive_cut": r["naive_cut_pct"], "danger_real": r["danger_real"],
                     "ball_x3": float(b3[0]) if np.isfinite(b3).all() else np.nan,
                     "att_ahead3": int(np.nansum(A3[:, 0] > b3[0])) if np.isfinite(b3).all() else np.nan,
                     "n_back": len(r["players"]), "box_0_3": box_between(M, t, 0, 30), "box_3_10": box_between(M, t, 30, 100),
                     "players": [{k: p[k] for k in ("id", "name", "number", "best_run", "path", "real_path")} for p in r["players"]],
                     "taus": r["taus"]})
    tt = turnover_table(M)
    pickle.dump({"rows": rows, "table": tt}, open(path, "wb"))
    return mid, f"{len(rows)} turnovers scored"


def test():
    from fit_values import CTX
    parts = [pickle.load(open(p, "rb")) for p in sorted(OUT.glob("*.pkl"))]
    R = pd.DataFrame([r for p in parts for r in p["rows"]])
    X = pd.concat([p["table"].assign(mid=int(p["rows"][0]["mid"])) for p in parts if p["rows"]])
    O = R.merge(X.drop(columns=["third"]), on=["mid", "event_id"])
    O["phase"] = O.phase.fillna("none")
    print(f"turnovers scored: {len(R)} in {R.mid.nunique()} matches; median recovery gap {O.gap.median():.1f}%")
    O = O[(O.box_0_3 == 0) & O.box_3_10.notna()].copy()
    print(f"test set (no box entry in the first 3 s): {len(O)}; box entry 3-10 s: {100 * O.box_3_10.mean():.1f} per 100")
    ST = ["bx", "by", "b_ahead", "b_near", "n_back"]
    q = O.groupby("third").gap.transform(lambda g: pd.qcut(g.rank(method="first"), 4, labels=False))
    worst, best = O[q == 3].reset_index(drop=True), O[q == 0].reset_index(drop=True)
    Z = O[ST].std()
    pairs = []
    for th in O.third.unique():
        w, b = worst[worst.third == th], best[best.third == th]
        if len(w) and len(b):
            ix = NearestNeighbors(n_neighbors=1).fit((b[ST] / Z).values).kneighbors((w[ST] / Z).values)[1][:, 0]
            pairs += [(w.iloc[i], b.iloc[j]) for i, j in enumerate(ix)]
    diff = np.array([a.box_3_10 - b.box_3_10 for a, b in pairs])
    mids = np.array([a.mid for a, _ in pairs]); um = np.unique(mids); where = {m: np.where(mids == m)[0] for m in um}
    rng = np.random.default_rng(0)
    boot = [diff[np.concatenate([where[m] for m in rng.choice(um, len(um))])].mean() for _ in range(1000)]
    lo, hi = 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)
    print(f"PRIMARY matched pairs: {len(pairs)}; worse recovery {100 * np.mean([a.box_3_10 for a, _ in pairs]):.1f} vs better "
          f"{100 * np.mean([b.box_3_10 for _, b in pairs]):.1f} box entries per 100; difference {100 * diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    O["gapz"] = (O.gap - O.gap.mean()) / O.gap.std()
    m = smf.ols("box_3_10 ~ gapz + n_back" + CTX + " + C(third)", data=O).fit(cov_type="cluster", cov_kwds={"groups": O.mid})
    a, b = m.conf_int().loc["gapz"]
    print(f"SECONDARY regression: +1 sd recovery gap -> {100 * m.params['gapz']:+.2f} box entries per 100 [{100 * a:+.2f}, {100 * b:+.2f}], p = {m.pvalues['gapz']:.4f}")
    ok = lo > 0 and m.params["gapz"] > 0 and m.pvalues["gapz"] < 0.05
    print("VERDICT (primary + secondary):", "PASS" if ok else "FAIL (kill: the channel run stays)")
    # addendum 2: is it exposure, or a dumb rule, rather than better routes?
    O["ldanger"] = np.log(O.danger_real.clip(lower=1e-6)); O["naivez"] = (O.naive_cut - O.naive_cut.mean()) / O.naive_cut.std()
    d = O.dropna(subset=["ball_x3", "att_ahead3"])
    a_ = smf.ols("box_3_10 ~ gapz + n_back + ldanger + ball_x3 + att_ahead3" + CTX + " + C(third)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})
    print(f"A exposure controls: {100 * a_.params['gapz']:+.2f} [{100 * a_.conf_int().loc['gapz'][0]:+.2f}, {100 * a_.conf_int().loc['gapz'][1]:+.2f}], p = {a_.pvalues['gapz']:.4f}")
    b_ = smf.ols("box_3_10 ~ gapz + naivez + n_back + ldanger + ball_x3 + att_ahead3" + CTX + " + C(third)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})
    print(f"B with the dumb rule: route gap {100 * b_.params['gapz']:+.2f} (p = {b_.pvalues['gapz']:.4f}); dumb rule {100 * b_.params['naivez']:+.2f} (p = {b_.pvalues['naivez']:.4f})")
    j = smf.ols("box_3_10 ~ gapz + n_back + press + prot + out" + CTX + " + C(third)", data=O).fit(cov_type="cluster", cov_kwds={"groups": O.mid})
    print(f"with MPV job counts: {100 * j.params['gapz']:+.2f}, p = {j.pvalues['gapz']:.4f}")
    page = ok and a_.params["gapz"] > 0 and a_.pvalues["gapz"] < 0.05 and b_.params["gapz"] > 0 and b_.pvalues["gapz"] < 0.05
    print("VERDICT for the page (primary, secondary, A and B):", "KEEP the replay" if page else "DROP the replay (the channel run stays)")


if __name__ == "__main__":
    if "--test-only" not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        mids = [int(m) for m in list_matches().match_id]
        with Pool(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2) as P:
            for mid, msg in P.imap_unordered(one, mids):
                print("match", mid, msg, flush=True)
    test()
