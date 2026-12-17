"""Locked pose tests (docs/locked/LOCKED_POSE_FINAL.json), on the two matches with body-pose data.

P1  passer's head and the pass: does adding where the passer's head points (0.5 s before the pass) to the shipped
    pass-choice model name the real receiver better on a match it was not fitted on?
P2  body turn when falling back: do players of the team that lost the ball who already face their own goal start
    their recovery run sooner?

Run:  python scripts/check_pose.py      (streams both matches and their pose files; about 10 minutes)
Writes src/firstrule/pose_values.json with the fitted numbers and the verdicts.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize_scalar

from firstrule import shape as S
from firstrule.data import load_match
from firstrule.pose import POSE_MATCHES, body_direction, head_direction, load_pose
from firstrule.turnover import _state, find_turnovers

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "src" / "firstrule" / "pose_values.json"


def choice_probs(Mo, pos, vel, att, passer, cands):
    fg = S.cand_feats(pos, vel, att, passer, cands, False)
    vf = np.array([S.val_feats(pos, vel, att, pos[c] + vel[c] * min(0.6 + np.linalg.norm(pos[c] - pos[passer]) / 18.7, 2.0)) for c in cands], dtype=float)
    s = Mo["sel"].predict_proba(S.selF(fg, vf))[:, 1]
    return s / s.sum()


def p1_rows(M, Mo, P):
    rows = []
    for p in S.passes(M):
        c = S.candidates(M, p)
        if c is None or p["f"] - p["possession_start"] < 5 or p["offside"]:
            continue
        att, cands = c
        j = P.get(p["f"] - 5, {}).get(int(M.player_ids[p["passer"]]))
        h = head_direction(j) if j else None
        if h is None:
            continue
        h = h * p["s"]  # into the attacking-right frame of the pass
        ps = choice_probs(Mo, p["pos"], p["vel"], att, p["passer"], cands)
        d = p["pos"][cands] - p["pos"][p["passer"]]
        cos = (d @ h) / (np.linalg.norm(d, axis=1) + 1e-9)
        rows.append((ps, cos, cands.index(p["target"])))
    return rows


def ll(beta, rows):
    t = 0.0
    for ps, cos, ch in rows:
        z = np.log(ps + 1e-9) + beta * cos
        t += z[ch] - np.log(np.exp(z).sum())
    return t


def p2_rows(M, P):
    out = []
    for t in find_turnovers(M).to_dict("records"):
        if t["minute"] < 2:
            continue
        st = _state(M, t); f, s = int(t["frame"]), int(t["sign"])
        if f + 33 >= M.n_frames:
            continue
        for k, i in enumerate(st["ai"]):
            if st["job"][k] == "press":
                continue
            j = P.get(f, {}).get(int(M.player_ids[i]))
            b = body_direction(j) if j else None
            if b is None:
                continue
            pos = st["pos"][i]; g = np.array([52.5, 0.0]) - pos; g /= np.linalg.norm(g) + 1e-9
            facing = float(np.dot(b * s, g))
            tr = M.pos[f:f + 34, i] * s
            if not np.isfinite(tr).all():
                continue
            v = np.diff(tr, axis=0) / 0.1 @ g  # speed towards his own goal, every 0.1 s
            sm = np.convolve(v, np.ones(3) / 3, mode="valid")  # running average over 0.3 s
            hit = np.flatnonzero(sm[:30] >= 3.0)
            out.append({"turnover": t["event_id"], "mid": M.match_id, "facing_goal": int(facing > 0.5), "facing": facing,
                        "v0": float(v[0]), "dist_ball": float(np.linalg.norm(pos - st["ball"])), "third": t["third"],
                        "start": float((hit[0] + 1) * 0.1) if len(hit) else np.nan})
    return out


def main():
    Mo = S.load_model()
    R1, R2 = {}, []
    for m in POSE_MATCHES:
        M = load_match(m)
        frames = [p["f"] - 5 for p in S.passes(M)] + [int(t) for t in find_turnovers(M).frame]
        P = load_pose(m, frames)
        print(m, "pose frames", len(P), flush=True)
        R1[m] = p1_rows(M, Mo, P)
        R2 += p2_rows(M, P)
    res = {"P1": {}, "P2": {}}
    ok1 = True
    for a, b in [(POSE_MATCHES[0], POSE_MATCHES[1]), (POSE_MATCHES[1], POSE_MATCHES[0])]:
        beta = minimize_scalar(lambda x: -ll(x, R1[a]), bounds=(-5, 5), method="bounded").x
        te = R1[b]
        top_plain = np.mean([np.argmax(ps) == ch for ps, _, ch in te])
        top_head = np.mean([np.argmax(np.log(ps + 1e-9) + beta * c) == ch for ps, c, ch in te])
        ll_plain, ll_head = ll(0.0, te) / len(te), ll(beta, te) / len(te)
        ok1 &= bool(top_head > top_plain and ll_head > ll_plain)
        res["P1"][f"fit_{a}_test_{b}"] = {"beta": round(beta, 3), "passes": len(te), "receiver_first_plain_pct": round(100 * top_plain, 1),
                                          "receiver_first_head_pct": round(100 * top_head, 1), "loglik_plain": round(ll_plain, 4), "loglik_head": round(ll_head, 4)}
        print(f"P1 fit on {a}, test on {b}: receiver named first {100 * top_plain:.1f}% -> {100 * top_head:.1f}% with the head; "
              f"log-likelihood {ll_plain:.4f} -> {ll_head:.4f} (n={len(te)}, beta={beta:.2f})")
    beta_all = minimize_scalar(lambda x: -ll(x, R1[POSE_MATCHES[0]] + R1[POSE_MATCHES[1]]), bounds=(-5, 5), method="bounded").x
    res["P1"].update({"beta_both": round(beta_all, 3), "pass": ok1})
    print("P1 VERDICT:", "PASS" if ok1 else "FAIL", f"(beta on both matches {beta_all:.2f})")

    D = pd.DataFrame(R2)
    print(f"P2 players: {len(D)}; facing own goal {100 * D.facing_goal.mean():.0f}%; started a recovery run within 3 s {100 * D.start.notna().mean():.0f}%")
    d = D.dropna(subset=["start"])
    m = smf.ols("start ~ facing_goal + v0 + dist_ball + C(third)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.turnover})
    lo, hi = m.conf_int().loc["facing_goal"]
    eff, p = float(m.params["facing_goal"]), float(m.pvalues["facing_goal"])
    ok2 = bool(eff <= -0.15 and hi < 0 and p < 0.05)
    print(f"P2 facing his own goal: recovery run starts {eff:+.2f} s [{lo:+.2f}, {hi:+.2f}], p = {p:.4f} (n={len(d)})")
    print("P2 VERDICT:", "PASS" if ok2 else "FAIL")
    res["P2"] = {"players": int(len(D)), "with_a_start": int(len(d)), "start_diff_s": round(eff, 3), "ci95": [round(lo, 3), round(hi, 3)], "p": round(p, 4), "pass": ok2,
                 "react_facing_goal_s": 0.3, "react_facing_away_s": round(0.3 - eff, 2) if ok2 else 0.3}
    OUT.write_text(json.dumps(res, indent=1)); print("wrote", OUT)


if __name__ == "__main__":
    main()
