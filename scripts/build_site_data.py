"""Pre-compute every moment of the 20 matches for the hosted tool page (site/data/<match_id>.json).

Turnovers take milliseconds; each settled-defence moment about 0.7 s, so this runs per match
and skips matches already written. Usage: python scripts/build_site_data.py [n_workers]
"""
from __future__ import annotations

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from firstrule.data import list_matches, load_match, load_meta
from firstrule.shape import _analyse_moment, candidates, load_model, passes, BLOCKS
from firstrule.turnover import THIRDS, _analyse, find_turnovers, values
from firstrule.pose import POSE_MATCHES, head_direction, load_pose

OUT = Path(__file__).resolve().parents[1] / "site" / "data"
ROOT_BUILD = Path(__file__).resolve().parents[1] / "build"


REC_STEP = 0.25  # s between replay samples
TURNOVERS_ONLY = "--turnovers-only" in sys.argv  # also read by worker processes
POSE_REDO = "--pose-settled" in sys.argv  # recompute settled moments of the two pose matches with the passer's head
_PV = Path(__file__).resolve().parents[1] / "src" / "firstrule" / "pose_values.json"
POSE_BETA = (json.loads(_PV.read_text())["P1"]["beta_both"] if _PV.exists() and json.loads(_PV.read_text())["P1"]["pass"] else 0.0)


def r1(v):
    return None if v is None else round(float(v), 1)


def one(mid: int):
    path = OUT / f"{mid}.json"
    keep = json.loads(path.read_text()) if path.exists() and (TURNOVERS_ONLY or POSE_REDO) else None
    if POSE_REDO and not TURNOVERS_ONLY and mid not in POSE_MATCHES:
        return mid, "skipped (no pose data)"
    if path.exists() and keep is None:
        return mid, "skipped"
    for attempt in range(4):
        try:
            M = load_match(mid); break
        except Exception as e:  # streaming occasionally drops
            print("retry", mid, type(e).__name__, flush=True)
    home, away = M.meta["home_team"], M.meta["away_team"]
    short = {M.home_team_id: home["short_name"], M.away_team_id: away["short_name"]}
    V, Mo = values(), load_model()
    SIZE = V["held_out_size"]["regain5"]["slope"]
    rec_file = ROOT_BUILD / "recovery" / f"{mid}.pkl"  # from scripts/check_recovery.py
    REC = {r["event_id"]: r for r in pickle.load(open(rec_file, "rb"))["rows"]} if rec_file.exists() else {}
    tos = []
    for t in find_turnovers(M).to_dict("records"):
        if t["minute"] < 2:
            continue
        r = _analyse(M, t, V); e = r["expected_change"]
        tos.append({"id": t["event_id"], "t": t["time"], "p": t["period"], "d": short[t["team_lost"]], "a": short[t["team_won"]], "w": THIRDS[t["third"]],
                    "jobs": r["jobs"], "ideal": r["ideal_jobs"], "ball": [r1(c) for c in r["ball"]],
                    # won back at the size that held on matches the values were not fitted on; box entries: direction only
                    "wb": r1(e["won_back_5s_pts"] * SIZE) if e["won_back_clear"] else None,
                    "bx": (-1 if e["opp_box_entry_10s_pts"] < 0 else 1) if e["opp_box_entry_clear"] and e["opp_box_entry_10s_pts"] != 0 else None,
                    "pl": [[q["number"], 0 if q["lost"] else 1, q["name"], q["role"] == "GK", r1(q["x"]), r1(q["y"]), q["job"], q["ideal"],
                            None if q.get("move_to") is None else [r1(c) for c in q["move_to"]], bool(q.get("too_far"))] for q in r["players"]]})
        rc = REC.get(t["event_id"])
        if rc:  # the next seconds: everyone as they really moved, players getting back on their best routes
            f0, sg = int(t["frame"]), int(t["sign"]); T = float(rc["taus"][-1]); ts = np.arange(0, T + 1e-9, REC_STEP)
            fr = [min(f0 + int(round(z * 10)), M.n_frames - 1) for z in ts]
            best = {p["id"]: p for p in rc["players"]}
            tr = lambda i: [[r1(c) for c in M.pos[k, i] * sg] for k in fr]
            for q, row in zip(r["players"], tos[-1]["pl"]):
                i = M.player_index(q["id"]); row.append(tr(i))
                b = best.get(q["id"])
                if b and b["best_run"] != "as he really ran":
                    P = np.array([[q["x"], q["y"]]] + b["path"]); tz = [0.0] + list(rc["taus"])
                    row.append([[r1(np.interp(z, tz, P[:, 0])), r1(np.interp(z, tz, P[:, 1]))] for z in ts])
                else:
                    row.append(None)
            tos[-1].update({"rT": T, "rs": REC_STEP, "rb": [[r1(c) for c in M.ball[k] * sg] for k in fr], "rc": r1(rc["gap"])})  # danger the routes remove beyond the placebo
    redo = POSE_REDO and mid in POSE_MATCHES  # settled moments recomputed only for the two pose matches
    st = keep["settled"] if keep and not redo else []
    pose_on = POSE_BETA and mid in POSE_MATCHES
    P = load_pose(mid, [p["f"] - 5 for p in passes(M)]) if pose_on and (not keep or redo) else {}
    for p in ([] if keep and not redo else passes(M)):
        if p["oop"] not in BLOCKS or p["f"] - p["possession_start"] < 10 or candidates(M, p) is None:
            continue
        look = None
        if pose_on:  # where the passer's head points 0.5 s before the pass (pose data)
            j = P.get(p["f"] - 5, {}).get(int(M.player_ids[p["passer"]]))
            h = head_direction(j) if j else None
            look = None if h is None else h * p["s"]
        r = _analyse_moment(M, p, Mo, look, POSE_BETA if look is not None else 0.0)
        st.append({"id": r["event_id"], "t": r["time"], "p": r["period"], "d": r["defending"], "a": r["attacking"], "w": r["block"],
                   "ball": [r1(c) for c in r["ball"]], "cut": r["danger_cut_pct"], "gap": r["shape_gap_pct"], "mv": r["mover"], "ru": r["runner_up"],
                   "sim": bool(r["several_moves_similar"]),
                   "pl": [[q["number"], 1 if q["attacking"] else 0, q["name"], q["role"] == "GK", r1(q["x"]), r1(q["y"]),
                           None if q["move_to"] is None else [r1(c) for c in q["move_to"]]] for q in r["players"]],
                   **({"look": r["look"], "passer": int(M.player_ids[p["passer"]]) and next(q["number"] for q in r["players"] if q["id"] == int(M.player_ids[p["passer"]]))} if r.get("look") else {})})
    meta = load_meta(mid)
    doc = {"match": {"id": mid, "home": home["short_name"], "away": away["short_name"], "score": [meta.get("home_team_score"), meta.get("away_team_score")],
                     "date": str(meta.get("date_time", ""))[:10]}, "turnovers": tos, "settled": st}
    path.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    return mid, f"{len(tos)} turnovers, {len(st)} settled"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for flag in ("--turnovers-only", "--pose-settled"):
        if flag in sys.argv:
            sys.argv.remove(flag)
    mids = [int(m) for m in list_matches().match_id]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as P:
        for mid, msg in P.imap_unordered(one, mids):
            print("match", mid, msg, flush=True)
    idx = []
    for mid in mids:
        d = json.loads((OUT / f"{mid}.json").read_text())["match"]
        idx.append(d)
    (OUT / "index.json").write_text(json.dumps(idx, separators=(",", ":")))
    print("index written")
