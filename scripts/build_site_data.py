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

OUT = Path(__file__).resolve().parents[1] / "site" / "data"
ROOT_BUILD = Path(__file__).resolve().parents[1] / "build"


REC_STEP = 0.25  # s between replay samples
TURNOVERS_ONLY = "--turnovers-only" in sys.argv  # also read by worker processes


def r1(v):
    return None if v is None else round(float(v), 1)


def one(mid: int):
    path = OUT / f"{mid}.json"
    keep = json.loads(path.read_text()) if path.exists() and TURNOVERS_ONLY else None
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
    rec_file = ROOT_BUILD / "recovery" / f"{mid}.pkl"  # from scripts/check_recovery.py
    REC = {r["event_id"]: r for r in pickle.load(open(rec_file, "rb"))["rows"]} if rec_file.exists() else {}
    tos = []
    for t in find_turnovers(M).to_dict("records"):
        if t["minute"] < 2:
            continue
        r = _analyse(M, t, V); e = r["expected_change"]
        tos.append({"id": t["event_id"], "t": t["time"], "p": t["period"], "d": short[t["team_lost"]], "a": short[t["team_won"]], "w": THIRDS[t["third"]],
                    "jobs": r["jobs"], "ideal": r["ideal_jobs"], "ball": [r1(c) for c in r["ball"]],
                    "wb": e["won_back_5s_pts"] if e["won_back_clear"] else None, "bx": e["opp_box_entry_10s_pts"] if e["opp_box_entry_clear"] else None,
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
            tos[-1].update({"rT": T, "rs": REC_STEP, "rb": [[r1(c) for c in M.ball[k] * sg] for k in fr], "rc": r1(rc["cut"])})
    st = keep["settled"] if keep else []
    for p in ([] if keep else passes(M)):
        if p["oop"] not in BLOCKS or p["f"] - p["possession_start"] < 10 or candidates(M, p) is None:
            continue
        r = _analyse_moment(M, p, Mo)
        st.append({"id": r["event_id"], "t": r["time"], "p": r["period"], "d": r["defending"], "a": r["attacking"], "w": r["block"],
                   "ball": [r1(c) for c in r["ball"]], "cut": r["danger_cut_pct"], "gap": r["shape_gap_pct"], "mv": r["mover"], "ru": r["runner_up"],
                   "sim": bool(r["several_moves_similar"]),
                   "pl": [[q["number"], 1 if q["attacking"] else 0, q["name"], q["role"] == "GK", r1(q["x"]), r1(q["y"]),
                           None if q["move_to"] is None else [r1(c) for c in q["move_to"]]] for q in r["players"]]})
    meta = load_meta(mid)
    doc = {"match": {"id": mid, "home": home["short_name"], "away": away["short_name"], "score": [meta.get("home_team_score"), meta.get("away_team_score")],
                     "date": str(meta.get("date_time", ""))[:10]}, "turnovers": tos, "settled": st}
    path.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    return mid, f"{len(tos)} turnovers, {len(st)} settled"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--turnovers-only" in sys.argv:  # rebuild turnovers, keep each file's settled moments
        sys.argv.remove("--turnovers-only")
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
