"""Find one clear real example for each coaching instruction, per team and per team-match.

Interim script (Phase 1). Reads the exploration tables and streams tracking for the
candidate turnovers, then writes build/briefs_v3.json, which build_report merges in.

For every instruction it looks for the clearest real turnover and the single player
whose job should change:
  press_mid   midfield turnover with 0-1 pressers: the nearest protector (within 12 m) goes to the ball
  press_deep  own-third turnover with 3+ pressers: the presser furthest from the ball drops goal-side
  out         3+ players out of play: the one closest to a goal-side position runs there
  never       a player caught upfield who did not start a recovery run: his goal-side position
The suggested view applies the instruction to the real frame; it is not a simulation.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from firstrule.data import list_matches, load_match, load_meta

ENG = Path(os.environ.get("FR_EXPLORATION", "/home/claude/engine"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "build/briefs_v3.json")
GOAL = np.array([52.5, 0.0])  # the team that lost the ball defends the right-hand goal in every drawing
N_CAND = 8

X = pd.read_pickle(ENG / "ch2_main3.pkl").reset_index(drop=True)
X = X[X.minute >= 2]
PL = pd.read_pickle(ENG / "step2_players.pkl")
PL["never"] = PL.run_t.isna().astype(int)
PL = PL[PL.loss.isin(["pass", "possession_loss"])]
CA = PL[(PL.caught == 1) & (PL.press == 0)]
CHP = pd.read_pickle(ENG / "ch2_players.pkl")

matches = list_matches()
TEAM_NAME, LABEL = {}, {}
names = {}
for _, m in matches.iterrows():
    TEAM_NAME[int(m.home_team_id)] = m.home_team
    TEAM_NAME[int(m.away_team_id)] = m.away_team
    meta = load_meta(int(m.match_id))
    LABEL[int(m.match_id)] = f"{m.home_team} {meta.get('home_team_score')}-{meta.get('away_team_score')} {m.away_team}, {m.date_time[:10]}"
    for p in meta["players"]:
        names[int(p["id"])] = {"name": p.get("short_name") or f'{p["first_name"]} {p["last_name"]}', "number": p.get("number")}


def r(x, n=1):
    return None if x is None or not np.isfinite(float(x)) else round(float(x), n)


def carry(frames):
    """Players who leave the tracked area mid-clip keep their last known position."""
    for k in range(1, len(frames)):
        for j, pt in enumerate(frames[k]):
            if pt[0] is None:
                frames[k][j] = frames[k - 1][j]
    return frames


def goalside_spot(p, ball):
    """Nearest point to the player on the line from the ball to the centre of his own goal."""
    d = GOAL - ball
    t = np.clip(np.dot(p - ball, d) / np.dot(d, d), 0.15, 1.0)
    return ball + t * d


def anim(row, Mt):
    f = int(row.f)
    s = Mt.attack_sign(int(row.B), int(row.period))
    pj = PL[(PL.mid == row.mid) & (PL.eid == row.eid)].set_index("i")
    cj = CHP[(CHP.mid == row.mid) & (CHP.eid == row.eid)].set_index("i")
    idx = [i for i in range(Mt.pos.shape[1]) if not np.isnan(Mt.pos[f, i, 0])]
    players = []
    for i in idx:
        lost = int(Mt.team_ids[i]) == int(row.A)
        job = None
        if lost and str(Mt.roles[i]) != "GK":
            job = "press" if i in pj.index and pj.loc[i, "press"] == 1 else "out" if i in cj.index and cj.loc[i, "back_2.75_3"] == 0 else "protect"
        nm = names.get(int(Mt.player_ids[i]), {})
        players.append({"lost": lost, "job": job, "n": nm.get("number"), "name": nm.get("name"), "role": str(Mt.roles[i]), "_i": i})
    frames, balls = [], []
    for k in range(0, 51, 5):
        fr = min(f + k, Mt.n_frames - 1)
        frames.append([[r(Mt.pos[fr, i, 0] * s), r(Mt.pos[fr, i, 1] * s)] for i in idx])
        b = Mt.ball[fr]
        balls.append([r(b[0] * s), r(b[1] * s)] if not np.isnan(b[0]) else None)
    return {"mid": int(row.mid), "eid": str(row.eid), "match": LABEL[int(row.mid)], "team": int(row.A), "team_name": TEAM_NAME[int(row.A)],
            "opp_name": TEAM_NAME[int(row.B)], "minute": int(row.minute), "third": row.third,
            "split": {j: int(row[j]) for j in ["press", "prot", "out"]}, "regained": bool(row.regain5), "box": bool(row.box10),
            "players": players, "frames": carry(frames), "balls": balls}


def who(p):
    return f"{p['name']} (#{p['n']})" if p.get("n") is not None else p["name"] or "A player"


def suggest(lever, a, pid_i=None):
    """Return the single job change the instruction asks for in this real frame, or None if the moment is not a clear example."""
    if a["balls"][0] is None:
        return None
    ball = np.array(a["balls"][0])
    pos = [np.array(p) for p in a["frames"][0]]
    own = [j for j, p in enumerate(a["players"]) if p["lost"] and p["role"] != "GK"]
    press = [j for j in own if a["players"][j]["job"] == "press"]
    if lever == "press_mid":
        prot = [j for j in own if a["players"][j]["job"] == "protect"]
        if not prot:
            return None
        j = min(prot, key=lambda k: np.linalg.norm(pos[k] - ball))
        d = float(np.linalg.norm(pos[j] - ball))
        if d > 12:
            return None
        lead = f"Only {who(a['players'][press[0]])} went to the ball." if len(press) == 1 else "Nobody went to the ball."
        return {"i": j, "type": "press", "to": [r(ball[0]), r(ball[1])], "dist": r(d, 0),
                "text": f"{lead} {who(a['players'][j])} was {d:.0f} m away and could have been the {'second' if press else 'first'} presser."}
    if lever == "press_deep":
        if len(press) < 3:
            return None
        j = max(press, key=lambda k: np.linalg.norm(pos[k] - ball))
        to = goalside_spot(pos[j], ball)
        return {"i": j, "type": "drop", "to": [r(to[0]), r(to[1])], "dist": r(np.linalg.norm(to - pos[j]), 0),
                "text": f"{len(press)} players went to the ball. {who(a['players'][j])} could have dropped goal-side to protect instead."}
    if lever in ("out", "never"):
        cands = [j for j in own if a["players"][j]["job"] == "out"] if lever == "out" else [j for j in own if a["players"][j]["_i"] == pid_i]
        if not cands:
            return None
        spots = {j: goalside_spot(pos[j], ball) for j in cands}
        j = min(cands, key=lambda k: np.linalg.norm(spots[k] - pos[k]))
        d = float(np.linalg.norm(spots[j] - pos[j]))
        if lever == "out":
            text = f"{a['split']['out']} players were out of play. {who(a['players'][j])} was {d:.0f} m from a goal-side position."
        else:
            text = f"{who(a['players'][j])} was caught upfield and did not start a recovery run. A goal-side position was {d:.0f} m away."
        return {"i": j, "type": "goalside", "to": [r(spots[j][0]), r(spots[j][1])], "dist": r(d, 0), "text": text}
    return None


def candidates(lever, T):
    T = T.sort_values(["box10", "regain5"], ascending=[False, True])
    if lever == "press_mid":
        C = T[(T.third == "mid") & (T.press <= 1)]
    elif lever == "press_deep":
        C = T[(T.third == "deep") & (T.press >= 3)]
    elif lever == "out":
        C = T[T.out >= 3].sort_values(["box10", "out"], ascending=False)
    else:
        keys = set(zip(T.mid, T.eid))
        c = CA[(CA.never == 1).to_numpy() & np.array([(m, e) in keys for m, e in zip(CA.mid, CA.eid)], dtype=bool)].copy()
        c = c.merge(T[["mid", "eid", "box10", "regain5"]], on=["mid", "eid"]).sort_values(["box10", "dist"], ascending=[False, True])
        return [(row.mid, row.eid, int(row.i)) for row in c.head(N_CAND).itertuples()]
    return [(row.mid, row.eid, None) for row in C.head(N_CAND).itertuples()]


LEVERS = ["press_mid", "press_deep", "out", "never"]
scopes = {}
for A, T in X.groupby("A"):
    scopes[f"team|{int(A)}"] = T
    for mid, Tm in T.groupby("mid"):
        scopes[f"match|{int(A)}|{int(mid)}"] = Tm

wanted = {(k, lv): candidates(lv, T) for k, T in scopes.items() for lv in LEVERS}
by_mid = defaultdict(set)
for cands in wanted.values():
    for mid, eid, _ in cands:
        by_mid[int(mid)].add(eid)

xi = X.set_index(["mid", "eid"])
ANIM = {}
for mid in sorted(by_mid):
    for attempt in range(4):
        try:
            Mt = load_match(mid, with_events=False, with_phases=False)
            break
        except Exception as e:  # streaming from GitHub occasionally drops; retry
            print("retry", mid, attempt, type(e).__name__, flush=True)
    else:
        raise RuntimeError(f"could not load match {mid}")
    for eid in by_mid[mid]:
        row = xi.loc[(mid, eid)].copy()
        row["mid"], row["eid"] = mid, eid
        ANIM[(mid, eid)] = anim(row, Mt)
    print("match", mid, len(by_mid[mid]), flush=True)

out = {"team": {}, "match": {}}
found = 0
for (k, lv), cands in wanted.items():
    for mid, eid, pi in cands:
        a = ANIM[(int(mid), eid)]
        sg = suggest(lv, a, pi)
        if sg:
            ex = {key: v for key, v in a.items()}
            ex["players"] = [{kk: vv for kk, vv in p.items() if kk != "_i"} for p in a["players"]]
            ex["sug"] = sg
            parts = k.split("|")
            if parts[0] == "team":
                out["team"].setdefault(parts[1], {})[lv] = ex
            else:
                out["match"].setdefault(f"{parts[1]}|{parts[2]}", {})[lv] = ex
            found += 1
            break

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, separators=(",", ":")))
print("examples", found, "of", len(wanted), "->", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
