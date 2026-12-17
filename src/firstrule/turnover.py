"""Turnovers: find every moment a team loses the ball, give each of its players a job,
and work out the ideal jobs for that moment.

All positions are drawn so the team that WON the ball attacks to the right (+x). The
team that lost it therefore defends the goal at (52.5, 0).

Jobs at the moment of the turnover (for the team that lost the ball, goalkeeper excluded):
  press    can reach the ball carrier within 1.5 s
  protect  goal-side of the ball, or can get between the ball and his own goal before a
           ball moving at 2.75 m/s gets there (within 3 s)
  out      neither: out of play for this turnover
"""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pandas as pd

from .data.skillcorner import Match

# reach-time model: react for 0.3 s, then run straight at up to 7 m/s
REACT, VMAX = 0.3, 7.0
PRESS_T = 1.5        # s to reach the carrier to count as pressing
FEASIBLE_PRESS_T = 2.0  # s: close enough to be asked to press
BALL_V = 2.75        # m/s: how fast the ball is assumed to move towards goal
HORIZON = 3.0        # s: to count as protecting
FEASIBLE_HORIZON = 5.0  # s: close enough to be asked to get back
GOAL = np.array([52.5, 0.0])
_DG = np.arange(2.5, 47.5, 2.5)  # sample points along the ball-to-goal line (m from the ball)
THIRDS = {"high": "attacking third", "mid": "middle third", "deep": "own third"}


def reach_time(P: np.ndarray, V: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Seconds for players at P with velocity V to reach points Q. Returns (..., n_players)."""
    c = P + V * REACT
    return REACT + np.linalg.norm(Q[..., None, :] - c, axis=-1) / VMAX


def third_of(ball_x: float) -> str:
    """Pitch area where the ball was lost, from the losing team's point of view."""
    return "deep" if ball_x > 17.5 else "high" if ball_x < -17.5 else "mid"


def clock(minute: int, second: int) -> str:
    return f"{int(minute)}:{int(second):02d}"


def find_turnovers(match: Match) -> pd.DataFrame:
    """Every open-play turnover (ball lost from a pass or a lost duel/dribble) in a match."""
    if match.events is None:
        raise ValueError("load the match with events (load_match(match_id))")
    d = match.events
    pp = d[d.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True).copy()
    pp["prev_team"] = pp.team_id.shift(1)
    pp["prev_end"] = pp.end_type.shift(1)
    pp["prev_phase"] = pp.team_in_possession_phase_type.shift(1)
    tv = pp[(pp.team_id != pp.prev_team) & pp.prev_team.notna() & pp.start_type.isin(["recovery", "pass_interception"])
            & pp.game_interruption_before.isna() & pp.prev_end.isin(["pass", "possession_loss"])]
    F = match.n_frames
    rows = []
    for r in tv.itertuples():
        f = int(r.frame_start)
        if f < 10 or f + 160 >= F or int(r.player_id) not in set(map(int, match.player_ids)):
            continue
        rows.append({"event_id": str(r.event_id), "frame": f, "period": int(r.period), "minute": int(r.minute_start),
                     "time": clock(r.minute_start, r.second_start), "team_lost": int(r.prev_team), "team_won": int(r.team_id),
                     "carrier": int(r.player_id), "loss": r.prev_end, "phase": r.prev_phase, "game_state": r.game_state,
                     "sign": 1 if r.attacking_side == "left_to_right" else -1})
    out = pd.DataFrame(rows)
    if len(out):
        out["third"] = [third_of(match.pos[f, match.player_index(c), 0] * s) for f, c, s in zip(out.frame, out.carrier, out.sign)]
    return out


def _state(match: Match, t: pd.Series | dict) -> dict:
    """Positions, velocities, reach times and jobs at the turnover frame."""
    f, s = int(t["frame"]), int(t["sign"])
    P = match.pos
    pos = P[f] * s
    vel = np.nan_to_num((P[f] - P[f - 5]) * s / 0.5)
    car = match.player_index(t["carrier"])
    ball = pos[car]
    lost = int(t["team_lost"])
    ai = np.flatnonzero((match.team_ids == lost) & (match.roles != "GK") & np.isfinite(pos[:, 0]))
    Q = ball + vel[car] * 0.5
    tp = reach_time(pos[ai], vel[ai], Q[None])[0]
    gside = pos[ai, 0] > ball[0]
    u = (GOAL - ball) / (np.linalg.norm(GOAL - ball) + 1e-9)
    G = ball + _DG[:, None] * u
    G[:, 0] = np.minimum(G[:, 0], 52.5)
    tG = reach_time(pos[ai], vel[ai], G).T  # (players, points)
    ok = lambda h: (tG <= _DG[None, :] / BALL_V) & ((_DG / BALL_V) <= h)[None, :]
    back3 = ok(HORIZON).any(1)
    press = tp <= PRESS_T
    prot = ~press & (gside | back3)
    job = np.where(press, "press", np.where(prot, "protect", "out"))
    # Recovery run for getting back: straight back in his own channel, racing a ball that moves towards goal at
    # BALL_V, until he is 1 m goal-side of it. The earliest point he can make it (within FEASIBLE_HORIZON) is his
    # spot, so players getting back spread across the width instead of meeting on one line.
    spots, back5 = [], np.zeros(len(ai), bool)
    ts = np.arange(0.0, FEASIBLE_HORIZON + 1e-9, 0.1)
    tx = np.minimum(ball[0] + BALL_V * ts * u[0] + 1.0, 52.5)
    for k, i in enumerate(ai):
        if gside[k]:
            spots.append(None)
            back5[k] = True
            continue
        Q = np.stack([tx, np.full_like(tx, np.clip(pos[i, 1], -34.0, 34.0))], 1)
        made = np.flatnonzero(reach_time(pos[[i]], vel[[i]], Q)[:, 0] <= ts)
        spots.append(Q[made[0]] if len(made) else None)
        back5[k] = bool(len(made))
    return dict(pos=pos, vel=vel, car=car, ball=ball, ai=ai, tp=tp, gside=gside, back3=back3, back5=back5, job=job, spots=spots)


def _outcomes(match: Match, t, st) -> dict:
    """Ball won back within 5 s; opponent ball in the box within 10 s (losing team's box)."""
    f, s, lost = int(t["frame"]), int(t["sign"]), int(t["team_lost"])
    d = match.events
    pp = d[d.event_type == "player_possession"]
    nxt = pp[(pp.team_id == lost) & (pp.frame_start > f)].frame_start
    fr = int(nxt.min()) if len(nxt) else None
    if fr is not None and fr > f + 150:
        fr = None
    end10 = min(fr if fr else f + 100, f + 100)
    won = int(t["team_won"])
    b0 = match.ball[f] * s
    if np.isfinite(b0).all() and b0[0] > 36 and abs(b0[1]) < 20.16:  # already in the box: not an entry
        return {"regain5": int(fr is not None and fr <= f + 50), "box10": np.nan}
    box, valid = 0, False
    for k in range(f, max(end10, f + 1) + 1, 5):
        b2 = match.ball[k] * s
        if not np.isfinite(b2).all():
            continue
        if (np.isfinite(match.pos[k, :, 0]) & (match.team_ids == won)).sum() < 5:
            continue
        valid = True
        if b2[0] > 36 and abs(b2[1]) < 20.16:
            box = 1
    return {"regain5": int(fr is not None and fr <= f + 50), "box10": box if valid else np.nan}


def turnover_table(match: Match) -> pd.DataFrame:
    """One row per turnover: jobs, the situation (for fitting values) and what happened next."""
    T = find_turnovers(match)
    rows = []
    for t in T.to_dict("records"):
        st = _state(match, t)
        if len(st["ai"]) < 8 or not np.isfinite(st["ball"]).all():
            continue
        pos, vel, car, ball = st["pos"], st["vel"], st["car"], st["ball"]
        won = (match.team_ids == t["team_won"]) & np.isfinite(pos[:, 0])
        won[car] = False
        o = _outcomes(match, t, st)
        if not np.isfinite(o["box10"]):
            continue
        rows.append({**{k: t[k] for k in ["event_id", "frame", "period", "minute", "time", "team_lost", "team_won", "loss", "phase", "game_state", "third"]},
                     "press": int((st["job"] == "press").sum()), "prot": int((st["job"] == "protect").sum()), "out": int((st["job"] == "out").sum()),
                     "bx": float(ball[0]), "by": float(abs(ball[1])),
                     "b_ahead": int(((pos[:, 0] > ball[0]) & won & (match.roles != "GK")).sum()),
                     "b_near": int((np.linalg.norm(pos[won] - ball, axis=1) < 10).sum()),
                     "car_speed": float(np.linalg.norm(vel[car])), "dribble": int(t["loss"] == "possession_loss"),
                     "n_A": int(len(st["ai"])), "t_fd": float(st["tp"].min()), "fd_goalside": int(st["gside"][np.argmin(st["tp"])]), **o})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the ideal jobs
def values() -> dict:
    """Fitted job values (from scripts/fit_values.py): per pitch area, the value of the
    1st..4th presser and of each protector, relative to a player out of play."""
    return json.loads(files("firstrule").joinpath("values.json").read_text())


def _setup_value(v: dict, press: int, prot: int) -> float:
    return sum(v["press_steps"][: min(press, len(v["press_steps"]))]) + v["protect"] * prot


def _pick(T: pd.DataFrame, when=None, event_id=None) -> dict:
    if event_id is not None:
        t = T[T.event_id == str(event_id)]
    elif isinstance(when, (int, np.integer)):
        t = T.loc[[(T.frame - int(when)).abs().idxmin()]]
    else:
        mm, ss = (int(x) for x in str(when).split(":"))
        sec = T.minute * 60 + T.time.str.split(":").str[1].astype(int)
        goal = mm * 60 + ss
        before = sec[sec <= goal + 2]
        t = T.loc[[before.idxmax() if len(before) else (sec - goal).abs().idxmin()]]
    if not len(t):
        raise ValueError("no turnover found for that moment")
    return t.iloc[0].to_dict()


def analyse_turnover(match: Match, when: str | int | None = None, event_id: str | None = None) -> dict:
    """Analyse one turnover: who did which job, the ideal jobs, and the expected difference.

    Pick the turnover by match time (``when="37:12"``, the nearest turnover at or before it),
    by tracking frame (``when=52310``) or by ``event_id``.
    """
    return _analyse(match, _pick(find_turnovers(match), when, event_id))


def _analyse(match: Match, t: dict, V: dict | None = None) -> dict:
    st = _state(match, t)
    V = V or values()
    th = t["third"]
    target, cap = V["min_pressers"][th], V["max_pressers"][th]
    job, ideal, move = st["job"], st["job"].copy(), [None] * len(st["ai"])
    order = np.argsort(st["tp"])
    n_press = int((job == "press").sum())
    if n_press < target:  # bring in the nearest players who could still reach the carrier
        for k in order:
            if n_press >= target:
                break
            if ideal[k] != "press" and st["tp"][k] <= FEASIBLE_PRESS_T:
                p_, b_ = st["pos"][st["ai"][k]], st["ball"]
                ideal[k], move[k] = "press", (b_ + (p_ - b_) * min(1.0, 1.5 / (np.linalg.norm(p_ - b_) + 1e-9))).tolist()
                n_press += 1
    elif cap is not None and n_press > cap:  # only where extra pressers are shown to add danger
        for k in order[::-1]:
            if n_press <= cap:
                break
            if ideal[k] == "press":
                ideal[k] = "protect"
                move[k] = st["spots"][k].tolist() if st["spots"][k] is not None else None
                n_press -= 1
    for k in range(len(ideal)):  # nobody left out of play if he can get back (where getting back is shown to help)
        if V.get("get_back", {}).get(th, True) and ideal[k] == "out" and st["back5"][k] and st["spots"][k] is not None:
            ideal[k], move[k] = "protect", st["spots"][k].tolist()
    meta = {int(p["id"]): p for p in match.meta["players"]}
    name = lambda pid: meta[pid].get("short_name") or f'{meta[pid].get("first_name", "")} {meta[pid].get("last_name", "")}'.strip()
    lost_team = match.meta["home_team"] if t["team_lost"] == match.home_team_id else match.meta["away_team"]
    won_team = match.meta["away_team"] if t["team_lost"] == match.home_team_id else match.meta["home_team"]
    players = []
    jk = {int(i): k for k, i in enumerate(st["ai"])}
    for i in range(len(match.player_ids)):
        if not np.isfinite(st["pos"][i, 0]):
            continue
        pid = int(match.player_ids[i])
        k = jk.get(i)
        players.append({"id": pid, "name": name(pid), "number": meta[pid].get("number"), "team": int(match.team_ids[i]),
                        "lost": int(match.team_ids[i]) == t["team_lost"], "role": str(match.roles[i]),
                        "x": round(float(st["pos"][i, 0]), 2), "y": round(float(st["pos"][i, 1]), 2),
                        "job": None if k is None else str(job[k]), "ideal": None if k is None else str(ideal[k]),
                        "move_to": None if k is None or move[k] is None or ideal[k] == job[k] else [round(float(c), 2) for c in move[k]],
                        "secs_to_ball": None if k is None else round(float(st["tp"][k]), 2),
                        "too_far": k is not None and ideal[k] == "out"})
    cnt = lambda j: {"press": int((j == "press").sum()), "protect": int((j == "protect").sum()), "out": int((j == "out").sum())}
    a, b = cnt(job), cnt(ideal)
    eff, clear = {}, {}
    for y in ("regain5", "box10"):
        eff[y] = round(100 * (_setup_value(V[th][y], b["press"], b["protect"]) - _setup_value(V[th][y], a["press"], a["protect"])), 1)
        used = [f"p{k}" for k in range(min(a["press"], b["press"]) + 1, min(max(a["press"], b["press"]), 4) + 1)]
        used += ["prot"] if a["protect"] != b["protect"] else []
        pv = V[th][y]["p"]
        # "clear" only if every value behind the change is significant (match-clustered test, p < 0.05)
        clear[y] = bool(used) and all(pv[n] < 0.05 for n in used)
    return {"match_id": match.match_id, "event_id": t["event_id"], "time": t["time"], "period": t["period"], "pitch_area": THIRDS[th],
            "team_lost": lost_team["short_name"], "team_won": won_team["short_name"], "loss": t["loss"],
            "ball": [round(float(c), 2) for c in st["ball"]], "carrier": int(t["carrier"]), "players": players,
            "jobs": a, "ideal_jobs": b, "min_pressers": target, "max_pressers": cap,
            "expected_change": {"won_back_5s_pts": eff["regain5"], "opp_box_entry_10s_pts": eff["box10"],
                                "won_back_clear": clear["regain5"], "opp_box_entry_clear": clear["box10"]},
            "evidence": V["evidence"][th]}
