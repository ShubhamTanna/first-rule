"""Recovery runs over the next seconds after a turnover (prototype, under test: docs/locked/LOCKED_RECOVERY.json).

For every player whose ideal job is to get back, try what he really did and 10 other routes at the same effort (a
player the tool asks to get back sprints the length of his channel run and then holds; a player already goal-side
covers the distance he really covered), scoring each by the attack's danger every
half-second from 0.5 s to 3.0 s while the opponents and the ball move as they really did. Players choose one after another, nearest to the
ball first, each seeing his teammates' chosen runs, so two players are not sent to cover the same lane. Danger comes from the
Shape Gap pass model (chance each receiver is picked x chance the pass arrives x threat he would then have).
"""
from __future__ import annotations

import numpy as np

from .data.skillcorner import Match
from .shape import danger, load_model
from .turnover import REACT, VMAX, GOAL, _analyse

STEPS = np.arange(0.5, 3.01, 0.5)  # seconds after the turnover
_DEG = [0, 20, -20, 40, -40, 60, -60]
RUNS = [f"straight back{'' if d == 0 else f', {abs(d)} deg ' + ('left' if d > 0 else 'right')}" for d in _DEG] + [
    "towards the centre of goal", "onto the ball-to-goal line", "goal-side of the nearest attacker"]
PLACEBO = [0.3, -0.3, 0.6, -0.6]  # m, sideways from the real path


def _rot(v, deg):
    a = np.radians(deg)
    return np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([1.0, 0.0])


def _frame(match: Match, fr: int, s: int, won: int):
    pos = match.pos[fr] * s
    vel = np.nan_to_num((match.pos[fr] - match.pos[fr - 5]) * s / 0.5).astype(np.float32)
    ball = match.ball[fr] * s
    att = (match.team_ids == won) & np.isfinite(pos[:, 0])
    A = np.flatnonzero(att)
    if not np.isfinite(ball).all() or not len(A):
        return None
    d = np.linalg.norm(pos[A] - ball, axis=1)
    if d.min() > 3.0:  # ball in flight or loose: no man on the ball to score from
        return None
    carrier = int(A[np.argmin(d)])
    return pos, vel, att, carrier, [int(i) for i in A if i != carrier]


def recovery_runs(match: Match, t: dict, model: dict | None = None) -> dict | None:
    """Best run over the next 3 s for each player asked to get back, and the recovery gap for the turnover."""
    M = model or load_model()
    r = _analyse(match, t)
    f0, s, won, lost = int(t["frame"]), int(t["sign"]), int(t["team_won"]), int(t["team_lost"])
    pp = match.events[match.events.event_type == "player_possession"]
    regain = pp[(pp.team_id == lost) & (pp.frame_start > f0)].frame_start
    stop = int(regain.min()) if len(regain) else match.n_frames
    backs = [match.player_index(q["id"]) for q in r["players"] if q["lost"] and q["ideal"] == "protect" and q["role"] != "GK"]
    backs = [i for i in backs if np.isfinite(match.pos[f0:f0 + 31, i]).all()]
    if not backs:
        return None
    P0 = match.pos[f0] * s
    V0 = np.nan_to_num((match.pos[f0] - match.pos[f0 - 5]) * s / 0.5)
    ball0 = match.ball[f0] * s
    # run directions for each player, fixed at the turnover
    dirs = {}
    for i in backs:
        c = P0[i] + V0[i] * REACT
        line = ball0 + np.clip(np.dot(c - ball0, _unit(GOAL - ball0)), 0, None) * _unit(GOAL - ball0)
        A = np.flatnonzero((match.team_ids == won) & np.isfinite(P0[:, 0]))
        na = A[np.argmin(np.linalg.norm(P0[A] - P0[i], axis=1))]
        gs = P0[na] + 2.0 * _unit(GOAL - P0[na])
        dirs[i] = [_rot(np.array([1.0, 0.0]), d) for d in _DEG] + [_unit(GOAL - c), _unit(line - c), _unit(gs - c)]

    # Effort is the same on every route. A player the tool asks to get back sprints the length of his channel run
    # (react 0.3 s, then 7 m/s) and then holds; a player already goal-side covers the distance he really covered.
    sprint = {}
    for q in r["players"]:
        i = match.player_index(q["id"])
        if i in backs and q["job"] == "out" and q.get("move_to") is not None:
            sprint[i] = float(np.linalg.norm(np.array(q["move_to"]) - (P0[i] + V0[i] * REACT)))

    def covered(i, fr):
        seg = np.linalg.norm(np.diff(match.pos[f0:fr + 1, i], axis=0), axis=1)
        return float(np.nansum(seg))

    def run_at(i, u, tau, fr):
        if i in sprint:
            c = P0[i] + V0[i] * min(tau, REACT)
            q = c + u * min(VMAX * max(0.0, tau - REACT), sprint[i])
        else:
            q = P0[i] + u * covered(i, fr)
        return np.array([np.clip(q[0], -52.5, 52.5), np.clip(q[1], -34.0, 34.0)])  # stay on the pitch

    # the seconds to score: until the ball is won back, a new period, or the end of the window
    fx = []
    for tau in STEPS:
        fr = f0 + int(round(tau * 10))
        if fr >= stop or fr >= match.n_frames or match.period[fr] != match.period[f0]:
            break
        x = _frame(match, fr, s, won)
        if x is not None:
            fx.append((tau, fr, x))
    if len(fx) < 2:
        return None
    # options per player: what he really did, or one of the runs, either 8 m and hold, or the full sprint
    opts = [("real", None)] + [("run", j) for j in range(len(RUNS))]

    def place(q, i, o, tau, fr):
        if o[0] == "run":
            q[i] = run_at(i, dirs[i][o[1]], tau, fr)
        return q

    def evaluate(choice, i):  # mean danger over the window for every option of player i, others as in choice
        D = []
        for tau, fr, (pos, vel, att, carrier, cands) in fx:
            base_q = pos.copy()
            for k, o in choice.items():
                if k != i:
                    place(base_q, k, o, tau, fr)
            POS = [place(base_q.copy(), i, o, tau, fr) for o in opts]
            D.append(danger(M, POS, vel, att, carrier, cands)[0])
        return np.mean(D, axis=0)

    # players choose one after another, nearest to the ball first, each seeing his teammates' chosen runs
    order = sorted(backs, key=lambda i: np.linalg.norm(P0[i] - ball0))
    choice = {i: opts[0] for i in backs}
    base, cuts = None, {}
    for i in order:
        d = evaluate(choice, i)
        if base is None:
            base = float(d[0])  # everyone as they really ran
        before = float(d[0])
        j = int(np.argmin(d)); choice[i] = opts[j]
        cuts[i] = 100 * (before - d[j]) / base
    comb = float(evaluate(choice, order[-1]).min())
    # noise floor: tiny sideways shifts of each player's real path, everyone else as they really ran
    plac = {}
    for i in backs:
        D = []
        for tau, fr, (pos, vel, att, carrier, cands) in fx:
            POS = [pos]
            for o in PLACEBO:
                q = pos.copy()
                if np.isfinite(pos[i]).all():
                    q[i] = pos[i] + o * _rot(_unit(vel[i] if np.linalg.norm(vel[i]) > 0.1 else np.array([1.0, 0.0])), 90)
                POS.append(q)
            D.append(danger(M, POS, vel, att, carrier, cands)[0])
        D = np.mean(D, axis=0); plac[i] = max(0.0, float(D[0] - D[1:].min()))
    # dumb-rule baseline: every player asked to get back drops straight back (up to 4 m, reached after 1 s) on his real run
    naive = []
    for tau, fr, (pos, vel, att, carrier, cands) in fx:
        q = pos.copy()
        for i in sprint:
            if np.isfinite(pos[i]).all():
                q[i] = [min(pos[i, 0] + 4.0 * min(tau, 1.0), 52.5), pos[i, 1]]
        naive.append(danger(M, [q], vel, att, carrier, cands)[0][0])
    naive = float(np.mean(naive))
    frames = [fr for _, fr, _ in fx]
    out = []
    for i in order:
        o = choice[i]; pid = int(match.player_ids[i]); q = next(q for q in r["players"] if q["id"] == pid)
        path = [(match.pos[fr, i] * s).round(2).tolist() if o[0] == "real" else run_at(i, dirs[i][o[1]], tau, fr).round(2).tolist() for tau, fr, _ in fx]
        out.append({"id": pid, "name": q["name"], "number": q["number"],
                    "best_run": "as he really ran" if o[0] == "real" else RUNS[o[1]],
                    "danger_cut_pct": round(cuts[i], 1), "placebo_cut_pct": round(100 * plac[i] / base, 1), "path": path,
                    "real_path": [(match.pos[fr, i] * s).round(2).tolist() for fr in frames]})
    return {"event_id": t["event_id"], "time": t["time"], "frames": frames, "taus": [float(tau) for tau, _, _ in fx], "players": out,
            "danger_real": base, "danger_best": comb,
            "team_cut_pct": round(100 * (base - comb) / base, 1), "naive_cut_pct": round(100 * (base - naive) / base, 1),
            "recovery_gap": round(100 * ((base - comb) - sum(plac.values())) / base, 1), "turnover": r}
