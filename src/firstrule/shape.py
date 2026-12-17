"""Settled defence: Shape Gap.

For a pass made against an organised defence (high, medium or low block), a pass-option
model scores how dangerous the moment is: for every possible receiver, the chance the pass
is chosen x the chance it is completed x the threat the receiver would have. The optimiser
then tries realistic moves for the five defenders nearest the ball (1.75 m or 3.5 m in 8
directions, one defender at a time) and keeps the one that lowers the danger most.

Shape Gap = share of the danger the best single move removes, minus what a tiny placebo
move (0.3 m or 0.6 m) removes, so the number is about positioning, not about model noise.

Everything here was built only from the competition data. Positions are drawn so the team
in possession attacks to the right (+x); the defending team defends the goal at (52.5, 0).
"""
from __future__ import annotations

import pickle
from importlib.resources import files

import numpy as np
import pandas as pd

from .data.skillcorner import Match

# ---------------------------------------------------------------- reach and pass features
TAU, VMAX = 0.3, 7.0
BALL = {"ground": (0.6, 18.7), "high": (1.35, 23.3)}  # (release time s, speed m/s)
GOAL = np.array([52.5, 0.0])
BLOCKS = ("high_block", "medium_block", "low_block")


def tdef(P, V, Q):
    """Seconds for players at P (velocity V) to reach points Q -> (..., n_players)."""
    c = P + V * TAU
    return TAU + np.linalg.norm(Q[..., None, :] - c, axis=-1) / VMAX


NAMES = ["d", "fwd", "tx", "ty", "dgoal", "ang", "high", "press", "lane_min", "n_lane", "lane_perp", "rec_marg", "near_rec", "n5", "goal_side"]
BASE = ["d", "fwd", "tx", "ty", "dgoal", "ang", "high", "press"]
GEOM = ["lane_min", "n_lane", "lane_perp", "rec_marg", "near_rec", "n5", "goal_side"]


def cand_feats(pos, vel, att_mask, passer, cands, high=False):
    """Features of a pass from ``passer`` to each candidate receiver."""
    a0, vb = BALL["high"] if high else BALL["ground"]
    ok = ~np.isnan(pos[:, 0])
    dmask = (~att_mask) & ok
    P, V = pos[dmask], vel[dmask]
    src = pos[passer]
    out = []
    for c in cands:
        tgt = pos[c]
        d0 = np.linalg.norm(tgt - src); tb = a0 + d0 / vb
        T = tgt + vel[c] * min(tb, 2.0)
        d = np.linalg.norm(T - src); tb = a0 + d / vb
        fr = np.linspace(0.08, 0.95, 12); Q = src + fr[:, None] * (T - src)
        tq = a0 * fr + fr * d / vb if not high else (a0 + fr * d / vb)
        td = tdef(P, V, Q)
        marg = td - tq[:, None]
        if high:
            marg = marg[-3:]  # lofted: only the landing end matters
        lane_min = marg.min() if marg.size else 5.0
        n_lane = (marg.min(0) < 0).sum() if marg.size else 0
        seg = T - src; L2 = max((seg ** 2).sum(), 1e-6); w = ((P - src) @ seg) / L2
        between = (w > 0.05) & (w < 0.95)
        perp = np.abs((P[:, 0] - src[0]) * seg[1] - (P[:, 1] - src[1]) * seg[0]) / np.sqrt(L2)
        lane_perp = perp[between].min() if between.any() else 30.0
        trec = tdef(P, V, T[None])[0]
        rec_marg = (trec - tb).min() if len(trec) else 5.0
        dist_rec = np.linalg.norm(P - T, axis=1)
        near_rec = dist_rec.min() if len(dist_rec) else 30.0
        n5 = (dist_rec < 5).sum()
        press = np.linalg.norm(P - src, axis=1).min() if len(P) else 30.0
        dg = np.linalg.norm(GOAL - T); ang = np.arctan2(abs(T[1]), max(52.5 - T[0], 0.1))
        goal_side = ((P[:, 0] > T[0]) & (np.abs(P[:, 1] - T[1]) < 12)).sum()
        out.append([d, T[0] - src[0], T[0], abs(T[1]), dg, ang, float(high), press,
                    np.clip(lane_min, -3, 5), n_lane, min(lane_perp, 30), np.clip(rec_marg, -3, 5), min(near_rec, 30), n5, goal_side])
    return np.array(out, dtype=float)


VN = ["tx", "ty", "dgoal", "ang", "near", "n5", "n10", "cone", "goal_side", "mates_ahead"]


def val_feats(pos, vel, att_mask, T):
    """Features of a ball-holder at point T."""
    ok = ~np.isnan(pos[:, 0]); P = pos[(~att_mask) & ok]; A = pos[att_mask & ok]
    dg = np.linalg.norm(GOAL - T); ang = np.arctan2(abs(T[1]), max(52.5 - T[0], 0.1))
    dd = np.linalg.norm(P - T, axis=1)
    v = GOAL - T; L = np.linalg.norm(v) + 1e-6; w = ((P - T) @ v) / L
    perp = np.abs((P[:, 0] - T[0]) * v[1] - (P[:, 1] - T[1]) * v[0]) / L
    cone = ((w > 0) & (w < L) & (perp < 2 + 0.3 * w)).sum()
    return [T[0], abs(T[1]), dg, ang, min(dd.min() if len(dd) else 30, 30), (dd < 5).sum(), (dd < 10).sum(), cone, (P[:, 0] > T[0]).sum(), (A[:, 0] > T[0]).sum()]


CI = [NAMES.index(k) for k in BASE + GEOM]
SI = [NAMES.index(k) for k in ["d", "fwd", "tx", "ty", "dgoal", "ang", "lane_min", "n_lane", "lane_perp", "rec_marg", "near_rec", "n5", "goal_side"]]
MC = [-1, 0, 0, 0, 0, 0, 0, 1, 1, -1, 1, 1, 1, -1, 0]
MS = [0, 0, 0, 0, 0, 0, 1, -1, 1, 1, 1, -1, 0, 1, -1, 0, 0, 0, 0, 0]


def selF(fg, vf):
    d = fg[:, 0:1]
    return np.c_[fg[:, SI], vf[:, [VN.index(k) for k in ["near", "n5", "cone", "mates_ahead"]]], np.log1p(d), d ** 2 / 100, np.clip(fg[:, 8:9], -3, 5) ** 2]


# ---------------------------------------------------------------- expected threat (xT) grid
NX, NY = 16, 12
XC = np.linspace(-52.5, 52.5, NX + 1); YC = np.linspace(-34, 34, NY + 1)
xc = (XC[:-1] + XC[1:]) / 2; yc = (YC[:-1] + YC[1:]) / 2


def _cell(x, y):
    i = np.clip(((np.asarray(x) + 52.5) / 105 * NX).astype(int), 0, NX - 1)
    j = np.clip(((np.asarray(y) + 34) / 68 * NY).astype(int), 0, NY - 1)
    return i, j


def _geo(x, y):
    x = np.asarray(x, float); y = np.abs(np.asarray(y, float)); d = np.hypot(52.5 - x, y)
    a = np.abs(np.arctan2(3.66 - y, 52.5 - x) - np.arctan2(-3.66 - y, 52.5 - x))
    return np.log(np.maximum(d, 0.5)), a


def fit_xt(A: pd.DataFrame, sigma=0.0, iters=60):
    """Expected threat on a 16 x 12 grid from carries, passes and shots."""
    from scipy.ndimage import gaussian_filter
    from sklearn.linear_model import LogisticRegression
    A = pd.concat([A, A.assign(y0=-A.y0, y1=-A.y1)])  # mirror left-right
    sh = A[A.kind == "shot"]; mv = A[A.kind != "shot"]
    S = np.zeros((NX, NY)); M = np.zeros((NX, NY)); C = np.zeros((NX, NY, NX, NY))
    i, j = _cell(sh.x0, sh.y0); np.add.at(S, (i, j), 1)
    i, j = _cell(mv.x0, mv.y0); np.add.at(M, (i, j), 1)
    ok = mv[mv.ok == 1]; i, j = _cell(ok.x0, ok.y0); k, l = _cell(ok.x1, ok.y1); np.add.at(C, (i, j, k, l), 1)
    if sigma > 0:
        S = gaussian_filter(S, sigma, mode="nearest"); M = gaussian_filter(M, sigma, mode="nearest"); C = gaussian_filter(C, sigma, mode="nearest")
    tot = S + M + 1e-9; s = S / tot; m = M / tot
    T = C.reshape(NX * NY, NX * NY) / (M.reshape(-1, 1) + 1e-9)
    succ = np.zeros((NX, NY)); i, j = _cell(ok.x0, ok.y0); np.add.at(succ, (i, j), 1)
    att = np.zeros((NX, NY)); i, j = _cell(mv.x0, mv.y0); np.add.at(att, (i, j), 1)
    if sigma > 0:
        succ = gaussian_filter(succ, sigma, mode="nearest"); att = gaussian_filter(att, sigma, mode="nearest")
    rate = (succ / (att + 1e-9)).reshape(-1); rs = T.sum(1); T = T * (rate / (rs + 1e-12))[:, None]
    ld, an = _geo(sh.x0, sh.y0); lr = LogisticRegression(C=1.0).fit(np.c_[ld, an], sh.ok)
    gx, gy = np.meshgrid(xc, yc, indexing="ij"); ld, an = _geo(gx.ravel(), gy.ravel()); g = lr.predict_proba(np.c_[ld, an])[:, 1]
    sv = s.reshape(-1); mvv = m.reshape(-1); xt = np.zeros(NX * NY)
    for _ in range(iters):
        xt = sv * g + mvv * (T @ xt)
    return xt.reshape(NX, NY)


def xt_interp(xt):
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((xc, yc), xt, bounds_error=False, fill_value=None)
    return lambda x, y: np.maximum(f(np.c_[np.clip(np.asarray(x, float), xc[0], xc[-1]), np.clip(np.asarray(y, float), yc[0], yc[-1])]), 0)


CXN = ["xt", "x", "ay", "dist", "ang", "d_near", "d5", "d10", "d_goalside", "d_cone", "a_ahead", "a_box", "a_ft", "overload", "a_near_ahead"]
CXM = [1, 0, 0, 0, 0, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1]


def cx_feats(pos, att_mask, carrier, T, xtf):
    """Threat features with the ball at T held by ``carrier`` (team-supported threat)."""
    ok = np.isfinite(pos[:, 0]); D = pos[(~att_mask) & ok]; Am = att_mask & ok
    if carrier is not None:
        Am = Am.copy(); Am[carrier] = False
    A = pos[Am]
    x, y = T; ay = abs(y); dist = np.hypot(52.5 - x, ay); ang = abs(np.arctan2(3.66 - ay, 52.5 - x) - np.arctan2(-3.66 - ay, 52.5 - x))
    dd = np.linalg.norm(D - T, axis=1) if len(D) else np.array([30.0])
    v = GOAL - T; L = np.linalg.norm(v) + 1e-6; w = ((D - T) @ v) / L; perp = np.abs((D[:, 0] - x) * v[1] - (D[:, 1] - y) * v[0]) / L
    cone = int(((w > 0) & (w < L) & (perp < 2 + 0.3 * w)).sum())
    d_ahead = int((D[:, 0] > x).sum())
    a_ahead = int((A[:, 0] > x).sum()); a_box = int(((A[:, 0] > 36) & (np.abs(A[:, 1]) < 20.16)).sum()); a_ft = int((A[:, 0] > 17.5).sum())
    a_near = int(((A[:, 0] > x) & (np.linalg.norm(A - T, axis=1) < 20)).sum())
    return [float(xtf(np.array([x]), np.array([y]))[0]), x, ay, dist, ang, min(dd.min(), 30), int((dd < 5).sum()), int((dd < 10).sum()), d_ahead, cone, a_ahead, a_box, a_ft, a_ahead - d_ahead, a_near]


# ---------------------------------------------------------------- danger and the optimiser
def _xtf(M):
    if "_xtf" not in M:
        M["_xtf"] = xt_interp(M["xt"])
    return M["_xtf"]


def danger(M, POS, vel, att, passer, cands, look=None, beta=0.0):
    """Danger of each shape in POS: sum over receivers of chosen x completed x threat.

    look: where the passer's head points (unit vector, attacking-right frame), from pose data where it exists; the
    chance each receiver is picked is then multiplied by exp(beta x cosine between the head and the receiver)."""
    n = len(cands); fg = []; fh = []; vf = []; cf = []
    for pos in POS:
        fg.append(cand_feats(pos, vel, att, passer, cands, False)); fh.append(cand_feats(pos, vel, att, passer, cands, True))
        for c in cands:
            T = pos[c] + vel[c] * min(0.6 + np.linalg.norm(pos[c] - pos[passer]) / 18.7, 2.0)
            vf.append(val_feats(pos, vel, att, T)); cf.append(cx_feats(pos, att, c, T, _xtf(M)))
    fg = np.vstack(fg); fh = np.vstack(fh); vf = np.array(vf, dtype=float); cf = np.array(cf, dtype=float)
    d = fg[:, 0]; ph = M["hi"].predict_proba(np.c_[d, d ** 2 / 100])[:, 1]
    g2 = fg.copy(); g2[:, NAMES.index("high")] = 0; h2 = fh.copy(); h2[:, NAMES.index("high")] = 1
    pc = ((1 - ph) * M["comp"].predict_proba(g2[:, CI])[:, 1] + ph * M["comp"].predict_proba(h2[:, CI])[:, 1]).reshape(-1, n)
    s = M["sel"].predict_proba(selF(fg, vf))[:, 1].reshape(-1, n)
    if look is not None and beta:
        for k, pos in enumerate(POS):
            d = pos[cands] - pos[passer]
            s[k] = s[k] * np.exp(beta * (d @ look) / (np.linalg.norm(d, axis=1) + 1e-9))
    ps = s / s.sum(1, keepdims=True)
    v = M["cxm"].predict(cf).reshape(-1, n)
    return (ps * pc * v).sum(1), pc


_ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
OFF = np.array([[r * np.cos(a), r * np.sin(a)] for r in (1.75, 3.5) for a in _ang])
PLACEBO = 0.3 / 3.5 * 2  # scales the moves to 0.3 m and 0.6 m


def single_best(M, pos, vel, att, passer, cands, defs, scale, look=None, beta=0.0):
    POS, tag = [], []
    for di in defs:
        for o in OFF:
            q = pos.copy(); q[di] = pos[di] + o * scale; POS.append(q); tag.append(di)
    dz, _ = danger(M, [pos] + POS, vel, att, passer, cands, look, beta)
    return dz[0], dz[1:], np.array(tag)


# ---------------------------------------------------------------- moments from a match
def passes(match: Match) -> list[dict]:
    """Every pass in the match as a frozen moment (positions at the pass), attack to the right."""
    d = match.events
    pos = match.pos
    F = len(pos)
    pp = d[d.event_type == "player_possession"].sort_values("frame_start")
    ix = {int(p): i for i, p in enumerate(match.player_ids)}
    out = []
    for r in pp.itertuples():
        if r.end_type != "pass" or r.pass_outcome not in ("successful", "unsuccessful", "offside"):
            continue
        f = int(r.frame_end)
        if f >= F or int(r.player_id) not in ix or pd.isna(r.player_targeted_id) or int(r.player_targeted_id) not in ix:
            continue
        s = 1 if r.attacking_side == "left_to_right" else -1
        p = pos[f]; v = np.nan_to_num((p - pos[max(f - 5, 0)]) / 0.5).astype(np.float32)
        out.append(dict(event_id=str(r.event_id), f=f, possession_start=int(r.frame_start), s=s, team=int(r.team_id),
                        passer=ix[int(r.player_id)], target=ix[int(r.player_targeted_id)], pos=p * s, vel=v * s,
                        ok=r.pass_outcome == "successful", offside=r.pass_outcome == "offside", high=bool(r.high_pass == True),
                        oop=r.team_out_of_possession_phase_type, period=int(r.period), minute=int(r.minute_start), second=int(r.second_start)))
    return out


def candidates(match: Match, p: dict):
    att = match.team_ids == p["team"]
    pos = p["pos"]
    if np.isnan(pos[p["passer"], 0]) or np.isnan(pos[p["target"], 0]):
        return None
    cands = [int(i) for i in np.where(att & ~np.isnan(pos[:, 0]))[0] if i != p["passer"]]
    return (att, cands) if p["target"] in cands else None


def settled_moments(match: Match) -> pd.DataFrame:
    """Passes made against an organised defence, at least 1 s into the passer's possession."""
    rows = []
    for p in passes(match):
        if p["oop"] in BLOCKS and p["f"] - p["possession_start"] >= 10 and candidates(match, p) is not None:
            rows.append({k: p[k] for k in ["event_id", "f", "team", "oop", "period", "minute", "second"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["time"] = [f"{m}:{s:02d}" for m, s in zip(out.minute, out.second)]
    return out


def load_model() -> dict:
    """The pass-option model shipped with the package (trained on all 20 matches)."""
    return pickle.loads(files("firstrule").joinpath("shape_model.pkl").read_bytes())


def analyse_moment(match: Match, when: str | None = None, event_id: str | None = None, model: dict | None = None) -> dict:
    """Best single realistic move for the five defenders nearest the ball, and the Shape Gap.

    Pick the moment by match time (``when="37:00"``, the nearest settled moment at or before it) or ``event_id``.
    """
    P = {p["event_id"]: p for p in passes(match)}
    if event_id is None:
        S = settled_moments(match)
        mm, ss = (int(x) for x in str(when).split(":"))
        sec = S.minute * 60 + S.second
        before = sec[sec <= mm * 60 + ss + 2]
        event_id = S.loc[before.idxmax() if len(before) else (sec - (mm * 60 + ss)).abs().idxmin(), "event_id"]
    return _analyse_moment(match, P[str(event_id)], model or load_model())


NEAR_EQUAL_PTS = 2.0  # another defender's best move within 2 points of danger cut counts as "about as good"


def _analyse_moment(match: Match, p: dict, M: dict, look=None, beta: float = 0.0) -> dict:
    att, cands = candidates(match, p)
    pos, vel, passer = p["pos"], p["vel"], p["passer"]
    ball = pos[passer]
    od = [i for i in np.where((~att) & ~np.isnan(pos[:, 0]))[0] if match.roles[i] != "GK"]
    defs = list(np.array(od)[np.argsort([np.linalg.norm(pos[i] - ball) for i in od])][:5])
    base, dz, tag = single_best(M, pos, vel, att, passer, cands, defs, 1.0, look, beta)
    _, dzp, _ = single_best(M, pos, vel, att, passer, cands, defs, PLACEBO, look, beta)
    k = int(np.argmin(dz)); mover = int(tag[k]); to = pos[mover] + OFF[k % len(OFF)]
    cut = lambda v: float(100 * (base - v) / base)
    per_def = sorted(((cut(dz[tag == d].min()), int(d)) for d in defs), reverse=True)
    runner = per_def[1] if len(per_def) > 1 else (None, None)
    meta = {int(q["id"]): q for q in match.meta["players"]}
    name = lambda pid: meta[pid].get("short_name") or f'{meta[pid].get("first_name", "")} {meta[pid].get("last_name", "")}'.strip()
    att_team = match.meta["home_team"] if p["team"] == match.home_team_id else match.meta["away_team"]
    def_team = match.meta["away_team"] if p["team"] == match.home_team_id else match.meta["home_team"]
    pid = lambda i: int(match.player_ids[i])
    players = [{"id": pid(i), "name": name(pid(i)), "number": meta[pid(i)].get("number"), "attacking": bool(att[i]), "role": str(match.roles[i]),
                "x": round(float(pos[i, 0]), 2), "y": round(float(pos[i, 1]), 2), "checked": int(i) in set(map(int, defs)),
                "move_to": [round(float(to[0]), 2), round(float(to[1]), 2)] if int(i) == mover else None}
               for i in range(len(pos)) if np.isfinite(pos[i, 0])]
    return {"match_id": match.match_id, "event_id": p["event_id"], "time": f"{p['minute']}:{p['second']:02d}", "period": p["period"],
            "defending": def_team["short_name"], "attacking": att_team["short_name"], "block": p["oop"].replace("_", " "),
            "ball": [round(float(c), 2) for c in ball], "players": players,
            "look": None if look is None or not beta else [round(float(c), 3) for c in look],
            "mover": {"name": name(pid(mover)), "number": meta[pid(mover)].get("number"), "metres": round(float(np.linalg.norm(OFF[k % len(OFF)])), 2)},
            "runner_up": None if runner[1] is None else {"name": name(pid(runner[1])), "number": meta[pid(runner[1])].get("number"), "danger_cut_pct": round(runner[0], 1)},
            "several_moves_similar": runner[0] is not None and per_def[0][0] - runner[0] < NEAR_EQUAL_PTS,
            "danger_actual": round(float(base), 5), "danger_ideal": round(float(dz.min()), 5),
            "danger_cut_pct": round(cut(dz.min()), 1), "shape_gap_pct": round(float(100 * (dzp.min() - dz.min()) / base), 1)}
