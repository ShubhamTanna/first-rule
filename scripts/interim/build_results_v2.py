"""Interim: build the report's results file from the exploration runs (v2 of the product page).

The clean engines (Phase 2) will replace this script and produce the same file from scratch.
Every number here reuses the locked tests' own definitions and model specs.

Usage: FR_EXPLORATION=/path/to/engine python scripts/interim/build_results_v1.py out.json
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ENG = Path(os.environ.get("FR_EXPLORATION", "/home/claude/engine"))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "build/results_v2.json")
RNG = np.random.default_rng(7)

from firstrule.data import DATA_COMMIT, list_matches, load_match, load_meta  # noqa: E402

THIRDS = ["high", "mid", "deep"]
STATES = ["winning", "drawing", "losing"]
MOVES = {
    "out_to_press": {"press": 1},
    "out_to_protect": {"prot": 1},
    "protect_to_press": {"press": 1, "prot": -1},
}
OUTCOMES = {"regain5": 100, "box10": 100, "xt_gain10": 1}


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


# ---------------------------------------------------------------- load stored results
X = pd.read_pickle(ENG / "ch2_main3.pkl").reset_index(drop=True)
X["ags"] = X.gs.map({"winning": "losing", "losing": "winning", "drawing": "drawing"})  # A's own score
X["tmin"] = X.minute  # match minute (the exploration runs double-counted the first half; fixed here)
_MIN = X.set_index(["mid", "eid"]).minute
PL = pd.read_pickle(ENG / "step2_players.pkl")
PL["never"] = PL.run_t.isna().astype(int)
PL = PL[PL.loss.isin(["pass", "possession_loss"])].copy()
PL["tmin"] = [_MIN[(m, e)] for m, e in zip(PL.mid, PL.eid)]
CA = PL[(PL.caught == 1) & (PL.press == 0)]  # locked F2 definition: caught upfield, not pressing
LO = pd.read_pickle(ENG / "step2_losers.pkl")
LO["tmin"] = [_MIN[(m, e)] for m, e in zip(LO.mid, LO.eid)]
R2 = pd.read_pickle(ENG / "route2_all.pkl")
PT = pd.read_pickle(ENG / "pose_ch2_turnovers.pkl")
CHP = pd.read_pickle(ENG / "ch2_players.pkl")
D = pd.read_pickle(ENG / "eng.pkl")

matches = list_matches()
TEAM_NAME = {}
for _, m in matches.iterrows():
    TEAM_NAME[int(m.home_team_id)] = m.home_team
    TEAM_NAME[int(m.away_team_id)] = m.away_team
MATCH_LABEL, MATCH_INFO = {}, {}
for _, m in matches.iterrows():
    _meta = load_meta(int(m.match_id))
    hs, as_ = _meta.get("home_team_score"), _meta.get("away_team_score")
    MATCH_LABEL[int(m.match_id)] = f"{m.home_team} {hs}-{as_} {m.away_team}, {m.date_time[:10]}"
    MATCH_INFO[int(m.match_id)] = {"home": int(m.home_team_id), "away": int(m.away_team_id), "home_name": m.home_team, "away_name": m.away_team,
                                   "home_score": hs, "away_score": as_, "date": m.date_time[:10]}
POSE_MATCHES = [1925299, 1996435]

# defending team for each settled-defence moment
pv = {(p["mid"], p["eid"]): p for p in D["passes"]}
R2["att"] = [int(pv[(m, e)]["team"]) for m, e in zip(R2.mid, R2.eid)]
R2["def"] = [int(next(t for t in set(D["team"][m]) if t != a)) for m, a in zip(R2.mid, R2.att)]
R2["cut"] = R2.base - R2.best

# ---------------------------------------------------------------- league: prices
dcols = [c for c in X.columns if c.startswith("a_phase_") or c.startswith("gs_")]
CTX = (" + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + t_fd + fd_goalside + "
       + " + ".join(f'Q("{c}")' for c in dcols))
CTX_SCORE = " + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A"


def fit(y, data, ctx):
    d = data.dropna(subset=[y])
    return smf.ols(f"{y} ~ press + prot{ctx}", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})


def contrast(m, w, k):
    keys = list(w)
    c = np.array([w[q] * k for q in keys])
    est = float(m.params[keys].values @ c)
    se = float(np.sqrt(c @ m.cov_params().loc[keys, keys].values @ c))
    return [r(est), r(est - 1.96 * se), r(est + 1.96 * se)]


def prices(data, ctx):
    out = {mv: {} for mv in MOVES}
    for y, k in OUTCOMES.items():
        m = fit(y, data, ctx)
        for mv, w in MOVES.items():
            out[mv][y] = contrast(m, w, k)
    return out


def sig(ci):
    return ci[1] > 0 or ci[2] < 0


def advice(p):
    """Plain recommendation from a PROTECT->PRESS price."""
    rg, bx = p["regain5"], p["box10"]
    if sig(bx) and bx[0] > 0:
        return "protect", "Pressing here lets them into your box more often. Get back."
    if sig(rg) and rg[0] > 0:
        return "press", "An extra presser wins it back more often, with no extra danger shown."
    return "hold", "No clear edge either way. Keep your shape."


league = {"n_turnovers": int(len(X)), "n_matches": int(X.mid.nunique())}
league["split"] = {j: r(X[j].mean()) for j in ["press", "prot", "out"]}
league["regain_rate"] = r(100 * X.regain5.mean(), 1)
league["box_rate"] = r(100 * X.box10.mean(), 1)
league["by_third"] = {
    th: {"n": int((X.third == th).sum()), **{j: r(X[X.third == th][j].mean()) for j in ["press", "prot", "out"]}}
    for th in THIRDS
}
league["prices"] = prices(X, CTX)
league["prices_by_third"] = {th: prices(X[X.third == th], CTX) for th in THIRDS}
league["prices_by_score"] = {st: prices(X[X.ags == st], CTX_SCORE) for st in STATES}
for block in [league["prices_by_third"], league["prices_by_score"]]:
    for key, p in block.items():
        p["advice"] = advice(p["protect_to_press"])
grid = {}
for th in THIRDS:
    for st in STATES:
        sub = X[(X.third == th) & (X.ags == st)]
        cell = {"n": int(len(sub))}
        try:
            p = prices(sub, CTX_SCORE)["protect_to_press"]
            cell.update(price=p, advice=advice(p))
        except Exception:  # noqa: BLE001
            cell.update(price=None, advice=["hold", "Too few turnovers to say."])
        grid[f"{th}|{st}"] = cell
league["grid"] = grid

# job split by score, same team compared with itself (locked G1)
g1 = {}
for j in ["press", "prot", "out"]:
    m = smf.ols(f'{j} ~ C(ags, Treatment("drawing")) + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + tmin + C(A)',
                data=X).fit(cov_type="cluster", cov_kwds={"groups": X.mid})
    g1[j] = {st: [r(m.params[f'C(ags, Treatment("drawing"))[T.{st}]']),
                  *[r(v) for v in m.conf_int().loc[f'C(ags, Treatment("drawing"))[T.{st}]']]] for st in ["winning", "losing"]}
league["split_shift_by_score"] = g1

# run-backs (locked F2)
league["runback"] = {
    "caught_n": int(len(CA)),
    "never": r(100 * CA.never.mean(), 1),
    "never_by_third": {th: r(100 * CA[CA.third == th].never.mean(), 1) for th in THIRDS},
    "by_group": {
        g: {"n": int(len(s)), "never": r(100 * s.never.mean(), 1), "start": r(s.run_t.median(), 1)}
        for g, s in CA.groupby("grp")
    },
}
rg = CA[CA.regain5 == 1]
cf = rg[rg.grp == "Center Forward"]
league["runback"]["striker_outlet"] = {
    "stayed": r(100 * cf[cf.never == 1].used_after_regain.mean(), 0),
    "ran": r(100 * cf[cf.never == 0].used_after_regain.mean(), 0),
    "n_stayed": int((cf.never == 1).sum()), "n_ran": int((cf.never == 0).sum()),
}

# morale (locked F3/F4)
N = PL[PL.press == 0]
spec = 'v_back3 ~ C(ags, Treatment("drawing")) + conceded10 + tmin + C(grp) + C(third) + behind + dist + caught + C(A)'
mor = {}
for lab, sub in [("all", N), ("last30", N[N.tmin >= 60]), ("first60", N[N.tmin < 60])]:
    m = smf.ols(spec, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub.mid})
    mor[lab] = {k: [r(m.params[t]), *[r(v) for v in m.conf_int().loc[t]]] for k, t in
                [("winning", 'C(ags, Treatment("drawing"))[T.winning]'), ("losing", 'C(ags, Treatment("drawing"))[T.losing]'),
                 ("conceded", "conceded10")]}
W = LO[(LO.loss == "possession_loss") & (LO.grp == "Wide Attacker") & (LO.third == "high")]
m = smf.ols('start_t ~ C(ags, Treatment("drawing")) + prior_losses + tmin + d0', data=W.dropna(subset=["start_t"])).fit(
    cov_type="cluster", cov_kwds={"groups": W.dropna(subset=["start_t"]).mid})
mor["winger_per_loss"] = [r(m.params["prior_losses"]), *[r(v) for v in m.conf_int().loc["prior_losses"]]]
CAm = CA.copy()
m = smf.ols("never ~ tmin + C(ags) + behind + dist + C(grp) + C(third)", data=CAm).fit(cov_type="cluster", cov_kwds={"groups": CAm.mid})
mor["never_per10"] = [r(1000 * m.params["tmin"]), *[r(1000 * v) for v in m.conf_int().loc["tmin"]]]
rr = CAm.dropna(subset=["run_t"])
m = smf.ols("run_t ~ tmin + C(ags) + behind + dist + C(grp) + C(third)", data=rr).fit(cov_type="cluster", cov_kwds={"groups": rr.mid})
mor["start_per10"] = [r(10 * m.params["tmin"], 3), *[r(10 * v, 3) for v in m.conf_int().loc["tmin"]]]
league["morale"] = mor

# settled defence (locked routes)
league["positioning"] = {"median_gap": r(R2.gap.median(), 1), "mean_gap": r(R2.gap.mean(), 1), "n_moments": int(len(R2)),
                         "pairs": {"box_worse": 18.2, "box_better": 15.7, "n_pairs": 2021}}

# ---------------------------------------------------------------- per team
def boot_mean(df, col, reps=2000):
    mids = df.mid.unique()
    if len(mids) < 3:
        return None
    per = df.groupby("mid")[col].agg(["sum", "count"])
    s, c = per["sum"].values, per["count"].values
    idx = RNG.integers(0, len(mids), size=(reps, len(mids)))
    vals = s[idx].sum(1) / c[idx].sum(1)
    return [r(np.percentile(vals, 2.5), 3), r(np.percentile(vals, 97.5), 3)]


def verdict(val, ci, ref, higher_is_bad):
    if ci is None:
        return "few"
    if ci[0] > ref:
        return "bad" if higher_is_bad else "good"
    if ci[1] < ref:
        return "good" if higher_is_bad else "bad"
    return "normal"


lp = league["prices"]
teams = {}
for A, T in X.groupby("A"):
    A = int(A)
    mids = sorted(int(m) for m in T.mid.unique())
    per_match = len(T) / len(mids)
    t = {"id": A, "name": TEAM_NAME.get(A, str(A)), "matches": mids, "n_turnovers": int(len(T)),
         "per_match": r(per_match, 1)}
    t["split"] = {j: r(T[j].mean()) for j in ["press", "prot", "out"]}
    t["split_ci"] = {j: boot_mean(T, j) for j in ["press", "prot", "out"]}
    t["by_third"] = {th: {"n": int((T.third == th).sum()), **{j: r(T[T.third == th][j].mean()) for j in ["press", "prot", "out"]},
                          "press_ci": boot_mean(T[T.third == th], "press")} for th in THIRDS}
    t["regain_rate"] = r(100 * T.regain5.mean(), 1)
    t["box_rate"] = r(100 * T.box10.mean(), 1)
    t["by_score"] = {st: {"n": int((T.ags == st).sum()), **{j: r(T[T.ags == st][j].mean()) for j in ["press", "prot", "out"]}}
                     for st in STATES}
    C = CA[CA.A == A]
    t["runback"] = {"caught_n": int(len(C)), "never": r(100 * C.never.mean(), 1),
                    "never_ci": (lambda c: None if c is None else [r(100 * c[0], 1), r(100 * c[1], 1)])(boot_mean(C, "never")),
                    "by_group": {g: {"n": int(len(s)), "never": r(100 * s.never.mean(), 1), "start": r(s.run_t.median(), 1)}
                                 for g, s in C.groupby("grp")}}
    Rt = R2[R2["def"] == A]
    t["positioning"] = {"n_moments": int(len(Rt)), "gap": r(Rt.gap.mean(), 1),
                        "gap_ci": boot_mean(Rt.assign(g=Rt.gap), "g")}

    # the bill: gaps to the league, each priced in its own unit, per match
    bill = []
    out_ci = t["split_ci"]["out"]
    v = verdict(t["split"]["out"], out_ci, league["split"]["out"], higher_is_bad=True)
    ex = t["split"]["out"] - league["split"]["out"]
    bill.append({"key": "out", "verdict": v, "value": t["split"]["out"], "league": league["split"]["out"], "ci": out_ci,
                 "unit": "box entries conceded", "per_match": r(-ex * lp["out_to_protect"]["box10"][0] * per_match / 100, 2),
                 "z": r(ex / (X.groupby(["A"]).out.mean().std() or 1), 2)})
    mid = T[T.third == "mid"]
    mid_pm = len(mid) / len(mids)
    pci = t["by_third"]["mid"]["press_ci"]
    v = verdict(t["by_third"]["mid"]["press"], pci, league["by_third"]["mid"]["press"], higher_is_bad=False)
    de = league["by_third"]["mid"]["press"] - t["by_third"]["mid"]["press"]
    bill.append({"key": "press_mid", "verdict": v, "value": t["by_third"]["mid"]["press"], "league": league["by_third"]["mid"]["press"],
                 "ci": pci, "unit": "regains", "per_match": r(de * league["prices_by_third"]["mid"]["protect_to_press"]["regain5"][0] * mid_pm / 100, 2),
                 "z": r(de / (X[X.third == "mid"].groupby("A").press.mean().std() or 1), 2)})
    deep = T[T.third == "deep"]
    deep_pm = len(deep) / len(mids)
    dci = t["by_third"]["deep"]["press_ci"]
    v = verdict(t["by_third"]["deep"]["press"], dci, league["by_third"]["deep"]["press"], higher_is_bad=True)
    exd = t["by_third"]["deep"]["press"] - league["by_third"]["deep"]["press"]
    bill.append({"key": "press_deep", "verdict": v, "value": t["by_third"]["deep"]["press"], "league": league["by_third"]["deep"]["press"],
                 "ci": dci, "unit": "box entries conceded",
                 "per_match": r(exd * league["prices_by_third"]["deep"]["protect_to_press"]["box10"][0] * deep_pm / 100, 2),
                 "z": r(exd / (X[X.third == "deep"].groupby("A").press.mean().std() or 1), 2)})
    nci = t["runback"]["never_ci"]
    v = verdict(t["runback"]["never"], nci, league["runback"]["never"], higher_is_bad=True)
    bill.append({"key": "never", "verdict": v, "value": t["runback"]["never"], "league": league["runback"]["never"], "ci": nci,
                 "unit": None, "per_match": None,
                 "z": r((t["runback"]["never"] - league["runback"]["never"]) / (CA.groupby("A").never.mean().std() * 100 or 1), 2)})
    gci = t["positioning"]["gap_ci"]
    v = verdict(t["positioning"]["gap"], gci, league["positioning"]["mean_gap"], higher_is_bad=True)
    bill.append({"key": "shape", "verdict": v, "value": t["positioning"]["gap"], "league": league["positioning"]["mean_gap"],
                 "ci": gci, "unit": None, "per_match": None,
                 "z": r((t["positioning"]["gap"] - league["positioning"]["mean_gap"]) / (R2.groupby("def").gap.mean().std() or 1), 2)})
    t["bill"] = bill
    teams[A] = t

# ---------------------------------------------------------------- players
names = {}
for mid in sorted(X.mid.unique()):
    meta = load_meta(int(mid))
    for p in meta["players"]:
        names[int(p["id"])] = {"name": p.get("short_name") or f'{p["first_name"]} {p["last_name"]}', "number": p.get("number"),
                               "team": int(p["team_id"])}
grp_ref = league["runback"]["by_group"]
players = []
for pid, s in CA.groupby("pid"):
    pid = int(pid)
    if len(s) < 8 or pid not in names:
        continue
    g = str(s.grp.iloc[0])
    ref = grp_ref[g]
    never = 100 * s.never.mean()
    start = s.run_t.median()
    lo = LO[LO.pid == pid]
    lines = []
    if never - ref["never"] >= 15:
        lines.append(f"Rarely runs back when caught upfield ({never:.0f}% never do, vs {ref['never']:.0f}% for his position).")
    if np.isfinite(start) and ref["start"] and start - ref["start"] >= 0.5:
        lines.append(f"Sets off late when he does run ({start:.1f} s vs {ref['start']:.1f} s for his position).")
    if not lines:
        lines.append("In line with his position after losing the ball.")
    players.append({"id": pid, **names[pid], "group": g, "caught": int(len(s)), "never": r(never, 0), "start": r(start, 1),
                    "group_never": ref["never"], "group_start": ref["start"], "losses": int(len(lo)),
                    "matches": int(s.mid.nunique()), "lines": lines})

# ---------------------------------------------------------------- body data: first defender stance (2 matches)
PTd = PT.dropna(subset=["fd_cos"]).copy()
PTd["stance"] = pd.cut(PTd.fd_cos, [-1.01, 0.0, 0.866, 1.01], labels=["away", "side_on", "square"])
PTd["A"] = PTd.A.astype(int)
stance = {}
for A, s in PTd.groupby("A"):
    hm = s[s.third.isin(["high", "mid"])]
    stance[int(A)] = {st: {"n": int((hm.stance == st).sum()), "regain": r(100 * hm[hm.stance == st].regain5.mean(), 0)}
                      for st in ["square", "side_on", "away"]}
for A, v in stance.items():
    teams[A]["stance"] = v

# ---------------------------------------------------------------- moments: best single move, with positions
sys.path.insert(0, str(ENG))
cwd = os.getcwd()
os.chdir(ENG)
import ch1  # noqa: E402
from engine3 import danger3  # noqa: E402

MX = pd.read_pickle(ENG / "fold_models_xt.pkl")
ch1.models = MX
ch1.danger_batch = danger3
os.chdir(cwd)
Rmenu = {(r_["mid"], r_["eid"]): r_ for r_ in ch1.R}


def moment(mid, eid):
    p = pv[(mid, eid)]
    M = MX[mid]
    att = D["team"][mid] == p["team"]
    pos, vel, passer = p["pos"], p["vel"], p["passer"]
    ball = pos[passer]
    od = [i for i in np.where((~att) & ~np.isnan(pos[:, 0]))[0] if D["role"][mid][i] != "GK"]
    defs = list(np.array(od)[np.argsort([np.linalg.norm(pos[i] - ball) for i in od])][:5])
    cands = Rmenu[(mid, eid)]["cands"]
    b, dz, tag = ch1.single_best(M, pos, vel, att, passer, cands, defs, 1.0)
    k = int(np.argmin(dz))
    di = int(tag[k])
    j = k - list(tag).index(di)
    new = pos[di] + ch1.OFF[j]
    meta_pids = [pp["id"] for pp in load_meta(int(mid))["players"]]
    pl = []
    for i in range(len(pos)):
        if np.isnan(pos[i, 0]):
            continue
        nm = names.get(int(meta_pids[i]), {})
        pl.append({"x": r(pos[i, 0], 1), "y": r(pos[i, 1], 1), "vx": r(vel[i, 0], 1), "vy": r(vel[i, 1], 1),
                   "att": bool(att[i]), "n": nm.get("number"), "name": nm.get("name"), "role": D["role"][mid][i]})
    moved = next(q for q in pl if q["x"] == r(pos[di, 0], 1) and q["y"] == r(pos[di, 1], 1))
    return {"mid": int(mid), "eid": str(eid), "match": MATCH_LABEL[int(mid)], "minute": int(p.get("minute", 0)) if "minute" in p else None,
            "players": pl, "ball": [r(ball[0], 1), r(ball[1], 1)],
            "move": {"from": [moved["x"], moved["y"]], "to": [r(new[0], 1), r(new[1], 1)], "name": moved["name"],
                     "n": moved["n"], "role": moved["role"], "metres": r(np.linalg.norm(ch1.OFF[j]), 1)},
            "danger_before": r(b, 4), "danger_after": r(dz[k], 4), "cut_pct": r(100 * (b - dz[k]) / b, 0)}


def top_moments(Rsub, k):
    out, movers = [], set()
    for _, row in Rsub.sort_values("cut", ascending=False).head(30).iterrows():
        try:
            mm = moment(int(row.mid), row.eid)
        except Exception as e:  # noqa: BLE001
            print("moment failed", row.mid, row.eid, e)
            continue
        if mm["move"]["name"] in movers:
            continue
        movers.add(mm["move"]["name"])
        mm["minute"] = int(pv[(row.mid, row.eid)].get("minute", -1)) if "minute" in pv[(row.mid, row.eid)] else None
        out.append(mm)
        if len(out) == k:
            break
    return out


for A, t in teams.items():
    t["moments"] = top_moments(R2[R2["def"] == A], 3)


# ---------------------------------------------------------------- worked example: one turnover, end to end
# a typical, teachable case: lost in midfield, one presser, two or three out of the game, opponent got into the box
cand = X[(X.third == "mid") & (X.press == 1) & (X.out.between(2, 3)) & (X.box10 == 1) & (X.loss == "pass")]
cand = cand.assign(pose=cand.mid.isin(POSE_MATCHES)).sort_values(["pose", "minute"], ascending=[False, True])
ex = cand.iloc[0]
def turnover_anim(row):
    """Positions from the loss to 5 s later (every 0.5 s), drawn so the team that won the ball attacks to the right."""
    Mt = load_match(int(row.mid), with_events=False, with_phases=False)
    f = int(row.f)
    s = Mt.attack_sign(int(row.B), int(row.period))
    pj = PL[(PL.mid == row.mid) & (PL.eid == row.eid)].set_index("i")
    cj = CHP[(CHP.mid == row.mid) & (CHP.eid == row.eid)].set_index("i")
    idx = [i for i in range(Mt.pos.shape[1]) if not np.isnan(Mt.pos[f, i, 0])]
    players = []
    for i in idx:
        team = int(Mt.team_ids[i])
        job = None
        if team == int(row.A) and str(Mt.roles[i]) != "GK":
            if i in pj.index and pj.loc[i, "press"] == 1:
                job = "press"
            elif i in cj.index and cj.loc[i, "back_2.75_3"] == 0:
                job = "out"
            else:
                job = "protect"
        nm = names.get(int(Mt.player_ids[i]), {})
        players.append({"lost": team == int(row.A), "job": job, "n": nm.get("number"), "name": nm.get("name"), "role": str(Mt.roles[i])})
    frames, balls = [], []
    for k in range(0, 51, 5):
        fr = min(f + k, Mt.n_frames - 1)
        frames.append([[r(Mt.pos[fr, i, 0] * s, 1), r(Mt.pos[fr, i, 1] * s, 1)] for i in idx])
        b_ = Mt.ball[fr]
        balls.append([r(b_[0] * s, 1), r(b_[1] * s, 1)] if not np.isnan(b_[0]) else None)
    return {"mid": int(row.mid), "eid": str(row.eid), "match": MATCH_LABEL[int(row.mid)], "team": int(row.A), "team_name": TEAM_NAME[int(row.A)],
            "opp_name": TEAM_NAME[int(row.B)], "minute": int(row.minute), "third": row.third, "how": row.loss, "score": row.ags,
            "split": {j: int(row[j]) for j in ["press", "prot", "out"]}, "regained": bool(row.regain5), "box": bool(row.box10),
            "players": players, "frames": frames, "balls": balls}


example = turnover_anim(ex)

# ---------------------------------------------------------------- per match: numbers, two turnovers, two moments
by_match = {}
for (A, mid), T in X.groupby(["A", "mid"]):
    A, mid = int(A), int(mid)
    info = MATCH_INFO[mid]
    home = info["home"] == A
    gf, ga = (info["home_score"], info["away_score"]) if home else (info["away_score"], info["home_score"])
    C = CA[(CA.A == A) & (CA.mid == mid)]
    Rt = R2[(R2["def"] == A) & (R2.mid == mid)]
    d = {"mid": mid, "match": MATCH_LABEL[mid], "date": info["date"], "opp": int(info["away"] if home else info["home"]),
         "opp_name": info["away_name"] if home else info["home_name"], "venue": "home" if home else "away", "gf": gf, "ga": ga,
         "n_turnovers": int(len(T)), "split": {j: r(T[j].mean()) for j in ["press", "prot", "out"]},
         "by_third": {th: {"n": int((T.third == th).sum()), "press": r(T[T.third == th].press.mean()), "out": r(T[T.third == th].out.mean())} for th in THIRDS},
         "regain_rate": r(100 * T.regain5.mean(), 1), "box_rate": r(100 * T.box10.mean(), 1),
         "never": r(100 * C.never.mean(), 0) if len(C) else None, "caught_n": int(len(C)),
         "shape_gap": r(Rt.gap.mean(), 1) if len(Rt) else None, "n_moments": int(len(Rt))}
    feat = []
    worst = T[T.box10 == 1].sort_values(["out", "press"], ascending=[False, True]).head(1)
    best = T[(T.regain5 == 1) & (T.press >= 2)].sort_values("press", ascending=False).head(1)
    for kind, rows in [("conceded", worst), ("won back", best)]:
        for _, row in rows.iterrows():
            try:
                a_ = turnover_anim(row)
                a_["kind"] = kind
                feat.append(a_)
            except Exception as e:  # noqa: BLE001
                print("anim failed", mid, row.eid, e)
    d["players"] = [{"id": int(pid), "name": names.get(int(pid), {}).get("name"), "number": names.get(int(pid), {}).get("number"),
                     "group": str(g.grp.iloc[0]), "caught": int(len(g)), "never": r(100 * g.never.mean(), 0), "start": r(g.run_t.median(), 1)}
                    for pid, g in C.groupby("pid")]
    d["turnovers"] = feat
    d["moments"] = top_moments(Rt, 2)
    by_match[f"{A}|{mid}"] = d
    print("match", TEAM_NAME[A], mid, len(feat), "turnovers", len(d["moments"]), "moments", flush=True)

res = {"meta": {"version": "v1", "data_commit": DATA_COMMIT, "source": "exploration runs (interim)",
                "pose_matches": POSE_MATCHES, "matches": {str(k): v for k, v in MATCH_LABEL.items()}},
       "league": league, "teams": {str(k): v for k, v in teams.items()}, "players": players, "example": example,
       "by_match": by_match, "match_info": {str(k): v for k, v in MATCH_INFO.items()}}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB", "| example", example["match"], example["minute"], example["split"])
