"""Build the Shape Gap pass-option model from the 20 competition matches and save it to
src/firstrule/shape_model.pkl.

Steps (all from the provided SkillCorner data, nothing else):
  1. shots and a shot model (xG), cross-fitted: each match's shots are scored by a model
     trained on the other 19 matches
  2. an expected-threat grid (xT) from carries, passes and shots
  3. a threat model for the ball-holder: xG his team creates in the next 15 s, from the
     xT of his spot and the positions of team-mates and defenders (sampled every second)
  4. pass models: completion, chance of a lofted pass, and which receiver is chosen

Run:  python scripts/fit_shape_model.py [cache_dir]   (streams all 20 matches)
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from sklearn.linear_model import LogisticRegression

from firstrule.data import list_matches, load_match
from firstrule import shape as S

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "src" / "firstrule" / "shape_model.pkl"
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else None
XG_COLS = ["ldist", "ang", "ncone", "lpress", "gkd", "gko", "gkc", "corner", "fk", "touch"]


def xt_actions(M):
    d = M.events; P = M.pos; F = len(P); ix = {int(p): i for i, p in enumerate(M.player_ids)}
    pp = d[d.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    A = []
    for k, r in pp.iterrows():
        s = 1 if r.attacking_side == "left_to_right" else -1
        f0, f1 = int(r.frame_start), int(r.frame_end)
        if int(r.player_id) not in ix or f1 >= F:
            continue
        i = ix[int(r.player_id)]; a = P[f0, i] * s; b = P[f1, i] * s
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        if np.linalg.norm(b - a) >= 3:
            A.append((M.match_id, r.team_id, "carry", a[0], a[1], b[0], b[1], 1))
        et = r.end_type
        if et == "shot":
            A.append((M.match_id, r.team_id, "shot", b[0], b[1], np.nan, np.nan, int(r.lead_to_goal == True)))
        elif et == "pass":
            ok = r.pass_outcome == "successful"; dest = (np.nan, np.nan)
            if ok and k + 1 < len(pp):
                nx = pp.iloc[k + 1]
                if nx.team_id == r.team_id and int(nx.player_id) in ix and int(nx.frame_start) < F:
                    q = P[int(nx.frame_start), ix[int(nx.player_id)]] * s
                    if np.isfinite(q).all():
                        dest = (q[0], q[1])
                    else:
                        ok = None
                else:
                    ok = None
            if ok is not None:
                A.append((M.match_id, r.team_id, "pass", b[0], b[1], dest[0], dest[1], int(ok)))
        elif et in ("possession_loss", "clearance"):
            A.append((M.match_id, r.team_id, "lost", b[0], b[1], np.nan, np.nan, 0))
    return pd.DataFrame(A, columns=["mid", "team", "kind", "x0", "y0", "x1", "y1", "ok"])


def shots(M):
    d = M.events; P = M.pos; team = M.team_ids; role = M.roles; ix = {int(p): i for i, p in enumerate(M.player_ids)}
    sh = d[(d.event_type == "player_possession") & (d.end_type == "shot")]
    G = np.array([52.5, 0.0]); L = np.array([52.5, -3.66]); R = np.array([52.5, 3.66])
    rows = []
    for r in sh.itertuples():
        f = int(r.frame_end); s = 1 if r.attacking_side == "left_to_right" else -1
        if f >= len(P) or int(r.player_id) not in ix:
            continue
        pos = P[f] * s; i = ix[int(r.player_id)]; Sx = pos[i]
        if not np.isfinite(Sx).all():
            continue
        ok = np.isfinite(pos[:, 0]); opp = (team != r.team_id) & ok
        gk = np.where(opp & (role == "GK"))[0]; df = np.where(opp & (role != "GK"))[0]
        dist = np.linalg.norm(G - Sx); a1 = np.arctan2(L[1] - Sx[1], L[0] - Sx[0]); a2 = np.arctan2(R[1] - Sx[1], R[0] - Sx[0]); ang = abs(a2 - a1)

        def in_tri(Q):
            sgn = lambda p1, p2, p3: (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
            d1, d2, d3 = sgn(Q, Sx, L), sgn(Q, L, R), sgn(Q, R, Sx)
            return ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
        ncone = sum(in_tri(pos[j]) for j in df)
        dd = np.linalg.norm(pos[df] - Sx, axis=1) if len(df) else np.array([30.0])
        if len(gk):
            g = pos[gk[0]]; gkd = np.linalg.norm(g - G); v = G - Sx
            gko = abs((g[0] - Sx[0]) * v[1] - (g[1] - Sx[1]) * v[0]) / (np.linalg.norm(v) + 1e-9); gkc = int(in_tri(g))
        else:
            gkd, gko, gkc = np.nan, np.nan, 0
        st = r.start_type if isinstance(r.start_type, str) else ""; gi = r.game_interruption_before if isinstance(r.game_interruption_before, str) else ""
        rows.append(dict(mid=M.match_id, team=r.team_id, f=f, goal=int(r.lead_to_goal == True), dist=dist, ang=ang, ncone=ncone, press=min(dd.min(), 30),
                         gkd=gkd, gko=gko, gkc=gkc, touch=(r.frame_end - r.frame_start) / 10, corner=int("corner" in st or "corner" in gi),
                         fk=int("free_kick" in st or "free_kick" in gi)))
    return pd.DataFrame(rows)


def cx_frames(M, xtf, Sm):
    P = M.pos; B = M.ball; poss = M.possession; per = M.period; team = M.team_ids; F = len(P)
    pp = M.events[M.events.event_type == "player_possession"]
    side = {(tm, pr): 1 if g.attacking_side.mode().iloc[0] == "left_to_right" else -1 for (tm, pr), g in pp.groupby(["team_id", "period"])}
    rows = []
    for t in range(0, F - 1, 10):
        g = poss[t]
        if g == 0 or per[t] == 0 or not np.isfinite(B[t]).all():
            continue
        tm = M.home_team_id if g == 1 else M.away_team_id; s = side.get((tm, int(per[t])))
        if s is None:
            continue
        pos = P[t] * s; att = team == tm; ball = B[t] * s
        ok = np.isfinite(pos[:, 0]) & att
        if ok.sum() < 5:
            continue
        cand = np.where(ok)[0]; car = cand[np.argmin(np.linalg.norm(pos[cand] - ball, axis=1))]
        seg = poss[t:min(t + 150, F)]; lost = np.where((seg != g) & (seg != 0))[0]; end = t + (lost[0] if len(lost) else len(seg))
        sh = Sm[(Sm.team == tm) & (Sm.f > t) & (Sm.f <= end)]
        rows.append([M.match_id, t, tm, s] + S.cx_feats(pos, att, car, ball, xtf) + [sh.xg.sum()])
    return pd.DataFrame(rows, columns=["mid", "t", "team", "s"] + S.CXN + ["xg15"])


def menu(M):
    out = []
    for p in S.passes(M):
        c = S.candidates(M, p)
        if c is None:
            continue
        att, cands = c; pos, vel = p["pos"], p["vel"]
        fg = S.cand_feats(pos, vel, att, p["passer"], cands, high=False); fh = S.cand_feats(pos, vel, att, p["passer"], cands, high=True)
        vf = np.array([S.val_feats(pos, vel, att, pos[k] + vel[k] * min(0.6 + np.linalg.norm(pos[k] - pos[p["passer"]]) / 18.7, 2.0)) for k in cands])
        out.append(dict(mid=M.match_id, cands=cands, chosen=cands.index(p["target"]), fg=fg, fh=fh, vf=vf, high=p["high"], ok=p["ok"], offside=p["offside"]))
    return out


def gather():
    if CACHE and (CACHE / "shape_tables.pkl").exists():
        return pickle.load(open(CACHE / "shape_tables.pkl", "rb"))
    T = {"A": [], "shots": [], "menu": [], "matches": []}
    for mid in list_matches().match_id:
        for attempt in range(4):
            try:
                M = load_match(int(mid)); break
            except Exception as e:
                print("retry", mid, type(e).__name__, flush=True)
        T["A"].append(xt_actions(M)); T["shots"].append(shots(M)); T["menu"] += menu(M); T["matches"].append(int(mid))
        print("match", mid, "passes", sum(r["mid"] == mid for r in T["menu"]), flush=True)
    T["A"] = pd.concat(T["A"], ignore_index=True); T["shots"] = pd.concat(T["shots"], ignore_index=True)
    if CACHE:
        CACHE.mkdir(parents=True, exist_ok=True); pickle.dump(T, open(CACHE / "shape_tables.pkl", "wb"))
    return T


def main():
    T = gather()
    mids = T["matches"]
    # 1. shot model, cross-fitted by match
    X = T["shots"].copy(); X["ldist"] = np.log(X.dist); X["gkd"] = X.gkd.fillna(X.gkd.median()); X["gko"] = X.gko.fillna(X.gko.median()); X["lpress"] = np.log(X.press + 0.5)
    gb = lambda: HC(max_iter=150, learning_rate=0.03, max_depth=2, min_samples_leaf=30, l2_regularization=1.0, monotonic_cst=[-1, 1, -1, 1, 1, 0, -1, 0, 0, 0], random_state=0)
    X["xg"] = 0.0
    for m in mids:
        tr = X.mid != m
        X.loc[~tr, "xg"] = gb().fit(X.loc[tr, XG_COLS], X.goal[tr]).predict_proba(X.loc[~tr, XG_COLS])[:, 1]
    print("shots", len(X), "goals", int(X.goal.sum()), "xG", round(X.xg.sum(), 1))
    # 2. xT from all actions
    xt = S.fit_xt(T["A"], sigma=0.0); xtf = S.xt_interp(xt)
    # 3. ball-holder threat model (frames every second)
    CX = []
    for m in mids:
        M = load_match(int(m), with_phases=False)
        CX.append(cx_frames(M, xtf, X[X.mid == m]))
    CX = pd.concat(CX, ignore_index=True)
    cxm = HR(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, monotonic_cst=S.CXM, random_state=0).fit(CX[S.CXN].values, CX.xg15)
    print("threat frames", len(CX))
    # 4. pass models
    R = T["menu"]
    Xc = np.array([(r["fh"] if r["high"] else r["fg"])[r["chosen"]][S.CI] for r in R if not r["offside"]]); yc = [r["ok"] for r in R if not r["offside"]]
    comp = HC(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, monotonic_cst=S.MC, random_state=0).fit(Xc, yc)
    dd = np.array([[r["fg"][r["chosen"], 0]] for r in R]); hh = np.array([r["high"] for r in R])
    hi = LogisticRegression().fit(np.c_[dd, dd ** 2 / 100], hh)
    Xs = np.vstack([S.selF(r["fg"], r["vf"]) for r in R]); ys = np.concatenate([np.arange(len(r["cands"])) == r["chosen"] for r in R])
    sel = HC(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, monotonic_cst=S.MS, random_state=0).fit(Xs, ys)
    print("passes", len(R))
    OUT.write_bytes(pickle.dumps(dict(comp=comp, hi=hi, sel=sel, cxm=cxm, xt=xt, trained_on=mids)))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
