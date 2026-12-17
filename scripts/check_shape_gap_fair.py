"""Shape Gap with models that have not seen the match (leave one match out).

For each of the 20 matches, the pass-choice, pass-completion, lofted-pass and ball-holder threat models are refitted
on the other 19 matches (same settings as fit_shape_model.py; the shot model is already cross-fitted by match; the xT
pitch-value grid is shared), and every settled-defence moment of the left-out match is re-scored with them. The gaps
are saved to build/cache/shape_gap_fair.pkl; then run  python scripts/check_shape_gap.py --fair  for the real-match
check on these gaps.

Run:  python scripts/check_shape_gap_fair.py [workers]   (about 1.5 to 2 hours on two cores)
"""
from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from firstrule import shape as S  # noqa: E402
from firstrule.data import load_match  # noqa: E402

CACHE = Path(__file__).resolve().parents[1] / "build" / "cache"
sys.argv = [sys.argv[0], str(CACHE)] + sys.argv[1:]  # fit_shape_model reads its cache folder from argv
import fit_shape_model as F  # noqa: E402

FOLDS = CACHE / "shape_folds"


def prepare():
    """Shared pieces: training tables, cross-fitted shot values, xT grid, ball-holder frames (cached)."""
    T = F.gather()
    cx_path = CACHE / "shape_cx.pkl"
    if cx_path.exists():
        return T, *pickle.load(open(cx_path, "rb"))
    mids = T["matches"]
    X = T["shots"].copy(); X["ldist"] = np.log(X.dist); X["gkd"] = X.gkd.fillna(X.gkd.median()); X["gko"] = X.gko.fillna(X.gko.median()); X["lpress"] = np.log(X.press + 0.5)
    gb = lambda: HC(max_iter=150, learning_rate=0.03, max_depth=2, min_samples_leaf=30, l2_regularization=1.0, monotonic_cst=[-1, 1, -1, 1, 1, 0, -1, 0, 0, 0], random_state=0)
    X["xg"] = 0.0
    for m in mids:
        tr = X.mid != m
        X.loc[~tr, "xg"] = gb().fit(X.loc[tr, F.XG_COLS], X.goal[tr]).predict_proba(X.loc[~tr, F.XG_COLS])[:, 1]
    xt = S.fit_xt(T["A"], sigma=0.0); xtf = S.xt_interp(xt)
    CX = []
    for m in mids:
        M = load_match(int(m), with_phases=False)
        c = F.cx_frames(M, xtf, X[X.mid == m]); c["mid"] = int(m); CX.append(c)
        print("threat frames", m, len(c), flush=True)
    CX = pd.concat(CX, ignore_index=True)
    pickle.dump((xt, CX), open(cx_path, "wb"))
    return T, xt, CX


def fold(m: int):
    """Models fitted without match m."""
    path = FOLDS / f"{m}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    T, xt, CX = prepare()
    R = [r for r in T["menu"] if r["mid"] != m]
    C = CX[CX.mid != m]
    cxm = HR(loss="poisson", max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, monotonic_cst=S.CXM, random_state=0).fit(C[S.CXN].values, C.xg15)
    Xc = np.array([(r["fh"] if r["high"] else r["fg"])[r["chosen"]][S.CI] for r in R if not r["offside"]]); yc = [r["ok"] for r in R if not r["offside"]]
    comp = HC(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, monotonic_cst=S.MC, random_state=0).fit(Xc, yc)
    dd = np.array([[r["fg"][r["chosen"], 0]] for r in R]); hh = np.array([r["high"] for r in R])
    hi = LogisticRegression().fit(np.c_[dd, dd ** 2 / 100], hh)
    Xs = np.vstack([S.selF(r["fg"], r["vf"]) for r in R]); ys = np.concatenate([np.arange(len(r["cands"])) == r["chosen"] for r in R])
    sel = HC(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, monotonic_cst=S.MS, random_state=0).fit(Xs, ys)
    Mo = dict(comp=comp, hi=hi, sel=sel, cxm=cxm, xt=xt, trained_on=[x for x in T["matches"] if x != m])
    FOLDS.mkdir(parents=True, exist_ok=True); pickle.dump(Mo, open(path, "wb"))
    return Mo


def score(m: int):
    out = CACHE / "shape_fair" / f"{m}.pkl"
    if out.exists():
        return m, "skipped"
    Mo = fold(m)
    M = load_match(int(m))
    rows = {}
    for p in S.passes(M):
        if p["oop"] not in S.BLOCKS or p["f"] - p["possession_start"] < 10 or S.candidates(M, p) is None:
            continue
        r = S._analyse_moment(M, p, Mo)
        rows[str(r["event_id"])] = {"gap": r["shape_gap_pct"], "cut": r["danger_cut_pct"], "mover": r["mover"]["number"]}
    out.parent.mkdir(parents=True, exist_ok=True); pickle.dump(rows, open(out, "wb"))
    return m, f"{len(rows)} moments"


if __name__ == "__main__":
    T, xt, CX = prepare()
    mids = [int(x) for x in T["matches"]]
    for m in mids:  # fit the 20 fold models first (one at a time: each fit already uses both cores)
        fold(m); print("fold", m, flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as P:
        for m, msg in P.imap_unordered(score, mids):
            print("scored", m, msg, flush=True)
    allg = {}
    for m in mids:
        allg.update({(m, k): v for k, v in pickle.load(open(CACHE / "shape_fair" / f"{m}.pkl", "rb")).items()})
    pickle.dump(allg, open(CACHE / "shape_gap_fair.pkl", "wb"))
    print("moments", len(allg))
