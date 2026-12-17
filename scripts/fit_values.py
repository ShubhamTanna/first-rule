"""Fit the turnover job values used by firstrule.analyse_turnover and save them to
src/firstrule/values.json.

For each pitch area, a linear model of each outcome (ball won back within 5 s; opponent
box entry within 10 s) on the number of pressers (as steps: 1st, 2nd, 3rd, 4th or more)
and the number of protectors, with match-clustered errors and controls for the situation
(ball position, carrier speed, nearby players, how the ball was lost, phase of play and
score). Significance: each switch (the k-th presser instead of a protector; a protector instead of
a player out of play) is tested with the match-clustered model (p < 0.05). As a second, weaker check,
each value is re-estimated on 200 random half-samples of the matches (stability, not out-of-sample).

For each pitch area the tool then knows two numbers:
  min_pressers  the largest k whose presser significantly adds balls won back without significantly
                adding opponent box entries; 0 (no presser advice) if none does
  max_pressers  one less than the first k whose presser significantly adds opponent box entries;
                none if no presser does
The ideal adds pressers only up to min_pressers and removes them only above max_pressers.

Run:  python scripts/fit_values.py   (streams all 20 matches from SkillCorner's GitHub)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from firstrule.data import list_matches, load_match
from firstrule.turnover import turnover_table

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "src" / "firstrule" / "values.json"
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else None  # optional: where to keep the turnover table between runs
CTX = " + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + t_fd + fd_goalside + C(phase) + C(game_state)"
STEPS = 4
ALPHA = 0.05  # significance level for a value to be used
SPLITS = 200


def table() -> pd.DataFrame:
    if CACHE and CACHE.exists():
        return pd.read_pickle(CACHE)
    parts = []
    for mid in list_matches().match_id:
        for attempt in range(4):
            try:
                M = load_match(int(mid))
                break
            except Exception as e:  # streaming occasionally drops; retry
                print("retry", mid, type(e).__name__, flush=True)
        T = turnover_table(M)
        T["mid"] = int(mid)
        parts.append(T)
        print("match", mid, len(T), flush=True)
    X = pd.concat(parts, ignore_index=True)
    if CACHE:
        X.to_pickle(CACHE)
    return X


def fit(d: pd.DataFrame, y: str):
    d = d.dropna(subset=[y]).copy()
    d["phase"] = d.phase.fillna("none")
    for k in range(1, STEPS + 1):
        d[f"p{k}"] = (d.press >= k).astype(int)
    f = f"{y} ~ " + " + ".join(f"p{k}" for k in range(1, STEPS + 1)) + " + prot" + CTX
    return smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})


def main():
    X = table()
    X = X[X.minute >= 2]
    print("turnovers used:", len(X), "matches:", X.mid.nunique())
    rng = np.random.default_rng(5)
    mids = np.array(sorted(X.mid.unique()))
    splits = [set(rng.choice(mids, len(mids) // 2, replace=False)) for _ in range(SPLITS)]
    names = [f"p{k}" for k in range(1, STEPS + 1)] + ["prot"]
    out = {"note": "Values are changes in percentage points / 100 (e.g. 0.068 = +6.8 pts). press_steps[k-1] = value of "
                   "the k-th presser, protect = value of each protector, both relative to a player out of play.",
           "n_turnovers": int(len(X)), "n_matches": int(X.mid.nunique()), "min_pressers": {}, "max_pressers": {}, "evidence": {}}
    for th in ["high", "mid", "deep"]:
        D = X[X.third == th]
        out[th], rep = {}, {}
        for y in ["regain5", "box10"]:
            m = fit(D, y)
            ci = m.conf_int()
            halves = {n: [] for n in names}
            for S in splits:
                for side in (True, False):
                    try:
                        h = fit(D[D.mid.isin(S) == side], y)
                        for n in names:  # switches: k-th presser taken from the protectors; protector vs out of play
                            halves[n].append(h.params[n] - h.params["prot"] if n != "prot" else h.params[n])
                    except Exception:
                        pass
            full = {n: m.params[n] - m.params["prot"] if n != "prot" else m.params[n] for n in names}
            same = {n: float(np.mean(np.sign(halves[n]) == np.sign(full[n]))) for n in names}
            sw = {}
            for n in names:  # the switch behind each value, with its own test
                tt = m.t_test(f"{n} - prot = 0" if n != "prot" else "prot = 0")
                lo_, hi_ = np.asarray(tt.conf_int()).ravel()
                sw[n] = {"pts": round(100 * float(np.asarray(tt.effect).ravel()[0]), 1), "ci95": [round(100 * lo_, 1), round(100 * hi_, 1)],
                         "p": round(float(np.asarray(tt.pvalue).ravel()[0]), 4)}
            out[th][y] = {"press_steps": [round(float(m.params[f"p{k}"]), 4) for k in range(1, STEPS + 1)],
                          "protect": round(float(m.params["prot"]), 4),
                          "ci95": {n: [round(float(ci.loc[n, 0]), 4), round(float(ci.loc[n, 1]), 4)] for n in names},
                          "p": {n: round(float(m.pvalues[n]), 4) for n in names},
                          "switch": sw,
                          "stable_half_samples": {n: round(same[n], 3) for n in names}}
            rep[y] = sw
        # k-th presser switched in from the protectors: step k minus one protector
        target, cap, ev = 0, None, {}
        for k in range(1, STEPS + 1):
            r, b = rep["regain5"][f"p{k}"], rep["box10"][f"p{k}"]
            adds_regains = r["pts"] > 0 and r["p"] < ALPHA
            adds_danger = b["pts"] > 0 and b["p"] < ALPHA
            ev[f"presser_{k}"] = {"won_back": r, "box_entry": b,
                                  "won_back_stable_half_samples": out[th]["regain5"]["stable_half_samples"][f"p{k}"],
                                  "box_entry_stable_half_samples": out[th]["box10"]["stable_half_samples"][f"p{k}"]}
            if adds_regains and not adds_danger:
                target = max(target, k)
            if adds_danger and cap is None:
                cap = k - 1
        ev["protector"] = {"won_back": rep["regain5"]["prot"], "box_entry": rep["box10"]["prot"],
                           "won_back_stable_half_samples": out[th]["regain5"]["stable_half_samples"]["prot"],
                           "box_entry_stable_half_samples": out[th]["box10"]["stable_half_samples"]["prot"]}
        gb = rep["box10"]["prot"]
        out.setdefault("get_back", {})[th] = bool(gb["pts"] < 0 and gb["p"] < ALPHA)  # a protector significantly cuts box entries
        out["min_pressers"][th] = target
        out["max_pressers"][th] = cap
        out["evidence"][th] = ev
        print(th, "min/max pressers:", target, cap, json.dumps(ev))
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
