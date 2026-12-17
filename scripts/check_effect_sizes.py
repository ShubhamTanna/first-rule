"""How big are the turnover effects on matches the values were not fitted on?

For each match in turn, the job values are fitted on the other 19 matches (same model as fit_values.py, per pitch
third) and used to score every turnover in the held-out match: how much better or worse its job split was than an
average split, in percentage points of each outcome. Then, on held-out turnovers only, the real outcome is regressed
on that score with the same situation controls. A slope of 1.00 means the values are the right size on new matches;
0 means no signal. This is the check behind the tool's note that sizes may be smaller on new matches.

Run:  python scripts/check_effect_sizes.py [cache.pkl]   (the turnover table; built from SkillCorner's GitHub if absent)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_values import CTX, STEPS, table  # noqa: E402  same table and controls as the shipped values

warnings.filterwarnings("ignore")


def steps(d: pd.DataFrame) -> pd.DataFrame:
    for k in range(1, STEPS + 1):
        d[f"p{k}"] = (d.press >= k).astype(int)
    return d


def main():
    X = steps(table().copy())
    X["phase"] = X.phase.fillna("none")  # as in fit_values.fit
    X = X[X.minute >= 2]
    terms = " + ".join(f"p{k}" for k in range(1, STEPS + 1)) + " + prot"
    rows = []
    for mid in sorted(X.mid.unique()):
        tr, te = X[X.mid != mid], X[X.mid == mid].copy()
        for th in ["high", "mid", "deep"]:
            a, b = tr[tr.third == th], te[te.third == th].copy()
            if not len(b):
                continue
            for y in ["regain5", "box10"]:
                m = smf.ols(f"{y} ~ {terms}{CTX}", data=a.dropna(subset=[y])).fit()
                cols = [f"p{k}" for k in range(1, STEPS + 1)] + ["prot"]
                mu = a[cols].mean()
                b[f"score_{y}"] = 100 * sum(m.params[c] * (b[c] - mu[c]) for c in cols)
            rows.append(b)
    T = pd.concat(rows)
    print(f"held-out turnovers: {len(T)} in {T.mid.nunique()} matches")
    for y, lab in [("regain5", "ball won back within 5 s"), ("box10", "opponent box entry within 10 s")]:
        s, d = f"score_{y}", T.dropna(subset=[y])
        r = smf.ols(f"{y} ~ {s}{CTX} + C(third)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})
        lo, hi = r.conf_int().loc[s]
        print(f"{lab}: slope on unseen matches {100 * r.params[s]:.2f} [{100 * lo:.2f}, {100 * hi:.2f}], p = {r.pvalues[s]:.3f}"
              "   (1.00 = right size, 0 = no signal)")


if __name__ == "__main__":
    main()
