# Interim check (2026-12-16), run on the exploration tables. The clean rebuild re-runs it on the package tables.
"""Scope test: does the per-turnover 'value missed' (best realistic one-player job change)
predict real outcomes on matches the model has not seen?"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings("ignore")
X = pd.read_pickle('/home/claude/engine/ch2_main3.pkl').reset_index(drop=True)
X = X[X.minute >= 2].copy()
dcols = [c for c in X.columns if c.startswith("a_phase_") or c.startswith("gs_")]
CTX = (" + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + t_fd + fd_goalside + " + " + ".join(f'Q("{c}")' for c in dcols))
# availability of a realistic switch (from the role counts at looser thresholds)
X["near_press"] = (X["press_2.0"] - X["press_1.5"]).clip(lower=0)            # could reach the carrier within 2.0 s instead of 1.5 s
X["near_back"] = (X["out_1.5_2.75_3"] - X["out_1.5_2.75_5"]).clip(lower=0)   # out of play, but goal-side within 5 s instead of 3 s
rows = []
for mid in sorted(X.mid.unique()):
    tr, te = X[X.mid != mid], X[X.mid == mid].copy()
    for th in ["high", "mid", "deep"]:
        a, b = tr[tr.third == th], te[te.third == th].copy()
        if not len(b): continue
        g = {}
        for y in ["box10", "regain5"]:
            m = smf.ols(f"{y} ~ press + prot{CTX}", data=a.dropna(subset=[y])).fit()
            bp, bq = m.params["press"], m.params["prot"]          # vs out of play
            sw = {"protect_to_press": bp - bq, "press_to_protect": bq - bp, "out_to_protect": bq}
            sign = -1 if y == "box10" else 1                      # improvement = fewer box entries / more regains
            avail = {"protect_to_press": b.near_press > 0, "press_to_protect": b.press > 0, "out_to_protect": b.near_back > 0}
            best = np.zeros(len(b)); which = np.array([""] * len(b), dtype=object)
            for k, v in sw.items():
                val = np.where(avail[k], sign * v, 0.0)
                upd = val > best; best = np.where(upd, val, best); which = np.where(upd, k, which)
            b[f"gap_{y}"] = 100 * best; b[f"move_{y}"] = which
        rows.append(b)
T = pd.concat(rows)
print("turnovers tested:", len(T), " matches:", T.mid.nunique())
for y in ["box10", "regain5"]:
    gcol = f"gap_{y}"
    print(f"\n=== {y}: value missed = best realistic one-player change (percentage points) ===")
    print("share with a positive gap: %.0f%%   mean gap %.1f pts   most common best move: %s" % (100 * (T[gcol] > 0).mean(), T[gcol].mean(), T[f'move_{y}'].value_counts().head(3).to_dict()))
    # 1) held-out association, controlling for situation (no role counts in the model)
    m1 = smf.ols(f"{y} ~ {gcol}{CTX} + C(third)", data=T.dropna(subset=[y])).fit(cov_type="cluster", cov_kwds={"groups": T.dropna(subset=[y]).mid})
    c, lo, hi = m1.params[gcol], *m1.conf_int().loc[gcol]
    print("situation-controlled effect of +1 pt gap on %s rate: %+.2f pts [%+.2f, %+.2f]  p=%.4f" % (y, 100 * c, 100 * lo, 100 * hi, m1.pvalues[gcol]))
    # 2) plain comparison within thirds: top quarter of gap vs bottom quarter
    T["q"] = T.groupby("third")[gcol].transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
    top, bot = T[T.q == 3][y].mean(), T[T.q == 0][y].mean()
    print("raw rate: largest-gap quarter %.1f%% vs smallest-gap quarter %.1f%%" % (100 * top, 100 * bot))
    # 3) does it add anything beyond simply counting players out of play / pressers?
    m2 = smf.ols(f"{y} ~ {gcol} + press + prot{CTX} + C(third)", data=T.dropna(subset=[y])).fit(cov_type="cluster", cov_kwds={"groups": T.dropna(subset=[y]).mid})
    c2, lo2, hi2 = m2.params[gcol], *m2.conf_int().loc[gcol]
    print("beyond role counts: %+.2f pts [%+.2f, %+.2f]  p=%.3f" % (100 * c2, 100 * lo2, 100 * hi2, m2.pvalues[gcol]))
T.to_pickle('/home/claude/tests_scope/gap_T.pkl')
