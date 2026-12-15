# Interim check (2026-12-16), run on the exploration tables. The clean rebuild re-runs it on the package tables.
"""Second check: per-turnover 'setup score' = how much better/worse this team's job split was than an
average split in the same kind of situation, valued with TRV fitted on the other 19 matches."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings("ignore")
X = pd.read_pickle('/home/claude/engine/ch2_main3.pkl').reset_index(drop=True)
X = X[X.minute >= 2].copy()
dcols = [c for c in X.columns if c.startswith("a_phase_") or c.startswith("gs_")]
CTX = (" + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + t_fd + fd_goalside + " + " + ".join(f'Q("{c}")' for c in dcols))
rows = []
for mid in sorted(X.mid.unique()):
    tr, te = X[X.mid != mid], X[X.mid == mid].copy()
    for th in ["high", "mid", "deep"]:
        a, b = tr[tr.third == th], te[te.third == th].copy()
        if not len(b): continue
        for y in ["box10", "regain5"]:
            m = smf.ols(f"{y} ~ press + prot{CTX}", data=a.dropna(subset=[y])).fit()
            mu = a[["press", "prot"]].mean()
            b[f"setup_{y}"] = 100 * (m.params["press"] * (b.press - mu.press) + m.params["prot"] * (b.prot - mu.prot))
        rows.append(b)
T = pd.concat(rows)
for y in ["box10", "regain5"]:
    s = f"setup_{y}"; d = T.dropna(subset=[y])
    m = smf.ols(f"{y} ~ {s}{CTX} + C(third)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.mid})
    c, lo, hi = m.params[s], *m.conf_int().loc[s]
    d = d.copy(); d["q"] = d.groupby("third")[s].transform(lambda v: pd.qcut(v.rank(method="first"), 4, labels=False))
    print(f"{y}: slope on held-out matches {100*c:.2f} [{100*lo:.2f}, {100*hi:.2f}] (1.00 = model is right on new matches, 0 = no signal), p={m.pvalues[s]:.4f}")
    print(f"   worst-setup quarter {100*d[d.q==(3 if y=='box10' else 0)][y].mean():.1f}%  vs  best-setup quarter {100*d[d.q==(0 if y=='box10' else 3)][y].mean():.1f}%   (sd of score {d[s].std():.1f} pts)")
# team level: is the average setup score per team-match stable and does it track team outcomes?
g = T.groupby(["A", "mid"]).agg(sb=("setup_box10", "mean"), sr=("setup_regain5", "mean"), box=("box10", "mean"), reg=("regain5", "mean"), n=("box10", "size")).reset_index()
print("team-match level (n=%d): corr(setup box score, box rate)=%.2f   corr(setup regain score, regain rate)=%.2f" % (len(g), g.sb.corr(g.box), g.sr.corr(g.reg)))
