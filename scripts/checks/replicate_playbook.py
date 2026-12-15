# Interim check (2026-12-16), run on the exploration tables. The clean rebuild re-runs it on the package tables.
"""Re-check each playbook recommendation on matches it was not estimated from.
For every effect: the full-data estimate, then 200 random splits of the 20 matches into two halves of 10;
the effect is estimated in each half separately. Reported: how often a half points the same way as the
full estimate, how often a half alone clears zero, and the middle 80% of half estimates."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings, json
warnings.filterwarnings("ignore")
E = '/home/claude/engine/'
X = pd.read_pickle(E + 'ch2_main3.pkl').reset_index(drop=True)
X["ags"] = X.gs.map({"winning": "losing", "losing": "winning", "drawing": "drawing"})
X["tmin"] = X.minute
_MIN = X.set_index(["mid", "eid"]).minute
dcols = [c for c in X.columns if c.startswith("a_phase_") or c.startswith("gs_")]
CTX = (" + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A + t_fd + fd_goalside + " + " + ".join(f'Q("{c}")' for c in dcols))
CTXS = " + bx + I(bx**2) + by + b_ahead + b_near + car_speed + dribble + n_A"
PL = pd.read_pickle(E + 'step2_players.pkl'); PL["never"] = PL.run_t.isna().astype(int)
PL = PL[PL.loss.isin(["pass", "possession_loss"])].copy(); PL["tmin"] = [_MIN[(m, e)] for m, e in zip(PL.mid, PL.eid)]
CA = PL[(PL.caught == 1) & (PL.press == 0)].copy()
LO = pd.read_pickle(E + 'step2_losers.pkl'); LO["tmin"] = [_MIN[(m, e)] for m, e in zip(LO.mid, LO.eid)]
R2 = pd.read_pickle(E + 'route2_all.pkl')

def ols(f, d):
    return smf.ols(f, data=d).fit()
def trv(third=None, gs=None, y="regain5", w=(1, -1)):
    def est(d):
        d = d[d.third == third] if third else d
        d = d[d.ags == gs] if gs else d
        d = d.dropna(subset=[y]); m = ols(f"{y} ~ press + prot{CTX if gs is None else CTXS}", d)
        return 100 * (w[0] * m.params["press"] + w[1] * m.params["prot"])
    return est
def rate_diff(df, col, mask_a, mask_b, scale=100):
    return lambda d: scale * (d.loc[mask_a(d), col].mean() - d.loc[mask_b(d), col].mean())
def coef(formula, term, scale=1.0, src=None):
    return lambda d: scale * ols(formula, d).params[term]

N = PL[PL.press == 0]
W = LO[(LO.loss == "possession_loss") & (LO.grp == "Wide Attacker") & (LO.third == "high")].dropna(subset=["start_t"])
SPEC = 'v_back3 ~ C(ags, Treatment("drawing")) + conceded10 + tmin + C(grp) + C(third) + behind + dist + caught + C(A)'
TESTS = [
 # (id, label, data, estimator, unit, expected sign)
 ("1a", "Midfield: one more presser -> balls won back", X, trv("mid", y="regain5"), "pts", +1),
 ("1b", "Midfield: one more presser -> opponent box entries", X, trv("mid", y="box10"), "pts", 0),
 ("2", "Own third: one more presser -> opponent box entries", X, trv("deep", y="box10"), "pts", +1),
 ("3", "Attacking third: one more presser -> balls won back", X, trv("high", y="regain5"), "pts", 0),
 ("4a", "Out of play -> protecting: opponent box entries", X, trv(None, y="box10", w=(0, 1)), "pts", -1),
 ("4b", "Out of play -> pressing: balls won back", X, trv(None, y="regain5", w=(1, 0)), "pts", +1),
 ("15a", "Drawing: one more presser -> balls won back", X, trv(None, "drawing", "regain5"), "pts", +1),
 ("15b", "Losing: one more presser -> opponent box entries", X, trv(None, "losing", "box10"), "pts", +1),
 ("7", "No recovery run: own third minus attacking third", CA, rate_diff(CA, "never", lambda d: d.third == "deep", lambda d: d.third == "high"), "pts", +1),
 ("8", "No recovery run: strikers minus wingers", CA, rate_diff(CA, "never", lambda d: d.grp == "Center Forward", lambda d: d.grp == "Wide Attacker"), "pts", +1),
 ("9", "Recovery start: wingers minus midfielders (median)", CA, lambda d: d[d.grp == "Wide Attacker"].run_t.median() - d[d.grp == "Midfield"].run_t.median(), "s", +1),
 ("16", "Winger: later start per earlier lost dribble", W, coef('start_t ~ C(ags, Treatment("drawing")) + prior_losses + tmin + d0', "prior_losses"), "s", +1),
 ("17", "Last 30 min, winning: faster recovery runs", N[N.tmin >= 60], coef(SPEC, 'C(ags, Treatment("drawing"))[T.winning]'), "m/s", +1),
 ("18", "After conceding: change in recovery speed", N, coef(SPEC, "conceded10"), "m/s", 0),
 ("22", "No recovery run: change per 10 minutes played", CA, coef("never ~ tmin + C(ags) + behind + dist + C(grp) + C(third)", "tmin", 1000), "pts", +1),
 ("24", "Settled: bigger Shape Gap -> more threat conceded", R2, coef("sthreat_gain10 ~ gap + ball_x + ball_y + car_speed + att_ahead + sthreat0", "gap"), "per pt", +1),
 ("12b", "Settled: bigger Shape Gap -> opponent box entries", R2, coef("box10 ~ gap + ball_x + ball_y + car_speed + att_ahead + sthreat0", "gap", 100), "pts per pt", +1),
]
rng = np.random.default_rng(11); mids = np.array(sorted(X.mid.unique()))
splits = [set(rng.choice(mids, 10, replace=False)) for _ in range(200)]
out = []
for tid, lab, D, est, unit, exp in TESTS:
    full = est(D)
    halves = []
    for S in splits:
        for side in (True, False):
            sub = D[D.mid.isin(S) == side]
            try: halves.append(est(sub))
            except Exception: pass
    h = np.array(halves); same = np.mean(np.sign(h) == np.sign(full))
    lo, hi = np.percentile(h, [10, 90])
    out.append(dict(id=tid, test=lab, full=round(float(full), 2), unit=unit, same_dir=round(100 * same), half_lo=round(float(lo), 2), half_hi=round(float(hi), 2)))
    print(f"{tid:>4} {lab:<58} full {full:+7.2f} {unit:<10} same direction in unseen half {100*same:5.0f}%   half range {lo:+.2f} to {hi:+.2f}")
json.dump(out, open('/home/claude/tests_scope/recheck.json', 'w'), indent=1)
