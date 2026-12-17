"""Whole-team view: the same moment results, added up per defending team.

Reads the per-match files written by build_site_data.py (site/data/<match>.json) and writes
site/data/teams.json. Nothing new is estimated here: every number is a count or an average of
results the moment tool already shows.
"""
import collections
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "site", "data")
THIRDS = ["attacking third", "middle third", "own third"]


def turnover_flags(t):
    outfield = [p for p in t["pl"] if not p[1] and not p[3]]
    ch = [p for p in outfield if p[6] and p[6] != p[7]]
    return {
        "ideal": not ch,
        "short": any(p[7] == "press" and p[6] != "press" for p in ch),
        "over": any(p[6] == "press" and p[7] != "press" for p in ch),
        "back": any(p[6] == "out" and p[7] == "protect" for p in ch),
        "trade": t["wb"] is not None and t["bx"] is not None and (t["wb"] > 0) == (t["bx"] > 0),
    }


def summarise(turnovers, settled, matches):
    out = {"matches": len(matches), "turnovers": len(turnovers), "settled": len(settled), "by_third": {}}
    for th in THIRDS + ["all"]:
        T = [t for t in turnovers if th == "all" or t["w"] == th]
        F = [turnover_flags(t) for t in T]
        n = len(T)
        pct = lambda k: round(100 * sum(f[k] for f in F) / n, 1) if n else None
        out["by_third"][th] = {"n": n, "ideal": pct("ideal"), "short": pct("short"), "over": pct("over"),
                               "back": pct("back"), "trade": pct("trade"),
                               "press_actual": round(statistics.mean(t["jobs"]["press"] for t in T), 2) if n else None,
                               "press_ideal": round(statistics.mean(t["ideal"]["press"] for t in T), 2) if n else None}
    n = len(turnovers)
    # average of the per-moment expected changes; "no clear effect" counts as 0
    out["worth"] = {"won_back": round(sum(t["wb"] or 0 for t in turnovers) / n, 1) if n else None,
                    "box": round(sum(t["bx"] or 0 for t in turnovers) / n, 1) if n else None}
    cuts = [s["cut"] for s in settled]
    out["settled_cut_median"] = round(statistics.median(cuts), 1) if cuts else None
    return out


def main():
    files = sorted(f for f in glob.glob(os.path.join(DATA, "*.json")) if os.path.basename(f)[0].isdigit())
    byteam_t, byteam_s, byteam_m = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set)
    players = collections.defaultdict(lambda: collections.defaultdict(lambda: {"on": 0, "changed": 0, "kinds": collections.Counter()}))
    movers = collections.defaultdict(collections.Counter)
    allT, allS = [], []
    for f in files:
        D = json.load(open(f))
        mid = D["match"]["id"]
        for t in D["turnovers"]:
            byteam_t[t["d"]].append(t); byteam_m[t["d"]].add(mid); allT.append(t)
            for p in t["pl"]:
                if p[1] or p[3]:
                    continue
                rec = players[t["d"]][(p[2], p[0])]
                rec["on"] += 1
                if p[6] and p[6] != p[7]:
                    rec["changed"] += 1
                    rec["kinds"][f"{'out of play' if p[6] == 'out' else p[6]} → {p[7]}"] += 1
        for s in D["settled"]:
            byteam_s[s["d"]].append(s); byteam_m[s["d"]].add(mid); allS.append(s)
            movers[s["d"]][(s["mv"]["name"], s["mv"]["number"])] += 1
    teams = {}
    for team in sorted(byteam_t):
        sm = summarise(byteam_t[team], byteam_s[team], byteam_m[team])
        P = [{"name": k[0], "number": k[1], "on": v["on"], "changed": v["changed"],
              "pct": round(100 * v["changed"] / v["on"], 1), "kind": v["kinds"].most_common(1)[0][0] if v["kinds"] else None}
             for k, v in players[team].items() if v["on"] >= 20]
        sm["players"] = sorted(P, key=lambda r: (-r["pct"], -r["on"]))[:6]
        nS = len(byteam_s[team])
        sm["movers"] = [{"name": k[0], "number": k[1], "n": c, "pct": round(100 * c / nS, 1)} for k, c in movers[team].most_common(3)]
        teams[team] = sm
    # rank on "already ideal" (higher is better), among teams
    for t in teams:  # ties share a rank
        v = teams[t]["by_third"]["all"]["ideal"]
        teams[t]["ideal_rank"] = 1 + sum(teams[u]["by_third"]["all"]["ideal"] > v for u in teams)
    league = summarise(allT, allS, {json.load(open(f))["match"]["id"] for f in files})
    json.dump({"note": "Counts and averages of the moment tool's results, per defending team. Players listed need 20+ turnovers on the pitch.",
               "n_teams": len(teams), "league": league, "teams": teams},
              open(os.path.join(DATA, "teams.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    print(len(teams), "teams;", "league already ideal", league["by_third"]["all"]["ideal"], "%")


if __name__ == "__main__":
    main()
