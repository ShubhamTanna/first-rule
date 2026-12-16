"""The moment picker: every turnover and settled-defence moment in a match, in one list."""
from __future__ import annotations

import pandas as pd

from .data.skillcorner import Match
from .shape import settled_moments
from .turnover import THIRDS, _analyse, find_turnovers, values


def list_moments(match: Match, team: str | int | None = None, kind: str | None = None) -> pd.DataFrame:
    """One row per moment, in match order.

    kind      "turnover" (the first seconds after a team loses the ball) or "settled"
              (a pass against an organised defence); both if None
    team      only moments where this team is defending (name, short name or id)

    For turnovers the list already says whether the ideal jobs differ from what happened
    and the expected change. Settled moments are scored when you open one with
    analyse_moment, because each takes about 1.5 s.
    """
    names = {match.home_team_id: match.meta["home_team"], match.away_team_id: match.meta["away_team"]}
    short = {k: v["short_name"] for k, v in names.items()}
    other = {match.home_team_id: match.away_team_id, match.away_team_id: match.home_team_id}
    rows = []
    if kind in (None, "turnover"):
        V = values()
        for t in find_turnovers(match).to_dict("records"):
            if t["minute"] < 2:  # kick-off moments are left out, as in the fitted values
                continue
            r = _analyse(match, t, V)
            e = r["expected_change"]
            rows.append({"kind": "turnover", "time": t["time"], "period": t["period"], "event_id": t["event_id"],
                         "defending": short[t["team_lost"]], "attacking": short[t["team_won"]], "where": THIRDS[t["third"]],
                         "jobs": f'{r["jobs"]["press"]} press / {r["jobs"]["protect"]} protect / {r["jobs"]["out"]} out',
                         "ideal": f'{r["ideal_jobs"]["press"]} press / {r["ideal_jobs"]["protect"]} protect / {r["ideal_jobs"]["out"]} out',
                         "changes": sum(p["job"] != p["ideal"] for p in r["players"] if p["job"] is not None),
                         "won_back_pts": e["won_back_5s_pts"] if e["won_back_clear"] else None,
                         "box_entry_pts": e["opp_box_entry_10s_pts"] if e["opp_box_entry_clear"] else None, "_sort": t["frame"]})
    if kind in (None, "settled"):
        for m in settled_moments(match).to_dict("records"):
            att = m["team"]
            rows.append({"kind": "settled", "time": m["time"], "period": m["period"], "event_id": m["event_id"],
                         "defending": short[other[att]], "attacking": short[att], "where": m["oop"].replace("_", " "),
                         "jobs": None, "ideal": None, "changes": None, "won_back_pts": None, "box_entry_pts": None, "_sort": m["f"]})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    if team is not None:
        key = {str(k): v for k, v in short.items()}
        want = key.get(str(team), team)
        want = next((short[k] for k, v in names.items() if team in (v["name"], v["short_name"], k)), want)
        out = out[out.defending == want]
    return out.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
