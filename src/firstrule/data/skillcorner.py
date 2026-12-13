"""Load SkillCorner open data straight from SkillCorner's GitHub into memory.

Nothing is written to disk: the competition asks that the data is streamed from
SkillCorner's repository, not shipped or downloaded. Every load is pinned to one
commit of SkillCorner's repository (``DATA_COMMIT``) so results stay identical even
if SkillCorner later refreshes a file. Pass ``commit="master"`` to use the latest.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

try:  # optional speed-up
    import orjson

    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads

#: The SkillCorner opendata commit every result in this project was produced with.
DATA_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"

_RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/{commit}/data"
# Tracking files are stored with Git LFS, so they are served from GitHub's media host.
_LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/{commit}/data"

TRACKING_FPS = 10

#: The tracking ``possession.group`` value, coded as an integer per frame.
POSSESSION_CODES = {"home team": 1, "away team": 2}


def _get(url: str, timeout: int = 120) -> requests.Response:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r


def list_matches(commit: str = DATA_COMMIT) -> pd.DataFrame:
    """All matches in SkillCorner's open data, one row per match."""
    rows = _get(f"{_RAW.format(commit=commit)}/matches.json").json()
    return pd.DataFrame(
        {
            "match_id": [r["id"] for r in rows],
            "date_time": [r["date_time"] for r in rows],
            "home_team_id": [r["home_team"]["id"] for r in rows],
            "home_team": [r["home_team"]["short_name"] for r in rows],
            "away_team_id": [r["away_team"]["id"] for r in rows],
            "away_team": [r["away_team"]["short_name"] for r in rows],
        }
    ).sort_values("match_id", ignore_index=True)


def load_meta(match_id: int, commit: str = DATA_COMMIT) -> dict:
    """Match metadata: teams, players, roles, pitch size, attacking sides."""
    return _get(f"{_RAW.format(commit=commit)}/matches/{match_id}/{match_id}_match.json").json()


def load_events(match_id: int, commit: str = DATA_COMMIT) -> pd.DataFrame:
    """SkillCorner dynamic events (possessions, passing options, runs, pressure...)."""
    url = f"{_RAW.format(commit=commit)}/matches/{match_id}/{match_id}_dynamic_events.csv"
    return pd.read_csv(io.StringIO(_get(url).text), low_memory=False)


def load_phases(match_id: int, commit: str = DATA_COMMIT) -> pd.DataFrame:
    """SkillCorner phases of play (build-up, high block, transition...)."""
    url = f"{_RAW.format(commit=commit)}/matches/{match_id}/{match_id}_phases_of_play.csv"
    return pd.read_csv(io.StringIO(_get(url).text), low_memory=False)


@dataclass
class Match:
    """One match held in memory.

    Arrays are indexed by tracking frame (10 per second). Player arrays are indexed in
    the order of ``player_ids``. Positions are in metres, pitch centre at (0, 0), in
    SkillCorner's coordinates (not flipped for attacking direction: use
    :meth:`attack_sign`).
    """

    match_id: int
    meta: dict
    pos: np.ndarray  # (frames, players, 2) float32, NaN when not tracked
    ball: np.ndarray  # (frames, 2) float32
    period: np.ndarray  # (frames,) int8, 0 = not in play
    possession: np.ndarray  # (frames,) int8: 1 home, 2 away, 0 none (raw tracking flag)
    player_ids: np.ndarray
    team_ids: np.ndarray
    roles: np.ndarray  # e.g. "LCB"
    position_groups: np.ndarray  # e.g. "Central Defender"
    home_team_id: int
    away_team_id: int
    pitch_length: float
    pitch_width: float
    home_team_side: list  # per period: "left_to_right" / "right_to_left"
    events: pd.DataFrame | None = None
    phases: pd.DataFrame | None = None
    _index: dict = field(default_factory=dict, repr=False)

    @property
    def n_frames(self) -> int:
        return len(self.period)

    def player_index(self, player_id: int) -> int:
        if not self._index:
            self._index.update({int(p): i for i, p in enumerate(self.player_ids)})
        return self._index[int(player_id)]

    def team_of(self, player_id: int) -> int:
        return int(self.team_ids[self.player_index(player_id)])

    def attack_sign(self, team_id: int, period: int) -> int:
        """+1 if ``team_id`` attacks towards +x in ``period``, else -1."""
        home_side = self.home_team_side[int(period) - 1]
        home_sign = 1 if home_side == "left_to_right" else -1
        return home_sign if int(team_id) == self.home_team_id else -home_sign

    def players_of(self, team_id: int) -> np.ndarray:
        """Indices (into ``player_ids``) of a team's players."""
        return np.flatnonzero(self.team_ids == int(team_id))


def _parse_tracking(lines, pid_index: dict, n_players: int):
    period, poss, ball, frames, rows = {}, {}, {}, [], []
    for raw in lines:
        if not raw:
            continue
        r = _loads(raw)
        f = r["frame"]
        frames.append(f)
        period[f] = r["period"] or 0
        g = (r.get("possession") or {}).get("group")
        poss[f] = POSSESSION_CODES.get(g, 0)
        b = r.get("ball_data")
        if b and b.get("x") is not None:
            ball[f] = (b["x"], b["y"])
        for p in r["player_data"]:
            i = pid_index.get(p["player_id"])
            if i is not None and p["x"] is not None:
                rows.append((f, i, p["x"], p["y"]))
    F = max(frames) + 1
    pos = np.full((F, n_players, 2), np.nan, np.float32)
    if rows:
        a = np.asarray(rows, dtype=np.float64)
        pos[a[:, 0].astype(int), a[:, 1].astype(int)] = a[:, 2:4]
    ball_a = np.full((F, 2), np.nan, np.float32)
    for f, xy in ball.items():
        ball_a[f] = xy
    per = np.zeros(F, np.int8)
    pss = np.zeros(F, np.int8)
    for f in period:
        per[f] = period[f]
        pss[f] = poss[f]
    return pos, ball_a, per, pss


@lru_cache(maxsize=4)
def load_match(
    match_id: int, with_events: bool = True, with_phases: bool = True, commit: str = DATA_COMMIT
) -> Match:
    """Stream one match (tracking, metadata, events, phases) into memory.

    The four most recent matches are kept in memory, so repeated calls are instant.
    """
    meta = load_meta(match_id, commit)
    pids = [p["id"] for p in meta["players"]]
    pid_index = {p: i for i, p in enumerate(pids)}
    url = f"{_LFS.format(commit=commit)}/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl"
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        pos, ball, per, poss = _parse_tracking(r.iter_lines(), pid_index, len(pids))
    return Match(
        match_id=int(match_id),
        meta=meta,
        pos=pos,
        ball=ball,
        period=per,
        possession=poss,
        player_ids=np.array(pids),
        team_ids=np.array([p["team_id"] for p in meta["players"]]),
        roles=np.array([p["player_role"]["acronym"] for p in meta["players"]]),
        position_groups=np.array([p["player_role"]["position_group"] for p in meta["players"]]),
        home_team_id=int(meta["home_team"]["id"]),
        away_team_id=int(meta["away_team"]["id"]),
        pitch_length=float(meta["pitch_length"]),
        pitch_width=float(meta["pitch_width"]),
        home_team_side=list(meta["home_team_side"]),
        events=load_events(match_id, commit) if with_events else None,
        phases=load_phases(match_id, commit) if with_phases else None,
    )
