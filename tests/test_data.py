"""Data loading checks. Run with: pytest -m network"""

import numpy as np
import pytest

from firstrule.data import DATA_COMMIT, list_matches, load_match

MATCH = 1925299  # Brisbane Roar v Perth Glory, one of the two matches with pose data


@pytest.mark.network
def test_twenty_matches_listed():
    ms = list_matches()
    assert len(ms) == 20
    assert MATCH in set(ms.match_id)


@pytest.mark.network
def test_match_loads_into_memory():
    m = load_match(MATCH)
    assert m.pos.ndim == 3 and m.pos.shape[2] == 2
    assert m.pos.shape[0] == m.ball.shape[0] == m.period.shape[0] == m.possession.shape[0]
    assert m.pos.shape[1] == len(m.player_ids) == len(m.team_ids) == len(m.roles)
    assert set(np.unique(m.period)) <= {0, 1, 2, 3, 4, 5}
    assert set(np.unique(m.team_ids)) == {m.home_team_id, m.away_team_id}
    assert m.events is not None and len(m.events) > 1000
    assert m.pitch_length > 90 and m.pitch_width > 55


@pytest.mark.network
def test_attack_direction_flips_between_halves_and_teams():
    m = load_match(MATCH)
    h, a = m.home_team_id, m.away_team_id
    assert m.attack_sign(h, 1) == -m.attack_sign(a, 1)
    assert m.attack_sign(h, 1) == -m.attack_sign(h, 2)


def test_data_is_pinned_to_a_commit():
    assert len(DATA_COMMIT) == 40
