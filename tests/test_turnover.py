"""The turnover engine. Network tests stream one match from SkillCorner's GitHub."""
import pytest

from firstrule.turnover import reach_time, third_of, values
import numpy as np


def test_reach_time():
    t = reach_time(np.array([[0.0, 0.0]]), np.zeros((1, 2)), np.array([[7.0, 0.0]]))
    assert t.shape == (1, 1) and abs(t[0, 0] - (0.3 + 1.0)) < 1e-9


def test_thirds():
    assert third_of(30) == "deep" and third_of(0) == "mid" and third_of(-30) == "high"


def test_values_targets():
    V = values()
    assert V["n_turnovers"] == 2696 and V["n_matches"] == 20
    # rules only from values significant in a match-clustered test (2026-12-17)
    assert V["min_pressers"] == {"high": 0, "mid": 2, "deep": 0}
    assert V["max_pressers"] == {"high": None, "mid": None, "deep": None}
    assert V["get_back"] == {"high": True, "mid": False, "deep": True}
    ev = V["evidence"]
    assert ev["mid"]["presser_2"]["won_back"]["pts"] == pytest.approx(10.6, abs=0.05)
    assert ev["mid"]["presser_2"]["won_back"]["p"] < 0.001
    assert ev["deep"]["protector"]["box_entry"]["p"] < 0.05
    assert V["held_out_size"]["regain5"]["slope"] == pytest.approx(0.35, abs=0.01)


@pytest.mark.network
def test_one_match_matches_exploration():
    from firstrule import load_match, turnover_table, analyse_turnover
    M = load_match(1925299)
    T = turnover_table(M)
    assert len(T) == 141
    # job counts and outcomes pinned from the exploration run (Brisbane FC v Perth Glory)
    assert (T.press.sum(), T.prot.sum(), T.out.sum(), T.regain5.sum(), int(T.box10.sum())) == (235, 976, 199, 35, 12)
    r = analyse_turnover(M, "35:53")
    assert r["jobs"] == {"press": 3, "protect": 2, "out": 5}
    assert r["ideal_jobs"] == r["jobs"]  # middle third, already 2+ pressers; getting back not proven there
