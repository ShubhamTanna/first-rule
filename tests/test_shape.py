"""Settled defence (Shape Gap). Network tests stream one match from SkillCorner's GitHub."""
import numpy as np
import pytest

from firstrule import shape


def test_moves():
    assert shape.OFF.shape == (16, 2)
    assert sorted(set(np.round(np.linalg.norm(shape.OFF, axis=1), 2))) == [1.75, 3.5]


def test_model_loads():
    M = shape.load_model()
    assert set(["comp", "hi", "sel", "cxm", "xt"]) <= set(M) and len(M["trained_on"]) == 20


@pytest.mark.network
def test_moment():
    from firstrule import load_match, settled_moments, analyse_moment
    M = load_match(1925299)
    assert len(settled_moments(M)) == 477
    r = analyse_moment(M, "37:00")
    assert r["defending"] == "Perth Glory" and r["mover"]["number"] == 12
    assert r["danger_cut_pct"] == pytest.approx(43.7, abs=0.1) and r["shape_gap_pct"] == pytest.approx(35.6, abs=0.1)


@pytest.mark.network
def test_moment_list():
    from firstrule import load_match, list_moments
    L = list_moments(load_match(1925299))
    assert L.kind.value_counts().to_dict() == {"settled": 477, "turnover": 137}
    b = list_moments(load_match(1925299), team="Brisbane FC", kind="turnover")
    assert set(b.defending) == {"Brisbane FC"} and len(b) > 0
