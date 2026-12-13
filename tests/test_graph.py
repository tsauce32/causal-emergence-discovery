import json

import numpy as np
import pytest

from benchmarks.hard_panel.generate import FEATURES, simulate, study
from benchmarks.hard_panel.graph_check import trial
from causal_emergence_discovery import StudySpec, discover_graph
from causal_emergence_discovery.graph import _moments


def test_recover_graph_ignores_roles_and_row_order():
    data, _, _ = simulate(seed=771)
    panel = data.loc[data.site != 3]
    spec = StudySpec.from_dict(study())
    fit = discover_graph(panel, spec)
    reduced = panel[["entity", "site", "time", *FEATURES]].sample(
        frac=1, random_state=7
    )
    assert discover_graph(reduced, spec) == fit
    assert fit["graph"]["status"] == "assessed"
    assert len(fit["graph"]["contrasts"]) == 20
    assert len(fit["edges"]) == 5
    json.dumps(fit, allow_nan=False)
    for c in fit["graph"]["contrasts"]:
        lo, hi = c["interval"]
        assert lo < c["coefficient"] < hi
        assert c["selected"] == (lo > 0 or hi < 0)


def test_shared_cause_control():
    row = trial(0, "disconnected", 1000)
    assert row["graph"]["predicted"] == 0
    assert row["pooled"]["predicted"] > 0


def test_bad_panels():
    data, _, _ = simulate(12, 50)
    spec = StudySpec.from_dict(study())
    with pytest.raises(ValueError, match="every wave"):
        discover_graph(data.iloc[1:], spec)
    with pytest.raises(ValueError, match="constant"):
        discover_graph(data.assign(site=data.time), spec)
    with pytest.raises(ValueError, match="regular spacing"):
        discover_graph(data[data.time < 3], spec)


def test_no_groups_is_not_negative_evidence():
    data, _, _ = simulate(4, 50)
    data[FEATURES] = 0.0
    fit = discover_graph(data, StudySpec.from_dict(study()))
    assert fit["graph"]["status"] == "insufficient_groups"
    assert not fit["edges_assessed"]


def test_degenerate_moments():
    x = np.zeros((100, 4, 2))
    with pytest.raises(np.linalg.LinAlgError):
        _moments(x, x)


def test_incomplete_graph_cannot_receive_perfect_null_score():
    from benchmarks.hard_panel.score import score_structure

    empty = {"groups": {}, "edges": []}
    for status in ("weak_instruments", "partial", "insufficient_groups"):
        assert (
            score_structure(empty, {**empty, "graph": {"status": status}})["edges"]
            is None
        )


def test_low_relevance_abstains():
    df, _, _ = simulate(102000, 250)
    fit = discover_graph(df[df.site != 3], StudySpec.from_dict(study()))
    assert fit["graph"]["status"] == "weak_instruments"
    assert not fit["edges_assessed"]
