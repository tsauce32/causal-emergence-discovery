import json

import numpy as np
import pytest

from benchmarks.hard_panel.falsify_check import controls, synthetic
from causal_emergence_discovery import falsify_graph


def test_site_controls_and_equivalent_shock():
    pair, shock = controls(127000)
    sites = {r["environment"]["site"]: r for r in pair["environments"]}
    assert pair["survivors_across_assessed_sites"] == []
    assert "forward" in sites["stable"]["surviving_forecasts"]
    assert "forward" not in sites["absent"]["surviving_forecasts"]
    assert sites["opposite"]["directions"][0]["status"] == "contradicted"
    assert sites["opposite"]["surviving_forecasts"] == []
    assert len(sites["opposite"]["failed_calibration"]) == 4
    assert shock["delayed_common_cause"]["status"] == "observationally_unresolved"
    assert shock["environments"][0]["directions"][0]["status"] == "replicated"
    assert len(shock["environments"][0]["comparisons"]) == 6


def test_external_site_cannot_change_frozen_models():
    train, spec = synthetic(41, "stable", 0)
    first, _ = synthetic(43, "stable", 3000)
    second, _ = synthetic(44, "opposite", 3000)
    a, b = [falsify_graph(train, spec, validation=d) for d in (first, second)]
    for field in ("groups", "edges", "models", "graph"):
        assert a[field] == b[field]
    pa, pb = [fit["falsification"]["pairs"][0] for fit in (a, b)]
    assert pa["forecast_weights"] == pb["forecast_weights"]
    assert pa["environments"] != pb["environments"]
    assert a["falsification"]["family_tests"] == 11
    json.dumps(a, allow_nan=False)


def test_entity_split_is_reproducible_and_ignores_nonmeasurements():
    panel, spec = synthetic(31, "stable", 0)
    a = falsify_graph(panel, spec)
    b = falsify_graph(panel.assign(score=np.nan).sample(frac=1, random_state=44), spec)
    assert a == b
    assert a["baseline_entities"] == 1500
    assert a["falsification"]["validation_entities"] == 500


def test_external_grid_and_small_cohort():
    train, spec = synthetic(41, "stable", 0)
    small, _ = synthetic(44, "stable", 3000, 20)
    with pytest.raises(ValueError, match="wave grid"):
        falsify_graph(train, spec, validation=small.assign(time=small.time + 1))
    result = falsify_graph(train, spec, validation=small)
    assert result["falsification"]["status"] == "insufficient_validation"
    assert (
        result["falsification"]["pairs"][0]["environments"][0]["status"]
        == "insufficient_entities"
    )


def test_no_arrow_does_not_become_confirmation():
    train, spec = synthetic(41, "stable", 0)
    train[spec.role_columns("measurement")] = 0.0
    result = falsify_graph(train, spec)
    assert result["falsification"]["status"] == "no_candidates"
    assert result["falsification"]["pairs"] == []
