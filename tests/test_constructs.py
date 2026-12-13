import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.hard_panel.recover import evaluate
from causal_emergence_discovery import StudySpec, discover_constructs, score_constructs


def fixture(n_groups):
    rng = np.random.default_rng(38)
    n = 800
    frame = pd.DataFrame({"person": range(n), "wave": 0, "site": np.arange(n) % 2})
    truth = []
    for i in range(n_groups):
        factor = rng.normal(size=n)
        names = [f"item-{rng.integers(10**10)}" for _ in range(4 + i)]
        truth.append(frozenset(names))
        for j, k in enumerate(names):
            frame[k] = (-1) ** j * factor + rng.normal(scale=0.35, size=n)
    for i in range(8):
        frame[f"spurious{i}"] = 100 * frame.site + rng.normal(size=n)
    frame["constant"] = 0.1
    spec = StudySpec.from_dict(
        {
            "id_column": "person",
            "time_column": "wave",
            "environments": ["site"],
            "columns": {k: "measurement" for k in frame.columns[3:]},
            "outcomes": ["y"],
            "interventions": ["a"],
        }
    )
    return frame, spec, set(truth)


@pytest.mark.parametrize("count", [0, 1, 3, 7])
def test_unknown_count_and_site_confounding(count):
    frame, spec, truth = fixture(count)
    fit = discover_constructs(frame, spec)
    assert {frozenset(g) for g in fit["groups"].values()} == truth
    assert len(fit["unassigned"]) == 9
    assert not fit["edges_assessed"]


def test_frozen_scoring_and_ignored_columns():
    frame, spec, _ = fixture(2)
    fit = discover_constructs(frame, spec)
    later = frame.assign(wave=1, y=2, a=0)
    later.loc[:, list(fit["groups"]["C1"])] = 0.0
    panel = pd.concat([later, frame.assign(y=4, a=1)], ignore_index=True)
    assert discover_constructs(panel[panel.columns[::-1]], spec) == fit
    scores = score_constructs(panel, json.loads(json.dumps(fit)))
    np.testing.assert_allclose(scores.C1.iloc[: len(frame)], scores.C1.iloc[0])
    np.testing.assert_allclose(
        scores.C1.iloc[len(frame) :], score_constructs(frame, fit).C1
    )
    with pytest.raises(ValueError, match="unique"):
        discover_constructs(pd.concat([frame, frame]), spec)
    with pytest.raises(ValueError, match="finite"):
        discover_constructs(frame.assign(constant=np.nan), spec)


def test_blind_recovery_and_negative_control():
    result = evaluate(99014)
    assert result["perfect"] and result["unassigned"] == 80
    assert result["shuffled_groups"] == 0
    assert min(result["target_abs_r"].values()) > 0.85


def test_two_correlated_constructs():
    from benchmarks.hard_panel.separation import separation

    assert separation(0.65, 331) == (True, False)
