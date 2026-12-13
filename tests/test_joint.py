"""End-to-end tests of the locked search, competing accounts and temporal checks."""

import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from causal_emergence_discovery import StudySpec, TheoryConfig, run_joint
from causal_emergence_discovery.joint_search import _cells
from causal_emergence_discovery.theory import _Sample
from examples.generate_joint_panel import build_panel, build_spec

TRIAL = TheoryConfig(intervention="assigned", randomized=True)
SPEC = StudySpec.from_dict(build_spec())


@pytest.mark.parametrize("has_arm", [True, False])
def test_vectorized_vs_independent_cell_calculation(has_arm):
    rng = np.random.default_rng(18)
    m = rng.integers(0, 2, (500, 5)).astype(float)
    m[:, 4] = m[:, 0]
    pairs = np.asarray(list(combinations(range(5), 2)))
    y = rng.normal(size=len(m))
    arm = rng.integers(0, 2, len(m)) if has_arm else None
    fitted, n, ok = _cells(_Sample(y, arm), m, pairs, 10)
    for row, (a, b) in enumerate(pairs):
        assert bool(ok[row]) == ((a, b) != (0, 4))
        for state in range(4):
            mask = 2 * m[:, a] + m[:, b] == state
            assert n[row, state] == mask.sum()
            if ok[row]:
                expected = (
                    (y[mask & (arm == 1)].mean() - y[mask & (arm == 0)].mean())
                    if has_arm
                    else y[mask].mean()
                )
                assert fitted[row, state] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("case", "preference", "status"),
    [
        ("interaction", "full", "supported"),
        ("additive", "additive", "supported"),
        ("xor", "interaction_only", "supported"),
        ("null", "pooled", "not_supported"),
        ("single", "B_only", "not_supported"),
    ],
)
def test_five_known_systems(case, preference, status):
    r = run_joint(build_panel(case), SPEC, TRIAL)
    json.dumps(r, allow_nan=False)
    assert r["status"] == status
    assert r["theories"]["preferred"] == preference
    assert r["search"]["eligible_pairs"] == 940
    assert r["holdout"]["rival_checks"]["full"]["structure"] == "unrestricted"
    if status == "supported":
        assert {item["expression"]["label"] for item in r["locked_rules"]} == {
            "demand - capacity",
            "support",
        }
        assert r["holdout"]["rival_checks"]["pooled"]["structure"] == "contradicted"
    if case == "xor":
        assert r["holdout"]["support_routes"] == {
            "both_main_contrasts": False,
            "interaction": True,
        }
    if case == "additive":
        assert r["holdout"]["rival_checks"]["additive"]["structure"] == "not_rejected"
    if case == "interaction":
        assert r["holdout"]["rival_checks"]["additive"]["contradicted_terms"] == [
            "interaction"
        ]


def test_heldout_cells_and_lagged_link_by_hand():
    panel = build_panel()
    r = run_joint(panel, SPEC, TRIAL)
    ids = r["validation"]["outer"]["test_indices"]
    df = panel[panel.time == 0].set_index("entity").loc[ids].copy()
    later = panel[panel.time == 1].set_index("entity").loc[ids]
    df["delta"] = later.score - df.score
    df["future_support"] = (later.support > 0).astype(float)
    grouped = df.groupby([df.support > 0, df.demand > df.capacity, "assigned"])
    means = grouped.delta.mean()
    for a in (0, 1):
        for b in (0, 1):
            key = (bool(a), bool(b))
            expected = means[(*key, 1)] - means[(*key, 0)]
            assert r["holdout"]["cells"][f"{a}{b}"]["estimate"] == pytest.approx(
                expected
            )
    forward, back = r["relationships"]
    probs = grouped.future_support.mean()
    assert forward["estimate"] == pytest.approx(
        probs.xs(True, level=1).mean() - probs.xs(False, level=1).mean()
    )
    assert (forward["source"], forward["target"], forward["status"]) == (
        "B",
        "A",
        "supported",
    )
    assert back["status"] == "not_supported"
    assert forward["assignment"]["kind"] == "assignment_effect"
    assert forward["assignment"]["status"] == "not_supported"
    assert r == run_joint(panel.sample(frac=1, random_state=3), SPEC, TRIAL)


@pytest.mark.parametrize("change", ["reverse", "collapse", "missing", "remove_link"])
def test_reserved_data_cannot_change_recipes_or_predictions(change):
    panel = build_panel()
    before = run_joint(panel, SPEC, TRIAL)
    held = panel.entity.isin(before["validation"]["outer"]["test_indices"])
    follow = held & (panel.time == 1)
    base = held & (panel.time == 0)
    if change == "reverse":
        panel.loc[follow, "score"] = (
            2 * panel.loc[base, "score"].to_numpy() - panel.loc[follow, "score"]
        )
    elif change == "collapse":
        panel.loc[base, "support"] = 0
    elif change == "missing":
        panel.loc[follow, "score"] = np.nan
    else:
        panel.loc[follow, "support"] = np.nan
    after = run_joint(panel, SPEC, TRIAL)
    for key in ["search", "locked_rules", "theories", "validation"]:
        assert before[key] == after[key]
    if change == "reverse":
        assert after["status"] == "not_supported"
        assert after["holdout"]["rival_checks"]["full"]["forecast_misses"]
    elif change == "remove_link":
        assert after["relationships"][0]["status"] == "not_evaluable"
        assert after["holdout"] == before["holdout"]
    else:
        assert after["status"] == "not_evaluable"
        assert after["relationships"] == []


def test_intervention_affects_future_state_but_observational_wording_is_distinct():
    panel = build_panel()
    panel.loc[panel.time == 1, "support"] = (
        2 * panel.loc[panel.time == 1, "assigned"] - 1
    )
    for randomized in [True, False]:
        r = run_joint(panel, SPEC, replace(TRIAL, randomized=randomized))
        link = r["relationships"][0]
        assert link["assignment"]["kind"] == (
            "assignment_effect" if randomized else "arm_association"
        )
        assert link["assignment"]["estimate"] == pytest.approx(1.0)
        assert link["assignment"]["status"] == "supported"
        assert link["status"] == "not_supported"


def test_lag_two_and_prediction():
    panel = build_panel()
    baseline = panel[panel.time == 0]
    future = panel[panel.time == 1].assign(time=2)
    future["score"] = (
        np.sign(baseline.support) * np.sign(baseline.demand - baseline.capacity)
    ).to_numpy()
    panel = pd.concat([panel, future], ignore_index=True)
    r = run_joint(panel, SPEC, TheoryConfig(lag=2))
    assert r["design"] == "prediction"
    assert r["status"] == "supported"
    assert r["theories"]["preferred"] == "interaction_only"
    assert r["relationships"][0]["status"] == "supported"
    assert "assignment" not in r["relationships"][0]


def test_budget_and_no_fallback():
    panel = build_panel()
    result = run_joint(panel, SPEC, TRIAL, width=12)
    assert result["search"]["truncated"]
    assert result == run_joint(panel, SPEC, TRIAL, width=12)
    with pytest.raises(ValueError, match="width"):
        run_joint(panel, SPEC, TRIAL, width=1)
    r = run_joint(panel, SPEC, replace(TRIAL, min_cell=150))
    assert r["status"] == "no_rule"
    assert not r["locked_rules"] and r["holdout"] is None
    r = run_joint(panel, SPEC, replace(TRIAL, min_contrast=10))
    assert r["status"] == "not_supported"


def test_contradiction_is_visible_even_when_development_preferred_a_single_rule():
    r = run_joint(build_panel("single", seed=24005), SPEC, TRIAL)
    assert r["holdout"]["preferred_structure"] == "contradicted"
    assert "contradicts that prediction" in r["narrative"]
