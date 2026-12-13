"""Statistical contracts for one selected hypothesis on independent entities."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from causal_emergence_discovery import StudySpec, TheoryConfig, run_theory
from examples.generate_theory_panel import build_panel, build_spec

RESPONSE = TheoryConfig(intervention="assigned", randomized=True)


@pytest.fixture
def trial():
    df = build_panel().drop(columns=[f"noise_{i}" for i in range(1, 9)])
    return df, StudySpec.from_dict(build_spec())


def test_crossover_matches_direct_heldout_comparison(trial):
    df, spec = trial
    result = run_theory(df, spec, RESPONSE)
    assert result["status"] == "supported"
    assert result["locked_rule"]["expression"]["label"] == "demand - capacity"
    assert result["locked_rule"]["threshold"] == 0
    assert result["emergence_evidence_status"] == "not_assessed"
    assert result["search"]["numeric_columns"] == ["score", "demand", "capacity"]
    test = result["validation"]["outer"]["test_indices"]
    before = df[df.time == 0].set_index("entity").loc[test].copy()
    before["change"] = df[df.time == 1].set_index("entity").score - before.score
    g = before.demand > before.capacity
    for name, part in [
        ("pooled", before),
        ("rule_true", before[g]),
        ("rule_false", before[~g]),
    ]:
        means = part.groupby("assigned").change.mean()
        assert result["holdout"][name]["estimate"] == pytest.approx(means[1] - means[0])
    assert result["holdout"]["difference"]["approximate_95"][0] > 3
    assert "opposite signs" in result["narrative"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("case", ["constant", "null"])
def test_control_does_not_claim_subgroups(case):
    report = run_theory(
        build_panel(case), StudySpec.from_dict(build_spec(case)), RESPONSE
    )
    assert report["status"] in ("not_supported", "no_rule")
    assert "opposite signs" not in report["narrative"]


@pytest.mark.parametrize("change", ["reverse", "missing_y", "missing_arm", "collapsed"])
def test_holdout_mutation_never_selects_another_rule(trial, change):
    df, spec = trial
    original = run_theory(df, spec, RESPONSE)
    held = df.entity.isin(original["validation"]["outer"]["test_indices"])
    baseline = held & (df.time == 0)
    if change == "reverse":
        after = held & (df.time == 1)
        df.loc[after, "score"] = (
            2 * df.loc[baseline, "score"].to_numpy() - df.loc[after, "score"]
        )
    elif change == "missing_y":
        df.loc[held & (df.time == 1), "score"] = np.nan
    elif change == "missing_arm":
        df.loc[baseline, "assigned"] = 0
    else:
        df.loc[baseline, ["capacity", "demand"]] = 0
    changed = run_theory(df, spec, RESPONSE)
    for field in ("locked_rule", "search", "validation"):
        assert changed[field] == original[field]
    assert changed["status"] == (
        "not_supported" if change == "reverse" else "not_evaluable"
    )
    json.dumps(changed, allow_nan=False)


def test_observational_and_margin(trial):
    df, spec = trial
    result = run_theory(df, spec, replace(RESPONSE, randomized=False, min_contrast=5))
    assert result["status"] == "not_supported"
    assert "No causal effect is identified" in result["narrative"]
    assert result["design"] == "observational"


def test_predictive_product_and_frozen_imputation(trial):
    df, spec = trial
    after = df.time == 1
    df.loc[after, "score"] = np.sign(
        df.loc[after, "demand"] * df.loc[after, "capacity"]
    )
    report = run_theory(df, spec)
    assert report["design"] == "prediction"
    assert report["locked_rule"]["expression"]["op"] == "product"
    assert report["status"] == "supported"
    assert report["holdout"]["difference"]["estimate"] == pytest.approx(2.0)
    test = report["validation"]["outer"]["test_indices"]
    df.loc[(df.time == 0) & df.entity.isin(test[:20]), "demand"] = np.nan
    later = run_theory(df, spec)
    assert later["locked_rule"] == report["locked_rule"]
    assert later["holdout"]["imputed_counts"]["demand"] == 20


def test_ignores_later_transitions_and_respects_lag(trial):
    df, spec = trial
    extra = df[df.time == 1].assign(time=2, score=0)
    panel = pd.concat([extra, df], ignore_index=True)
    assert run_theory(panel, spec, RESPONSE) == run_theory(df, spec, RESPONSE)
    assert run_theory(panel, spec, TheoryConfig(lag=2))["status"] == "no_rule"


def test_rejection_budget_and_exclusions(trial):
    df, spec = trial
    df["leak"] = df["assigned"]
    df["other"] = np.nan
    spec = replace(
        spec,
        exclude=("leak",),
        columns={
            **spec.columns,
            "other": replace(spec.columns["capacity"], name="other"),
        },
    )
    report = run_theory(df, spec, replace(RESPONSE, max_expressions=4))
    assert report["search"]["truncated"]
    assert report["search"]["rejected_splits"] >= 2
    assert report["search"]["numeric_columns"] == [
        "score",
        "demand",
        "capacity",
        "other",
    ]
    with pytest.raises(ValueError, match="max_expressions"):
        run_theory(df, spec, replace(RESPONSE, max_expressions=1))


def test_ambiguous_data_rejected(trial):
    df, spec = trial
    with pytest.raises(ValueError, match="Duplicate"):
        run_theory(pd.concat([df, df.head(1)]), spec, RESPONSE)
    with pytest.raises(ValueError, match="0/1"):
        run_theory(df.assign(assigned=3), spec, RESPONSE)
    with pytest.raises(ValueError, match="adjustment"):
        run_theory(
            df,
            StudySpec.from_dict(
                {
                    **build_spec(),
                    "adjustment": {"columns": ["capacity"], "rationale": "pre"},
                }
            ),
            RESPONSE,
        )
    with pytest.raises(ValueError, match="intervention"):
        run_theory(df, spec, replace(RESPONSE, intervention="score"))
