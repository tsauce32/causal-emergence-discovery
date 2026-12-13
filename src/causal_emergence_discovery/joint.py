"""Discover a pair of binary macrovariables and test competing explanations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .joint_search import indicator, joint_search
from .relationships import relationships
from .rivals import FAMILY_SIZE, STATES, Z, check_models, lock_models
from .schema import numeric_values
from .spec import StudySpec
from .theory import TheoryConfig, _prepare, _sample


def _cells(frame, sample, locked, minimum):
    a, b = (indicator(frame, recipe) for recipe in locked)
    states = 2 * a.astype(int) + b.astype(int)
    cells = {key: sample.estimate(states == i, minimum) for i, key in enumerate(STATES)}
    return states, cells


def _analyze(df, spec, config, width):
    dev, holdout, names, outcome, target, splits, report = _prepare(df, spec, config)
    sample = _sample(dev, outcome, target, config.intervention)
    audit, locked, forecasts = joint_search(dev, names, sample, splits, config, width)
    report.update(
        schema_version="joint-1",
        search=audit,
        locked_rules=locked,
        theories=None,
        relationships=[],
        holdout=None,
        status="no_rule",
        simultaneous_tests={
            "family_size": FAMILY_SIZE,
            "critical_value": Z,
            "method": "Bonferroni",
            "approximate_coverage": 0.95,
        },
    )
    if not locked:
        report["reason"] = (
            "No disjoint pair had sufficient development support."
            if not audit["eligible_pairs"]
            else "No pair improved on the pooled model."
        )
        return report
    _, development = _cells(dev, sample, locked, config.min_cell)
    if None in development.values():
        report["reason"] = (
            "The selected pair lost cell support during the development refit."
        )
        return report
    models = lock_models(forecasts, development)
    report["theories"] = models

    # No search, threshold changes, model switches or replacement entities past this line.
    try:
        test = _sample(holdout, outcome, target, config.intervention)
        states, cells = _cells(holdout, test, locked, config.min_cell)
    except ValueError as exc:
        report.update(status="not_evaluable", reason=str(exc))
        return report
    imputed = {
        c: int(numeric_values(holdout[c])[0].isna().sum())
        for rule in locked
        for c in rule["medians"]
    }
    evaluation = {
        "cells": cells,
        "imputed_counts": imputed,
        "pooled": test.estimate(np.ones(len(holdout), bool), config.min_cell),
    }
    report["holdout"] = evaluation
    if None in cells.values():
        report.update(
            status="not_evaluable",
            reason="Insufficient held-out support for at least one joint cell.",
        )
        return report
    for cell in cells.values():
        half = Z * cell["standard_error"]
        cell["simultaneous_interval"] = [
            cell["estimate"] - half,
            cell["estimate"] + half,
        ]
    evaluation.update(check_models(models, cells, config.min_contrast))
    report["status"] = evaluation["status"]
    report["relationships"] = relationships(
        df, holdout, spec, locked, states, test.arm, config.min_cell, report["design"]
    )
    return report


def run_joint(
    df: pd.DataFrame,
    spec: StudySpec,
    config: TheoryConfig | None = None,
    *,
    width: int = 80,
) -> dict:
    """Search two-rule partitions, lock rivals and report independent holdout checks."""
    if type(width) is not int or not 2 <= width <= 256:
        raise ValueError("Joint search width must be an integer between 2 and 256.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            report = _analyze(df, spec, config or TheoryConfig(), width)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Numeric overflow. Rescale inputs.") from exc
    report["narrative"] = render_joint(report)
    json.dumps(report, allow_nan=False)
    return report


def _label(recipe):
    expr = recipe["expression"]
    if expr["op"] == "difference" and recipe["threshold"] == 0:
        return f"{expr['left']} > {expr['right']}"
    return f"{expr['label']} > {recipe['threshold']:.6g}"


def render_joint(report):
    """Render the same contrasts, design and competing predictions stored in JSON."""
    design = report["design"]
    config, cohort = report["config"], report["cohort"]
    title = {
        "supported": "Joint pattern supported",
        "not_supported": "Holdout did not establish a joint pattern",
        "not_evaluable": "Holdout inconclusive",
        "no_rule": "No eligible joint hypothesis",
    }[report["status"]]
    lines = [
        f"{title} · {config['outcome']} · {design}",
        f"Baseline to observation {config['lag'] + 1}. Used {cohort['development_entities']} entities for discovery and reserved {cohort['holdout_entities']} for testing.",
    ]
    if cohort["input_entities"] > cohort["eligible_entities"]:
        lines.append(
            f"{cohort['input_entities'] - cohort['eligible_entities']} entities lacked the requested follow-up visit."
        )
    if report["search"]["truncated"]:
        lines.append("The search budget covered only a subset of candidate rules.")
    for key, recipe in zip("AB", report["locked_rules"]):
        lines.append(f"{key} means {_label(recipe)}.")
    if "reason" in report:
        return "\n".join([*lines, report["reason"]])
    held = report["holdout"]
    preferred = report["theories"]["preferred"]
    estimand = (
        "mean follow-up"
        if design == "prediction"
        else f"difference in mean change ({config['intervention']}=1 minus 0)"
    )
    labels = {
        "pooled": "a common response",
        "A_only": "A alone",
        "B_only": "B alone",
        "additive": "separate additive contributions",
        "interaction_only": "a pure interaction",
        "full": "four distinct cell estimates",
    }
    lines.append(
        f"Development favored {labels[preferred]}. The overall held-out {estimand} was {held['pooled']['estimate']:+.3g}."
    )
    means = [f"{held['cells'][key]['estimate']:+.3g}" for key in STATES]
    lines.append(
        f"Neither condition {means[0]}, A alone {means[2]}, B alone {means[1]}, both {means[3]}."
    )
    inter = held["contrasts"]["interaction"]
    low, high = inter["simultaneous_interval"]
    lines.append(
        f"The interaction contrast was {inter['estimate']:+.3g} (simultaneous interval {low:+.3g} to {high:+.3g})."
    )
    if inter["excludes_zero"]:
        cells = held["cells"]
        gap_without = cells["10"]["estimate"] - cells["00"]["estimate"]
        gap_with = cells["11"]["estimate"] - cells["01"]["estimate"]
        lines.append(
            f"The gap for A changed from {gap_without:+.3g} without B to {gap_with:+.3g} with B. This contradicts a purely additive explanation."
        )
    else:
        lines.append("The data leave an additive explanation open.")
    if report["status"] == "supported":
        if not held["support_routes"]["interaction"]:
            directions = [
                "higher" if held["contrasts"][k]["estimate"] > 0 else "lower"
                for k in "AB"
            ]
            lines.append(
                f"In a new cohort, test whether the response is {directions[0]} with A and {directions[1]} with B, averaging over the other condition."
            )
        else:
            direction = "larger" if inter["estimate"] > 0 else "smaller"
            lines.append(
                f"In a new cohort, test whether the gap for A is again {direction} when B holds."
            )
    if held["preferred_structure"] == "contradicted":
        conflicts = ", ".join(held["rival_checks"][preferred]["contradicted_terms"])
        lines.append(
            f"The preferred explanation predicted zero for {conflicts}. The holdout contradicts that prediction."
        )
    if held["preferred_structure"] == "unrestricted":
        lines.append(
            "The four-cell model can fit any pattern. Only its numeric forecasts can fail here."
        )
    misses = held["rival_checks"][preferred]["forecast_misses"]
    if misses:
        lines.append(
            f"The preferred model missed {len(misses)} of four held-out cell intervals."
        )
    for link in report["relationships"]:
        if link["status"] == "supported":
            lines.append(
                f"After standardizing over baseline {link['target']} and any assignment groups, baseline {link['source']} predicted a {100 * link['estimate']:+.1f} percentage point difference in the probability of {link['target']} at follow-up."
            )
        elif link["status"] == "not_evaluable":
            lines.append(
                f"Could not evaluate follow-up {link['target']}. {link['reason']}"
            )
        assignment = link.get("assignment", {})
        if assignment.get("status") == "supported":
            lines.append(
                f"Arm 1 versus 0 differed by {assignment['estimate'] * 100:+.1f} percentage points in follow-up {link['target']} probability after standardizing over baseline states."
            )
    if any(held["imputed_counts"].values()):
        lines.append("Missing baseline inputs used development medians.")
    if design == "randomized":
        lines.append(
            "Only assignment was declared randomized. Effect interpretation assumes independent assignment, pre-treatment inputs and unbiased follow-up."
        )
    else:
        lines.append(
            "These observational associations can reflect selection or shared causes."
        )
    lines.append(
        "Temporal prediction alone cannot identify a causal pathway between the two conditions."
    )
    return "\n".join(lines)
