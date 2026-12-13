"""Holdout transition checks using frozen baseline definitions at follow-up."""

from __future__ import annotations

from itertools import product
from math import sqrt

import numpy as np
import pandas as pd

from .joint_search import indicator
from .rivals import Z
from .schema import numeric_values


def _probability(values):
    # Wilson bounds stay non-degenerate even when every sampled event is identical.
    n = len(values)
    p = float(np.mean(values))
    scale = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / scale
    radius = Z * sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / scale
    return {
        "n": n,
        "estimate": p,
        "simultaneous_interval": [center - radius, center + radius],
    }


def _difference(rows, axis):
    # Equal standardization over the other baseline states and, where
    # present, assignment. Use simultaneous rectangle bounds conservatively.
    signs = [(1 if key[axis] == "1" else -1) for key in rows]
    count = len(rows) // 2
    estimate = sum(s * r["estimate"] for s, r in zip(signs, rows.values())) / count
    limits = [
        sum(
            s * r["simultaneous_interval"][k if s > 0 else 1 - k]
            for s, r in zip(signs, rows.values())
        )
        / count
        for k in (0, 1)
    ]
    return {
        "estimate": estimate,
        "simultaneous_interval": limits,
        "status": "supported" if limits[0] > 0 or limits[1] < 0 else "not_supported",
    }


def relationships(df, baseline, spec, recipes, states, arm, minimum, design):
    """Inspect both cross-lags. No claim of causal orientation between measured states."""
    ids = [spec.id_column, spec.time_column]
    index = pd.MultiIndex.from_arrays(
        [baseline[ids[0]], baseline["__lead_time"]], names=ids
    )
    future = df.set_index(ids).reindex(index)
    results = []
    for j, target in enumerate("AB"):
        other = "AB"[1 - j]
        item = {"target": target, "source": other, "kind": "conditional_cross_lag"}
        results.append(item)
        cols = list(recipes[j]["medians"])
        if any(spec.column_spec(c).allowed_as_effect is False for c in cols):
            item.update(
                status="not_evaluable",
                reason="A follow-up variable is excluded as an effect.",
            )
            continue
        if any(numeric_values(future[c])[0].isna().any() for c in cols):
            item.update(status="not_evaluable", reason="Missing follow-up inputs.")
            continue
        try:
            label = indicator(future, recipes[j])
        except ValueError as exc:
            item.update(status="not_evaluable", reason=str(exc))
            continue
        rows = {}
        for state, a in product(range(4), [None] if arm is None else [0, 1]):
            mask = states == state
            if a is not None:
                mask &= arm == a
            if mask.sum() >= minimum:
                key = f"{state:02b}" + ("" if a is None else str(a))
                rows[key] = _probability(label[mask])
        if len(rows) != (4 if arm is None else 8):
            item.update(
                status="not_evaluable", reason="Insufficient transition support."
            )
            continue
        item.update(_difference(rows, 1 - j), probabilities=rows)
        if arm is not None:
            item["assignment"] = {
                **_difference(rows, 2),
                "kind": "assignment_effect"
                if design == "randomized"
                else "arm_association",
            }
    return results
