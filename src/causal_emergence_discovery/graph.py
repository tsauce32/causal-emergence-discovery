"""Exploratory lagged graph using forward orthogonal deviations."""

from statistics import NormalDist

import numpy as np
import pandas as pd

from .constructs import discover_constructs
from .spec import StudySpec


def _panel(df, spec):
    time, entity = spec.time_column, spec.id_column
    if time not in df or entity not in df:
        raise ValueError("Missing time or entity column.")
    data = df.copy()
    data[time] = pd.to_numeric(data[time], errors="raise")
    waves = np.sort(data[time].unique().astype(float))
    gaps = np.diff(waves)
    if (
        len(waves) < 4
        or not np.isfinite(waves).all()
        or gaps[0] <= 0
        or not np.allclose(gaps, gaps[0], rtol=1e-8, atol=0)
    ):
        raise ValueError("Use at least four numeric waves with regular spacing.")
    if (
        data[[entity, time]].isna().any().any()
        or data.duplicated([entity, time]).any()
        or len(data) != data[entity].nunique() * len(waves)
    ):
        raise ValueError("Each entity needs one row at every wave.")
    env = spec.environment_columns()
    if any(
        e not in data
        or data[e].isna().any()
        or data.groupby(entity, observed=True)[e].nunique().max() > 1
        for e in env
    ):
        raise ValueError("Environments must be complete and constant within entity.")
    return data.sort_values([entity, time]).reset_index(drop=True), len(waves)


def _views(data, spec, fit, waves, *, reference=None):
    # Alternate strong and weak items across two disjoint proxy sets.
    views = []
    for side in (0, 1):
        cols = []
        for name, members in fit["groups"].items():
            weights = np.array(fit["models"][name]["weights"])
            raw = data[members].to_numpy(dtype=float)
            baseline = raw[::waves] if reference is None else reference[members].to_numpy(dtype=float)
            strength = abs(weights) * baseline.std(axis=0)
            take = np.argsort(-strength, kind="stable")[side::2]
            cols.append(raw[:, take] @ weights[take])
        scores = pd.DataFrame(np.column_stack(cols), index=data.index)
        strata = [data[e] for e in [spec.time_column, *spec.environment_columns()]]
        centered = scores - scores.groupby(strata, observed=True).transform("mean")
        arr = centered.to_numpy().reshape(-1, waves, len(cols))
        scale = arr[:, 0].std(axis=0)
        if not np.isfinite(arr).all() or (scale <= 0).any():
            raise ValueError(
                "Graph requires finite indicators and varying proxy scores."
            )
        views.append(arr / scale)
    return views


def _moments(a, b):
    # Subtract future means from both sides of each transition.
    # Within each window project predictors onto the opposite proxy
    # at the current and (when available) prior wave, pooling both swaps.
    instruments, predictors, responses = [], [], []
    for t in range(a.shape[1] - 2):
        end = a.shape[1] - t - 2
        scale = np.sqrt(end / (end + 1))
        z = np.vstack(
            [view[:, max(0, t - 1) : t + 1].reshape(len(a), -1) for view in (a, b)]
        )
        x = scale * np.vstack([v[:, t] - v[:, t + 1 : -1].mean(axis=1) for v in (b, a)])
        y = scale * np.vstack(
            [v[:, t + 1] - v[:, t + 2 :].mean(axis=1) for v in (b, a)]
        )
        # Exclude both proxy rows of the focal entity from its own
        # first stage via the leave-cluster-out projection identity.
        n = len(a)
        pinv = np.linalg.pinv(z)
        fitted = z @ (pinv @ x)
        indices = np.column_stack([np.arange(n), np.arange(n) + n])
        blocks = z[indices] @ pinv.T[indices].transpose(0, 2, 1)
        if np.linalg.eigvalsh(blocks).max() >= 1 - 1e-8:
            return 0.0, None, None
        residual = np.linalg.solve(np.eye(2) - blocks, (x - fitted)[indices])
        fitted = x - np.vstack([residual[:, 0], residual[:, 1]])
        instruments.extend(np.split(fitted, 2))
        predictors.extend(np.split(x, 2))
        responses.extend(np.split(y, 2))
    z, x, y = [
        np.stack(block, axis=1) for block in (instruments, predictors, responses)
    ]
    zx = z.transpose(0, 2, 1) @ x
    zy = z.transpose(0, 2, 1) @ y
    matrix = zx.sum(axis=0)
    # The instrument for one source is orthogonal to all other
    # regressors. Its sample correlation with its own regressor
    # quantifies relevance after accounting for the other sources.
    inv = np.linalg.inv(matrix)
    individual = z @ inv.T
    strength = 1 / np.sqrt((individual**2).sum(axis=(0, 1)) * (x**2).sum(axis=(0, 1)))
    beta = inv @ zy.sum(axis=0)
    influence = inv @ (zy - zx @ beta)
    se = np.sqrt((influence**2).sum(axis=0) * len(a) / (len(a) - 1))
    if not np.isfinite(beta).all() or not np.isfinite(se).all() or (se <= 0).any():
        return strength, None, None
    return strength, beta, se


def discover_graph(df: pd.DataFrame, spec: StudySpec) -> dict:
    """Discover measurement groups and screen all directed one-lag changes."""
    data, waves = _panel(df, spec)
    fit = discover_constructs(data, spec)
    labels = list(fit["groups"])
    p = len(labels)
    graph = {
        "waves": waves,
        "method": "split_proxy_forward_iv",
        "contrasts": [],
        "causal_identification": "assumption_dependent",
        "interval_method": "approximate entity-clustered Bonferroni 95% family, conditional on discovered scores",
        "assumptions": [
            "stable linear one-wave dynamics",
            "independent entities",
            "time-invariant additive entity effects",
            "sequentially exogenous innovations",
            "stable measurement and independent errors across proxy sets",
        ],
        "lag": float(data[spec.time_column].iloc[1])
        - float(data[spec.time_column].iloc[0]),
    }
    fit["graph"] = graph
    if p < 2:
        graph["status"] = "insufficient_groups"
        return fit
    a, b = _views(data, spec, fit, waves)
    try:
        strength, beta, se = _moments(a, b)
    except np.linalg.LinAlgError:
        strength, beta, se = 0.0, None, None
    relevance = np.broadcast_to(strength, (p,))
    graph["source_relevance"] = dict(zip(labels, relevance.tolist()))
    weak = [
        name for name, r in zip(labels, relevance) if beta is None or len(a) * r**2 < 10
    ]
    graph["unassessed_sources"] = weak
    if len(weak) == p:
        graph["status"] = "weak_instruments"
        fit["narrative"] = (
            "The earlier scores did not predict changes reliably enough to assess arrows."
        )
        return fit
    graph["status"] = "partial" if weak else "assessed"
    fit["edges_assessed"] = True
    critical = NormalDist().inv_cdf(1 - 0.025 / (p * (p - 1)))
    for i, source in enumerate(labels):
        if source in weak:
            continue
        for j, target in enumerate(labels):
            if i == j:
                continue
            value = float(beta[i, j])
            width = float(critical * se[i, j])
            selected = abs(value) > width > 0
            graph["contrasts"].append(
                {
                    "source": source,
                    "target": target,
                    "coefficient": value,
                    "interval": [value - width, value + width],
                    "selected": selected,
                }
            )
            if selected:
                fit["edges"].append([source, target])
    arrows = ", ".join(f"{u} → {v}" for u, v in fit["edges"])
    fit["narrative"] = (
        f"Found {p} measurement groups. "
        + (
            f"Candidate one-wave links include {arrows}. "
            if arrows
            else "No one-wave links cleared the screening threshold. "
        )
        + (
            f"Weak instruments prevented assessment of outgoing links from {', '.join(weak)}. "
            if weak
            else ""
        )
        + "Stable additive influences cancel in changes. A hidden shock with delayed effects can mimic a direct link. These arrows are hypotheses."
    )
    return fit
