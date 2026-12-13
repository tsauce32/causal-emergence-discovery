"""Exploratory measurement groups from shared correlation profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import declared_feature_types
from .spec import StudySpec


def _components(corr):
    # For pair i,j, compare correlations with all *other* indicators.
    # Clearing the diagonal removes i,j from the dot product. Subtract
    # r_ij squared separately from both norms to remove them there too.
    r = corr.copy()
    np.fill_diagonal(r, 0)
    ss = np.maximum((r * r).sum(axis=1)[:, None] - r * r, 0)
    norm = np.sqrt(ss * ss.T)
    cosine = np.divide(r @ r.T, norm, out=np.zeros_like(r), where=norm > 1e-12)
    links = (np.abs(r) >= 0.15) & (np.sign(r) * cosine >= 0.80)
    # Peel vertices with fewer than three remaining neighbors (3-core).
    keep = np.ones(len(r), dtype=bool)
    while True:
        new = keep & (links[:, keep].sum(axis=1) >= 3)
        if np.array_equal(new, keep):
            break
        keep = new
    while keep.any():
        stack = [int(np.flatnonzero(keep)[0])]
        keep[stack] = False
        members = []
        while stack:
            i = stack.pop()
            members.append(i)
            adjacent = np.flatnonzero(links[i] & keep)
            keep[adjacent] = False
            stack.extend(adjacent)
        yield from _split(corr, sorted(members))


def _split(corr, members):
    """Check a linked block for a second shared dimension before pooling."""
    block = corr[np.ix_(members, members)]
    values, vectors = np.linalg.eigh(block)
    if len(members) >= 8 and values[-2] > 1.5:
        # Orient each item by its first component before partitioning.
        side = vectors[:, -2] * vectors[:, -1] > 0
        parts = [
            [i for i, flag in zip(members, side) if flag == sign]
            for sign in (True, False)
        ]
        if min(map(len, parts)) >= 4:
            for part in sorted(parts):
                yield from _split(corr, part)
            return
    yield members


def discover_constructs(df: pd.DataFrame, spec: StudySpec) -> dict:
    """Fit on the earliest observation per entity. No outcome or count input."""
    keys = [spec.id_column, spec.time_column]
    env = spec.environment_columns()
    blocked = set(keys + env + spec.outcome_columns() + spec.intervention_columns())
    candidates = sorted(set(spec.role_columns("measurement")) - blocked)
    kinds = declared_feature_types(spec.columns, candidates)
    names = [x for x in candidates if kinds.get(x) != "categorical"]
    missing = sorted(set(keys + env + names) - set(df))
    if missing:
        raise ValueError(f"Missing construct inputs {missing}")
    if not names:
        raise ValueError("Declare numeric measurement columns in the study spec.")
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Expected unique nonmissing entity and time keys.")
    base = df.sort_values(spec.time_column, kind="stable").drop_duplicates(
        spec.id_column
    )
    if len(base) < 50:
        raise ValueError("Construct discovery requires at least 50 entities.")
    if base[env].isna().any().any():
        raise ValueError("Missing baseline environment.")
    raw = base[names].astype(float)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Expected finite baseline measurements.")
    if env:
        by_site = base.groupby(env, observed=True, sort=False)
        if len(base) - by_site.ngroups < 40:
            raise ValueError("Too few observations within environments.")
        centered = raw - raw.groupby([base[e] for e in env], observed=True).transform(
            "mean"
        )
    else:
        centered = raw - raw.mean()
    x = centered.to_numpy()
    x[:, raw.nunique().to_numpy() == 1] = 0.0
    norms = np.linalg.norm(x, axis=0)
    x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
    corr = x.T @ x
    groups, models = {}, {}
    for indices in _components(corr):
        label = f"C{len(groups) + 1}"
        while label in keys or label in groups:
            label += "_"
        members = [names[i] for i in indices]
        groups[label] = members
        block = corr[np.ix_(indices, indices)]
        values, vectors = np.linalg.eigh(block)
        v = vectors[:, -1]
        # Unit within-site variance and reproducible (arbitrary) orientation.
        v = v * np.sign(v[np.argmax(abs(v))]) / np.sqrt(values[-1])
        models[label] = {
            "mean": raw[members].mean().tolist(),
            "weights": (v * np.sqrt(len(base)) / norms[indices]).tolist(),
            "variance_fraction": float(values[-1] / len(indices)),
        }
    used = {x for group in groups.values() for x in group}
    return {
        "groups": groups,
        "edges": [],
        "edges_assessed": False,
        "unassigned": sorted(set(names) - used),
        "models": models,
        "baseline_entities": len(base),
        "id_column": keys[0],
        "time_column": keys[1],
        "narrative": f"Found {len(groups)} candidate measurement groups among {len(names)} indicators. "
        f"{len(names) - len(used)} indicators remained unassigned. Causal relationships were not assessed.",
    }


def score_constructs(df: pd.DataFrame, result: dict) -> pd.DataFrame:
    """Apply frozen linear scores to new entities or waves without refitting."""
    scores = df[[result["id_column"], result["time_column"]]].copy()
    for label, members in result["groups"].items():
        model = result["models"][label]
        if not set(members).issubset(df):
            raise ValueError(f"Missing measurements for {label}")
        x = df[members].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"Expected finite measurements for {label}")
        scores[label] = (x - model["mean"]) @ model["weights"]
    return scores
