"""Challenge frozen lag forecasts and retest graph directions on separate entities."""

from itertools import combinations
from statistics import NormalDist

import numpy as np
import pandas as pd

from .constructs import score_constructs
from .graph import _moments, _panel, _views, discover_graph
from .spec import StudySpec


def _sites(data, spec):
    env = spec.environment_columns()
    if not env:
        return [({}, data)]
    return [
        (dict(zip(env, map(str, key))), part)
        for key, part in data.groupby(env, sort=True, observed=True)
    ]


def _split(data, spec, validation, seed):
    data, waves = _panel(data, spec)
    entity = spec.id_column
    if validation is not None:
        other, k = _panel(validation, spec)
        if k != waves or not np.array_equal(
            data[spec.time_column].unique(), other[spec.time_column].unique()
        ):
            raise ValueError("Validation must have the same wave grid.")
        if data[entity].isin(other[entity]).any() or set(
            data[entity].astype(str)
        ) & set(other[entity].astype(str)):
            raise ValueError("Validation and discovery entity IDs must be disjoint.")
        return data, other, waves
    rng = np.random.default_rng(seed)
    reserved = []
    for _, part in _sites(data, spec):
        ids = part[entity].unique()
        reserved.extend(rng.permutation(ids)[: max(1, len(ids) // 4)])
    mask = data[entity].isin(reserved)
    return data.loc[~mask], data.loc[mask], waves


def _design(data, fit, waves):
    labels = list(fit["groups"])
    scores = score_constructs(data, fit)[labels].to_numpy()
    values = scores.reshape(-1, waves, len(labels))
    # Separate transition intercepts. Only the current row supplies predictors.
    intercepts = np.tile(np.eye(waves - 1), (len(values), 1))
    return np.column_stack(
        [values[:, :-1].reshape(-1, len(labels)), intercepts]
    ), values[:, 1:]


def _fit_pair(x, y, i, j):
    models = {}
    for outcome, excluded in [(i, j), (j, i)]:
        for include in (False, True):
            keep = np.ones(x.shape[1], dtype=bool)
            keep[excluded] = include
            beta, _, rank, _ = np.linalg.lstsq(
                x[:, keep], y[:, :, outcome].ravel(), rcond=None
            )
            if rank != keep.sum():
                raise ValueError(
                    "Rank deficient development forecast. Check redundant scores."
                )
            coef = np.zeros(x.shape[1])
            coef[keep] = beta
            models[outcome, include] = coef
    return models


def _compare(models, x, y, i, j, critical):
    losses = {}
    calibration = {}
    for (outcome, include), coef in models.items():
        observed = y[:, :, outcome]
        residual = observed - (x @ coef).reshape(observed.shape)
        # A calibrated conditional forecast should leave no predictable
        # error along the current partner score, even when every rival is poor.
        partner = j if outcome == i else i
        moment = (residual * x[:, partner].reshape(observed.shape)).mean(axis=1)
        center = float(moment.mean())
        radius = float(critical * moment.std(ddof=1) / np.sqrt(len(moment)))
        calibration[outcome, include] = {
            "mean": center,
            "interval": [center - radius, center + radius],
            "failed": abs(center) > radius,
        }
        losses[outcome, include] = (residual**2).mean(axis=1)
    variants = [
        ("neither", False, False),
        ("forward", True, False),
        ("reverse", False, True),
        ("feedback", True, True),
    ]
    joint = {
        name: (losses[i, reverse] + losses[j, forward]) / 2
        for name, forward, reverse in variants
    }
    failed = {
        name
        for name, forward, reverse in variants
        if calibration[i, reverse]["failed"] or calibration[j, forward]["failed"]
    }
    comparisons = []
    rejected = set()
    for left, right in combinations(joint, 2):
        delta = joint[left] - joint[right]
        mean = float(delta.mean())
        width = float(critical * delta.std(ddof=1) / np.sqrt(len(delta)))
        worse = left if mean > width else right if mean < -width else None
        if worse:
            rejected.add(worse)
        comparisons.append(
            {
                "left": left,
                "right": right,
                "mse_difference": mean,
                "interval": [mean - width, mean + width],
                "worse": worse,
            }
        )
    return {
        "joint_mse": {name: float(v.mean()) for name, v in joint.items()},
        "comparisons": comparisons,
        "partner_error_checks": {
            f"{'source' if k == i else 'target'}_{'with' if include else 'without'}_partner": v
            for (k, include), v in calibration.items()
        },
        "failed_calibration": sorted(failed),
        "outperformed": sorted(rejected),
        "surviving_forecasts": sorted(set(joint) - rejected - failed),
    }


def _replication(part, spec, fit, waves, reference):
    # Fit independent IV moments only for sign replication. No validation
    # information enters the frozen forecasts, grouping or proxy allocation.
    try:
        a, b = _views(part, spec, fit, waves, reference=reference)
        strength, beta, se = _moments(a, b)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if beta is None:
        return None
    return strength, beta, se


def _direction(rep, i, j, sign, critical, n):
    if rep is None or n * rep[0][i] ** 2 < 10:
        return {"status": "weak_instruments"}
    value = float(rep[1][i, j])
    width = float(rep[2][i, j] * critical)
    status = "unresolved"
    if abs(value) > width:
        status = "replicated" if value * sign > 0 else "contradicted"
    return {
        "status": status,
        "estimate": value,
        "interval": [value - width, value + width],
    }


def falsify_graph(
    df: pd.DataFrame,
    spec: StudySpec,
    *,
    validation: pd.DataFrame | None = None,
    seed: int = 17,
) -> dict:
    """Discover on development entities, then challenge each linked pair by site."""
    train, test, waves = _split(df, spec, validation, seed)
    fit = discover_graph(train, spec)
    sites = _sites(test, spec)
    report = {
        "split": "external" if validation is not None else "within_environment",
        "seed": seed if validation is None else None,
        "development_entities": len(train) // waves,
        "validation_entities": len(test) // waves,
        "pairs": [],
        "status": "no_candidates",
        "causal_identification": "unresolved",
    }
    fit["falsification"] = report
    if not fit["edges"]:
        fit["narrative"] += (
            " No candidate links were available for independent testing."
        )
        return fit
    labels = list(fit["groups"])
    ordered = {}
    for link in fit["graph"]["contrasts"]:
        if link["selected"]:
            key = (link["source"], link["target"])
            ordered.setdefault(key[::-1] if key[::-1] in ordered else key, []).append(
                link
            )
    tests = len(sites) * (10 * len(ordered) + len(fit["edges"]))
    critical = NormalDist().inv_cdf(1 - 0.025 / tests)
    report.update({"family_tests": tests, "critical_value": critical})
    report["forecast_columns"] = labels + [f"transition_{i}" for i in range(waves - 1)]
    train_x, train_y = _design(train, fit, waves)
    reference = train.iloc[::waves]
    frozen = {}
    for source, target in ordered:
        i, j = labels.index(source), labels.index(target)
        frozen[source, target] = _fit_pair(train_x, train_y, i, j)
    prepared = []
    for env, part in sites:
        n = len(part) // waves
        design = _design(part, fit, waves) if n >= 30 else None
        rep = _replication(part, spec, fit, waves, reference) if design else None
        prepared.append((env, n, design, rep))
    lines = [fit["narrative"]]
    report["status"] = (
        "assessed"
        if all(d for _, _, d, _ in prepared)
        else (
            "partial"
            if any(d for _, _, d, _ in prepared)
            else "insufficient_validation"
        )
    )
    for (source, target), links in ordered.items():
        i, j = labels.index(source), labels.index(target)
        models = frozen[source, target]
        pair = {
            "source": source,
            "target": target,
            "environments": [],
            "rivals": {
                "neither": [],
                "forward": [[source, target]],
                "reverse": [[target, source]],
                "feedback": [[source, target], [target, source]],
            },
            "intervention_predictions": [
                {
                    "shift": a,
                    "measure_next": b,
                    "direct": "nonzero response if the direct path is active",
                    "shock_only": "no response if the shock and other pathways stay fixed",
                }
                for a, b in [(source, target), (target, source)]
            ],
            "forecast_weights": {
                f"{labels[k]}_{'with' if included else 'without'}_partner": v.tolist()
                for (k, included), v in models.items()
            },
            "delayed_common_cause": {
                "status": "observationally_unresolved",
                "prediction": "A shared shock can reproduce the same observed lag forecasts.",
                "test": f"Randomly shift {source} without changing the shock or directly affecting {target}. "
                f"A direct effect predicts a change in next-wave {target}. A shock-only model predicts none.",
            },
        }
        for env, n, design, rep in prepared:
            row = {"environment": env, "entities": n}
            pair["environments"].append(row)
            if design is None:
                row["status"] = "insufficient_entities"
                continue
            row["status"] = "assessed"
            row.update(_compare(models, *design, i, j, critical))
            row["directions"] = []
            for link in links:
                a, b = link["source"], link["target"]
                result = _direction(
                    rep,
                    labels.index(a),
                    labels.index(b),
                    link["coefficient"],
                    critical,
                    n,
                )
                row["directions"].append({"source": a, "target": b, **result})
        tested = [r for r in pair["environments"] if r["status"] == "assessed"]
        common = (
            sorted(set.intersection(*(set(r["surviving_forecasts"]) for r in tested)))
            if tested
            else []
        )
        pair["survivors_across_assessed_sites"] = common
        report["pairs"].append(pair)
        if tested:
            desc = {
                "forward": f"{source} → {target} only",
                "reverse": f"{target} → {source} only",
                "feedback": "both directions",
                "neither": "neither direction",
            }
            if common:
                remaining = " or ".join(desc[k] for k in common)
                lines.append(
                    f"For {source} and {target}, the remaining forecasts allow {remaining}."
                )
            else:
                lines.append(
                    f"For {source} and {target}, no frozen forecast passed every tested environment."
                )
        else:
            lines.append("Too few validation entities to compare forecasts.")
        for index, link in enumerate(links):
            a, b = link["source"], link["target"]
            decisions = [
                r["directions"][index]["status"]
                for r in pair["environments"]
                if "directions" in r
            ]
            if len(sites) == 1:
                if decisions:
                    detail = {
                        "weak_instruments": "the earlier scores were too weak to check the sign",
                        "unresolved": "the interval included zero",
                        "contradicted": "the validation estimate had the opposite sign",
                        "replicated": "the validation estimate reproduced the sign",
                    }
                    lines.append(f"For {a} → {b}, {detail[decisions[0]]}.")
                continue
            lines.append(
                f"For {a} → {b}, {decisions.count('replicated')} of {len(sites)} validation groups reproduced the sign, "
                f"{decisions.count('contradicted')} contradicted it and "
                f"{len(sites) - decisions.count('replicated') - decisions.count('contradicted')} were inconclusive."
            )
    lines.append(
        "A delayed common cause remains possible. A targeted intervention that changes the source while leaving the shared cause fixed could distinguish the explanations."
    )
    fit["narrative"] = "\n".join(lines)
    return fit
