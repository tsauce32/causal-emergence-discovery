"""Predeclare competing accounts and falsify their restrictions on new entities."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

STATES = ("00", "01", "10", "11")
# Cells run from A=false,B=false through A=true,B=true. These are
# equal-weight contrasts, regardless of observed state frequencies.
CONTRASTS = {
    "A": np.array([-0.5, -0.5, 0.5, 0.5]),
    "B": np.array([-0.5, 0.5, -0.5, 0.5]),
    "interaction": np.array([1.0, -1.0, -1.0, 1.0]),
}
MODELS = {
    "pooled": (),
    "A_only": ("A",),
    "B_only": ("B",),
    "interaction_only": ("interaction",),
    "additive": ("A", "B"),
    "full": tuple(CONTRASTS),
}

# One family: 4 outcome cells, 3 contrasts, at most 2 * 4 * 2 transition
# probabilities. Reusing a bound to check several theories adds no new tests.
FAMILY_SIZE = 23
Z = NormalDist().inv_cdf(1 - 0.05 / (2 * FAMILY_SIZE))


def _forecast(values, terms):
    """Project the four training estimands onto an orthogonal subspace."""
    predicted = np.full(4, np.mean(values), dtype=float)
    for name in terms:
        axis = CONTRASTS[name]
        predicted += axis * ((axis @ values) / (axis @ axis))
    return predicted


def lock_models(folds, cells):
    development = np.array([cells[k]["estimate"] for k in STATES])
    # For equal state weighting an extra orthogonal coefficient adds one
    # quarter of the mean cell variance to expected estimation error.
    # Use a log(n) multiplier to favor parsimonious accounts in a large search.
    n = sum(sum(c["counts"]) for c in cells.values())
    cost = float(
        np.log(n) * np.mean([c["standard_error"] ** 2 for c in cells.values()]) / 4
    )
    models = {}
    for name, terms in MODELS.items():
        losses = [
            float(weights @ ((_forecast(train, terms) - observed) ** 2))
            for train, observed, weights in folds
        ]
        models[name] = {
            "cv_loss": float(np.mean(losses)),
            "penalized_loss": float(np.mean(losses)) + cost * len(terms),
            "fold_losses": losses,
            "predicts_zero": [t for t in CONTRASTS if t not in terms],
            "predictions": dict(zip(STATES, _forecast(development, terms).tolist())),
        }
    preferred = min(models, key=lambda k: models[k]["penalized_loss"])
    return {
        "preferred": preferred,
        "cost_per_term": cost,
        "models": models,
        "development_contrasts": {
            k: float(w @ development) for k, w in CONTRASTS.items()
        },
    }


def check_models(locked, estimates, margin):
    """Contrast restrictions concern structure. Forecast misses concern point calibration."""
    observed = np.array([estimates[key]["estimate"] for key in STATES])
    errors = np.array([estimates[key]["standard_error"] for key in STATES])
    contrasts = {}
    for term, axis in CONTRASTS.items():
        center = float(axis @ observed)
        half = Z * float(np.linalg.norm(axis * errors))
        low, high = center - half, center + half
        expected = locked["development_contrasts"][term]
        replicated = (low > margin and expected > 0) or (
            high < -margin and expected < 0
        )
        contrasts[term] = {
            "estimate": center,
            "simultaneous_interval": [low, high],
            "excludes_zero": low > 0 or high < 0,
            "direction_supported": replicated,
        }
    checks = {}
    for name, model in locked["models"].items():
        conflicts = [t for t in model["predicts_zero"] if contrasts[t]["excludes_zero"]]
        misses = [
            key
            for idx, key in enumerate(STATES)
            if abs(model["predictions"][key] - observed[idx]) > Z * errors[idx]
        ]
        status = (
            "unrestricted"
            if not model["predicts_zero"]
            else ("contradicted" if conflicts else "not_rejected")
        )
        checks[name] = {
            "structure": status,
            "contradicted_terms": conflicts,
            "forecast_misses": misses,
        }
    preferred = locked["preferred"]
    # Test two prespecified routes with the same simultaneous intervals.
    # Neither route changes the development choice among rival theories.
    routes = {
        "both_main_contrasts": all(
            contrasts[t]["direction_supported"] for t in ("A", "B")
        ),
        "interaction": contrasts["interaction"]["direction_supported"],
    }
    return {
        "status": "supported" if any(routes.values()) else "not_supported",
        "contrasts": contrasts,
        "rival_checks": checks,
        "support_routes": routes,
        "preferred_structure": checks[preferred]["structure"],
    }
