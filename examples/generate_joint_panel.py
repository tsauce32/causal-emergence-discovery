"""Generate a synthetic two-wave panel with joint treatment-effect modifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_emergence_discovery.spec import StudySpec

CASES = ("interaction", "additive", "single", "null", "xor")


def build_panel(
    case: str = "interaction", seed: int = 42, n: int = 3200
) -> pd.DataFrame:
    """Build a reproducible two-wave panel for the selected effect mechanism."""
    if case not in CASES:
        raise ValueError(f"Unknown case: {case}")
    if n <= 0:
        raise ValueError("n must be positive")

    rng = np.random.default_rng(seed)
    demand_0 = rng.normal(size=n)
    capacity_0 = rng.normal(size=n)
    support_0 = rng.normal(size=n)
    assigned = rng.binomial(1, 0.5, size=n)
    baseline = rng.normal(loc=0.0, scale=5.0, size=n)
    u = 2 * (demand_0 > capacity_0).astype(int) - 1
    v = 2 * (support_0 > 0).astype(int) - 1

    if case == "interaction":
        effect = 2 * u + 1.5 * v + u * v
    elif case == "additive":
        effect = 2 * u + 1.5 * v
    elif case == "single":
        effect = 2 * u
    elif case == "xor":
        effect = 2 * u * v
    else:
        effect = np.zeros(n)
    followup = baseline + assigned * effect + rng.normal(size=n)

    predictors_0 = {
        "demand": demand_0,
        "capacity": capacity_0,
        "support": support_0,
        "noise_1": rng.normal(size=n),
        "noise_2": rng.normal(size=n),
    }
    predictors_1 = {
        "demand": rng.normal(size=n),
        "capacity": rng.normal(size=n),
        "support": 1.2 * u + rng.normal(size=n),
        "noise_1": rng.normal(size=n),
        "noise_2": rng.normal(size=n),
    }

    rows: list[dict[str, float | int]] = []
    for time, scores, predictors in (
        (0, baseline, predictors_0),
        (1, followup, predictors_1),
    ):
        for entity in range(n):
            row: dict[str, float | int] = {
                "entity": entity,
                "time": time,
                "score": float(scores[entity]),
                "assigned": int(assigned[entity]),
            }
            row.update(
                {name: float(values[entity]) for name, values in predictors.items()}
            )
            rows.append(row)
    return pd.DataFrame(rows)


def build_spec() -> dict[str, object]:
    """Return the numeric StudySpec contract for the generated panel."""
    columns: dict[str, dict[str, object]] = {
        "score": {
            "role": "outcome",
            "type": "numeric",
            "allowed_as_cause": False,
            "allowed_as_adjustment": False,
            "tags": ["repeated-measure"],
        },
        "assigned": {
            "role": "intervention",
            "type": "numeric",
            "tags": ["randomized", "assigned-at-baseline", "binary"],
        },
        "demand": {"role": "measurement", "type": "numeric", "tags": ["context"]},
        "capacity": {"role": "measurement", "type": "numeric", "tags": ["context"]},
        "support": {"role": "measurement", "type": "numeric", "tags": ["context"]},
        "noise_1": {
            "role": "covariate",
            "type": "numeric",
            "tags": ["independent-noise"],
        },
        "noise_2": {
            "role": "covariate",
            "type": "numeric",
            "tags": ["independent-noise"],
        },
        "entity": {"role": "individual", "type": "numeric", "tags": ["identifier"]},
        "time": {"role": "unknown", "type": "numeric", "tags": ["time-index"]},
    }
    return {
        "dataset": {"id_column": "entity", "time_column": "time"},
        "outcomes": ["score"],
        "interventions": ["assigned"],
        "columns": columns,
        "metadata": {
            "generator": "examples/generate_joint_panel.py",
            "cases": list(CASES),
            "entities_default": 3200,
            "periods": [0, 1],
            "mechanism": {
                "assignment": "Bernoulli(0.5), randomized once and carried across both rows",
                "baseline_score": "Normal(0, 5)",
                "outcome_change": "assigned * effect + independent Normal(0, 1) error",
                "effects": {
                    "interaction": "2*u + 1.5*v + u*v",
                    "additive": "2*u + 1.5*v",
                    "single": "2*u",
                    "null": "0",
                    "xor": "2*u*v",
                },
                "modifiers": "u=2*1[demand>capacity]-1; v=2*1[support>0]-1",
                "followup_support": "1.2*u + independent Normal(0, 1) noise",
                "followup_demand_capacity": "fresh independent Normal(0, 1) measurements",
                "noise_predictors": "two fresh independent Normal(0, 1) measurements per wave",
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="Directory for panel.csv and study.json"
    )
    parser.add_argument("--case", choices=CASES, default="interaction")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = args.output_dir / "panel.csv"
    spec_path = args.output_dir / "study.json"
    existing = [path.name for path in (panel_path, spec_path) if path.exists()]
    if existing:
        parser.error(f"refusing to overwrite existing file(s): {', '.join(existing)}")

    panel = build_panel(args.case, args.seed)
    spec_data = build_spec()
    StudySpec.from_dict(spec_data)
    panel.to_csv(panel_path, index=False)
    spec_path.write_text(json.dumps(spec_data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {panel_path}")
    print(f"Wrote {spec_path}")


if __name__ == "__main__":
    main()
