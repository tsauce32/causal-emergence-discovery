"""Generate a two-wave randomized panel for the theory-panel demo.

Each of 2,000 independent entities is randomized to an intervention at
baseline. Demand and capacity are independent standard-normal measurements.
In the default crossover case, treatment shifts follow-up score by +2 when
demand exceeds capacity and by -2 otherwise, so the average treatment effect
is zero even though the effect varies with the measured context. The
``constant`` and ``null`` cases provide simple comparison mechanisms. Baseline
score is independent Normal(0, 8), and follow-up score adds independent
standard-normal noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_emergence_discovery.spec import StudySpec


def build_panel(case: str = "crossover", seed: int = 42) -> pd.DataFrame:
    """Build the deterministic panel for one requested effect mechanism."""
    if case not in {"crossover", "constant", "null"}:
        raise ValueError(f"Unknown case: {case}")

    rng = np.random.default_rng(seed)
    entity_count = 2_000
    demand = rng.normal(size=entity_count)
    capacity = rng.normal(size=entity_count)
    assigned = rng.binomial(1, 0.5, size=entity_count)
    baseline = rng.normal(loc=0.0, scale=8.0, size=entity_count)
    noise_predictors = {
        f"noise_{index}": rng.normal(size=entity_count) for index in range(1, 9)
    }

    if case == "crossover":
        treatment_effect = np.where(demand > capacity, 2.0, -2.0)
    elif case == "constant":
        treatment_effect = np.full(entity_count, 2.0)
    else:
        treatment_effect = np.zeros(entity_count)
    followup = baseline + assigned * treatment_effect + rng.normal(size=entity_count)

    rows: list[dict[str, float | int]] = []
    for time, scores in ((0, baseline), (1, followup)):
        for entity in range(entity_count):
            row: dict[str, float | int] = {
                "entity": entity,
                "time": time,
                "score": float(scores[entity]),
                "assigned": int(assigned[entity]),
                "demand": float(demand[entity]),
                "capacity": float(capacity[entity]),
            }
            row.update(
                {
                    name: float(values[entity])
                    for name, values in noise_predictors.items()
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def build_spec(case: str = "crossover", seed: int = 42) -> dict[str, object]:
    """Return explicit roles, numeric types, and tags for every panel field."""
    columns: dict[str, dict[str, object]] = {
        "score": {"role": "outcome", "type": "numeric", "tags": ["repeated-measure"]},
        "assigned": {
            "role": "intervention",
            "type": "numeric",
            "tags": ["randomized", "assigned-at-baseline", "binary"],
        },
        "demand": {
            "role": "measurement",
            "type": "numeric",
            "tags": ["context", "baseline"],
        },
        "capacity": {
            "role": "measurement",
            "type": "numeric",
            "tags": ["context", "baseline"],
        },
    }
    columns.update(
        {
            f"noise_{index}": {
                "role": "covariate",
                "type": "numeric",
                "tags": ["independent-noise"],
            }
            for index in range(1, 9)
        }
    )
    columns["entity"] = {
        "role": "individual",
        "type": "numeric",
        "tags": ["identifier"],
    }
    columns["time"] = {"role": "unknown", "type": "numeric", "tags": ["time-index"]}
    return {
        "dataset": {"id_column": "entity", "time_column": "time"},
        "outcomes": ["score"],
        "interventions": ["assigned"],
        "columns": columns,
        "metadata": {
            "generator": "examples/generate_theory_panel.py",
            "case": case,
            "seed": seed,
            "entities": 2000,
            "periods": [0, 1],
            "mechanism": {
                "assignment": "Bernoulli(0.5), randomized once at baseline and carried across both rows",
                "baseline_score": "Normal(0, 8)",
                "followup_score": "baseline + assigned * effect + Normal(0, 1)",
                "effect": {
                    "crossover": "+2 if demand > capacity, otherwise -2",
                    "constant": "+2",
                    "null": "0",
                }[case],
                "demand_capacity": "independent Normal(0, 1)",
                "noise_predictors": "8 independent Normal(0, 1) variables",
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="Directory for panel.csv and study.json"
    )
    parser.add_argument(
        "--case", choices=("crossover", "constant", "null"), default="crossover"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = output_dir / "panel.csv"
    spec_path = output_dir / "study.json"
    existing = [path.name for path in (panel_path, spec_path) if path.exists()]
    if existing:
        parser.error(f"refusing to overwrite existing file(s): {', '.join(existing)}")

    panel = build_panel(args.case, args.seed)
    spec_data = build_spec(args.case, args.seed)
    # Check that the serialized contract can be loaded by the package.
    StudySpec.from_dict(spec_data)
    panel.to_csv(panel_path, index=False)
    spec_path.write_text(json.dumps(spec_data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {panel_path}")
    print(f"Wrote {spec_path}")


if __name__ == "__main__":
    main()
