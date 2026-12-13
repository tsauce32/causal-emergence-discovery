"""Integration coverage for the demand/capacity theorize CLI."""

import json

import numpy as np
import pandas as pd

from causal_emergence_discovery.cli import main


def _write_panel(tmp_path):
    """Write a deterministic randomized two-wave panel and its explicit spec."""
    rng = np.random.default_rng(1907)
    n_entities = 1600
    assigned = rng.integers(0, 2, size=n_entities)
    demand = rng.normal(size=n_entities)
    capacity = rng.normal(size=n_entities)
    baseline = rng.normal(size=n_entities)
    effect = np.where(demand > capacity, 2.0, -2.0)
    followup = baseline + assigned * effect + rng.normal(scale=0.1, size=n_entities)

    rows = []
    for entity in range(n_entities):
        for time, score in ((0, baseline[entity]), (1, followup[entity])):
            rows.append(
                {
                    "entity": entity,
                    "time": time,
                    "assigned": int(assigned[entity]),
                    "demand": demand[entity],
                    "capacity": capacity[entity],
                    "score": score,
                }
            )
    csv_path = tmp_path / "panel.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    spec_path = tmp_path / "study.json"
    spec_path.write_text(
        json.dumps(
            {
                "dataset": {"id_column": "entity", "time_column": "time"},
                "outcomes": ["score"],
                "interventions": ["assigned"],
                "columns": {
                    "assigned": {"role": "intervention", "type": "numeric"},
                    "demand": {"role": "context", "type": "numeric"},
                    "capacity": {"role": "context", "type": "numeric"},
                    "score": {"role": "outcome", "type": "numeric"},
                },
            }
        ),
        encoding="utf-8",
    )
    return csv_path, spec_path


def test_theorize_cli_uses_spec_and_writes_json(tmp_path, capsys):
    csv_path, spec_path = _write_panel(tmp_path)
    json_path = tmp_path / "theory.json"

    exit_code = main(
        [
            "theorize",
            str(csv_path),
            str(spec_path),
            "--intervention",
            "assigned",
            "--randomized",
            "--json",
            "--output",
            str(json_path),
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    result = json.loads(stdout)
    assert json.loads(json_path.read_text(encoding="utf-8")) == result
    assert result["status"] == "supported"
    assert result["design"] == "randomized"
    narrative = result["narrative"].lower()
    assert "demand" in narrative
    assert "capacity" in narrative


def test_theorize_cli_without_spec_infers_observational_design(tmp_path, capsys):
    csv_path, _ = _write_panel(tmp_path)

    exit_code = main(
        [
            "theorize",
            str(csv_path),
            "--id-column",
            "entity",
            "--time-column",
            "time",
            "--outcome",
            "score",
            "--intervention",
            "assigned",
            "--json",
        ]
    )

    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["design"] == "observational"
    assert result["narrative"]


def test_theorize_randomized_requires_intervention(tmp_path, capsys):
    csv_path, _ = _write_panel(tmp_path)

    exit_code = main(["theorize", str(csv_path), "--randomized"])

    assert exit_code == 2
    assert "intervention" in capsys.readouterr().err.lower()
