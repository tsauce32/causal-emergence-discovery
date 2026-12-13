"""Integration tests for external construct graph falsification."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd


def _panel(entity_start, n_entities=2000, seed=811):
    rng = np.random.default_rng(seed)
    rows = []
    for entity in range(entity_start, entity_start + n_entities):
        x, y = rng.normal(size=2)
        for wave in range(4):
            if wave:
                next_x = 0.4 * x + rng.normal(scale=0.8)
                next_y = 0.4 * y + 0.6 * x + rng.normal(scale=0.8)
                x, y = next_x, next_y
            row = {"entity": entity, "time": wave}
            row.update({f"x{i}": x + rng.normal(scale=0.2) for i in range(6)})
            row.update({f"y{i}": y + rng.normal(scale=0.2) for i in range(6)})
            rows.append(row)
    return pd.DataFrame(rows)


def _write_inputs(tmp_path, *, overlapping=False):
    train = _panel(0, seed=811)
    validation = _panel(0 if overlapping else 5000, seed=1291)
    panel_path = tmp_path / "panel.csv"
    external_path = tmp_path / "external.csv"
    train.to_csv(panel_path, index=False)
    validation.to_csv(external_path, index=False)
    columns = {
        f"{prefix}{i}": {"role": "measurement", "type": "numeric"}
        for prefix in ("x", "y")
        for i in range(6)
    }
    study_path = tmp_path / "study.json"
    study_path.write_text(
        json.dumps(
            {
                "dataset": {"id_column": "entity", "time_column": "time"},
                "columns": columns,
            }
        ),
        encoding="utf-8",
    )
    return panel_path, study_path, external_path


def _run(panel, study, validation, output):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "causal_emergence_discovery",
            "constructs",
            str(panel),
            str(study),
            "--graph",
            "--falsify",
            "--validation",
            str(validation),
            "--output",
            str(output),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_falsify_cli_checks_external_panel_and_writes_report(tmp_path):
    panel, study, validation = _write_inputs(tmp_path)
    output = tmp_path / "report.json"

    result = _run(panel, study, validation, output)

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert report["edges"] == [["C1", "C2"]]
    pair = report["falsification"]["pairs"][0]
    assert pair["source"] == "C1"
    assert pair["target"] == "C2"


def test_falsify_cli_rejects_overlapping_entity_ids(tmp_path):
    panel, study, validation = _write_inputs(tmp_path, overlapping=True)
    result = _run(panel, study, validation, tmp_path / "report.json")

    assert result.returncode != 0
    assert "overlap" in result.stderr.lower() or "disjoint" in result.stderr.lower()


def test_falsify_requires_graph_mode(tmp_path):
    panel, study, validation = _write_inputs(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "causal_emergence_discovery",
            "constructs",
            str(panel),
            str(study),
            "--falsify",
            "--validation",
            str(validation),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "graph" in result.stderr.lower()


def test_falsify_cli_rejects_output_path_equal_to_validation_input(tmp_path):
    panel, study, validation = _write_inputs(tmp_path)
    original = validation.read_bytes()

    result = _run(panel, study, validation, validation)

    assert result.returncode != 0
    assert validation.read_bytes() == original
