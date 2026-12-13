"""Integration coverage for longitudinal construct graph discovery."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd


def _write_panel(tmp_path, *, irregular=False):
    rng = np.random.default_rng(9221)
    n_entities = 2000
    waves = [0, 1, 2, 3]
    rows = []
    for entity in range(n_entities):
        x, y = rng.normal(size=2)
        for wave in waves:
            if wave:
                next_x = 0.4 * x + rng.normal(scale=0.8)
                next_y = 0.4 * y + 0.6 * x + rng.normal(scale=0.8)
                x, y = next_x, next_y
            row = {"entity": entity, "time": float(wave), "wave_x": x, "wave_y": y}
            for i in range(6):
                row[f"x{i}"] = x + rng.normal(scale=0.2)
                row[f"y{i}"] = y + rng.normal(scale=0.2)
            rows.append(row)
    panel = pd.DataFrame(rows)
    if irregular:
        panel.loc[panel.time == 2, "time"] = 2.5
    panel_path = tmp_path / "panel.csv"
    panel.drop(columns=["wave_x", "wave_y"]).to_csv(panel_path, index=False)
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
    return panel_path, study_path


def _run(panel_path, study_path, output_path):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "causal_emergence_discovery",
            "constructs",
            str(panel_path),
            str(study_path),
            "--graph",
            "--output",
            str(output_path),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_graph_cli_recovers_expected_lagged_construct_edge(tmp_path):
    panel_path, study_path = _write_panel(tmp_path)
    output_path = tmp_path / "graph.json"

    result = _run(panel_path, study_path, output_path)

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert report["edges_assessed"] is True
    assert report["groups"] == {
        "C1": [f"x{i}" for i in range(6)],
        "C2": [f"y{i}" for i in range(6)],
    }
    assert report["edges"] == [["C1", "C2"]]


def test_graph_cli_rejects_irregular_numeric_wave_spacing(tmp_path):
    panel_path, study_path = _write_panel(tmp_path, irregular=True)
    result = _run(panel_path, study_path, tmp_path / "irregular.json")

    assert result.returncode != 0
    assert "regular" in result.stderr.lower() or "spacing" in result.stderr.lower()
