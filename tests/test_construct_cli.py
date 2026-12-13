"""CLI integration tests for measurement-only construct discovery."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd


def _write_study(tmp_path):
    rng = np.random.default_rng(413)
    entities = 700
    rows = []
    measurements = [f"m{i:02d}" for i in range(12)]
    # Two independent factors, each measured by six indicators with mixed signs.
    loadings = np.array([1, -1, 1, -1, 1, -1] * 2, dtype=float)
    for entity in range(entities):
        factors = rng.normal(size=(2, 2))
        for wave in range(2):
            values = np.concatenate(
                [factors[wave, 0] * loadings[:6], factors[wave, 1] * loadings[6:]]
            ) + rng.normal(scale=0.12, size=12)
            rows.append(
                {"entity": entity, "time": wave, **dict(zip(measurements, values))}
            )
    panel_path = tmp_path / "panel.csv"
    pd.DataFrame(rows).to_csv(panel_path, index=False)
    spec_path = tmp_path / "study.json"
    spec_path.write_text(
        json.dumps(
            {
                "dataset": {"id_column": "entity", "time_column": "time"},
                "columns": {
                    name: {"role": "measurement", "type": "numeric"}
                    for name in measurements
                },
            }
        ),
        encoding="utf-8",
    )
    return panel_path, spec_path, measurements


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "causal_emergence_discovery", *map(str, args)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_constructs_cli_reports_groups_edges_and_unassigned(tmp_path):
    panel, study, measurements = _write_study(tmp_path)
    output = tmp_path / "constructs.json"
    result = _run("constructs", panel, study, "--output", output, "--json")

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert isinstance(payload["groups"], dict)
    assert len(payload["groups"]) == 2
    recovered = [set(features) for features in payload["groups"].values()]
    assert sorted(map(len, recovered)) == [6, 6]
    assert set.union(*recovered) == set(measurements)
    assert payload["edges"] == []
    assert payload["unassigned"] == []


def test_constructs_cli_writes_optional_scores_with_id_time_and_group_columns(tmp_path):
    panel, study, _ = _write_study(tmp_path)
    output = tmp_path / "constructs.json"
    scores = tmp_path / "scores.csv"
    result = _run(
        "constructs", panel, study, "--output", output, "--scores", scores, "--json"
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    score_frame = pd.read_csv(scores)
    group_names = list(payload["groups"])
    assert list(score_frame.columns) == ["entity", "time", *group_names]
    assert len(score_frame) == 1400
    assert score_frame[["entity", "time"]].equals(
        pd.read_csv(panel)[["entity", "time"]]
    )
    assert score_frame[group_names].notna().all().all()


def test_constructs_cli_refuses_to_overwrite_an_input(tmp_path):
    panel, study, _ = _write_study(tmp_path)
    original = panel.read_bytes()
    result = _run("constructs", panel, study, "--output", panel, "--json")

    assert result.returncode != 0
    assert panel.read_bytes() == original
