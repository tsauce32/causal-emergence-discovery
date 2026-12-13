"""Integration coverage for the joint theorize CLI."""

import json

from causal_emergence_discovery.cli import main
from examples.generate_joint_panel import build_panel, build_spec


def _write_panel(tmp_path):
    csv_path = tmp_path / "joint_panel.csv"
    build_panel().to_csv(csv_path, index=False)
    spec_path = tmp_path / "joint_study.json"
    spec_path.write_text(json.dumps(build_spec()), encoding="utf-8")
    return csv_path, spec_path


def test_joint_cli_uses_spec_and_writes_json(tmp_path, capsys):
    csv_path, spec_path = _write_panel(tmp_path)
    output_path = tmp_path / "joint.json"

    exit_code = main(
        [
            "theorize",
            str(csv_path),
            str(spec_path),
            "--joint",
            "--intervention",
            "assigned",
            "--randomized",
            "--json",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    result = json.loads(stdout)
    assert json.loads(output_path.read_text(encoding="utf-8")) == result
    assert result["schema_version"] == "joint-1"
    assert result["design"] == "randomized"
    assert result["status"] == "supported"
    assert len(result["locked_rules"]) == 2
    narrative = result["narrative"].lower()
    assert "demand" in narrative
    assert "support" in narrative
    assert "capacity" in narrative


def test_joint_cli_without_spec_infers_observational_design(tmp_path, capsys):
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
            "--joint",
            "--json",
        ]
    )

    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["design"] == "observational"
    assert result["emergence_evidence_status"] == "not_assessed"
