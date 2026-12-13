import json
import subprocess
import sys

import pytest

from benchmarks.hard_panel.score import score_structure


def test_scores_membership_and_directed_edges_after_renaming():
    truth = {
        "groups": {"A": ["x001", "x002"], "B": ["x003", "x004"], "C": ["x005"]},
        "edges": [["A", "B"], ["B", "C"]],
        "extra": "ignored",
    }
    submission = {
        "groups": {
            "renamed-2": ["x003", "x004"],
            "renamed-1": ["x001", "x002"],
            "extra": ["x010"],
        },
        "edges": [["renamed-1", "renamed-2"]],
    }
    result = score_structure(truth, submission)
    assert result["membership"] == {
        "precision": pytest.approx(4 / 5),
        "recall": pytest.approx(4 / 5),
        "f1": pytest.approx(4 / 5),
    }
    assert result["edges"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
    }


def test_matching_uses_maximum_total_overlap_and_extra_edges_are_wrong():
    truth = {
        "groups": {"A": ["x001", "x002"], "B": ["x003", "x004"]},
        "edges": [["A", "B"]],
    }
    submission = {
        "groups": {"p": ["x001", "x002", "x003"], "q": ["x004"]},
        "edges": [["p", "q"], ["q", "p"]],
    }
    assert score_structure(truth, submission)["membership"] == {
        "precision": pytest.approx(0.75),
        "recall": pytest.approx(0.75),
        "f1": pytest.approx(0.75),
    }
    assert score_structure(truth, submission)["edges"]["precision"] == 0.5


def test_empty_sets_have_perfect_scores():
    empty = {"groups": {}, "edges": []}
    assert score_structure(empty, empty) == {
        "membership": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
        "edges": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
    }


@pytest.mark.parametrize(
    "data",
    [
        {"groups": {"a": []}, "edges": []},
        {"groups": {"a": ["x001", "x001"]}, "edges": []},
        {"groups": {"a": ["x001"], "b": ["x001"]}, "edges": []},
        {"groups": {"a": ["x201"]}, "edges": []},
        {"groups": {"a": ["x001"]}, "edges": [["a", "a"]]},
        {"groups": {"a": ["x001"]}, "edges": [["a", "z"]]},
        {"groups": {"a": ["x001"]}, "edges": ["a", "a"]},
    ],
)
def test_invalid_inputs_raise_value_error(data):
    with pytest.raises(ValueError):
        score_structure(data, {"groups": {}, "edges": []})


def test_module_cli_prints_json(tmp_path):
    truth = {"groups": {"a": ["x001"]}, "edges": []}
    submission = {"groups": {"b": ["x001"]}, "edges": []}
    truth_path, submission_path = tmp_path / "truth.json", tmp_path / "submission.json"
    truth_path.write_text(json.dumps(truth), encoding="utf-8")
    submission_path.write_text(json.dumps(submission), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.hard_panel.score",
            str(truth_path),
            str(submission_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["membership"]["f1"] == 1.0
