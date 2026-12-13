"""Scoring helpers for hard-panel construct recovery."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

FEATURES = {f"x{i:03d}" for i in range(1, 201)}


def _validate(
    data: Any, label: str
) -> tuple[dict[str, frozenset[str]], set[tuple[str, str]]]:
    if not isinstance(data, dict):
        raise TypeError(f"{label} must be an object")
    groups = data.get("groups")
    edges = data.get("edges")
    if not isinstance(groups, dict):
        raise TypeError(f"{label}.groups must be an object")
    if len(groups) > 5:
        raise ValueError(f"{label}.groups must contain at most 5 groups")
    normalized: dict[str, frozenset[str]] = {}
    seen: set[str] = set()
    for name, members in groups.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} group names must be nonempty strings")
        if not isinstance(members, list) or not members:
            raise ValueError(f"{label} group {name!r} must be a nonempty list")
        if any(not isinstance(x, str) or x not in FEATURES for x in members):
            raise ValueError(f"{label} group {name!r} contains an invalid feature")
        if len(set(members)) != len(members):
            raise ValueError(f"{label} group {name!r} contains duplicate features")
        overlap = seen.intersection(members)
        if overlap:
            raise ValueError(f"{label} groups overlap at {min(overlap)}")
        seen.update(members)
        normalized[name] = frozenset(members)
    if not isinstance(edges, list):
        raise TypeError(f"{label}.edges must be a list")
    normalized_edges: set[tuple[str, str]] = set()
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError(f"{label} edges must be [source, target] pairs")
        source, target = edge
        if (
            not isinstance(source, str)
            or not isinstance(target, str)
            or source not in normalized
            or target not in normalized
        ):
            raise ValueError(f"{label} edge refers to an unknown group")
        if source == target:
            raise ValueError(f"{label} edges cannot be self edges")
        if (source, target) in normalized_edges:
            raise ValueError(f"{label} contains a duplicate edge")
        normalized_edges.add((source, target))
    return normalized, normalized_edges


def _prf(tp: int, predicted: int, actual: int) -> dict[str, float]:
    precision = tp / predicted if predicted else (1.0 if not actual else 0.0)
    recall = tp / actual if actual else (1.0 if not predicted else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_structure(truth: dict, submission: dict) -> dict[str, Any]:
    """Return membership and directed-edge precision, recall, and F1 scores."""
    true_groups, true_edges = _validate(truth, "truth")
    pred_groups, pred_edges = _validate(submission, "submission")
    # Canonical membership ordering makes ties independent of user-supplied names.
    true_order = sorted(true_groups, key=lambda n: tuple(sorted(true_groups[n])))
    pred_order = sorted(pred_groups, key=lambda n: tuple(sorted(pred_groups[n])))
    best_score = -1
    best_mapping: dict[str, str] = {}
    # Each prediction maps to a distinct truth group. Unmatched groups remain unmapped.
    for choices in itertools.product([None, *true_order], repeat=len(pred_order)):
        matched = [x for x in choices if x is not None]
        if len(set(matched)) != len(matched):
            continue
        overlap = sum(
            len(pred_groups[p] & true_groups[t])
            for p, t in zip(pred_order, choices)
            if t is not None
        )
        if overlap > best_score:
            best_score = overlap
            best_mapping = {
                p: t
                for p, t in zip(pred_order, choices)
                if t is not None and len(pred_groups[p] & true_groups[t]) > 0
            }
    # Feature-level membership counts, so both missed and spurious members matter.
    correct_members = sum(
        len(pred_groups[p] & true_groups[t]) for p, t in best_mapping.items()
    )
    predicted_members = sum(map(len, pred_groups.values()))
    actual_members = sum(map(len, true_groups.values()))
    membership = _prf(correct_members, predicted_members, actual_members)

    mapped_edges = {
        (best_mapping[s], best_mapping[t])
        for s, t in pred_edges
        if s in best_mapping and t in best_mapping
    }
    edge_scores = _prf(len(mapped_edges & true_edges), len(pred_edges), len(true_edges))
    if "graph" in submission and submission["graph"].get("status") != "assessed":
        return {
            "membership": membership,
            "edges": None,
            "graph_status": submission["graph"].get("status"),
            "reason": "Full graph scoring requires assessment of all sources.",
        }
    return {"membership": membership, "edges": edge_scores}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        raise SystemExit(
            "usage: python -m benchmarks.hard_panel.score truth.json submission.json"
        )
    truth = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    submission = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(score_structure(truth, submission), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
