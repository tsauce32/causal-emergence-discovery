"""Joint search for two baseline macrovariables, including pure interactions."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, islice

import numpy as np

from .rules import Rule, iter_rules
from .theory import _columns, _cut, _gain, _make_folds


@dataclass(frozen=True)
class _Candidate:
    rule: Rule
    method: str

    @property
    def inputs(self):
        return (
            (self.rule.left,)
            if self.rule.right is None
            else (self.rule.left, self.rule.right)
        )

    def masks(self, fold):
        train = self.rule.values(fold.x_train)
        threshold = _cut(train, self.method)
        return train > threshold, self.rule.values(fold.x_validation) > threshold

    def freeze(self, frame):
        x, medians = _columns(frame, self.inputs)
        return {
            "expression": self.rule.to_dict(),
            "operator": ">",
            "medians": medians,
            "threshold": _cut(self.rule.values(x), self.method),
            "threshold_method": self.method,
        }


def indicator(frame, recipe):
    """Apply a frozen recipe with its original units and imputation values."""
    e = recipe["expression"]
    rule = Rule(e["op"], e["left"], e["right"])
    columns = list(recipe["medians"])
    values, _ = _columns(frame, columns, recipe["medians"])
    return rule.values(values) > recipe["threshold"]


def _shortlist(folds, names, config, width):
    total = len(names) + (
        3 * len(names) * (len(names) - 1) // 2 if config.pairwise else 0
    )
    if len(names) > config.max_expressions:
        raise ValueError("Increase max_expressions to cover all numeric columns.")
    tried = min(config.max_expressions, total)
    eligible = []
    for rule in islice(iter_rules(names, config.pairwise), tried):
        for method in ("zero", "median"):
            candidate = _Candidate(rule, method)
            gains = []
            for fold in folds:
                if any(name not in fold.x_train for name in candidate.inputs):
                    break
                gain = _gain(fold, *candidate.masks(fold), config.min_cell)
                if gain is None:
                    break
                gains.append(gain)
            if len(gains) == len(folds):
                eligible.append((candidate, float(np.mean(gains))))
    # Never require a positive marginal gain. In XOR, both marginals can be zero.
    indices = list(range(len(eligible)))
    if len(indices) > width:
        ranked = sorted(indices, key=lambda i: -eligible[i][1])
        keep = width // 2
        sampled = np.random.default_rng(config.seed).choice(
            ranked[keep:], size=width - keep, replace=False
        )
        indices = sorted(ranked[:keep] + sampled.tolist())
    return [eligible[i][0] for i in indices], {
        "numeric_columns": names,
        "available_expressions": total,
        "tried_expressions": tried,
        "eligible_splits": len(eligible),
        "width": width,
        "shortlisted_splits": len(indices),
        "truncated": len(eligible) > width or tried < total,
    }


def _joint_sums(masks, pairs, weights):
    """Sum weights in states 00, 01, 10, 11 for every pair at once."""
    i, j = pairs.T
    sums = weights @ masks
    both = (masks.T @ (weights[:, None] * masks))[i, j]
    return np.column_stack(
        (weights.sum() - sums[i] - sums[j] + both, sums[j] - both, sums[i] - both, both)
    )


def _cells(sample, masks, pairs, minimum):
    """Return four fitted estimands, support and eligibility for each joint hypothesis."""
    groups = (
        [np.ones(len(sample.y))] if sample.arm is None else [1 - sample.arm, sample.arm]
    )
    eligible = np.ones(len(pairs), bool)
    counts = np.zeros((len(pairs), 4))
    means = []
    for group in groups:
        size = _joint_sums(masks, pairs, group)
        eligible &= (size >= minimum).all(axis=1)
        counts += size
        means.append(
            _joint_sums(masks, pairs, group * sample.y) / np.maximum(1.0, size)
        )
    return (means[0] if sample.arm is None else means[1] - means[0]), counts, eligible


def joint_search(frame, names, sample, splits, config, width):
    """Rank complete four-cell partitions without using the outer holdout."""
    folds = _make_folds(frame, names, sample, splits, config.min_cell)
    candidates, audit = _shortlist(folds, names, config, width)
    pairs = np.asarray(
        [
            (i, j)
            for i, j in combinations(range(len(candidates)), 2)
            if set(candidates[i].inputs).isdisjoint(candidates[j].inputs)
        ],
        dtype=int,
    )
    audit.update(pairs_considered=len(pairs), eligible_pairs=0)
    if not len(pairs):
        return audit, [], []
    eligible = np.ones(len(pairs), bool)
    gains, projections = [], []
    for fold in folds:
        masks = [c.masks(fold) for c in candidates]
        x, v = (np.column_stack(side).astype(float) for side in zip(*masks))
        learned, _, ok_train = _cells(fold.train, x, pairs, config.min_cell)
        observed, counts, ok_test = _cells(fold.validation, v, pairs, config.min_cell)
        eligible &= ok_train & ok_test
        weights = counts / len(v)
        gains.append(
            np.sum(
                weights * ((observed - fold.pooled) ** 2 - (observed - learned) ** 2),
                axis=1,
            )
        )
        projections.append((learned, observed, weights))
    audit["eligible_pairs"] = int(eligible.sum())
    if not eligible.any():
        return audit, [], []
    average = np.mean(gains, axis=0)
    best = int(np.argmax(np.where(eligible, average, -np.inf)))
    audit.update(
        mean_gain=float(average[best]), fold_gains=[float(g[best]) for g in gains]
    )
    if average[best] <= 0:
        return audit, [], []
    locked = [candidates[i].freeze(frame) for i in pairs[best]]
    forecasts = [tuple(row[best] for row in fold) for fold in projections]
    return audit, locked, forecasts
