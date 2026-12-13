"""Search for one interpretable baseline rule and check it on new entities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import islice
from math import hypot, isfinite, sqrt

import numpy as np
import pandas as pd

from .panel import build_lagged_table, validate_panel
from .rules import Rule, iter_rules
from .schema import numeric_values, resolve_feature_schema
from .spec import StudySpec
from .validation import build_validation_plan


@dataclass(frozen=True)
class TheoryConfig:
    """With an intervention, compare changes between arms. Otherwise predict levels."""

    outcome: str | None = None
    intervention: str | None = None
    randomized: bool = False
    lag: int = 1
    folds: int = 3
    holdout_fraction: float = 0.25
    seed: int = 17
    min_cell: int = 20
    min_contrast: float = 0.0
    max_expressions: int = 1024
    pairwise: bool = True

    def __post_init__(self):
        if self.randomized and not self.intervention:
            raise ValueError("Randomized analysis requires an explicit intervention.")
        for key, minimum in (
            ("lag", 1),
            ("folds", 2),
            ("min_cell", 2),
            ("max_expressions", 1),
            ("seed", 0),
        ):
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        if not isfinite(self.min_contrast) or self.min_contrast < 0:
            raise ValueError("min_contrast must be finite and nonnegative.")
        if type(self.randomized) is not bool or type(self.pairwise) is not bool:
            raise ValueError("randomized and pairwise must be boolean.")


@dataclass
class _Sample:
    y: np.ndarray
    arm: np.ndarray | None

    def subset(self, idx):
        return _Sample(self.y[idx], None if self.arm is None else self.arm[idx])

    def values(self, mask, minimum):
        cells = (
            [self.y[mask]]
            if self.arm is None
            else [self.y[mask & (self.arm == a)] for a in (0, 1)]
        )
        return cells if all(len(x) >= minimum for x in cells) else None

    def estimate(self, mask, minimum):
        cells = self.values(mask, minimum)
        if cells is None:
            return None
        means = [float(x.mean()) for x in cells]
        estimate = means[0] if self.arm is None else means[1] - means[0]
        se = sqrt(sum(float(x.var(ddof=1)) / len(x) for x in cells))
        return {
            **_interval(estimate, se),
            "counts": [len(x) for x in cells],
            "means": means,
        }


def _interval(value, se):
    bounds = [value - 1.96 * se, value + 1.96 * se]
    if not all(map(isfinite, [value, se, *bounds])):
        raise ValueError("Non-finite estimate. Rescale numeric inputs.")
    return {"estimate": value, "standard_error": se, "approximate_95": bounds}


def _sample(frame, outcome, target, treatment):
    y = numeric_values(frame[target])[0].to_numpy()
    arm = None
    if treatment:
        arm = numeric_values(frame[treatment])[0].to_numpy()
        if not np.isin(arm, [0, 1]).all():
            raise ValueError("Intervention must be complete and coded 0/1 at baseline.")
        y = y - numeric_values(frame[outcome])[0].to_numpy()
    if not np.isfinite(y).all():
        raise ValueError(
            "Analysis outcomes must be complete and finite at the specified waves."
        )
    return _Sample(y, arm)


def _columns(frame, names, fitted=None):
    """Fit medians once per training set. A supplied mapping is frozen."""
    medians = {} if fitted is None else dict(fitted)
    arrays = {}
    for name in names:
        values = numeric_values(frame[name])[0].to_numpy()
        missing = np.isnan(values)
        if fitted is None:
            if missing.all():
                continue
            medians[name] = float(np.median(values[~missing]))
        if name in medians:
            arrays[name] = np.where(missing, medians[name], values)
    return arrays, medians


def _contrast(sample, mask, minimum):
    cells = sample.values(mask, minimum)
    if cells is None:
        return None
    return float(
        cells[0].mean() if sample.arm is None else cells[1].mean() - cells[0].mean()
    )


@dataclass
class _Fold:
    train: _Sample
    validation: _Sample
    x_train: dict
    x_validation: dict
    pooled: float


def _make_folds(frame, names, sample, splits, minimum):
    folds = []
    for split in splits:
        fit, test = list(split.train_indices), list(split.test_indices)
        x, medians = _columns(frame.iloc[fit], names)
        v, _ = _columns(frame.iloc[test], names, medians)
        training = sample.subset(fit)
        pooled = _contrast(training, np.ones(len(fit), bool), minimum)
        if pooled is None:
            raise ValueError("Insufficient arm support in development training data.")
        folds.append(_Fold(training, sample.subset(test), x, v, pooled))
    return folds


def _gain(fold, train_group, val_group, minimum):
    """Compare split and pooled forecasts of exactly the same validation estimands."""
    total = 0.0
    for train_mask, val_mask in ((train_group, val_group), (~train_group, ~val_group)):
        learned = _contrast(fold.train, train_mask, minimum)
        observed = _contrast(fold.validation, val_mask, minimum)
        if learned is None or observed is None:
            return None
        total += float(val_mask.mean()) * (
            (observed - fold.pooled) ** 2 - (observed - learned) ** 2
        )
    if not isfinite(total):
        raise ValueError("Non-finite validation gain. Rescale inputs.")
    return total


def _cut(values, kind):
    return 0.0 if kind == "zero" else float(np.median(values))


def _search(frame, names, sample, splits, config):
    total = len(names) + (
        3 * len(names) * (len(names) - 1) // 2 if config.pairwise else 0
    )
    if len(names) > config.max_expressions:
        raise ValueError(
            "Increase max_expressions to cover all numeric columns or exclude some."
        )
    folds = _make_folds(frame, names, sample, splits, config.min_cell)
    tried = min(total, config.max_expressions)
    scores = []
    for rule in islice(iter_rules(names, config.pairwise), tried):
        if any(
            rule.left not in f.x_train or (rule.right and rule.right not in f.x_train)
            for f in folds
        ):
            continue
        vectors = [(rule.values(f.x_train), rule.values(f.x_validation)) for f in folds]
        for kind in ("zero", "median"):
            gains = []
            for fold, (x, v) in zip(folds, vectors):
                cutoff = _cut(x, kind)
                gain = _gain(fold, x > cutoff, v > cutoff, config.min_cell)
                if gain is None:
                    break
                gains.append(gain)
            if len(gains) == len(folds):
                scores.append(
                    {
                        "expression": rule.to_dict(),
                        "threshold_method": kind,
                        "fold_gains": gains,
                        "mean_gain": float(np.mean(gains)),
                    }
                )
    scores.sort(key=lambda row: row["mean_gain"], reverse=True)
    return {
        "numeric_columns": names,
        "available_expressions": total,
        "tried_expressions": tried,
        "truncated": tried < total,
        "eligible_splits": len(scores),
        "rejected_splits": 2 * tried - len(scores),
        "development_top": scores[:5],
    }


def _lock(frame, sample, search, config):
    ranking = search["development_top"]
    if not ranking or ranking[0]["mean_gain"] <= 0:
        return None
    best = ranking[0]
    expression = best["expression"]
    rule = Rule(expression["op"], expression["left"], expression["right"])
    columns = [rule.left] + ([rule.right] if rule.right else [])
    inputs, medians = _columns(frame, columns)
    raw = rule.values(inputs)
    threshold = _cut(raw, best["threshold_method"])
    group = raw > threshold
    high = _contrast(sample, group, config.min_cell)
    low = _contrast(sample, ~group, config.min_cell)
    if high is None or low is None or high == low:
        return None
    return {
        **best,
        "threshold": threshold,
        "operator": ">",
        "medians": medians,
        "development_difference": high - low,
    }


def _evaluate(frame, outcome, target, config, locked):
    """Never select another rule or another cohort after entering this function."""
    try:
        sample = _sample(frame, outcome, target, config.intervention)
    except ValueError as exc:
        return {"status": "not_evaluable", "reason": str(exc)}
    pooled = sample.estimate(np.ones(len(frame), bool), config.min_cell)
    result = {"pooled": pooled}
    if pooled is None:
        return dict(
            result, status="not_evaluable", reason="Insufficient holdout arm support."
        )
    if locked is None:
        return dict(
            result,
            status="no_rule",
            reason="No eligible split improved on the pooled model in development or survived refitting.",
        )
    expr = locked["expression"]
    rule = Rule(expr["op"], expr["left"], expr["right"])
    values, _ = _columns(frame, list(locked["medians"]), locked["medians"])
    result["imputed_counts"] = {
        name: int(numeric_values(frame[name])[0].isna().sum()) for name in values
    }
    try:
        mask = rule.values(values) > locked["threshold"]
    except ValueError as exc:
        return dict(result, status="not_evaluable", reason=str(exc))
    yes = sample.estimate(mask, config.min_cell)
    no = sample.estimate(~mask, config.min_cell)
    if yes is None or no is None:
        return dict(
            result,
            status="not_evaluable",
            reason="Insufficient holdout support for the locked split.",
        )
    diff = yes["estimate"] - no["estimate"]
    se = hypot(yes["standard_error"], no["standard_error"])
    interval = _interval(diff, se)
    lower, upper = interval["approximate_95"]
    supported = (
        lower > config.min_contrast
        if locked["development_difference"] > 0
        else upper < -config.min_contrast
    )
    return dict(
        result,
        rule_true=yes,
        rule_false=no,
        difference=interval,
        status="supported" if supported else "not_supported",
    )


def _prepare(df, spec, config):
    """Shared cohort, validation plan and eligible baseline inputs for either search."""
    if df.columns.has_duplicates or spec.time_column == spec.id_column:
        raise ValueError(
            "Require distinct columns for each field, including ID and time."
        )
    summary = validate_panel(df, spec)
    if summary.duplicate_entity_times:
        raise ValueError("Duplicate entity times are ambiguous for baseline analysis.")
    outcomes = spec.outcome_columns(list(df.columns))
    outcome = config.outcome or (outcomes[0] if len(outcomes) == 1 else None)
    arm = config.intervention
    reserved = {spec.id_column, spec.time_column, *spec.exclude}
    treatments = spec.intervention_columns(list(df.columns))
    if (
        outcome not in outcomes
        or outcome in reserved
        or outcome in treatments
        or spec.column_spec(outcome).role == "exclude"
        or not spec.column_spec(outcome).can_be_effect()
    ):
        raise ValueError("Choose one eligible declared outcome.")
    if arm is not None and (
        not arm
        or arm not in treatments
        or arm in reserved
        or arm in outcomes
        or spec.column_spec(arm).role == "exclude"
        or not spec.column_spec(arm).can_cause()
    ):
        raise ValueError("Choose a distinct eligible declared intervention.")
    if spec.adjustment and arm:
        raise ValueError(
            "theorize compares unadjusted changes and cannot apply a declared adjustment set."
        )
    if arm and len(treatments) != 1:
        raise ValueError("Response analysis requires one declared intervention.")
    lagged = build_lagged_table(df, spec, outcomes=[outcome], lag=config.lag)
    cohort = lagged.data.drop_duplicates(spec.id_column, keep="first").reset_index(
        drop=True
    )
    plan = build_validation_plan(
        cohort,
        id_column=spec.id_column,
        time_column=spec.time_column,
        target_time_column=lagged.target_time_column,
        folds=config.folds,
        holdout_fraction=config.holdout_fraction,
        seed=config.seed,
    )
    dev = cohort.iloc[list(plan.outer.train_indices)].reset_index(drop=True)
    holdout = cohort.iloc[list(plan.outer.test_indices)].reset_index(drop=True)
    inputs = [
        n
        for n in spec.macro_feature_columns(list(df.columns))
        if n not in treatments and spec.column_spec(n).can_cause()
    ]
    if resolve_feature_schema(dev, [outcome], spec.columns).kind(outcome) != "numeric":
        raise ValueError("The outcome must be numeric.")
    schema = resolve_feature_schema(dev, inputs, spec.columns)
    names = [n for n in inputs if schema.kind(n) == "numeric"]
    if not names:
        raise ValueError("No usable numeric baseline predictors.")
    target = lagged.target_columns[outcome]
    design = (
        "prediction"
        if arm is None
        else ("randomized" if config.randomized else "observational")
    )
    # The plan was built from the baseline cohort, not every lagged transition.
    plan.audit["index_scope"]["outer"] = (
        "positions in the time-sorted first-transition cohort"
    )
    metadata = {
        "estimand": "mean_change_arm_1_minus_0" if arm else "mean_followup",
        "design": design,
        "config": {**asdict(config), "outcome": outcome},
        "emergence_evidence_status": "not_assessed",
        "cohort": {
            "input_entities": summary.entity_count,
            "eligible_entities": len(cohort),
            "development_entities": len(dev),
            "holdout_entities": len(holdout),
            "selection": "first baseline and lagged observation per entity",
        },
        "validation": plan.to_dict(),
    }
    return dev, holdout, names, outcome, target, plan.inner, metadata


def run_theory(
    df: pd.DataFrame, spec: StudySpec, config: TheoryConfig | None = None
) -> dict:
    """Learn one two-group hypothesis with independent development and test entities."""
    config = config or TheoryConfig()
    dev, holdout, names, outcome, target, splits, result = _prepare(df, spec, config)
    try:
        with np.errstate(over="raise", invalid="raise"):
            sample = _sample(dev, outcome, target, config.intervention)
            search = _search(dev, names, sample, splits, config)
            locked = _lock(dev, sample, search, config)
            check = _evaluate(holdout, outcome, target, config, locked)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Numeric overflow. Rescale inputs.") from exc
    result.update(
        {
            "schema_version": "theory-1",
            "status": check["status"],
            "search": search,
            "locked_rule": locked,
            "holdout": check,
        }
    )
    result["narrative"] = render_theory(result)
    return result


def render_theory(result: dict) -> str:
    """Render numbers from the frozen report, without inferring mechanisms."""
    design, cfg, cohort = result["design"], result["config"], result["cohort"]
    held, locked, search = result["holdout"], result["locked_rule"], result["search"]
    outcome = cfg["outcome"]
    lines = [
        f"{outcome} · {design} · {result['status'].replace('_', ' ')}",
        f"Baseline to observation {cfg['lag'] + 1}. Selected on {cohort['development_entities']} entities and checked on {cohort['holdout_entities']} others.",
    ]
    if cohort["eligible_entities"] < cohort["input_entities"]:
        lines.append(
            f"{cohort['input_entities'] - cohort['eligible_entities']} entities lacked the requested follow-up visit."
        )
    if search["truncated"]:
        lines.append(
            f"Budget limited the search to {search['tried_expressions']} of {search['available_expressions']} expressions."
        )
    if design == "prediction":
        quantity = f"mean follow-up {outcome}"
        limit = "This is a predictive association. Shared causes could explain the difference."
    else:
        arm = cfg["intervention"]
        quantity = f"difference in mean {outcome} change ({arm}=1 minus {arm}=0)"
        limit = (
            "Effect interpretation assumes the declared individual randomization, pre-treatment inputs, independent entities and unbiased follow-up. The mechanism is unknown."
            if design == "randomized"
            else "These are unadjusted observational comparisons. Selection or confounding could explain them. No causal effect is identified."
        )
    if held.get("pooled"):
        lines.append(
            f"Across held-out entities the {quantity} was {held['pooled']['estimate']:+.3g}."
        )
    if locked:
        expr = locked["expression"]
        condition = (
            f"{expr['left']} > {expr['right']}"
            if expr["op"] == "difference" and locked["threshold"] == 0
            else f"{expr['label']} > {locked['threshold']:.6g}"
        )
        lines.append(f"The development data selected the rule {condition}.")
        if "difference" in held:
            diff = held["difference"]
            lo, hi = diff["approximate_95"]
            lines.append(
                f"Where the rule held, the estimate was {held['rule_true']['estimate']:+.3g}, compared with {held['rule_false']['estimate']:+.3g} elsewhere."
            )
            lines.append(
                f"The contrast was {diff['estimate']:+.3g} (approximate 95% interval {lo:+.3g} to {hi:+.3g})."
            )
            if result["status"] == "supported":
                direction = "higher" if diff["estimate"] > 0 else "lower"
                if design == "randomized":
                    a, b = (
                        held["rule_true"]["approximate_95"],
                        held["rule_false"]["approximate_95"],
                    )
                    if (a[0] > 0 and b[1] < 0) or (a[1] < 0 and b[0] > 0):
                        lines.append(
                            "The estimated effects have opposite signs. A single average can obscure this pattern."
                        )
                lines.append(
                    f"Test in a new cohort whether the {quantity} is again {direction} where {condition}."
                )
            else:
                lines.append(
                    "The held-out comparison did not establish the predicted direction beyond the chosen margin."
                )
    if any(held.get("imputed_counts", {}).values()):
        lines.append(
            "Some held-out rule inputs were replaced with development medians. See imputed_counts in the report."
        )
    if "reason" in held:
        lines.append(held["reason"])
    lines.append(limit)
    return "\n".join(lines)
