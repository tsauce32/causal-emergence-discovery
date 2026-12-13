from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from causal_emergence_discovery.rules import Rule, iter_rules


def test_rule_values_and_serialized_description():
    data = {"demand": np.array([5.0, 8.0]), "capacity": np.array([3.0, 10.0])}
    rule = Rule("difference", "demand", "capacity")

    np.testing.assert_array_equal(rule.values(data), [2.0, -2.0])
    assert rule.label == "demand - capacity"
    assert rule.to_dict() == {
        "op": "difference",
        "left": "demand",
        "right": "capacity",
        "label": "demand - capacity",
    }
    with pytest.raises(FrozenInstanceError):
        rule.op = "sum"


@pytest.mark.parametrize(
    ("rule", "expected", "label"),
    [
        (Rule("identity", "x"), [1.0, 2.0], "x"),
        (Rule("product", "x", "y"), [3.0, 8.0], "x * y"),
        (Rule("sum", "x", "y"), [4.0, 6.0], "x + y"),
    ],
)
def test_supported_recipe_operations(rule, expected, label):
    data = {"x": np.array([1.0, 2.0]), "y": np.array([3.0, 4.0])}
    before = {key: value.copy() for key, value in data.items()}

    result = rule.values(data)

    np.testing.assert_array_equal(result, expected)
    assert rule.label == label
    for key, value in data.items():
        np.testing.assert_array_equal(value, before[key])
    if rule.op == "identity":
        result[0] = 99.0
        assert data["x"][0] == 1.0


def test_iter_rules_yields_identities_then_ordered_pair_recipes():
    rules = list(iter_rules(["a", "b", "c"]))
    assert [(rule.op, rule.left, rule.right) for rule in rules] == [
        ("identity", "a", None),
        ("identity", "b", None),
        ("identity", "c", None),
        ("difference", "a", "b"),
        ("product", "a", "b"),
        ("sum", "a", "b"),
        ("difference", "a", "c"),
        ("product", "a", "c"),
        ("sum", "a", "c"),
        ("difference", "b", "c"),
        ("product", "b", "c"),
        ("sum", "b", "c"),
    ]
    assert [rule.op for rule in iter_rules(["x", "y"], pairwise=False)] == [
        "identity",
        "identity",
    ]


@pytest.mark.parametrize(
    "args",
    [
        ("quotient", "x", "y"),
        ("identity", "x", "y"),
        ("sum", "x", None),
        ("sum", "", "y"),
    ],
)
def test_rejects_malformed_recipes(args):
    with pytest.raises(ValueError):
        Rule(*args)


@pytest.mark.parametrize(
    "columns",
    [["x", "x"], [""], ["x", 2], "x"],
)
def test_rejects_malformed_column_lists(columns):
    with pytest.raises((TypeError, ValueError)):
        list(iter_rules(columns))


@pytest.mark.parametrize(
    "data",
    [
        {"x": np.array([1.0, np.inf]), "y": np.ones(2)},
        {"x": np.array([[1.0, 2.0]]), "y": np.ones(2)},
        {"x": np.array([1.0, 2.0]), "y": np.array([1.0])},
    ],
)
def test_rejects_nonfinite_or_incompatible_inputs(data):
    with pytest.raises(ValueError):
        Rule("sum", "x", "y").values(data)


def test_rejects_arithmetic_overflow():
    limit = np.finfo(float).max
    with pytest.raises(ValueError, match="overflowed"):
        Rule("product", "x", "y").values({"x": np.array([limit]), "y": np.array([2.0])})


def test_missing_data_column_keeps_key_error_for_caller():
    with pytest.raises(KeyError):
        Rule("identity", "x").values({})
