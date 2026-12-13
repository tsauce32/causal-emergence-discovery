"""Small, deterministic recipes for constructing candidate numeric features."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

_BINARY_OPS = {"difference", "product", "sum"}
_ALL_OPS = _BINARY_OPS | {"identity"}


@dataclass(frozen=True)
class Rule:
    """A feature recipe using one or two named input columns."""

    op: str
    left: str
    right: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in _ALL_OPS:
            raise ValueError(f"unsupported rule operation: {self.op!r}")
        if not isinstance(self.left, str) or not self.left:
            raise ValueError("left must be a non-empty column name")
        if self.op == "identity":
            if self.right is not None:
                raise ValueError("identity rules must not have a right column")
        elif not isinstance(self.right, str) or not self.right:
            raise ValueError(f"{self.op} rules require a non-empty right column")

    @property
    def label(self) -> str:
        if self.op == "identity":
            return self.left
        symbol = {"difference": "-", "product": "*", "sum": "+"}[self.op]
        return f"{self.left} {symbol} {self.right}"

    def to_dict(self) -> dict[str, str | None]:
        return {
            "op": self.op,
            "left": self.left,
            "right": self.right,
            "label": self.label,
        }

    def values(self, data: dict[str, np.ndarray]) -> np.ndarray:
        """Evaluate this rule as a finite one-dimensional float vector."""
        try:
            left = np.asarray(data[self.left], dtype=float)
            right = (
                None
                if self.right is None
                else np.asarray(data[self.right], dtype=float)
            )
        except (TypeError, OverflowError) as exc:
            raise ValueError("rule inputs must be numeric") from exc
        if left.ndim != 1 or (right is not None and right.ndim != 1):
            raise ValueError("rule inputs must be one-dimensional vectors")
        if right is not None and left.shape != right.shape:
            raise ValueError("rule inputs must have matching shapes")
        if not np.all(np.isfinite(left)) or (
            right is not None and not np.all(np.isfinite(right))
        ):
            raise ValueError("rule inputs must contain only finite values")
        if self.op == "identity":
            # Copy to ensure the returned vector is independent of caller data.
            result = left.copy()
        else:
            assert right is not None
            with np.errstate(over="ignore", invalid="ignore"):
                if self.op == "difference":
                    result = left - right
                elif self.op == "product":
                    result = left * right
                else:
                    result = left + right
        if not np.all(np.isfinite(result)):
            raise ValueError("rule arithmetic overflowed or produced non-finite values")
        return np.asarray(result, dtype=float)


def iter_rules(columns: list[str], pairwise: bool = True) -> Iterator[Rule]:
    """Yield identities, followed by deterministic recipes for unordered pairs."""
    if not isinstance(columns, list):
        raise TypeError("columns must be a list of names")
    if any(not isinstance(name, str) or not name for name in columns):
        raise ValueError("column names must be non-empty strings")
    if len(set(columns)) != len(columns):
        raise ValueError("column names must be unique")
    if not isinstance(pairwise, bool):
        raise TypeError("pairwise must be a boolean")
    for name in columns:
        yield Rule("identity", name)
    if pairwise:
        for i, left in enumerate(columns):
            for right in columns[i + 1 :]:
                yield Rule("difference", left, right)
                yield Rule("product", left, right)
                yield Rule("sum", left, right)
