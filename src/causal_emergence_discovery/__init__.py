"""Tools for discovering macro-causal structure in longitudinal tables."""

from causal_emergence_discovery.constructs import discover_constructs, score_constructs
from causal_emergence_discovery.discovery import DiscoveryConfig, run_discovery
from causal_emergence_discovery.falsification import falsify_graph
from causal_emergence_discovery.graph import discover_graph
from causal_emergence_discovery.joint import run_joint
from causal_emergence_discovery.macro import MacroRefitTopologyError
from causal_emergence_discovery.panel import (
    LaggedDataset,
    build_lagged_table,
    validate_panel,
)
from causal_emergence_discovery.scoring import (
    SCORE_SCHEMA_VERSION,
    MacroScore,
    MacroScoreRefitError,
    PairedPredictiveScores,
)
from causal_emergence_discovery.spec import (
    AdjustmentSpec,
    ColumnSpec,
    StudySpec,
    load_spec,
)
from causal_emergence_discovery.theory import TheoryConfig, run_theory
from causal_emergence_discovery.validation import (
    DataSplit,
    ValidationPlan,
    build_validation_plan,
)

__version__ = "0.2.0"

__all__ = [
    "SCORE_SCHEMA_VERSION",
    "AdjustmentSpec",
    "ColumnSpec",
    "DataSplit",
    "DiscoveryConfig",
    "LaggedDataset",
    "MacroRefitTopologyError",
    "MacroScore",
    "MacroScoreRefitError",
    "PairedPredictiveScores",
    "StudySpec",
    "TheoryConfig",
    "ValidationPlan",
    "__version__",
    "build_lagged_table",
    "build_validation_plan",
    "discover_constructs",
    "discover_graph",
    "falsify_graph",
    "score_constructs",
    "load_spec",
    "run_discovery",
    "run_joint",
    "run_theory",
    "validate_panel",
]
