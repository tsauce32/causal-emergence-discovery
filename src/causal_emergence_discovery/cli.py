"""Command-line interface for causal-emergence-discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from causal_emergence_discovery.constructs import discover_constructs, score_constructs
from causal_emergence_discovery.discovery import DiscoveryConfig, run_discovery
from causal_emergence_discovery.falsification import falsify_graph
from causal_emergence_discovery.graph import discover_graph
from causal_emergence_discovery.joint import run_joint
from causal_emergence_discovery.panel import load_panel_csv, validate_panel
from causal_emergence_discovery.spec import StudySpec, load_spec
from causal_emergence_discovery.theory import TheoryConfig, run_theory


def validate_command(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    df = load_panel_csv(args.csv, spec=spec)
    summary = validate_panel(df, spec)
    print(f"PASS {args.csv}")
    print(f"rows: {summary.row_count}")
    print(f"entities: {summary.entity_count}")
    print(f"columns: {len(summary.observed_columns)}")
    for warning in summary.warnings:
        print(f"warning: {warning}")
    return 0


def discover_command(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    df = load_panel_csv(args.csv, spec=spec)
    config = DiscoveryConfig(
        outcome=args.outcome,
        lag=args.lag,
        max_states=args.max_states,
        paths=args.paths,
        branching_factor=args.branching_factor,
        folds=args.folds,
        top_k=args.top_k,
        validation_mode=args.validation_mode,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    result = run_discovery(df, spec, config)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _print_summary(result)
    return 0


def theorize_command(args: argparse.Namespace) -> int:
    config = TheoryConfig(
        outcome=args.outcome, intervention=args.intervention, randomized=args.randomized,
        lag=args.lag, folds=args.folds, holdout_fraction=args.holdout_fraction,
        seed=args.seed, min_cell=args.min_cell, min_contrast=args.min_contrast,
        max_expressions=args.max_expressions, pairwise=not args.univariate,
    )
    if args.spec:
        if args.id_column or args.time_column:
            raise ValueError("Choose the ID and time columns in the supplied study spec.")
        spec = load_spec(args.spec)
    else:
        if not (args.id_column and args.time_column and args.outcome):
            raise ValueError("Supply a study spec or --id-column, --time-column and --outcome.")
        spec = StudySpec.from_dict({
            "dataset": {"id_column": args.id_column, "time_column": args.time_column},
            "outcomes": [args.outcome],
            "interventions": [args.intervention] if args.intervention else [],
        })
    if args.joint_width is not None and not args.joint:
        raise ValueError("--joint-width requires --joint.")
    df = load_panel_csv(args.csv, spec)
    if args.joint:
        width = args.joint_width if args.joint_width is not None else 80
        result = run_joint(df, spec, config, width=width)
    else:
        result = run_theory(df, spec, config)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        destination = Path(args.output)
        if any(destination.resolve() == Path(p).resolve() for p in (args.csv, args.spec) if p):
            raise ValueError("Choose an output path distinct from the inputs.")
        destination.write_text(payload + "\n", encoding="utf-8")
    print(payload if args.json else result["narrative"])
    return 0


def constructs_command(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    df = load_panel_csv(args.csv, spec)
    if args.falsify and not args.graph:
        raise ValueError("--falsify requires --graph.")
    if args.validation and not args.falsify:
        raise ValueError("--validation requires --falsify.")
    paths = [Path(p).resolve() for p in (args.csv, args.spec, args.output, args.scores, args.validation) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("Choose distinct input and output paths.")
    if args.falsify:
        validation = load_panel_csv(args.validation, spec) if args.validation else None
        result = falsify_graph(df, spec, validation=validation)
    else:
        result = discover_graph(df, spec) if args.graph else discover_constructs(df, spec)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.scores:
        score_constructs(df, result).to_csv(args.scores, index=False)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload if args.json else result["narrative"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ced",
        description="Rank candidate macro representations of longitudinal tabular data.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Validate a CSV and study spec.")
    validate_parser.add_argument("csv")
    validate_parser.add_argument("spec")
    validate_parser.set_defaults(func=validate_command)

    discover_parser = subparsers.add_parser("discover", help="Run outcome-oriented discovery.")
    discover_parser.add_argument("csv")
    discover_parser.add_argument("spec")
    discover_parser.add_argument("--outcome", default=None)
    discover_parser.add_argument("--lag", type=int, default=1)
    discover_parser.add_argument("--max-states", type=int, default=6)
    discover_parser.add_argument("--paths", type=int, default=10)
    discover_parser.add_argument("--branching-factor", type=int, default=2)
    discover_parser.add_argument("--folds", type=int, default=5)
    discover_parser.add_argument("--top-k", type=int, default=10)
    discover_parser.add_argument(
        "--validation-mode", choices=("entity_holdout", "forward_time", "within_entity_interpolation"),
        default="entity_holdout", help="Predictive estimand: new entities, future periods, or observed-entity interpolation.",
    )
    discover_parser.add_argument("--holdout-fraction", type=float, default=0.2)
    discover_parser.add_argument("--seed", type=int, default=0)
    discover_parser.add_argument("--json", action="store_true", help="Print the full JSON result.")
    discover_parser.add_argument("--output", help="Write the full JSON result to a file.")
    discover_parser.set_defaults(func=discover_command)

    theory = subparsers.add_parser("theorize", help="Find baseline rules and test them on new entities.")
    theory.add_argument("csv")
    theory.add_argument("spec", nargs="?", help="Study JSON. Alternatively set ID, time and outcome below.")
    theory.add_argument("--id-column")
    theory.add_argument("--time-column")
    theory.add_argument("--outcome")
    theory.add_argument("--intervention", help="Compare changes by binary assignment instead of predicting levels.")
    theory.add_argument("--randomized", action="store_true",
                        help="Declare individual randomization with pre-treatment baseline inputs.")
    theory.add_argument("--joint", action="store_true",
                        help="Search two binary rules together and check rival explanations.")
    theory.add_argument("--joint-width", type=int,
                        help="Maximum shortlisted splits for --joint (2 to 256, default 80).")
    theory.add_argument("--univariate", action="store_true", help="Disable pairwise expressions.")
    theory.add_argument("--max-expressions", type=int, default=1024)
    theory.add_argument("--min-cell", type=int, default=20, help="Minimum entities per group and arm.")
    theory.add_argument("--min-contrast", type=float, default=0.0, help="Required margin in outcome units.")
    theory.add_argument("--lag", type=int, default=1, help="Follow-up in observations from baseline.")
    theory.add_argument("--folds", type=int, default=3)
    theory.add_argument("--holdout-fraction", type=float, default=0.25)
    theory.add_argument("--seed", type=int, default=17)
    theory.add_argument("--json", action="store_true", help="Print the evidence report as JSON.")
    theory.add_argument("--output", help="Write the evidence report as JSON.")
    theory.set_defaults(func=theorize_command)
    constructs = subparsers.add_parser("constructs", help="Find groups of numeric measurements.")
    constructs.add_argument("csv")
    constructs.add_argument("spec")
    constructs.add_argument("--output", help="Write groups and frozen scoring weights as JSON.")
    constructs.add_argument("--scores", help="Write scores for each entity and wave as CSV.")
    constructs.add_argument("--graph", action="store_true", help="Screen one-wave links on balanced panels.")
    constructs.add_argument("--falsify", action="store_true", help="Challenge graph hypotheses on separate entities.")
    constructs.add_argument("--validation", help="Separate validation panel, otherwise reserve 25% per environment.")
    constructs.add_argument("--json", action="store_true")
    constructs.set_defaults(func=constructs_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _print_summary(result: dict[str, object]) -> None:
    config = result["config"]
    panel = result["panel"]
    columns = result["columns"]
    top_macros = result["top_macros"]
    print("causal-emergence discovery")
    print(f"status: {result['status']}")
    print(f"rows: {panel['row_count']}  entities: {panel['entity_count']}")
    print(f"outcome: {config['outcome']}  lag: {config['lag']}  target: {columns['target']}")
    if "validation_mode" in config:
        fraction = config.get("holdout_fraction")
        holdout_text = "n/a" if fraction is None else f"{fraction:.0%}"
        print(f"validation: {config['validation_mode']}  outer holdout: {holdout_text}")
    print(f"candidate macro features: {len(columns['macro_features'])}")
    rejected_count = sum(
        len(search.get("rejected_candidates", []))
        for search in result.get("searches", [])
    )
    if rejected_count:
        print(f"rejected macro candidates (unsupported refit topology): {rejected_count}")
    feature_schema = result.get("feature_schema")
    if isinstance(feature_schema, dict):
        for name, item in feature_schema.items():
            if not isinstance(item, dict):
                continue
            missing = item.get("missing_outer_values", 0)
            invalid = item.get("invalid_outer_values", 0)
            unknown = item.get("unknown_outer_categories", 0)
            if missing or invalid or unknown:
                print(
                    f"outer feature {name}: kind={item.get('kind', 'unknown')} "
                    f"source={item.get('source', 'unknown')} missing={missing} "
                    f"invalid_numeric={invalid} unknown_categories={unknown}"
                )
    if top_macros:
        best = top_macros[0]
        ranking_score = best.get("ranking_score", best.get("score"))
        score_text = "n/a" if ranking_score is None else f"{ranking_score:.4f}"
        print(
            "best macro: "
            f"{best['macro_name']} "
            f"ranking_score={score_text} "
            f"states={best['state_count']}"
        )
        ranking_components = best.get("ranking_components")
        if ranking_components:
            component_text = ", ".join(
                f"{name}={value:.4f}" for name, value in ranking_components.items()
            )
            print(f"  ranking components: {component_text}")
        if best.get("macro_r2") is not None and best.get("micro_r2") is not None:
            print(
                "  raw predictive R2: "
                f"macro={best['macro_r2']:.4f}, micro={best['micro_r2']:.4f}"
            )
        difference = best.get("predictive_r2_difference")
        if difference is not None:
            print(
                "  predictive R2 difference (macro - micro, mean paired fold gap): "
                f"{difference:.4f}"
            )
        if best.get("predictive_evaluation_scope") is not None:
            print(f"  predictive evaluation scope: {best['predictive_evaluation_scope']}")
        if best.get("emergence_evidence_status") is not None:
            print(f"  emergence evidence: {best['emergence_evidence_status']}")
        validation_specificity = best.get("validation_specificity")
        if validation_specificity is not None:
            print(
                "  validation specificity "
                f"({best['specificity_definition']}): {validation_specificity:.4f}"
            )
        outcome_specificity = best.get("outcome_specificity")
        if outcome_specificity is not None:
            print(
                "  descriptive in-sample outcome specificity: "
                f"{outcome_specificity:.4f}"
            )
    evaluation = result.get("outer_evaluation")
    if evaluation is not None:
        evaluation_status = evaluation.get("status", "evaluated")
        macro_r2 = evaluation.get("macro_r2")
        micro_r2 = evaluation.get("micro_r2")
        if macro_r2 is None or micro_r2 is None:
            reason = evaluation.get("reason", evaluation.get("unavailable_reason"))
            if evaluation_status == "not_evaluable":
                suffix = f" reason={reason}" if reason else ""
                finite = evaluation.get("finite_test_targets")
                rows = evaluation.get("test_rows")
                if finite is not None and rows is not None:
                    suffix += f" finite_test_targets={finite}/{rows}"
                print(f"untouched holdout: not_evaluable{suffix}")
            else:
                suffix = f" reason={reason}" if reason else ""
                print(f"untouched holdout: status={evaluation_status}{suffix}")
            support = evaluation.get("target_support")
            if isinstance(support, dict):
                reserved = support.get("reserved_rows", support.get("reserved"))
                eligible = support.get("eligible_rows", support.get("eligible"))
                if reserved is not None or eligible is not None:
                    print(f"  holdout target support: reserved={reserved}, eligible={eligible}")
        else:
            rows = evaluation.get("test_rows", "n/a")
            difference = evaluation.get("predictive_r2_difference")
            difference_text = "" if difference is None else f", macro-micro={difference:.4f}"
            print(
                f"untouched holdout: macro_r2={macro_r2:.4f}, "
                f"micro_r2={micro_r2:.4f}{difference_text}, rows={rows}"
            )
    pathways = result["candidate_pathways"]
    if pathways:
        adjustment = result.get("adjustment") or {}
        estimand = adjustment.get("estimand")
        if estimand is not None:
            print(f"pathway regression estimand: {estimand}")
        uncertainty = adjustment.get("uncertainty") or {}
        if uncertainty.get("panel_uncertainty_status") == "unsupported":
            print("pathway uncertainty: IID OLS; panel-robust uncertainty unsupported")
        print("candidate pathways:")
        for pathway in pathways[:5]:
            coefficient = pathway["coefficient"]
            coefficient_text = "n/a" if coefficient is None else f"{coefficient:.4f}"
            print(
                f"  {pathway['intervention']} -> {columns['target']}: "
                f"associational coef={coefficient_text} "
                f"status={pathway.get('status', 'unknown')}"
            )
            design_rank = pathway.get("design_rank", pathway.get("rank"))
            design_columns = pathway.get("design_columns")
            if design_rank is not None and design_columns is not None:
                residual_df = pathway.get("residual_df")
                diagnostic = f"rank={design_rank}/{design_columns} residual_df={residual_df}"
                aliased = pathway.get("aliased_terms") or []
                if aliased:
                    diagnostic += f" aliased={','.join(map(str, aliased))}"
                print(f"    design: {diagnostic}")
            for term in pathway.get("terms", []):
                if not isinstance(term, dict):
                    continue
                term_coefficient = term.get("coefficient")
                term_text = "n/a" if term_coefficient is None else f"{term_coefficient:.4f}"
                label = term.get("feature_name", term.get("term", pathway['intervention']))
                contrast = ""
                if term.get("kind") == "categorical":
                    contrast = (
                        f" level={_format_category(term.get('level'))}"
                        f" vs reference={_format_category(term.get('reference_level'))}"
                    )
                print(
                    f"    term {label}{contrast}: coef={term_text} "
                    f"status={term.get('status', 'unknown')} "
                    f"uncertainty={term.get('uncertainty_status', 'unavailable')}"
                )
    for warning in result["warnings"]:
        print(f"warning: {warning}")


def _format_category(category: object) -> str:
    if isinstance(category, dict):
        if category.get("is_missing"):
            return "<missing>"
        return str(category.get("value"))
    return str(category)


if __name__ == "__main__":
    raise SystemExit(main())
