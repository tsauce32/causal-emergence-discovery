"""Repeat the theory demo with positive, constant and null effect controls."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from generate_theory_panel import build_panel, build_spec

from causal_emergence_discovery import StudySpec, TheoryConfig, run_theory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=10000)
    args = parser.parse_args()
    if args.replicates < 1 or args.start_seed < 0:
        parser.error("Use positive replicates and a nonnegative start seed.")
    config = TheoryConfig(intervention="assigned", randomized=True)
    summaries = {}
    for case in ("crossover", "constant", "null"):
        statuses = Counter()
        supported_rules = Counter()
        for seed in range(args.start_seed, args.start_seed + args.replicates):
            result = run_theory(
                build_panel(case, seed),
                StudySpec.from_dict(build_spec(case, seed)),
                config,
            )
            statuses[result["status"]] += 1
            if result["status"] == "supported":
                rule = result["locked_rule"]
                supported_rules[
                    f"{rule['expression']['label']} / {rule['threshold_method']}"
                ] += 1
        summaries[case] = {"statuses": statuses, "supported_rules": supported_rules}
    print(json.dumps({**vars(args), "cases": summaries}, indent=2))


if __name__ == "__main__":
    main()
