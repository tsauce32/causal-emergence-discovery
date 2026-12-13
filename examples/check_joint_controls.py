"""Reproduce a five-case simulation of the complete joint workflow."""

import argparse
import json
from collections import Counter

from generate_joint_panel import CASES, build_panel, build_spec

from causal_emergence_discovery import StudySpec, TheoryConfig, run_joint


def controls(replicates, start_seed):
    config = TheoryConfig(intervention="assigned", randomized=True)
    spec = StudySpec.from_dict(build_spec())
    for case in CASES:
        statuses = Counter()
        preferred = Counter()
        pairs = interaction = forward = reverse = 0
        for seed in range(start_seed, start_seed + replicates):
            result = run_joint(build_panel(case, seed), spec, config)
            statuses[result["status"]] += 1
            if result["theories"]:
                preferred[result["theories"]["preferred"]] += 1
            if result["status"] in ("no_rule", "not_evaluable"):
                continue
            interaction += int(
                result["holdout"]["contrasts"]["interaction"]["excludes_zero"]
            )
            labels = {
                key: rule["expression"]["label"]
                for key, rule in zip("AB", result["locked_rules"])
            }
            if set(labels.values()) == {"support", "demand - capacity"}:
                pairs += 1
                for link in result["relationships"]:
                    if link["status"] == "supported":
                        if labels[link["target"]] == "support":
                            forward += 1
                        else:
                            reverse += 1
        yield {
            "case": case,
            "replicates": replicates,
            "start_seed": start_seed,
            "joint_status": statuses,
            "development_preference": preferred,
            "interaction_excludes_zero": interaction,
            "evaluable_planted_pair": pairs,
            "forward_on_planted_pair": forward,
            "reverse_on_planted_pair": reverse,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=24000)
    args = parser.parse_args()
    if args.replicates < 1 or args.start_seed < 0:
        parser.error("Require at least one replicate and a nonnegative seed.")
    for summary in controls(args.replicates, args.start_seed):
        print(json.dumps(summary), flush=True)
