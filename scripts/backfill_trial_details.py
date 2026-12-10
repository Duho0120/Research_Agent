"""Rebuild detail records for one competition without rerunning any experiment."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.paths import experiment_dir
from research_agent.trial_detail_record import write_trial_detail_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.competition):
        parser.error("Invalid competition")
    root = experiment_dir(args.competition)
    if not root.is_dir():
        raise SystemExit("Competition directory not found")
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not re.fullmatch(r"trial_\d+", directory.name):
            continue
        record = write_trial_detail_record(args.competition, directory.name)
        rows = record["token_usage"]
        print(json.dumps({"competition": args.competition, "trial_id": directory.name,
                          "recorded_calls": len(rows),
                          "input_tokens": sum(row.get("input_tokens") or 0 for row in rows),
                          "output_tokens": sum(row.get("output_tokens") or 0 for row in rows),
                          "total_tokens": sum(row.get("total_tokens") or 0 for row in rows),
                          "estimated_cost_usd": record["cost_estimate"]["priced_usd"],
                          "unpriced_calls": record["cost_estimate"]["unpriced_calls"],
                          "pricing_date": record["cost_estimate"]["pricing_date"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
