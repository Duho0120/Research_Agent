"""Refresh only leaderboard metadata, without executing or submitting trials."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_agent.paths import experiment_dir
from research_agent.trial_ranking import get_trial_ranking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--competition', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[\w-]+', args.competition):
        parser.error('Invalid competition')
    for directory in sorted(experiment_dir(args.competition).iterdir()):
        if directory.is_dir() and re.fullmatch(r'trial_\d+', directory.name):
            try:
                result = get_trial_ranking(args.competition, directory.name, refresh=True)
                print(json.dumps({'trial_id': directory.name, **result}), flush=True)
            except FileNotFoundError:
                continue


if __name__ == '__main__':
    main()
