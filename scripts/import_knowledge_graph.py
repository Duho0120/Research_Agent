"""Place a Knowledge candidate-graph export in a local app's data directory."""

import argparse
import json
from pathlib import Path
import re
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--competition", required=True)
    parser.add_argument("--graph", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.competition):
        parser.error("Invalid competition identifier")
    graph = json.loads(args.graph.read_text(encoding="utf-8-sig"))
    if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        parser.error("Expected a Knowledge candidate-graph export")
    root = args.data_dir.resolve()
    folder = root / "paper_review" / args.competition
    if folder.resolve() != folder:
        parser.error("Graph directory resolves outside its expected location")
    target = folder / "knowledge_graph.json"
    payload = json.dumps({"competition": args.competition, "graph": graph}, ensure_ascii=False)
    if len(payload) > 4_000_000:
        parser.error("Graph exceeds the local app size limit")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
        staged = Path(stream.name)
        stream.write(payload)
    try:
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    print(target)


if __name__ == "__main__":
    main()
