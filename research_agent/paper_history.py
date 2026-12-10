"""Import explicitly selected archived evidence into a desktop paper project."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .paper_review_bridge import _identifier


class Archive:
    def __init__(self, db):
        self.db = db

    def get(self, kind, key):
        row = self.db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        if row is None:
            raise ValueError(f"Missing archived record {kind}/{key}")
        return json.loads(row[0])

    def all(self, kind):
        return [json.loads(row[0]) for row in self.db.execute("SELECT payload FROM records WHERE kind=? ORDER BY id", (kind,))]


def _insert(store, kind, row):
    from research_knowledge.insights import signature

    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, row["id"])).fetchone()
        if existing is None:
            store.put_in(db, kind, row)
        elif signature(json.loads(existing[0])) != signature(row):
            raise ValueError(f"Destination contains a different {kind}/{row['id']}")


def import_history(root, competition, database, source_project):
    from research_knowledge.candidate_lineage import record_attempt, register_candidate, source_record
    from research_knowledge.insights import signature
    from research_knowledge.paper_service import project_id, project_store
    from research_knowledge.round_memory import bind_knowledge, index_project
    from research_knowledge.store import Store

    root = Path(root).resolve()
    folder = root / _identifier(competition)
    if folder.resolve() != folder:
        raise ValueError("Paper project path differs from its expected location")
    target_project = project_id(competition)
    database = Path(database).resolve(strict=True)
    observations, evidence, papers = {}, {}, {}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        archive = Archive(db)
        candidates = [row for row in archive.all("idea_candidate") if row["project_id"] == source_project]
        if not candidates:
            raise ValueError("No candidates found for the explicitly selected archive project")
        by_id = {row["id"]: row for row in candidates}
        if any(set(row["parents"]) - by_id.keys() for row in candidates):
            raise ValueError("Candidate history contains a parent outside the selected project")

        def collect(ref, checksum):
            row = source_record(archive, ref, source_project)
            if signature(row) != checksum:
                raise ValueError(f"Archived reference has changed: {row['id']}")
            if ref["kind"] == "evidence":
                paper = archive.get("paper", row["paper_id"])
                if not row.get("text", "").strip() or not isinstance(row.get("page"), int):
                    raise ValueError(f"Missing archived passage or page: {row['id']}")
                papers[paper["id"]] = paper
                evidence[row["id"]] = row
            elif ref["kind"] == "experiment_memory":
                observations[row["id"]] = row
            else:
                raise ValueError(f"Unsupported archived source kind: {ref['kind']}")

        for candidate in candidates:
            for ref in candidate["sources"]:
                collect(ref, ref["source_sha256"])
        attempts = [row for row in archive.all("idea_attempt")
                    if row["project_id"] == source_project and row["candidate_id"] in by_id]
        for attempt in attempts:
            collect(attempt["source"], attempt["source_sha256"])

    store = project_store(Store(folder), {"project_id": target_project})
    for kind, records in (("paper", papers), ("evidence", evidence)):
        for row in records.values():
            _insert(store, kind, row)
    mapped = {}
    for key, row in observations.items():
        new_id = "EM-" + signature([target_project, source_project, key])[:24]
        _insert(store, "experiment_memory", dict(row, id=new_id, project_id=target_project,
                archive_source={"project_id": source_project, "record_id": key, "sha256": signature(row)}))
        bind_knowledge(store, target_project, "experiment_memory", new_id)
        mapped[key] = new_id

    pending = candidates.copy()
    while pending:
        ready = [row for row in pending if all(parent in mapped for parent in row["parents"])]
        if not ready:
            raise ValueError("Archived candidate ancestry contains a cycle")
        for row in ready:
            refs = [
                {**{k: v for k, v in ref.items() if k not in {"source_sha256", "origin"}},
                 "id": mapped.get(ref["id"], ref["id"])}
                for ref in row["sources"]
            ]
            fields = ("title", "proposed_change", "mechanism", "conditions", "target_element",
                      "motivation", "target_system", "change_reason")
            candidate = register_candidate(
                store, project_id=target_project, key=f"archive:{source_project}:{row['id']}",
                sources=refs, parents=[mapped[parent] for parent in row["parents"]],
                decision_context={"archive_source": {"project_id": source_project, "record_id": row["id"],
                                                      "sha256": signature(row)}, "original": row.get("decision_context")},
                **{field: row[field] for field in fields},
            )
            mapped[row["id"]] = candidate["id"]
            # Existing immutable candidates can predate a binding (for example
            # if a previous import stopped immediately after registration).
            bind_knowledge(store, target_project, "idea_candidate", candidate["id"])
            pending.remove(row)
    for row in attempts:
        source = dict(row["source"], id=mapped[row["source"]["id"]])
        record_attempt(store, candidate_id=mapped[row["candidate_id"]],
                       attempt_key=f"archive:{source_project}:{row['id']}",
                       outcome=row["outcome"], source=source, conditions=row["conditions"])
    store.rebuild_index()
    index = index_project(store, target_project)
    return {"competition": competition, "project_id": target_project, "source_project": source_project,
            "papers": len(papers), "passages": len(evidence), "observations": len(observations),
            "candidates": len(candidates), "attempts": len(attempts), "indexed_cards": index["indexed_cards"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--competition", required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--source-project", required=True)
    args = parser.parse_args()
    print(json.dumps(import_history(args.review_root, args.competition, args.database, args.source_project),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
