"""Local shared paper excerpts and read-only links to other experiments."""
from __future__ import annotations

from contextlib import closing
import argparse
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from .paper_history import _insert


def publish_excerpt(root, project, evidence_id, public_url):
    """Explicit local curation of one publicly sourced excerpt."""
    from research_knowledge.store import Store

    url = urlsplit(public_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        raise ValueError("An explicit public HTTPS source is required")
    evidence = project.get("evidence", evidence_id)
    if evidence.get("superseded") or evidence["kind"] not in {"text", "passage"} or not evidence["text"].strip():
        raise ValueError("Only current paper text can be shared")
    paper = project.get("paper", evidence["paper_id"])
    catalog = Store(root / "_shared_papers")
    _insert(catalog, "paper", paper)
    _insert(catalog, "evidence", evidence)
    _insert(catalog, "public_excerpt", {"id": evidence_id, "url": public_url, "paper_id": paper["id"]})
    catalog.rebuild_index()


def add_shared_sources(root, project, packet, *, query_context=""):
    from research_knowledge.need_workflow import _evidence_source, _seal
    from research_knowledge.store import Store, uid

    if any(source["kind"] in {"paper_evidence", "paper_claim"} for source in packet["sources"]):
        return packet
    path = root / "_shared_papers"
    if not (path / "knowledge.sqlite3").is_file():
        return packet
    catalog = Store(path)
    sources = [];rejected=[]
    for hit in catalog.search(packet["query"], limit=4):
        try:
            public = catalog.get("public_excerpt", hit["id"])
        except ValueError:
            continue
        evidence = catalog.get("evidence", hit["id"])
        if evidence.get("superseded") or len(evidence["text"]) > 4000:
            continue
        paper = catalog.get("paper", public["paper_id"])
        from .paper_search_context import relevance
        match=relevance(packet['query']+' '+query_context,evidence['text']+' '+paper.get('filename',''))
        if not match['accepted']:
            rejected.append({'id':evidence['id'],'paper':paper.get('filename'),'reason':'현재 질문과 연결되는 근거 부족','matches':match['matches']})
            continue
        _insert(project, "paper", paper)
        _insert(project, "evidence", evidence)
        source = _evidence_source(project, evidence["id"])
        source.update(origin="shared_public_excerpt", public_url=public["url"], paper_filename=paper["filename"], relevance=match)
        sources.append(source)
        if len(sources) == 2:
            break
    if not sources and not rejected:
        return packet
    expanded = {k: v for k, v in packet.items() if k != "record_sha256"}
    expanded.update(id=uid("NP"), sources=[*packet["sources"], *sources],shared_retrieval_selection={"rejected":rejected,"accepted":len(sources)})
    return _seal(project, "need_packet", expanded)


def other_experiment_links(root, competition, query, current_conditions):
    """Find local observation references without merging them into another project."""
    from research_knowledge.context_review import compare
    from research_knowledge.paper_service import project_id
    from research_knowledge.round_memory import query_terms

    terms = query_terms(query)[:20]
    if not terms or not current_conditions:
        return []
    expression = " OR ".join('"' + term.replace('"', '""') + '"*' for term in terms)
    hits = []
    for folder in sorted(root.iterdir()):
        if folder.name == competition or folder.name.startswith("_") or not re.fullmatch(r"[a-zA-Z0-9_-]+", folder.name):
            continue
        project = project_id(folder.name)
        database = folder / "projects" / project / "knowledge.sqlite3"
        if not database.is_file() or database.resolve() != database:
            continue
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
                continue
            rows = db.execute("""
                SELECT original.payload, bm25(memory_fts) AS rank FROM memory_fts
                JOIN records card ON card.kind='memory_card' AND card.id=memory_fts.id
                JOIN records original ON original.kind=json_extract(card.payload,'$.source_kind')
                  AND original.id=json_extract(card.payload,'$.source_id')
                WHERE memory_fts MATCH ? AND memory_fts.project_id=?
                  AND json_extract(card.payload,'$.source_kind') IN ('experiment_memory','experiment_plan_outcome')
                  AND json_extract(card.payload,'$.role')='experimental_observation'
                ORDER BY rank LIMIT 3
            """, (expression, project)).fetchall()
        for payload, score in rows:
            row = json.loads(payload)
            if row.get("project_id") != project or row.get("status") not in {"recorded", "user_reported_completed", "user_reported_failed"}:
                continue
            saved = row["conditions"]
            current = dict(current_conditions)
            snapshot = current.pop("app_snapshot", {})
            current.update(snapshot.get("trial_conditions", {}))
            for key in ("value", "cv_score", "lb_score"):
                current.pop(key, None)
            required = list(current) or ["evaluation"]
            condition_check = compare(saved, current, required)
            hits.append((score, {"competition": folder.name, "record_id": row["id"],
                                 "observation": row.get("observation") or row.get("note"), "metrics": row["metrics"],
                                 "conditions": saved, "provenance": row.get("source_provenance") or row.get("provenance"),
                                 "changed_conditions": condition_check["changed"],
                                 "unknown_conditions": condition_check["unknown"],
                                 "use": "local_reference_only"}))
    return [record for _, record in sorted(hits, key=lambda hit: hit[0])[:3]]


def register_method(root, key, title, summary, conditions, evidence_ids):
    from research_knowledge.store import Store
    from research_knowledge.insights import signature

    if not all(isinstance(item, str) and item.strip() for item in (key, title, summary, conditions)):
        raise ValueError("A shared method needs a title, explanation and applicability conditions")
    if not evidence_ids or len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Distinct public source references required")
    catalog = Store(root / "_shared_papers")
    for evidence_id in evidence_ids:
        catalog.get("public_excerpt", evidence_id)
        if catalog.get("evidence", evidence_id).get("superseded"):
            raise ValueError("A shared method must cite current evidence")
    row = {"id": "SM-" + signature(key)[:24], "title": title, "summary": summary,
           "conditions": conditions, "evidence_ids": evidence_ids,
           "origin": "curated_method_interpretation", "execution_authority": False}
    _insert(catalog, "shared_method", row)
    return row


def promote_completed_idea(root, competition, project, request):
    """Best-effort auto-promotion of one paper-grounded claim from a freshly completed
    paper_run into the cross-experiment shared graph. Runs only once per run (keyed on
    the run id) and only for evidence whose paper has a known public acquisition URL;
    user-attached PDFs with no verified public source are never promoted. The
    conditions text is explicitly marked unverified -- this fires right after wiki
    approval, before any real trial has tested the idea."""
    wiki_revision_id = request.get("data", {}).get("wiki_revision_id")
    if not wiki_revision_id:
        return None
    from research_knowledge.llm_wiki import check_revision

    try:
        revision, _ = check_revision(project, wiki_revision_id)
    except ValueError:
        return None
    content = revision["content"]
    claim = next((c for c in content["claims"] if c["kind"] == "paper_statement"), None)
    if claim is None:
        return None
    evidence_ids = []
    for ref in claim["source_refs"]:
        # llm_wiki.source() prefixes an evidence-kind wiki source's id with "E:"; a
        # paper_statement claim's refs are always this kind (see llm_wiki.validate()'s
        # allowed-source-kind map), so strip it back to the raw evidence id.
        source_id = ref["source_id"]
        if not source_id.startswith("E:"):
            continue
        try:
            evidence = project.get("evidence", source_id[2:])
        except ValueError:
            continue
        if evidence.get("superseded") or evidence["kind"] not in {"text", "passage"}:
            continue
        origin = next((o for o in project.all("paper_origin") if o["paper_id"] == evidence["paper_id"]), None)
        if origin is None:
            continue
        try:
            publish_excerpt(root, project, evidence["id"], origin["url"])
        except ValueError:
            continue
        if evidence["id"] not in evidence_ids:
            evidence_ids.append(evidence["id"])
    if not evidence_ids:
        return None
    conditions = "[미검증: 실제 실험 결과로 확인되지 않음, 논문 근거만 반영] " + claim["conditions"]
    try:
        return register_method(root, request["id"], content["title"], claim["text"], conditions, evidence_ids)
    except ValueError:
        return None


def export_graph_vault(root):
    from hashlib import sha256

    from .desktop_knowledge import _node_name, graph_scopes, knowledge_graph

    graph = knowledge_graph("", graph_scopes((), root=root), root=root)
    vault = root / "_shared_vault"
    vault.mkdir(exist_ok=True)
    if vault.resolve() != vault:
        raise ValueError("Shared vault path differs from its expected location")
    names = {row["id"]: "node-" + sha256(row["id"].encode()).hexdigest()[:24] for row in graph["nodes"]}
    related = {key: set() for key in names}
    for edge in graph["edges"]:
        source, target = edge["source"], edge["target"]
        if source in names and target in names:
            related[source].add(target)
            related[target].add(source)
    titles = {row["id"]: " ".join(_node_name(row).split()).replace("|", " ").replace("]", "") for row in graph["nodes"]}
    links = {key: f"[[{name}|{titles[key]}]]" for key, name in names.items()}
    for row in graph["nodes"]:
        key = row["id"]
        text = [f"# {titles[key]}", "", row.get("reading", {}).get("intro", ""), "",
                f"범위 · {row.get('scope', '공용')}", ""]
        for field in row.get("document", {}).get("record_sections", []):
            text.extend([f"## {field['label']}", "", str(field["text"]), ""])
        for ref in row.get("document", {}).get("references", []):
            text.extend([f"근거 · {ref['id']} · {ref.get('page', '미확인')}쪽", ""])
        text.extend(["## 연결된 기록", "", *(f"- {links[neighbor]}" for neighbor in sorted(related[key]))])
        (vault / (names[key] + ".md")).write_text("\n".join(text) + "\n", encoding="utf-8")
    (vault / "지식 그래프.md").write_text("# 지식 그래프\n\n" + "\n".join(f"- {link}" for link in links.values()), encoding="utf-8")
    return vault


def main():
    from research_knowledge.paper_service import project_id, project_store
    from research_knowledge.store import Store

    from .paper_review_bridge import _identifier

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--competition")
    parser.add_argument("--evidence", action="append")
    parser.add_argument("--public-url")
    parser.add_argument("--method-json", type=Path)
    parser.add_argument("--export-vault", action="store_true")
    args = parser.parse_args()
    root = args.review_root.resolve()
    if args.evidence:
        if not args.competition or not args.public_url:
            parser.error("Competition and public URL are required for excerpts")
        folder = root / _identifier(args.competition)
        if folder.resolve() != folder or not (folder / "knowledge.sqlite3").is_file():
            parser.error("Existing desktop project required")
        project = project_store(Store(folder), {"project_id": project_id(args.competition)})
        for key in args.evidence:
            publish_excerpt(root, project, key, args.public_url)
        print(f"Shared excerpts registered: {len(set(args.evidence))}")
    if args.method_json:
        method = register_method(root, **json.loads(args.method_json.read_text(encoding="utf-8-sig")))
        print(method["id"])
    if args.export_vault:
        print(export_graph_vault(root))


if __name__ == "__main__":
    main()
