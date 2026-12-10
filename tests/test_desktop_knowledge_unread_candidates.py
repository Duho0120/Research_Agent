"""Unread-candidate (no usable full text) pointers must surface in the knowledge graph."""
from hashlib import sha256
import json
import sys
from pathlib import Path

KNOWLEDGE_SRC = Path(__file__).resolve().parents[2] / "Research_Agent-Knowledge" / "src"
if str(KNOWLEDGE_SRC) not in sys.path:
    sys.path.insert(0, str(KNOWLEDGE_SRC))

import pytest

pytest.importorskip("research_knowledge")

from test_paper_request_editor import paper
from research_agent.desktop_knowledge import knowledge_graph


def _project_store(root, competition):
    from research_knowledge.store import Store
    project = "PJ-" + sha256(json.dumps(competition.casefold(), ensure_ascii=False).encode()).hexdigest()[:20]
    return Store(root / "review" / competition / "projects" / project), project


def _register_unread_candidate(store, project_id, candidate_id, *, title):
    from research_knowledge.literature import register_literature
    store.put("candidate", {"id": candidate_id, "title": title, "doi": "10.9999/example",
                            "authors": ["A Author"], "landing_url": "https://doi.org/10.9999/example",
                            "version_type": "journal-article"})
    register_literature(store, project_id=project_id, source_kind="candidate", source_id=candidate_id,
        reading_level="metadata_only", known_topics=[], possible_uses=["Public metadata evidence only"],
        open_questions=["Methods and limitations"], origin="agent_unread_candidate_pointer")


def test_unread_candidate_appears_as_a_distinct_graph_node(paper):
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    _register_unread_candidate(store, project, "DOI-example1234567", title="Example Unread Paper")

    graph = knowledge_graph(competition, (competition,))

    nodes = [n for n in graph["nodes"] if n["id"] == "S:literature_note:" + store.all("literature_note")[0]["id"]]
    assert len(nodes) == 1
    node = nodes[0]
    assert node["type"] == "unread_candidate"
    assert node["color"] == "gray"
    assert node["reading"]["title"] == "Example Unread Paper"
    assert "원문 미확보" in node["reading"]["intro"]
    sections = {row["label"]: row["text"] for row in node["document"]["record_sections"]}
    assert sections["선정 이유"] == "Public metadata evidence only"
    assert sections["읽기 목표"] == "Methods and limitations"
    assert sections["DOI/식별자"] == "10.9999/example"
    assert "주장(claim)" in sections["상태"]


def test_only_the_latest_pointer_for_a_candidate_is_shown(paper):
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    _register_unread_candidate(store, project, "DOI-versiontest000", title="First pass")
    _register_unread_candidate(store, project, "DOI-versiontest000", title="First pass")
    notes = sorted(store.all("literature_note"), key=lambda n: n["created_at"])
    assert len(notes) == 2

    graph = knowledge_graph(competition, (competition,))

    unread_nodes = [n for n in graph["nodes"] if n["type"] == "unread_candidate"]
    assert len(unread_nodes) == 1
    assert unread_nodes[0]["id"] == "S:literature_note:" + notes[-1]["id"]


def test_many_unread_candidates_are_capped_and_collapsed_into_one_overflow_node(paper):
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    from research_agent.desktop_knowledge import UNREAD_CANDIDATE_LIMIT
    total = UNREAD_CANDIDATE_LIMIT + 3
    for index in range(total):
        _register_unread_candidate(store, project, f"DOI-bulk{index:04d}", title=f"Bulk candidate {index}")

    graph = knowledge_graph(competition, (competition,))

    unread_nodes = [n for n in graph["nodes"] if n["type"] == "unread_candidate"]
    assert len(unread_nodes) == UNREAD_CANDIDATE_LIMIT + 1
    overflow = [n for n in unread_nodes if n["id"] == "S:literature_note:_overflow"]
    assert len(overflow) == 1
    assert f"외 {total - UNREAD_CANDIDATE_LIMIT}건" in overflow[0]["reading"]["title"]
    assert len(overflow[0]["document"]["record_sections"]) == total - UNREAD_CANDIDATE_LIMIT


def test_successfully_read_paper_pointers_are_not_shown_as_unread(paper):
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    from research_knowledge.literature import register_literature
    store.put("paper", {"id": "PAPER-1", "filename": "example.pdf", "sha256": "f" * 64, "page_count": 1})
    register_literature(store, project_id=project, source_kind="paper", source_id="PAPER-1",
        reading_level="metadata_only", known_topics=[], possible_uses=["Current question; not yet read"],
        open_questions=["q"])

    graph = knowledge_graph(competition, (competition,))

    assert not [n for n in graph["nodes"] if n["type"] == "unread_candidate"]


def _focused_read_note(note_id, project_id, *, paper_id="PAPER-2", title="Fully read paper"):
    return {"id": note_id, "created_at": "2026-11-29T00:00:00+00:00", "project_id": project_id,
            "source_kind": "paper", "source_id": paper_id, "reading_level": "focused_read",
            "source_snapshot": {"title": title}, "possible_uses": ["Compare learners on this exact split"],
            "open_questions": ["Adjacency matrix construction is not described"],
            "reading_note": "Mechanism relies on an undefined distance weighting."}


def test_fully_read_but_not_adopted_paper_appears_as_its_own_node(paper):
    """A paper that was read in full but produced no usable idea (needs_more_evidence/no_transfer)
    must still show up as knowledge, distinct from a never-acquired 'unread_candidate' pointer."""
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    store.put("literature_note", _focused_read_note("LN-read1", project))

    graph = knowledge_graph(competition, (competition,))

    nodes = [n for n in graph["nodes"] if n["id"] == "S:literature_note:LN-read1"]
    assert len(nodes) == 1
    node = nodes[0]
    assert node["type"] == "read_not_adopted"
    assert node["reading"]["title"] == "Fully read paper"
    assert "읽었으나 채택되지 않음" in node["reading"]["intro"]
    sections = {row["label"]: row["text"] for row in node["document"]["record_sections"]}
    assert sections["검토 당시 제안"] == "Compare learners on this exact split"
    assert "adjacency" in sections["남은 빈틈"].lower()


def test_live_idea_candidate_not_yet_exported_still_carries_its_pipeline_target_element(paper):
    """An idea_candidate found via the live SQLite fallback (not yet in knowledge_graph.json,
    e.g. because the run hasn't reached an export-eligible terminal status) must still expose
    target_element, or _pipeline_mesh can never connect it to its pipeline-stage node."""
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    store.put("idea_candidate", {"id": "IC-fixture0001", "project_id": project, "title": "Fixture idea",
        "proposed_change": "Replace the model body", "conditions": "Fixture conditions", "mechanism": "Fixture mechanism",
        "target_element": "model_definition", "motivation": "paper", "sources": [], "parents": [],
        "target_system": "experiment_pipeline", "execution_authority": False,
        "created_at": "2026-01-01T00:00:00+00:00", "content_sha256": "fixture"})

    graph = knowledge_graph(competition, (competition,))

    nodes = [n for n in graph["nodes"] if n["id"] == "IC-fixture0001"]
    assert len(nodes) == 1 and nodes[0]["type"] == "candidate"
    assert nodes[0]["target_element"] == "model_definition"


def test_paper_evidence_node_and_its_edge_to_the_candidate_survive(paper):
    """Evidence a candidate cites must remain a visible, connected node - the fact that its
    quote is also shown inline in the candidate's own detail tab is not a reason to drop the
    separate graph node, since that hides the evidence -> candidate -> result chain entirely."""
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    store.put("evidence", {"id": "E-fixture0001", "paper_id": "PAPER-3", "page": 4,
                            "text": "Fixture evidence quote long enough to pass checks."})
    store.put("idea_candidate", {"id": "IC-fixture0003", "project_id": project, "title": "Fixture idea",
        "proposed_change": "Replace the model body", "conditions": "Fixture conditions", "mechanism": "Fixture mechanism",
        "target_element": "model_definition", "motivation": "paper",
        "sources": [{"kind": "evidence", "id": "E-fixture0001"}], "parents": [],
        "target_system": "experiment_pipeline", "execution_authority": False,
        "created_at": "2026-01-01T00:00:00+00:00", "content_sha256": "fixture"})

    graph = knowledge_graph(competition, (competition,))

    source_nodes = [n for n in graph["nodes"] if n["id"] == "S:evidence:E-fixture0001"]
    assert len(source_nodes) == 1 and source_nodes[0]["type"] == "paper_source"
    assert {"source": "S:evidence:E-fixture0001", "target": "IC-fixture0003"} in graph["edges"]


def test_paper_motivated_candidate_is_not_mistaken_for_a_paper_excerpt():
    """candidate_lineage.graph() colors a paper-motivated candidate purple (to distinguish
    motivation: paper/experiment/mixed) - that must not collide with the unrelated heuristic
    that used 'color == purple' as a stand-in for 'this is a paper_source excerpt node'."""
    from research_agent.desktop_knowledge import _mesh_kind
    candidate = {"type": "candidate", "color": "purple"}
    assert _mesh_kind(candidate) == "i"
    excerpt = {"type": "paper_source", "color": "purple"}
    assert _mesh_kind(excerpt) == "r"


def test_shared_method_appears_in_its_originating_projects_own_graph(paper):
    """A promoted shared method must be explorable as its own node inside the project that
    produced it, not only in the separate cross-project 'overall knowledge' view - otherwise
    a reused method/concept has no independent identity within its own experiment's graph."""
    from research_knowledge.store import Store
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    store.put("evidence", {"id": "E-fixture0004", "paper_id": "PAPER-4", "page": 1,
                            "text": "Fixture evidence backing the shared method."})
    store.put("idea_candidate", {"id": "IC-fixture0004", "project_id": project, "title": "Fixture idea",
        "proposed_change": "Apply the shared method", "conditions": "Fixture conditions", "mechanism": "Fixture mechanism",
        "target_element": "model_definition", "motivation": "paper",
        "sources": [{"kind": "evidence", "id": "E-fixture0004"}], "parents": [],
        "target_system": "experiment_pipeline", "execution_authority": False,
        "created_at": "2026-01-01T00:00:00+00:00", "content_sha256": "fixture"})
    shared = Store(root / "review" / "_shared_papers")
    shared.put("shared_method", {"id": "SM-fixture0001", "title": "Fixture shared method",
        "summary": "Fixture summary", "conditions": "Fixture conditions",
        "evidence_ids": ["E-fixture0004"], "origin": "curated_method_interpretation",
        "execution_authority": False})

    graph = knowledge_graph(competition, (competition,))

    method_nodes = [n for n in graph["nodes"] if n["id"] == "SM-fixture0001"]
    assert len(method_nodes) == 1 and method_nodes[0]["type"] == "method"
    assert {"source": "S:evidence:E-fixture0004", "target": "SM-fixture0001", "relation": "방법 근거"} in graph["edges"]


def test_a_trial_source_connects_via_its_own_actually_applied_stage(paper):
    """A node with no target_element (most experiment_source/observation nodes) must still
    connect to the pipeline stage its own trial record actually applied - not just to whatever
    the single latest completed trial happens to use."""
    from research_agent.desktop_knowledge import render_graph
    root, competition, _ = paper
    (root / "app/experiments" / competition / "trial_001/internal/pipeline_structure.json").write_text(
        json.dumps({"competition": competition, "trial_id": "trial_001",
                    "stages": [{"id": "data_load", "included": True, "structured_details": {}}]}),
        encoding="utf-8")
    observations = root / "review" / competition / "trial_observations"
    observations.mkdir(parents=True, exist_ok=True)
    (observations / "trial_001.json").write_text(json.dumps({
        "id": "observation:trial_001", "type": "experiment_source", "trial_sources": ["trial_001"],
        "reading": {"title": "Fixture observation", "intro": "No target_element set"},
        "document": {"record_sections": []}}), encoding="utf-8")

    graph = knowledge_graph(competition, (competition,))
    page = render_graph(competition, graph, "observation:trial_001")

    assert 'data-related="data"' in page


def test_live_idea_candidate_fallback_node_is_meshed_into_its_pipeline_stage(paper):
    """End-to-end: a model_architecture-tagged idea_candidate, found only through the live
    SQLite fallback, must still get a pipeline-stage edge once render_graph runs _pipeline_mesh."""
    from research_agent.desktop_knowledge import render_graph
    root, competition, _ = paper
    (root / "app/experiments" / competition / "trial_001/internal/pipeline_structure.json").write_text(
        json.dumps({"competition": competition, "trial_id": "trial_001",
                    "stages": [{"id": "model_definition", "included": True, "structured_details": {}}]}),
        encoding="utf-8")
    store, project = _project_store(root, competition)
    store.put("idea_candidate", {"id": "IC-fixture0002", "project_id": project, "title": "Fixture idea",
        "proposed_change": "Replace the model body", "conditions": "Fixture conditions", "mechanism": "Fixture mechanism",
        "target_element": "model_definition", "motivation": "paper", "sources": [], "parents": [],
        "target_system": "experiment_pipeline", "execution_authority": False,
        "created_at": "2026-01-01T00:00:00+00:00", "content_sha256": "fixture"})

    graph = knowledge_graph(competition, (competition,))
    page = render_graph(competition, graph, "IC-fixture0002")

    assert 'data-related="model"' in page and "검토 대상" in page


def test_read_not_adopted_node_is_skipped_once_the_paper_has_an_idea_candidate(paper):
    """If the same paper's reading DID produce an idea_candidate, that candidate's own node
    (with its real review verdict) already represents the knowledge - showing both would be
    a confusing duplicate of the same reading."""
    root, competition, _ = paper
    store, project = _project_store(root, competition)
    store.put("literature_note", _focused_read_note("LN-read2", project, paper_id="PAPER-3"))
    store.put("evidence", {"id": "E-paper3", "paper_id": "PAPER-3", "page": 1, "text": "Exact split trees differ."})
    from research_knowledge.candidate_lineage import register_candidate
    register_candidate(store, project_id=project, key="k1", title="Compare learners",
        proposed_change="Use exact split learner", mechanism="Different partition boundaries",
        conditions="Same inputs and split", target_element="predictor", motivation="paper",
        sources=[dict(kind="evidence", id="E-paper3", role="primary", reason="Different tree splits")])

    graph = knowledge_graph(competition, (competition,))

    assert not [n for n in graph["nodes"] if n["id"] == "S:literature_note:LN-read2"]
    assert [n for n in graph["nodes"] if n["type"] == "candidate"]
