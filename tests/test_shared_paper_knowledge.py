from research_knowledge.store import Store, digest
from research_knowledge import llm_wiki as lw
from research_knowledge.source_policy import record_assessment
from research_agent.shared_paper_knowledge import promote_completed_idea


def qualify_fixture_source(project, paper_id, evidence_id, evidence_text):
    """Synthetic identity-check record so llm_wiki.prepare() treats this fixture paper
    as eligible scholarly evidence; mirrors Research_Agent-Knowledge's own test helper."""
    record_assessment(project, paper_id, {"material_type": "journal_article", "title": "Synthetic fixture paper",
        "authors": ["Fixture Author"], "venue": "Synthetic fixture venue",
        "identity_locator": "https://example.invalid/synthetic-paper",
        "reason": "Synthetic source identity for offline contract tests only",
        "peer_review_status": "reported_published_not_independently_audited",
        "citations": [{"evidence_id": evidence_id, "quote": evidence_text}]},
        note="Synthetic trusted-review fixture; not a real publication claim")


def make_completed_wiki(tmp_path, folder, *, paper_id, evidence_text, public_url):
    project = Store(tmp_path / folder)
    paper = {"id": paper_id, "sha256": digest(evidence_text.encode()), "filename": paper_id + ".pdf", "page_count": 1}
    project.put("paper", paper)
    evidence = {"id": "E-" + paper_id, "paper_id": paper_id, "kind": "text", "page": 1, "section": "method",
                "bbox": [0, 0, 10, 10], "text": evidence_text, "method": "native", "quality": "fixture", "asset": None}
    project.put("evidence", evidence)
    if public_url:
        # Added before the identity-check snapshot so eligibility()'s later re-snapshot
        # (which includes paper_origin) matches and does not mark the review stale.
        project.put("paper_origin", {"id": "PO-" + paper_id, "paper_id": paper_id, "candidate_id": "C-1",
                     "candidate": {}, "acquisition_id": "OA-1", "url": public_url, "sha256": paper["sha256"]})
    qualify_fixture_source(project, paper_id, evidence["id"], evidence_text)
    packet = lw.prepare(project, project_id="PRJ", topic="topic-" + paper_id, question="Q",
                        sources=[{"kind": "evidence", "id": evidence["id"]}])
    content = {"title": "Synthetic shared method for " + paper_id, "claim_changes": [],
               "claims": [{"id": "C-1", "text": evidence_text, "kind": "paper_statement",
                           "source_refs": [{"source_id": "E:" + evidence["id"], "quote": evidence_text}],
                           "conditions": "Only under the fixture evaluation split"}],
               "retired_claims": [], "conflicts": [], "open_questions": [], "related_pages": [],
               "unreviewed_scope": "Fixture only"}
    change = lw.propose(project, packet["id"], content=content)
    revision = lw.apply(project, change["id"])
    return project, revision


def test_promote_completed_idea_publishes_excerpt_and_registers_method(tmp_path):
    project, revision = make_completed_wiki(tmp_path, "project", paper_id="P-A",
        evidence_text="A synthetic shared method statement.", public_url="https://arxiv.org/pdf/9999.00000")
    request = {"id": "PR-1", "data": {"wiki_revision_id": revision["id"]}}
    promoted = promote_completed_idea(tmp_path, "comp", project, request)
    assert promoted is not None
    assert promoted["title"] == "Synthetic shared method for P-A"
    assert promoted["conditions"].startswith("[미검증")
    catalog = Store(tmp_path / "_shared_papers")
    assert catalog.get("public_excerpt", "E-P-A")["url"] == "https://arxiv.org/pdf/9999.00000"
    assert catalog.get("shared_method", promoted["id"]) == promoted
    # Idempotent: re-processing the same completed run does not fail or duplicate.
    again = promote_completed_idea(tmp_path, "comp", project, request)
    assert again["id"] == promoted["id"]


def test_promote_completed_idea_skips_without_wiki_revision():
    assert promote_completed_idea(None, "comp", None, {"id": "PR-2", "data": {}}) is None


def test_promote_completed_idea_skips_paper_with_no_known_public_url(tmp_path):
    project, revision = make_completed_wiki(tmp_path, "project2", paper_id="P-B",
        evidence_text="No known public source for this one.", public_url=None)
    request = {"id": "PR-3", "data": {"wiki_revision_id": revision["id"]}}
    assert promote_completed_idea(tmp_path, "comp", project, request) is None
