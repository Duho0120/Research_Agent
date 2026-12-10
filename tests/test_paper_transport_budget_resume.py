"""Reproduces the live bug found 2026-11-26: a budget pause mid-way through the
live search workflow (after query generation settled, before screening) left the
proposal permanently stuck - resuming failed with "Screen only a fresh nonempty
candidate set" instead of retrying the never-made call.

Root cause: paper_transport.policy_provider() converted the Knowledge service's
budget ValueError into Pause('needs_budget', ...) directly, before the Knowledge
service's own service_runtime.execute() ever saw a plain ValueError. That handler
is the one that verifies (via task/usage counts) nothing was actually called yet
and only then un-sticks the one-shot search_workflow stage guard. Converting to
Pause early skipped that check entirely, so the guard never reset.

This test drives the real research_knowledge.service_runtime/search_workflow
machinery through research_agent.paper_transport.policy_provider() - the exact
provider wrapper paper_proposal.run() installs - to prove the fix end to end,
not just inside either repo in isolation.
"""
import sys
from pathlib import Path

KNOWLEDGE_TESTS = Path(__file__).resolve().parents[2] / "Research_Agent-Knowledge" / "tests"
if str(KNOWLEDGE_TESTS) not in sys.path:
    sys.path.insert(0, str(KNOWLEDGE_TESTS))

import pytest

pytest.importorskip("research_knowledge")

from research_knowledge import paper_service as ps
from research_knowledge.service_runtime import ServiceRuntime
from research_knowledge.store import Store
from research_knowledge.paper_budget import PaperBudget, PolicyProvider, configure
from test_paper_service import spec, Model
from test_search_workflow import crossref, repository

from research_agent.paper_transport import policy_provider


def _runtime(service, ledger, model, reports):
    def provider(operation):
        budget = PaperBudget(operation, ledger=ledger)
        return policy_provider(PolicyProvider, model, budget, reports.append)
    return ServiceRuntime(service, provider, transports={"crossref": crossref, "arxiv": repository,
                                                          "pdf": lambda url: b"Not a PDF"})


def test_mid_workflow_budget_pause_resumes_through_the_main_app_wrapper(tmp_path):
    service = Store(tmp_path / "service")
    request = spec("search-flow")
    request.pop("paper_ids")
    r = ps.start(service, request, intent="Synthetic bounded search")
    model = Model()
    ledger = Store(tmp_path / "ledger")
    reports = []
    runtime = _runtime(service, ledger, model, reports)
    ps.grant_external(service, r["id"], note="Synthetic transport only")

    ps.advance(service, r["id"], runtime, max_steps=4)
    assert len(model.calls) == 1 and model.calls[0]["name"] == "research_query_generation"

    settled = next(row for row in ledger.all("paper_spend") if row["stage"] == "research_query_generation")
    configure(ledger, per_request_krw=int(float(settled["actual_krw"])) + 1)
    blocked = ps.advance(service, r["id"], runtime)
    assert blocked["status"] == "needs_budget" and len(model.calls) == 1, blocked["reason"]
    assert reports[-1]["code"] == "budget_limit"

    configure(ledger, per_request_krw=700)
    ps.resume(service, r["id"], note="Synthetic authorized test budget restored")
    done = ps.advance(service, r["id"], runtime)

    assert done["status"] == "no_sources", done["reason"]
    assert len(model.calls) == 2 and model.calls[1]["name"] == "research_candidate_screening"
