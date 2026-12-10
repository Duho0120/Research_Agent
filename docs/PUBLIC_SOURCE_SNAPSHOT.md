# Public source snapshot (2026-12-10)

This repository contains application code, tests, reusable configuration templates and documentation.
API keys, login/session databases, user data, chat and experiment histories, paper PDFs, knowledge databases,
generated images and build artifacts are intentionally excluded. Configure credentials and register experiments locally.
Docker builds do not bundle a previous user's Titanic experiment or demo seed. Runtime directories start empty.

## Knowledge integration

The optional paper/knowledge service is published separately:
https://github.com/Duho0120/Research_Agent-Knowledge

Clone that repository alongside this one, install it using its README, or set
`RESEARCH_AGENT_KNOWLEDGE_ROOT` to its checkout. The current application uses
`research_agent/desktop_knowledge.py` and `assets/desktop/knowledge_mesh.html` for its real-data graph.
The separate `codex/knowledge-graph-preview` branch preserves an older isolated pipeline/constellation design.
It contains illustrative graph examples; it is not merged into the current application and is not proof of real-data integration.

## Scope and history

This update is a selected source snapshot on top of the prior public main branch, rather than a push of
private development commits containing experimental records. Existing public history is preserved.
Local source data and development branches are not modified by preparing this snapshot.

## Preview branch

This branch preserves the isolated `codex/bike-pipeline-preview` source at fa82ba8.
It is a design/interaction preview, not the latest production application. Its graph content is illustrative.
