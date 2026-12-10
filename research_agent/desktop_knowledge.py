"""Display a competition-scoped Knowledge export in the personal app."""

import json
import re
import sqlite3
from contextlib import closing
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import urlencode

from .knowledge_pipeline import STRUCTURE_STAGES, applied_stages, pipeline_nodes
from .paper_review_bridge import _identifier, review_root
from .paths import project_root

ROLES = {
    "method": "공용 방법",
    "paper_source": "논문 근거",
    "candidate": "실험 후보",
    "attempt": "실험 결과",
    "experiment_source": "종합 관찰",
    "unread_candidate": "미확인 후보 (원문 미확보)",
    "read_not_adopted": "읽었으나 미채택",
}

DECLINED_REVIEW_STATUSES = {"reject", "hold", "revise"}


def graph_url(competition="", node="", tab="summary"):
    params = {"node": node, "tab": tab}
    if competition:
        params["competition"] = competition
    return "/_desktop/knowledge-graph?" + urlencode(params)


def _records(database, kinds):
    if not database.is_file() or database.resolve() != database:
        return []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        return [(kind, json.loads(payload)) for kind, payload in db.execute(
            f"SELECT kind,payload FROM records WHERE kind IN ({','.join('?' for _ in kinds)}) ORDER BY id", kinds)]


def _scoped_graph(competition, root):
    try:
        snapshot = load_graph(competition, root=root)
    except FileNotFoundError:
        snapshot = {"nodes": [], "edges": []}
    nodes = {row["id"]: row for row in snapshot["nodes"]
             if not re.search(r"\b(?:EM|IA|IC)-[a-f0-9]{10,}\b", _node_name(row))}
    observations = root / competition / "trial_observations"
    if observations.resolve() == observations:
        for path in sorted(observations.glob("trial_*.json"), reverse=True):
            if not re.fullmatch(r"trial_\d+", path.stem) or path.resolve() != path:
                continue
            try:
                node = json.loads(path.read_text(encoding="utf-8"))
                if node.get("generation", {}).get("status") == "skipped":
                    continue
                if node["id"] == f"observation:{path.stem}" and node["type"] == "experiment_source":
                    nodes[node["id"]] = node
            except (OSError, ValueError, TypeError, KeyError):
                continue
    edges = list(snapshot["edges"])
    project = "PJ-" + sha256(json.dumps(competition.casefold(), ensure_ascii=False).encode()).hexdigest()[:20]
    database = root / competition / "projects" / project / "knowledge.sqlite3"
    rows = _records(database, ("experiment_memory", "idea_candidate", "idea_attempt", "evidence",
                               "experiment_plan_outcome", "candidate_plan_link", "literature_note"))
    evidence = {row["id"]: row for kind, row in rows if kind == "evidence"}
    latest_unread = {}
    for kind, row in rows:
        if (kind == "literature_note" and row.get("project_id") == project
                and row.get("source_kind") == "candidate" and row.get("reading_level") == "metadata_only"):
            prior = latest_unread.get(row["source_id"])
            if prior is None or row["created_at"] > prior["created_at"]:
                latest_unread[row["source_id"]] = row
    ordered_unread = sorted(latest_unread.values(), key=lambda row: row["created_at"], reverse=True)
    for row in ordered_unread[:UNREAD_CANDIDATE_LIMIT]:
        node = _unread_candidate_node(row)
        nodes.setdefault(node["id"], node)
    overflow = ordered_unread[UNREAD_CANDIDATE_LIMIT:]
    if overflow:
        node = _unread_candidate_summary_node(overflow)
        nodes.setdefault(node["id"], node)
    # A paper that was fully read but drafted no usable idea (needs_more_evidence/no_transfer/
    # conflicting) still has a focused_read literature_note; skip papers that DID produce an
    # idea_candidate so the one more specific node (with its own review verdict) isn't duplicated.
    papers_with_candidates = {evidence[ref["id"]]["paper_id"] for kind, row in rows if kind == "idea_candidate"
                               and row.get("project_id") == project for ref in row.get("sources", [])
                               if ref.get("kind") == "evidence" and ref["id"] in evidence}
    latest_read_not_adopted = {}
    for kind, row in rows:
        if (kind == "literature_note" and row.get("project_id") == project
                and row.get("source_kind") == "paper" and row.get("reading_level") == "focused_read"
                and row["source_id"] not in papers_with_candidates):
            prior = latest_read_not_adopted.get(row["source_id"])
            if prior is None or row["created_at"] > prior["created_at"]:
                latest_read_not_adopted[row["source_id"]] = row
    for row in sorted(latest_read_not_adopted.values(), key=lambda row: row["created_at"], reverse=True)[:UNREAD_CANDIDATE_LIMIT]:
        node = _read_not_adopted_node(row)
        nodes.setdefault(node["id"], node)
    aliases = {}
    for kind, row in rows:
        if kind in {"evidence", "candidate_plan_link", "literature_note"} or row.get("project_id") != project:
            continue
        original = row.get("archive_source") or (row.get("decision_context") or {}).get("archive_source") or {}
        key = row["id"] if kind != "experiment_memory" else "S:experiment_memory:" + row["id"]
        old = original.get("record_id")
        if kind == "experiment_memory" and old:
            old = "S:experiment_memory:" + old
        if kind == "idea_attempt" and row["attempt_key"].startswith("archive:"):
            old = row["attempt_key"].rsplit(":", 1)[-1]
        aliases[row["id"]] = old if old in nodes else key
        if old in nodes or key in nodes:
            continue
        if kind in {"experiment_memory", "idea_attempt"}:
            # The archived records remain available with their existing source data.
            continue
        if kind == "idea_candidate":
            title, text, role = row["title"], row["proposed_change"], "candidate"
            fields = [(label, row[field]) for field, label in (("conditions", "적용 조건"), ("mechanism", "작동 원리"))
                      if row.get(field)]
            trial_sources = []
            target_element = row.get("target_element")
        else:
            trial = row["conditions"].get("trial_id")
            observation_id = f"observation:{trial}"
            if observation_id in nodes:
                aliases[row["id"]] = observation_id
                continue
            title = "논문 아이디어 적용"
            text, role = row["note"], "experiment_source"
            fields = []
            trial_sources = [trial] if trial else []
            target_element = None
        nodes[key] = {"id": key, "type": role, "trial_sources": trial_sources, "reading": {"title": title, "intro": text},
                      "target_element": target_element,
                      "document": {"record_sections": [{"label": label, "text": value if isinstance(value, str)
                                                       else json.dumps(value, ensure_ascii=False)} for label, value in fields]}}
    for kind, row in rows:
        if kind != "experiment_plan_outcome" or row.get("project_id") != project:
            continue
        for ref in row["conditions"].get("paper_evidence", []):
            excerpt = evidence.get(ref["evidence_id"])
            if excerpt and not excerpt.get("superseded"):
                source = "S:evidence:" + excerpt["id"]
                nodes.setdefault(source, _excerpt_node(excerpt))
                edges.append({"source": source, "target": aliases[row["id"]], "relation": "논문 후보의 관찰"})
        for link_kind, link in rows:
            if link_kind == "candidate_plan_link" and link["plan_id"] == row["plan_id"]:
                source, target = aliases.get(link["candidate_id"]), aliases.get(row["id"])
                if source in nodes and target in nodes:
                    edges.append({"source": source, "target": target, "relation": "실행 결과"})
    for kind, row in rows:
        if kind not in {"idea_candidate", "idea_attempt"} or row.get("project_id") != project:
            continue
        key = aliases.get(row["id"])
        if key not in nodes:
            continue
        refs = row["sources"] if kind == "idea_candidate" else [row["source"]]
        if kind == "idea_attempt" and row["candidate_id"] in aliases:
            edges.append({"source": aliases[row["candidate_id"]], "target": key})
        for ref in refs:
            source = aliases.get(ref["id"])
            if ref["kind"] == "evidence":
                excerpt = evidence.get(ref["id"])
                if not excerpt or excerpt.get("superseded"):
                    continue
                source = "S:evidence:" + ref["id"]
                nodes.setdefault(source, _excerpt_node(excerpt))
            if source in nodes:
                edges.append({"source": source, "target": key})
    cited_evidence = {key[len("S:evidence:"):] for key in nodes if key.startswith("S:evidence:")}
    if cited_evidence:
        for kind, row in _records(root / "_shared_papers" / "knowledge.sqlite3", ("shared_method",)):
            shared = set(row["evidence_ids"]) & cited_evidence
            if not shared:
                continue
            nodes.setdefault(row["id"], _method_node(row))
            for evidence_id in shared:
                edges.append({"source": "S:evidence:" + evidence_id, "target": row["id"], "relation": "방법 근거"})
    seen = set()
    unique = []
    for edge in edges:
        pair = edge["source"], edge["target"]
        if pair not in seen:
            seen.add(pair)
            unique.append(edge)
    return {"nodes": list(nodes.values()), "edges": [edge for edge in unique if edge["source"] in nodes and edge["target"] in nodes]}


def _method_node(row):
    return {"id": row["id"], "type": "method",
            "reading": {"title": row["title"], "intro": row["summary"]},
            "document": {"record_sections": [{"label": "적용 조건", "text": row["conditions"]}]}}


def _excerpt_node(row):
    return {"id": "S:evidence:" + row["id"], "type": "paper_source", "color": "purple",
            "reading": {"title": f'논문 발췌 · {row["page"]}쪽', "intro": row.get("section") or row["paper_id"]},
            "document": {"references": [{"id": row["id"], "page": row["page"], "quote": row["text"]}]}}


UNREAD_CANDIDATE_LIMIT = 10


def _unread_candidate_node(row):
    snapshot = row.get("source_snapshot") or {}
    title = snapshot.get("title") or row["source_id"]
    reasons = " · ".join(row.get("possible_uses") or []) or "기록 없음"
    questions = " · ".join(row.get("open_questions") or []) or "기록 없음"
    return {"id": "S:literature_note:" + row["id"], "type": "unread_candidate", "color": "gray",
            "reading": {"title": title, "intro": "원문 미확보 · 검토되지 않은 후보 — " + reasons},
            "document": {"record_sections": [
                {"label": "선정 이유", "text": reasons},
                {"label": "읽기 목표", "text": questions},
                {"label": "DOI/식별자", "text": snapshot.get("doi") or row["source_id"]},
                {"label": "원문 주소", "text": snapshot.get("landing_url") or "없음"},
                {"label": "상태", "text": "원문 PDF를 구하지 못해 서지정보만 등록된 미확인 후보입니다. "
                                         "지식 주장(claim)이나 실험 결론으로 쓰이지 않았고, 원문을 다시 구하면 갱신될 수 있습니다."},
            ]}}


def _read_not_adopted_node(row):
    snapshot = row.get("source_snapshot") or {}
    title = snapshot.get("title") or row["source_id"]
    uses = " · ".join(row.get("possible_uses") or []) or "기록 없음"
    gaps = " · ".join(row.get("open_questions") or []) or "기록 없음"
    return {"id": "S:literature_note:" + row["id"], "type": "read_not_adopted", "color": "gray",
            "reading": {"title": title, "intro": "원문을 읽었으나 채택되지 않음 — " + uses},
            "document": {"record_sections": [
                {"label": "검토 당시 제안", "text": uses},
                {"label": "남은 빈틈", "text": gaps},
                {"label": "읽은 내용 메모", "text": row.get("reading_note") or "기록 없음"},
                {"label": "상태", "text": "원문을 끝까지 읽었지만 쓸만한 아이디어를 만들지 못했거나 적용 불가로 "
                                         "판단됐습니다. 지식 주장(claim)이나 실험 결론으로 쓰이지 않았습니다."},
            ]}}


def _unread_candidate_summary_node(rows):
    titles = [(row.get("source_snapshot") or {}).get("title") or row["source_id"] for row in rows]
    shown, hidden = titles[:50], len(titles) - 50
    sections = [{"label": str(i + 1), "text": title} for i, title in enumerate(shown)]
    if hidden > 0:
        sections.append({"label": "·", "text": f"그 외 {hidden}건 더 (최신순으로 {UNREAD_CANDIDATE_LIMIT}건만 개별 표시)"})
    return {"id": "S:literature_note:_overflow", "type": "unread_candidate", "color": "gray",
            "reading": {"title": f"미확인 후보 외 {len(rows)}건",
                        "intro": "원문을 구하지 못해 서지정보만 등록된 후보들을 모아 보여줍니다. "
                                 "지식 주장이나 실험 결론으로 쓰이지 않습니다."},
            "document": {"record_sections": sections}}


def knowledge_graph(competition, competitions, *, root=None):
    root = root or review_root() or (project_root() / "paper_review").resolve()
    if competition:
        scoped = _scoped_graph(_identifier(competition), root)
        return scoped if scoped["nodes"] or competition in competitions else None
    shared = _records(root / "_shared_papers" / "knowledge.sqlite3", ("evidence", "public_excerpt", "shared_method"))
    public = {row["id"]: row for kind, row in shared if kind == "public_excerpt"}
    nodes, edges = {}, []
    for kind, row in shared:
        if kind == "evidence" and row["id"] in public and not row.get("superseded"):
            node = _excerpt_node(row)
            node["document"]["record_sections"] = [{"label": "공개 원문 주소", "text": public[row["id"]]["url"]}]
            nodes[node["id"]] = node
        elif kind == "shared_method":
            nodes[row["id"]] = _method_node(row)
            edges.extend({"source": row["id"], "target": "S:evidence:" + key} for key in row["evidence_ids"])
    return {"nodes": list(nodes.values()), "edges": [edge for edge in edges if edge["target"] in nodes]}


def graph_scopes(registered, *, root=None):
    root = root or review_root() or (project_root() / "paper_review").resolve()
    saved = {path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith("_")
             and path.resolve() == path and (any(path.joinpath(name).is_file()
                 for name in ("knowledge_graph.json", "knowledge.sqlite3")) or (path / "trial_observations").is_dir())} if root.is_dir() else set()
    return sorted(name for name in set(registered) | saved if name and all(c.isascii() and (c.isalnum() or c in "_-") for c in name))


def load_graph(competition, *, root=None):
    competition = _identifier(competition)
    root = root or review_root() or (project_root() / "paper_review").resolve()
    path = root / competition / "knowledge_graph.json"
    if path.resolve() != path:
        raise ValueError("지식 그래프 경로를 확인하세요.")
    with path.open(encoding="utf-8-sig") as stream:
        payload = stream.read(4_000_001)
    if len(payload) > 4_000_000:
        raise ValueError("지식 그래프 내보내기 크기를 확인하세요.")
    export = json.loads(payload)
    if export["competition"] != competition:
        raise ValueError("지식 그래프의 대회 식별자가 다릅니다.")
    graph = export["graph"]
    if not isinstance(graph["nodes"], list) or not isinstance(graph["edges"], list):
        raise ValueError("지식 그래프의 노드와 연결을 확인하세요.")
    return graph


def _node_name(node):
    return str(node.get("reading", {}).get("title") or node.get("document", {}).get("title") or node["id"])


def _anchor(url, label, active=False):
    current = ' aria-current="page"' if active else ""
    return f'<a href="{escape(url)}"{current}>{escape(label)}</a>'


ASSETS = Path(__file__).parent / "assets" / "desktop"
TARGET_STAGES = {"predictor": "model", "training_procedure": "train", "target_transform": "train",
                 "model_hyperparameters": "model", **STRUCTURE_STAGES}


def _pipeline_mesh(competition, nodes, edges):
    stages, has_run = pipeline_nodes(competition)
    if not nodes and not has_run:
        return
    nodes.update(stages)
    connected = set()
    for key, node in list(nodes.items()):
        if node.get("type") not in {"candidate", "experiment_source"} or node.get("source_current") is False:
            continue
        relation = "검토 대상" if node["type"] == "candidate" else "관련 관찰"
        # target_element names the axis the idea was proposed against; trial_sources' own
        # structural record names what a specific run actually applied. Neither is a guess -
        # both are recorded facts, so a node lacking one can still connect through the other.
        targets = set()
        declared = TARGET_STAGES.get(node.get("target_element"))
        if declared:
            targets.add(declared)
        for trial in node.get("trial_sources", []):
            targets |= applied_stages(competition, trial)
        for stage in targets & stages.keys():
            if (stage, key) not in connected:
                connected.add((stage, key))
                edges.append({"source": stage, "target": key, "relation": relation})


def _mesh_kind(node):
    if node.get("type") in {"unread_candidate", "read_not_adopted"}:
        return "u"
    if node.get("type") == "candidate" and node.get("review_status") in DECLINED_REVIEW_STATUSES:
        return "u"
    # The type field is authoritative; 'color' only distinguishes a candidate's own paper/
    # experiment/mixed motivation (palette purple/yellow/yellow_purple) and must never be
    # read as a node-kind signal, or a paper-motivated experiment candidate (purple) gets
    # mistaken for a paper excerpt node.
    mapped = {"pipeline_stage": "p", "pipeline_fact": "m", "method": "m",
              "paper_source": "r", "candidate": "i"}.get(node.get("type"))
    if mapped:
        return mapped
    return "r" if node.get("color") == "purple" else "e"


def _table(rows):
    return "<dl>" + "".join(
        f"<dt>{escape(str(label))}</dt><dd>{escape(str(value))}</dd>" for label, value in rows
    ) + "</dl>"


def _detail(node, tab):
    document = node.get("document", {})
    reading = node.get("reading", {})
    if node.get("source_current") is False or document.get("source_current") is False:
        return "<p>연결된 원본의 버전과 내용을 다시 확인해야 합니다.</p>"
    if tab == "concepts":
        return "".join(
            f"<h3>{escape(str(concept['name']))}</h3>"
            + _table((label, concept[key]) for key, label in (
                ("summary", "뜻"), ("mechanism", "작동 원리"), ("example", "이해용 예시"),
                ("limitations", "적용 한계"),
            ) if concept.get(key))
            for concept in document.get("concepts", [])
        ) or "<p>연결된 개념 설명이 없습니다.</p>"
    if tab == "evidence":
        rows = [(item["label"], item["text"]) for item in document.get("record_sections", [])]
        for ref in document.get("references", []):
            page = f" · PDF {ref['page']}쪽" if ref.get("page") is not None else ""
            rows.append(("근거", str(ref["id"]) + page + ("\n" + ref["quote"] if ref.get("quote") else "")))
        return _table(rows) if rows else "<p>저장된 상세 근거가 없습니다.</p>"
    comparisons = document.get("comparisons", [])
    rows = list(reading.get("rows", []))
    if node.get("type") == "candidate" and node.get("review_status") in DECLINED_REVIEW_STATUSES:
        verdict = {"reject": "기각", "hold": "보류", "revise": "수정 필요"}[node["review_status"]]
        rows.insert(0, ("독립 검토 결과", verdict + (f" · {node['review_reason']}" if node.get("review_reason") else "")))
    for group in node.get("best_in", []):
        rows.append(("비교 그룹 내 최고 성적", f"{group['title']} · {group['metric']}"))
    for row in comparisons:
        direction = "낮을수록 우수" if row["direction"] == "min" else "높을수록 우수"
        values = [f"{row['metric']} · {direction}"]
        for field, label in (("baseline", "기존"), ("candidate", "후보")):
            if row.get(field) is not None:
                values.append(f"{label} {row[field]:.5f}")
        values.append(f"{row['result']} {abs(row['gain']):.5f}")
        rows.append((row["label"], " · ".join(values)))
    intro = reading.get("intro") or document.get("summary") or "저장된 설명이 없습니다."
    return f"<p>{escape(str(intro))}</p>" + _table(rows)


def render_graph(competition, graph, selected="", tab="summary", *, scopes=()):
    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = list(graph["edges"])
    if competition:
        _pipeline_mesh(_identifier(competition), nodes, edges)
    if selected and selected not in nodes:
        raise ValueError("이 대회 그래프에 해당 노드가 없습니다.")
    if tab not in {"summary", "concepts", "evidence"}:
        raise ValueError("알 수 없는 노드 상세 탭입니다.")
    if not nodes:
        empty = "이 실험의 지식이 쌓이면 여기에 표시됩니다." if competition else "등록된 공용 논문 지식이 아직 없습니다."
        return _page(competition, f"<p>{empty}</p>", scopes)

    related = {key: {} for key in nodes}
    mesh_edges = []
    for edge in edges:
        source, target = edge["source"], edge["target"]
        if source not in nodes or target not in nodes or source == target:
            continue
        label = {"motivates": "근거", "tested_by": "시험", "derives_from": "파생"}.get(edge.get("relation"), edge.get("relation", "연결"))
        related[source][target] = label
        related[target][source] = label
        mesh_edges.append([source, target, label])

    selected = selected or next(iter(nodes))
    panels, payload, choices = [], [], []
    for index, (key, node) in enumerate(nodes.items()):
        name = _node_name(node)
        payload.append({"id": key, "name": name, "t": _mesh_kind(node), "panel": index, "best": bool(node.get("best_in"))})
        choices.append(f'<li>{_anchor(graph_url(competition, key), name)}</li>')
        detail_tab = tab if key == selected else "summary"
        tabs = " ".join(_anchor(graph_url(competition, key, choice), label, choice == detail_tab)
                        for choice, label in (("summary", "핵심 설명"), ("concepts", "개념 설명"), ("evidence", "상세 근거·조건")))
        links = " ".join(_anchor("/?" + urlencode({"competition": competition, "trial_detail": trial}), f"{trial} 회차 열기")
                         for trial in node.get("trial_sources", []) if competition and re.fullmatch(r"trial_\d+", str(trial)))
        record_links = f'<nav aria-label="근거 회차">{links}</nav>' if links else ""
        chips = "".join(f'<button type="button" data-related="{escape(other)}">{escape(label)} · {escape(_node_name(nodes[other]))}</button>'
                        for other, label in related[key].items())
        role = ROLES.get(node.get("type"), {"pipeline_stage": "파이프라인 요소", "pipeline_fact": "적용 기록"}.get(node["type"], "지식 기록"))
        panels.append(f'<template id="knowledge-panel-{index}"><h2>{escape(name)}</h2><p class="km-type">{escape(role)}</p>'
                      f'<nav aria-label="노드 상세">{tabs}</nav>{_detail(node, detail_tab)}{record_links}'
                      f'<div class="km-chips">{chips}</div></template>')
    data = json.dumps({"nodes": payload, "edges": mesh_edges, "selected": selected}, ensure_ascii=False).replace("<", "\\u003c")
    template = (ASSETS / "knowledge_mesh.html").read_text(encoding="utf-8")
    vendor = (ASSETS / "vendor" / "d3.v7.9.0.min.js").read_text(encoding="utf-8")
    mesh = template.replace("__KNOWLEDGE_D3_SCRIPT__", f"<script>{vendor}</script>").replace(
        "__STAGE_VISIBILITY__", "" if competition else "hidden")
    content = (f'<script type="application/json" id="knowledge-mesh-data">{data}</script>' + "".join(panels) + mesh
               + '<details><summary>노드 목록</summary><aside aria-label="노드 목록"><ul>'
               + "".join(choices) + "</ul></aside></details>")
    return _page(competition, content, scopes)


def _page(competition, content, scopes=()):
    from .desktop_view import KNOWLEDGE_PAGE_CSS, knowledge_topic

    review = "/paper-review?" + urlencode({"competition": competition})
    scope_nav = " ".join([_anchor(graph_url(), "전체 지식", not competition),
                          *(_anchor(graph_url(slug), knowledge_topic(slug), slug == competition) for slug in scopes)])
    experiment_nav = _anchor(review, "논문 검토") if competition else ""
    dashboard = "/?" + urlencode({"competition": competition}) if competition else "/"
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>지식 그래프</title>
<style>
{KNOWLEDGE_PAGE_CSS}
.km-info nav a{{color:#08705e;margin-right:.85rem}} .km-info a[aria-current]{{font-weight:700}}
.km-info dt{{font-weight:650}} .km-info dd{{margin:0 0 .8rem;white-space:pre-wrap;overflow-wrap:anywhere}}
</style></head><body class="knowledge-page"><main class="knowledge-shell">
<nav class="knowledge-toolbar" aria-label="지식 그래프 이동">{_anchor(dashboard, "실험 대시보드" if competition else "실험 목록")}{experiment_nav}</nav>
<header class="knowledge-hero"><h1>{'실험별 지식 그래프' if competition else '전체 논문 지식 그래프'}</h1>
<p class="knowledge-context">{escape(knowledge_topic(competition) if competition else "여러 실험에서 재사용하는 논문 지식")}</p>
<nav class="knowledge-scopes" aria-label="지식 범위">{scope_nav}</nav></header>
<div class="knowledge-graph-content">{content}</div></main></body></html>'''


def graph_message(competition, message, scopes=()):
    return _page(competition, f"<p>{escape(message)}</p>", scopes)
