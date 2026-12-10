"""Personal-workspace presentation, deliberately separate from web templates."""
from urllib.parse import urlencode


DESKTOP_CSS = r"""
body.personal-workspace { --accent:#087f69; --accent-2:#39424b; --ink:#20262d; --muted:#747d89; --line:#e4e7ec; --bg:#f5f6f8; --panel:#fff; background:var(--bg); color:var(--ink); font-family:'Segoe UI','Malgun Gothic',sans-serif; font-size:13px; letter-spacing:0; }
body.personal-workspace * { letter-spacing:0; }
.personal-workspace .catalog-v2-shell { display:grid; grid-template-columns:232px minmax(0,1fr); min-height:100vh; max-width:none; margin:0; }
.personal-workspace .catalog-v2-sidebar { position:sticky; top:0; height:100vh; display:flex; align-items:stretch; padding:0; gap:0; background:#1d2228; border:0; color:#d2d7de; }
.personal-brand { display:flex; align-items:center; gap:11px; padding:27px 20px 24px; color:#fff; }
.personal-brand img { width:36px; height:36px; border-radius:8px; }
.personal-brand strong { font-size:16px; font-weight:650; }
.personal-brand small { display:block; margin-top:4px; font-size:10px; color:#9da7b3; }
.personal-nav { padding:0 12px; }
.personal-workspace .catalog-v2-sidebar nav a { display:flex; justify-content:flex-start; min-height:42px; gap:11px; padding:10px 12px; border-radius:6px; font-size:12px; color:#b8c0ca; }
.personal-workspace .catalog-v2-sidebar nav a.active { background:#2c343c; color:#effff9; }
.personal-workspace .catalog-v2-sidebar nav a.active svg { color:#65d8b3; }
.personal-section-label { display:flex; align-items:center; justify-content:space-between; margin:28px 24px 12px; font-size:10px; font-weight:600; color:#8894a1; }
.personal-section-label span { font-size:10px; color:#ccd4dc; }
.personal-experiments { overflow:auto; padding:0 12px 12px; flex:1; }
.personal-experiment { display:flex; align-items:center; gap:10px; padding:11px 12px; margin-bottom:3px; border-radius:6px; color:#aeb9c5; min-width:0; font-size:12px; line-height:1.4; }
.personal-experiment:hover { background:#272f37; color:#fff; }
.personal-experiment.active { color:#e2fff4; background:#263d36; box-shadow:inset 2px 0 #65d8b3; }
.personal-experiment svg { width:15px; height:15px; flex:0 0 auto; opacity:.8; }
.personal-experiment span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.personal-sidebar-footer { display:flex; align-items:center; gap:10px; margin:12px 20px 20px; padding-top:19px; border-top:1px solid #353d46; font-size:11px; color:#b9c3cc; }
.personal-sidebar-footer .personal-local-mark { width:7px; height:7px; border-radius:2px; background:#65d8b3; }
.personal-sidebar-footer small { display:block; margin-top:3px; color:#7f8c98; font-size:10px; }
.personal-workspace .catalog-v2-main { min-width:0; background:#f5f6f8; }
.personal-workspace .catalog-v2-header { display:flex; min-height:72px; padding:14px 28px; gap:12px; border-bottom:1px solid var(--line); background:#fff; align-items:center; }
.personal-workspace .catalog-v2-brand { font-size:12px; color:#919aa5; gap:8px; flex-shrink:0; }
.personal-workspace .catalog-v2-brand strong { font-size:12px; font-weight:500; }
.personal-workspace .catalog-v2-brand>span { display:none; }
.personal-workspace .dashboard-actions { flex:1; align-items:center; justify-content:flex-end; gap:7px; }
.personal-workspace button,.personal-workspace .dashboard-actions a { display:inline-flex; justify-content:center; align-items:center; gap:7px; min-height:34px; border-radius:5px; font-family:inherit; font-size:12px; font-weight:600; padding:7px 11px; box-shadow:none; }
.personal-workspace button { background:#087f69; border:1px solid #087f69; color:#fff; }
.personal-workspace button:hover { background:#066b59; border-color:#066b59; }
.personal-workspace button.secondary { background:#fff; border-color:#dfe4e9; color:#47515d; }
.personal-workspace button.secondary:hover { background:#f4f6f8; }
.personal-workspace button.danger { color:#bd4b55; border-color:#eadadd; background:#fff; }
.personal-workspace button:disabled { opacity:.45; cursor:not-allowed; }
.personal-workspace .desktop-icon-only { width:34px; min-width:34px; height:34px; padding:7px; }
.desktop-icon-only>span.desktop-command-label { display:none; }
.personal-workspace .dashboard-desktop-utilities { display:contents; }
.personal-workspace .dashboard-mobile-utilities,.personal-workspace .tutorial-help-link { display:none; }
.personal-workspace .catalog-v2-content { max-width:1600px; width:100%; padding:29px 30px 36px; margin:0 auto; }
.personal-workspace .dashboard-v2-title { margin:0 0 25px; gap:16px; display:flex; align-items:flex-end; }
.personal-workspace .dashboard-v2-title>div { width:100%; }
.personal-workspace .dashboard-v2-title .eyebrow { font-size:10px; font-weight:600; color:#8b95a2; margin-bottom:9px; }
.personal-workspace .dashboard-v2-title h1 { font-size:25px; font-weight:650; color:#20272f; line-height:1.35; }
.personal-workspace .dashboard-v2-title .subtitle { color:#7c8692; font-size:12px; line-height:1.6; margin-top:6px; overflow-wrap:anywhere; }
.personal-workspace .dashboard-v2-title .competition-page-link { display:inline-flex; margin-top:9px; font-size:11px; color:#087f69; }
.personal-workspace .dashboard-v2-title form { display:none; }
.personal-workspace .summary-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:0; border-top:1px solid var(--line); border-bottom:1px solid var(--line); background:#fff; margin:0 0 26px; }
.personal-workspace .summary-grid .metric { min-width:0; min-height:112px; padding:20px 19px; border:0; border-right:1px solid var(--line); border-radius:0; box-shadow:none; background:transparent; }
.personal-workspace .summary-grid .metric:last-child { border-right:0; }
.personal-workspace .summary-grid .metric .label { display:flex; align-items:center; gap:7px; font-size:10px; color:#7e8896; font-weight:500; margin-bottom:13px; }
.personal-workspace .summary-grid .metric .label svg { width:13px; height:13px; color:#a0a9b4; }
.personal-workspace .summary-grid .metric .value { font-size:17px; font-weight:600; color:#26323c; line-height:1.5; overflow-wrap:anywhere; }
.personal-workspace .summary-grid .metric .value span { display:inline-block; margin-top:3px; font-size:10px; color:#818b98; font-weight:400; }
.personal-workspace .summary-grid .metric:first-child .value { color:#087f69; }
.personal-workspace .summary-grid .metric:nth-child(4) .value { color:#a16a16; }
.personal-workspace .summary-grid .metric:nth-child(2) { grid-column:auto; }
.personal-workspace .progress-panel { border:0; border-radius:0; background:transparent; padding:0 0 24px; margin:0; box-shadow:none; }
.personal-workspace h2 { font-size:14px; font-weight:650; color:#333d48; }
.personal-workspace .progress-panel h2 { display:flex; align-items:center; gap:8px; margin:0 0 12px; }
.personal-workspace .progress-panel pre { font-family:Consolas,'Malgun Gothic',monospace; font-size:11px; line-height:1.8; color:#bac8d5; background:#252c34; border:0; border-radius:6px; margin:0; padding:16px 18px; max-height:180px; overflow:auto; }
.personal-workspace .dashboard-content { display:block; background:transparent; }
.personal-workspace .panel { border:0; border-radius:0; padding:0; background:transparent; box-shadow:none; margin-bottom:26px; }
.personal-workspace .panel-head { padding:0; margin-bottom:13px; }
.personal-workspace .panel-head h2 { display:flex; gap:8px; align-items:center; margin:0; }
.personal-workspace .panel-head p { display:none; }
.personal-workspace .trial-table { background:#fff; font-size:11px; border:1px solid var(--line); border-collapse:collapse; min-width:0; width:100%; table-layout:fixed; }
.personal-workspace .trial-table col.trial-col-id { width:9%; }
.personal-workspace .trial-table col.trial-col-status { width:8%; }
.personal-workspace .trial-table col.trial-col-insight { width:5%; }
.personal-workspace .trial-table col.trial-col-source { width:8%; }
.personal-workspace .trial-table col.trial-col-score { width:7%; }
.personal-workspace .trial-table col.trial-col-axis { width:10%; }
.personal-workspace .trial-table col.trial-col-plan { width:10%; }
.personal-workspace .trial-table col.trial-col-best { width:5%; }
.personal-workspace .trial-table col.trial-col-submit { width:5%; }
.personal-workspace .trial-table col.trial-col-artifacts { width:21%; }
.personal-workspace .trial-table col.trial-col-detail { width:5%; }
.personal-workspace .trial-table th:nth-child(7),.personal-workspace .trial-table td:nth-child(7),
.personal-workspace .trial-table th:nth-child(8),.personal-workspace .trial-table td:nth-child(8),
.personal-workspace .trial-table col.trial-col-axis,.personal-workspace .trial-table col.trial-col-plan { display:none; }
.personal-workspace .trial-table .cell-tooltip { display:block; min-width:0; max-width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.personal-workspace .trial-table th { color:#7e8895; font-size:10px; font-weight:600; background:#fafbfc; padding:13px 12px; white-space:nowrap; }
.personal-workspace .trial-table td { padding:13px 12px; border-bottom:1px solid #edf0f3; vertical-align:middle; }
.personal-workspace .trial-table td { padding:12px 8px; overflow-wrap:anywhere; }
.personal-workspace .trial-table th { padding:13px 8px; }
.personal-workspace .trial-table td .artifact-links { display:flex; flex-wrap:wrap; gap:4px; }
.personal-workspace .trial-table td:last-child { text-align:center; }
.personal-workspace .trial-table .desktop-icon-only { min-width:27px; width:27px; padding:5px; }
.personal-workspace .trial-table tr:hover td { background:#f6faf8; }
.personal-workspace .trial-table button,.personal-workspace .trial-table a { font-size:10px; min-height:27px; border-radius:4px; padding:5px 8px; }
.personal-workspace .trial-table .icon-button { width:28px; }
.personal-workspace .trial-table td:first-child { font-weight:650; color:#374551; }
.personal-workspace .table-wrap { overflow:auto; width:100%; }
.personal-workspace .panel>details { padding:15px 0; border-top:1px solid var(--line); font-size:11px; color:#848e9a; }
.personal-workspace .chat-fab { right:24px; bottom:22px; width:48px; height:48px; min-width:48px; border-radius:12px; background:#087f69; border:0; font-size:12px; }
.personal-workspace .modal-backdrop { background:rgba(24,31,40,.42); backdrop-filter:blur(3px); }
.personal-workspace .modal { border-radius:8px; border:1px solid #e6e9ef; box-shadow:0 16px 60px rgba(18,26,36,.2); }
.personal-workspace .modal-head .eyebrow { display:none; }
.personal-workspace .modal-head h2 { font-size:18px; }
.personal-workspace .modal-head { padding-bottom:15px; border-bottom:1px solid var(--line); margin-bottom:18px; }
.personal-workspace .experiment-control-dialog .modal-head { padding:22px 24px; margin:0; }
.personal-workspace input,.personal-workspace select,.personal-workspace textarea { font-family:inherit; font-size:12px; border-radius:5px; border-color:#dce2e8; }
.personal-workspace input:focus,.personal-workspace select:focus,.personal-workspace textarea:focus { outline:2px solid #b1dece; outline-offset:1px; }
.personal-workspace .trial-count-control .trial-count-step { width:34px; height:21px; min-height:0; padding:0; border-radius:0; font-size:10px; }
.personal-workspace .trial-count-control input { height:42px; font-size:17px; text-align:left; border-radius:0; }
.personal-workspace .empty { font-size:12px; color:#9099a5; padding:18px 0; }
.personal-workspace svg.lucide { width:16px; height:16px; flex-shrink:0; stroke-width:1.8; }
@media(max-width:1190px) {
 .personal-workspace .catalog-v2-shell { grid-template-columns:196px minmax(0,1fr); }
 .personal-workspace .catalog-v2-header { padding:13px 18px; }
 .personal-workspace .catalog-v2-content { padding:24px 22px; }
 .personal-workspace .catalog-v2-brand { display:none; }
 .personal-workspace .summary-grid .metric { padding:17px 12px; }
 .personal-workspace .summary-grid .metric .value { font-size:15px; }
 .personal-workspace #experiment-feedback-button .desktop-command-label { display:none; }
 .personal-brand { padding:25px 16px; }
 .personal-brand strong { font-size:14px; }
 .personal-workspace .trial-table th:nth-child(7),.personal-workspace .trial-table td:nth-child(7),
 .personal-workspace .trial-table th:nth-child(8),.personal-workspace .trial-table td:nth-child(8),
 .personal-workspace .trial-table col.trial-col-axis,.personal-workspace .trial-table col.trial-col-plan { display:none; }
}
"""


def _experiment_name(option):
    slug = option.get("value", "")
    label = option.get_text(" ", strip=True)
    parts = label.split(" | ", 2)
    name = parts[1].strip() if len(parts) > 1 and parts[0] == slug else label
    return name if name and name != "-" else slug


def decorate_personal_page(soup):
    if not soup.body or not soup.head:
        return
    experiment_names = {
        option.get("value", ""): _experiment_name(option)
        for option in soup.select("#dashboard-experiment option")
    }
    delete_modal = soup.select_one("#delete-modal")
    if delete_modal:
        delete_modal["data-direct-confirm"] = "true"
        confirmation = delete_modal.select_one("#delete-step-confirm")
        typed = delete_modal.select_one("#delete-step-type")
        field = delete_modal.select_one("#delete-confirm-input")
        if confirmation:
            confirmation["hidden"] = ""
        if typed:
            typed.attrs.pop("hidden", None)
            warning = soup.new_tag("p", attrs={"class": "hint"})
            warning.string = "회차, 산출물, 채팅 이력을 포함한 실험 기록이 영구 삭제됩니다."
            typed.insert(0, warning)
        if field:
            field["required"] = ""
            field["aria-label"] = "실험 삭제 확인 문구"
    soup.body["class"] = [*soup.body.get("class", []), "personal-workspace"]
    style = soup.new_tag("style", id="personal-workspace-style")
    style.string = DESKTOP_CSS
    soup.head.append(style)
    favicon = soup.new_tag("link", rel="icon", href="/_desktop/assets/app.ico")
    soup.head.append(favicon)

    def icon(name):
        return soup.new_tag("i", attrs={"data-lucide": name, "aria-hidden": "true"})

    def command(node, name, *, title=None, compact=False):
        label = node.get_text(" ", strip=True)
        if title:
            label = title
        for child in list(node.contents):
            child.extract()
        text = soup.new_tag("span", attrs={"class": "desktop-command-label"})
        text.string = label
        node.extend([icon(name), text])
        node["title"] = label
        node["aria-label"] = label
        if compact:
            node["class"] = [*node.get("class", []), "desktop-icon-only"]

    sidebar = soup.select_one(".catalog-v2-sidebar")
    if sidebar:
        sidebar.clear()
        brand = soup.new_tag("a", href="/", attrs={"class": "personal-brand"})
        image = soup.new_tag("img", src="/_desktop/assets/app.png", alt="")
        title = soup.new_tag("div")
        strong = soup.new_tag("strong")
        strong.string = "Research Agent"
        subtitle = soup.new_tag("small")
        subtitle.string = "개인 연구실"
        title.extend([strong, subtitle])
        brand.extend([image, title])
        sidebar.append(brand)
        nav = soup.new_tag("nav", attrs={"class": "personal-nav"})
        for href, label, name in (("/", "실험 대시보드", "layout-dashboard"), ("/settings", "API 설정", "settings-2")):
            link = soup.new_tag("a", href=href, attrs={"class": "active" if href == "/" else ""})
            link.extend([icon(name), label])
            nav.append(link)
        sidebar.append(nav)
        options = soup.select("#dashboard-experiment option")
        caption = soup.new_tag("div", attrs={"class": "personal-section-label"})
        caption.string = "내 실험"
        count = soup.new_tag("span")
        count.string = str(len(options))
        caption.append(count)
        sidebar.append(caption)
        experiments = soup.new_tag("div", attrs={"class": "personal-experiments"})
        current = soup.select_one("#current-competition")
        for option in options:
            slug = option.get("value", "")
            link = soup.new_tag("a", href="/?" + urlencode({"competition": slug}), title=option.get_text(),
                                attrs={"class": "personal-experiment" + (" active" if current and current.get("value") == slug else "")})
            text = soup.new_tag("span")
            text.string = experiment_names[slug]
            link.extend([icon("flask-conical"), text])
            experiments.append(link)
        sidebar.append(experiments)
        footer = soup.new_tag("div", attrs={"class": "personal-sidebar-footer"})
        footer.append(soup.new_tag("span", attrs={"class": "personal-local-mark"}))
        title = soup.new_tag("div")
        title.string = "로컬 작업공간"
        small = soup.new_tag("small")
        small.string = "Windows · 개인 전용"
        title.append(small)
        footer.append(title)
        sidebar.append(footer)
    brand = soup.select_one(".catalog-v2-header .catalog-v2-brand strong")
    if brand:
        brand.string = "작업공간 / 대시보드"
    eyebrow = soup.select_one(".dashboard-v2-title .eyebrow")
    if eyebrow:
        eyebrow.string = "실험 작업공간"
    current = soup.select_one("#current-competition")
    heading = soup.select_one(".dashboard-v2-title h1")
    if current and current.get("value") and heading:
        heading.string = experiment_names.get(current["value"], current["value"])
    controls = [
        ('#experiment-control-button', "play", "실험 제어", False),
        ('[data-open-modal="new-experiment-modal"]', "plus", "새 실험", False),
        ('#experiment-insight-button', "lightbulb", "인사이트", False),
        ('#experiment-feedback-button', "message-square", None, False),
        ('[data-open-modal="delete-modal"]', "trash-2", "실험 지우기", True),
        ('.dashboard-actions a[href="/settings"]', "key-round", "API 설정", True),
    ]
    for selector, name, title, compact in controls:
        for node in soup.select(selector):
            command(node, name, title=title, compact=compact)
    for node in soup.select(".tutorial-help-link"):
        node.decompose()
    for node in soup.select("[data-open-trial-detail]"):
        command(node, "chart-no-axes-combined", title="회차 상세 보기", compact=True)
    for node in soup.select("button[data-close-modal]"):
        command(node, "x", title="닫기", compact=True)
    translations = {"trial":"회차", "local":"로컬 점수", "submit":"제출 점수", "axis":"개선축", "plan":"계획", "best":"베스트"}
    for node in soup.select(".trial-table th"):
        label = node.get_text(strip=True)
        if label in translations:
            node.string = translations[label]
    for node in soup.select(".trial-table td:nth-child(9) .badge"):
        if node.get_text(strip=True).casefold() == "best":
            node.string = "최고"
    for node in soup.select(".dashboard-actions a"):
        if node.get_text(strip=True) == "새로고침":
            command(node, "refresh-cw", compact=True)
    metrics = soup.select("#experiment-summary .metric")
    if metrics:
        value = metrics[0].select_one(".value")
        states = {"ready_next_trial":"다음 회차 준비", "running":"실행 중", "starting":"시작 중", "resuming":"재개 중", "paused":"중단됨", "completed":"완료", "failed":"실패", "await_human_review":"검토 대기"}
        if value and value.get_text(strip=True) in states:
            value.string = states[value.get_text(strip=True)]
    for node, name in zip(metrics, ("activity", "git-branch", "circle-check", "trophy", "message-square")):
        label = node.select_one(".label")
        if label:
            label.insert(0, icon(name))
    for selector, name in ((".progress-panel h2", "terminal"), ("#trial-list-panel h2", "list-filter")):
        node = soup.select_one(selector)
        if node:
            if selector == "#trial-list-panel h2":
                node.string = "실험 회차"
            node.insert(0, icon(name))
    library = soup.new_tag("script", src="/_desktop/assets/lucide.min.js")
    soup.body.append(library)
    script = soup.new_tag("script")
    script.string = "if(window.lucide)lucide.createIcons();"
    soup.body.append(script)
