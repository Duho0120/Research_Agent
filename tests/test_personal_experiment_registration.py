from contextlib import closing
import http.client
from io import BytesIO
import json
import zipfile
from threading import Thread
from unittest.mock import DEFAULT, patch
from urllib.parse import parse_qs, urlencode, urlsplit

from bs4 import BeautifulSoup

from research_agent import demo_one_cycle, desktop_app, web_app
from research_agent.paths import competition_dir
from research_agent.personal_experiment import (
    build_dataset_followup_plan, load_datasets, load_registration, load_settings_history, settings_for_planner,
)
from research_agent.state_db import list_trials, upsert_trial


def test_desktop_registration_preserves_first_plan_and_draft(tmp_path_factory, monkeypatch):
    tmp_path = tmp_path_factory.mktemp("personal")
    monkeypatch.setenv("RESEARCH_AGENT_DATA_ROOT", str(tmp_path / "app"))
    monkeypatch.setenv("RESEARCH_AGENT_AUTH_ENABLED", "0")
    monkeypatch.setenv("RESEARCH_AGENT_DEPLOYMENT_MODE", "local")
    monkeypatch.setenv("RESEARCH_AGENT_RUNTIME_DIR", str(tmp_path / "runtime"))
    dataset = tmp_path / "sales.csv"
    dataset.write_text("day,sales\n2026-11-01,12\n", encoding="utf-8")
    code = tmp_path / "baseline.py"
    code.write_text("def fit():\n    pass\n", encoding="utf-8")
    form = {
        "title": "매출 기준 실험", "goal": "일별 매출 예측", "success_criteria": "고정 검증 MAE 개선",
        "metric": "MAE", "direction": "minimize", "task_type": "regression", "data_type": "table", "data_path": str(dataset),
        "data_description": "일별 판매량", "split": "마지막 7일", "sample_unit": "하루", "label": "sales 열",
        "code_path": str(code), "code_reference": "baseline.py의 fit 및 마지막 7일 평가",
    }
    endpoint = "/_desktop/personal-experiment"
    with desktop_app.create_server() as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)) as client:
                def request(path, fields=None):
                    headers = {"Cookie": f"{server.cookie_name}={server.access_token}"}
                    if fields is None:
                        client.request("GET", path, headers=headers)
                    else:
                        headers["Content-Type"] = "application/x-www-form-urlencoded"
                        client.request("POST", path, body=urlencode(fields), headers=headers)
                    response = client.getresponse()
                    return response.status, response.getheader("Location"), response.read().decode("utf-8")

                status, _, catalog = request("/experiments")
                assert status == 200
                soup = BeautifulSoup(catalog, "html.parser")
                assert soup.select_one(f'.personal-catalog-registration form[action="{endpoint}"]')
                assert soup.select_one('.personal-catalog-registration form[action="/action"]')
                assert soup.select_one('button[data-open-modal="new-experiment-modal"]')
                assert soup.select_one('#new-experiment-modal[hidden]')
                assert endpoint not in web_app.new_experiment_panel()

                partial_id = "personal-" + "1" * 32
                partial = {"experiment_id": partial_id, "title": "작성하다 중단한 실험", "input_revision": "1"}
                assert request("/_desktop/personal-draft", partial)[0] == 200
                partial_page = request("/?" + urlencode({"competition": partial_id}))[2]
                assert "작성하다 중단한 실험" in partial_page and "초안 저장됨" in partial_page
                assert "작성하다 중단한 실험" in request("/experiments?kind=personal")[2]
                competition_catalog = BeautifulSoup(request("/experiments?kind=competitions")[2], "html.parser")
                assert "작성하다 중단한 실험" not in competition_catalog.select_one('.personal-catalog-grid').get_text()
                assert request("/_desktop/personal-draft", {**partial, "title": "충돌한 변경"})[0] == 400
                assert load_registration(partial_id)["registration"]["title"] == partial["title"]
                upload_zone = soup.select_one('[data-registration-personal] [data-personal-drop-zone]')
                assert upload_zone is not None
                def upload(files, context="registration"):
                    boundary = "personal-upload-test-boundary"
                    parts = []
                    for filename, content in files:
                        parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode() + content + b'\r\n')
                    body = b''.join(parts) + f'--{boundary}--\r\n'.encode()
                    query = urlencode({"experiment_id": partial_id, "context": context})
                    client.request("POST", "/_desktop/personal-upload?" + query, body, {
                        "Cookie": f"{server.cookie_name}={server.access_token}",
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                    })
                    response = client.getresponse()
                    return response.status, json.loads(response.read())

                archive = BytesIO()
                with zipfile.ZipFile(archive, "w") as bundle:
                    bundle.writestr("skeleton_C1/sample.csv", "frame_idx,label\n0,1\n")
                    bundle.writestr("skeleton_C2/sample.csv", "frame_idx,label\n0,2\n")
                    bundle.writestr("../../escape.csv", "unsafe")
                status, uploaded = upload([("joints.zip", archive.getvalue()), ("labels.csv", b"id,label\n1,0\n")])
                assert status == 200 and uploaded["ok"], uploaded
                from pathlib import Path
                folder = Path(uploaded["path"])
                assert (folder / "skeleton_C1" / "sample.csv").read_text() == "frame_idx,label\n0,1\n"
                assert (folder / "skeleton_C2" / "sample.csv").exists()
                assert (folder / "labels.csv").exists() and len(uploaded["skipped"]) == 1
                assert len(load_datasets(partial_id)) == 1
                assert not (folder.parent.parent / "escape.csv").exists()
                assert upload([("broken.zip", b"bad zip")])[0] == 400
                assert (folder / "labels.csv").exists()
                status, staged = upload([("roi.csv", b"frame,x,y\n0,1,2\n")], context="dataset")
                assert status == 200 and Path(staged["path"]).is_dir()
                assert len(load_datasets(partial_id)) == 1

                status, _, preview = request(endpoint, {**form, "action": "preview"})
                assert status == 200
                assert "day, sales" in preview and "코드에서 읽은 함수·클래스" in preview
                assert "낮을수록 좋음" in preview and BeautifulSoup(preview, "html.parser").select_one('button[value="confirm"]')
                preview_id = BeautifulSoup(preview, "html.parser").select_one('input[name="experiment_id"]')["value"]
                assert load_registration(preview_id)["status"] == "draft"
                assert form["title"] in request("/experiments?kind=personal")[2]

                status, link, _ = request(endpoint, {**form, "action": "confirm", "experiment_id": preview_id})
                assert status == 303
                experiment_id = parse_qs(urlsplit(link).query)["competition"][0]
                assert load_registration(experiment_id)["status"] == "planned"
                assert list_trials(experiment_id)[0]["status"] == "planned"
                assert not (competition_dir(experiment_id) / "execution_profile.yaml").exists()
                assert "계획 확정됨" in request(link)[2]
                assert form["title"] in request("/experiments")[2]
                settings_endpoint = "/_desktop/personal-settings"
                original = load_registration(experiment_id)
                first_change = {
                    "experiment_id": experiment_id, "expected_revision": "0",
                    "data_description": "평일과 주말 일별 판매량", "note": "첫 계획에서 요일 분포를 확인한다.",
                }
                assert request(settings_endpoint, first_change)[0] == 303
                assert request(settings_endpoint, first_change)[0] == 400
                assert "1회차 계획 변경 초안" in request(link)[2]
                assert settings_for_planner(experiment_id, "trial_001")["note"] == first_change["note"]

                upsert_trial({"competition_id": experiment_id, "trial_id": "trial_001", "status": "completed"})
                next_change = {
                    "experiment_id": experiment_id, "expected_revision": "1",
                    "success_criteria": "주말 오차도 별도로 확인", "split": "마지막 14일 고정",
                    "note": "전체 MAE가 줄어도 주말 오차가 증가하면 검토한다.",
                }
                assert request(settings_endpoint, next_change)[0] == 303
                updated_page = request(link)[2]
                assert "2회차 계획 변경 초안" in updated_page
                assert "평가 조건이 바뀝니다" in updated_page
                next_settings = settings_for_planner(experiment_id, "trial_002")
                assert next_settings["settings"]["success_criteria"] == next_change["success_criteria"]
                assert next_settings["source_trial_id"] == "trial_001"
                with patch.multiple(
                    demo_one_cycle, load_demo_context=DEFAULT, create_demo_experiment_plan=DEFAULT,
                    _load_ready_demo_plan=DEFAULT, _archive_plan_revision=DEFAULT,
                    _pin_planning_code_base=DEFAULT, _build_planning_context_pack_if_needed=DEFAULT,
                    _write_plan_result=DEFAULT, _write_continuation_context=DEFAULT,
                    _write_proposed_plan_preview_safely=DEFAULT, render_demo_context=DEFAULT, write_base_summary=DEFAULT,
                ) as planner:
                    planner["_load_ready_demo_plan"].return_value = {"personal_settings_revision": 1}
                    planner["load_demo_context"].return_value = {"status": "ready", "competition": experiment_id}
                    planner["create_demo_experiment_plan"].return_value = {"status": "ready"}
                    planner["_build_planning_context_pack_if_needed"].return_value = {}
                    planner["render_demo_context"].return_value = "# Fixture plan context\n"
                    planner["write_base_summary"].return_value = {}
                    updated = demo_one_cycle.prepare_workspace_trial_plan(
                        experiment_id, "trial_002", source_trial_id="trial_001",
                    )
                    planner["_archive_plan_revision"].assert_called_once()
                    context = planner["create_demo_experiment_plan"].call_args.args[2]
                    assert demo_one_cycle._compact_delta_context_for_prompt(context)["personal_settings"] == next_settings
                    assert updated["plan"]["personal_settings_revision"] == 2
                assert settings_for_planner(experiment_id, "trial_001")["settings"]["split"] == form["split"]
                assert settings_for_planner(experiment_id, "trial_003")["note"] == ""
                assert request(settings_endpoint, {
                    "experiment_id": experiment_id, "expected_revision": "2", "restore_revision": "1",
                })[0] == 303
                history = load_settings_history(experiment_id, original)
                assert len(history) == 4 and history[3]["settings"] == history[1]["settings"]
                assert settings_for_planner(experiment_id, "trial_002")["settings"]["split"] == form["split"]
                assert load_registration(experiment_id) == original

                media = tmp_path / "media"
                media.mkdir()
                (media / "labels.csv").touch()
                for data_type, grouping, prompt in [("image", "개체 ID", "촬영 세션"), ("audio", "화자 ID", "녹음 세션")]:
                    media_form = {**form, "data_type": data_type, "data_path": str(media), "label": "labels.csv",
                                  "task_type": "classification", "code_path": "", "code_reference": ""}
                    status, _, preview = request(endpoint, {**media_form, "action": "preview"})
                    assert status == 200 and "labels.csv" in preview
                    assert prompt in preview and not BeautifulSoup(preview, "html.parser").select_one('button[value="confirm"]')
                    assert request(endpoint, {**media_form, "action": "confirm"})[0] == 400
                    status, link, _ = request(endpoint, {**media_form, "action": "draft"})
                    assert status == 303 and "초안 저장됨" in request(link)[2]
                    draft_id = parse_qs(urlsplit(link).query)["competition"][0]
                    assert list_trials(draft_id)[0]["status"] == "draft"
                    assert request(endpoint, {**media_form, "action": "confirm", "experiment_id": draft_id, "grouping": grouping})[1] == link
                    assert load_registration(draft_id)["registration"]["grouping"] == grouping
                    if data_type == "image":
                        image_experiment_id, image_experiment_url = draft_id, link

                dataset_endpoint = "/_desktop/personal-dataset"
                first_plan = load_registration(image_experiment_id)
                joints = media / "joints.csv"
                joints.write_text("frame,x,y\n0001,10,20\n", encoding="utf-8")
                roi = media / "roi.csv"
                roi.write_text("frame,left,top,width,height\n0001,1,2,3,4\n", encoding="utf-8")
                baseline_data = {
                    "experiment_id": image_experiment_id, "name": "관절 좌표", "path": str(joints),
                    "description": "프레임 번호로 이미지와 연결한다.", "scope": "baseline",
                }
                followup_data = {
                    "experiment_id": image_experiment_id, "name": "ROI 태깅", "path": str(roi),
                    "description": "프레임 번호로 연결하고 수동 ROI 영역을 모델 입력에 사용한다.", "scope": "followup",
                }
                assert request(dataset_endpoint, {**followup_data, "description": ""})[0] == 400
                assert request(dataset_endpoint, {**followup_data, "path": str(media / "missing.csv")})[0] == 400
                assert request(dataset_endpoint, baseline_data)[0] == 303
                assert "다음 회차 계획 초안" not in request(image_experiment_url)[2]
                assert request(dataset_endpoint, followup_data)[0] == 303
                assert request(dataset_endpoint, followup_data)[0] == 303
                datasets = load_datasets(image_experiment_id)
                assert len(datasets) == 3
                assert datasets[0]['id'] == 'registration-data'
                assert load_registration(image_experiment_id) == first_plan
                followup = build_dataset_followup_plan(first_plan, datasets)
                assert followup["comparison_trial_id"] == "trial_001"
                assert followup["baseline_dataset_ids"] == [item['id'] for item in datasets if item['scope'] == 'baseline']
                assert followup["changes"][0]["description"] == followup_data["description"]
                assert followup["split"] == form["split"] and followup["metric"] == form["metric"]
                page = request(image_experiment_url)[2]
                assert "다음 회차 계획 초안" in page and followup_data["description"] in page
                upsert_trial({"competition_id": image_experiment_id, "trial_id": "trial_001", "status": "completed"})
                assert request(dataset_endpoint, {**baseline_data, "name": "또 다른 기준 데이터"})[0] == 400
                assert joints.read_text(encoding="utf-8") == "frame,x,y\n0001,10,20\n"
                assert roi.read_text(encoding="utf-8") == "frame,left,top,width,height\n0001,1,2,3,4\n"
        finally:
            server.shutdown()
            worker.join(timeout=5)
    assert dataset.read_text(encoding="utf-8") == "day,sales\n2026-11-01,12\n"
    assert code.read_text(encoding="utf-8") == "def fit():\n    pass\n"
