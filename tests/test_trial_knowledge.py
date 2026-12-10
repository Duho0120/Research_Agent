import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent.trial_knowledge import draft_reading, record_trial_observation


COMPARISON = {"axis": "data_split_cv", "score_directions": ("비교 제한", "미확인"),
              "validation_changed": True, "duplicate": True}


def response(title="검증 조건이 달라진 비교", *, keep=True):
    draft = {"keep": keep, "title": title if keep else "",
             "interpretation": "동일한 조건의 결과가 필요합니다." if keep else "",
             "followup": "파일을 다르게 만들어 제출하세요." if keep else ""}
    return {"status": "completed", "output_text": json.dumps(draft, ensure_ascii=False),
            "usage": {"input_tokens": 40, "output_tokens": 20}}


class TrialKnowledgeModelTest(unittest.TestCase):
    def test_prompt_projects_only_allowed_enum_values_and_keeps_usage_on_invalid_response(self):
        client = Mock()
        client.create_response.return_value = response("로컬 성능 개선 확인")
        draft, generation = draft_reading(client, dict(COMPARISON, trial="trial_043", local_score=0.521))
        payload = client.create_response.call_args.args[0]
        self.assertIsNone(draft)
        self.assertEqual(generation["status"], "invalid_response")
        self.assertEqual(generation["usage"]["input_tokens"], 40)
        self.assertFalse(payload["store"])
        self.assertEqual(json.loads(payload["input"].split("\n", 1)[1]), {
            "변경 유형": "검증 방식", "점수 방향": {"로컬": "비교 제한", "제출": "미확인"},
            "검증 조건 변경": True, "제출 파일 중복": True,
        })

    def test_failure_or_retry_preserves_the_local_observation(self):
        for api_failure in (True, False):
            with self.subTest(api_failure=api_failure), tempfile.TemporaryDirectory() as folder:
                client = Mock()
                client.create_response.return_value = response()
                if api_failure:
                    client.create_response.side_effect = RuntimeError("request failed")

                def local_node(competition, trial, *, comparison):
                    comparison.update(COMPARISON)
                    return {"reading": {"title": "검증 조건 변경", "intro": "로컬 비교는 제한됩니다.",
                                        "rows": [("다음 비교 아이디어", "같은 조건에서 비교하세요.")]}}

                root = Path(folder).resolve()
                with patch("research_agent.trial_knowledge.review_root", return_value=root), \
                     patch("research_agent.trial_knowledge.observation_node", side_effect=local_node):
                    self.assertEqual(record_trial_observation("demo", "trial_002", client=client), "recorded")
                    self.assertEqual(record_trial_observation("demo", "trial_002", client=client), "already_recorded")
                client.create_response.assert_called_once()
                node = json.loads((root / "demo/trial_observations/trial_002.json").read_text(encoding="utf-8"))
                self.assertEqual(node["generation"]["status"], "request_failed" if api_failure else "written")
                self.assertEqual(node["reading"]["intro"], "로컬 비교는 제한됩니다.")
                self.assertEqual(node["reading"]["rows"][-1][1], "같은 조건에서 비교하세요.")

    def test_no_observation_skips_model(self):
        with tempfile.TemporaryDirectory() as folder:
            client = Mock()
            with patch("research_agent.trial_knowledge.review_root", return_value=Path(folder).resolve()), \
                 patch("research_agent.trial_knowledge.observation_node", return_value=None):
                self.assertEqual(record_trial_observation("demo", "trial_002", client=client), "no_new_node")
            client.create_response.assert_not_called()
