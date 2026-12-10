import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent import trial_detail_record as records


class TrialDetailRecordTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.memory_patch = patch.object(records, "competition_memory_dir", return_value=self.root)
        self.memory_patch.start()
        self.addCleanup(self.memory_patch.stop)

    def usage_log(self, rows):
        (self.root / "token_usage.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    def test_usage_preserves_retries_and_cache_without_double_counting(self):
        row = {"competition": "demo", "trial_id": "trial_002", "call_type": "code_writing",
               "raw_usage": {"input_tokens": 100, "output_tokens": 20,
                             "input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 20}}}
        self.usage_log([row, row, {**row, "trial_id": "trial_001"}, {**row, "competition": "other"}])
        result = records.write_trial_detail_record("demo", "trial_002", out_dir=self.root)
        self.assertEqual(len(result["token_usage"]), 2)
        self.assertEqual(result["code_writer_retries"], 1)
        self.assertEqual(result["token_usage"][0]["total_tokens"], 120)
        self.assertEqual(result["token_usage"][0]["cached_input_tokens"], 50)
        self.assertEqual(result["token_usage"][0]["cache_write_tokens"], 20)
        self.assertIn("pricing_date", result["cost_estimate"])

    def test_unknown_usage_stays_unknown(self):
        self.usage_log([{"trial_id": "trial_002", "raw_usage": {}}])
        row = records.trial_usage_rows("demo", "trial_002")[0]
        self.assertIsNone(row["total_tokens"])
        self.assertIsNone(row["cached_input_tokens"])

    def test_execution_duration_accumulates_and_exception_is_preserved(self):
        @records.track_trial_run(lambda competition, trial: self.root)
        def execute(competition, trial, fail=False):
            pending = json.loads((self.root / "internal" / "trial_detail_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(pending["recording_status"], "running")
            self.assertTrue(pending["started_at"])
            if fail:
                raise RuntimeError("execution failed")
            return {"status": "duplicate_submission"}

        with patch.object(records.time, "monotonic", side_effect=[10.0, 12.0, 20.0, 23.0]):
            self.assertEqual(execute("demo", "trial_002")["status"], "duplicate_submission")
            with self.assertRaisesRegex(RuntimeError, "execution failed"):
                execute("demo", "trial_002", fail=True)
        data = json.loads((self.root / "internal" / "trial_detail_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(data["duration_seconds"], 5)
        self.assertEqual(len(data["execution_runs"]), 2)
        self.assertIsNone(data["fit_seconds"])
        self.assertEqual(data["recording_status"], "interrupted")
        self.assertTrue(data["finished_at"])

    def test_historical_backfill_does_not_invent_runtime(self):
        result = records.write_trial_detail_record("demo", "trial_002", out_dir=self.root)
        self.assertIsNone(result["duration_seconds"])
        self.assertIsNone(result["code_writer_retries"])

    def test_null_record_does_not_hide_valid_runtime_or_nested_retry(self):
        value = records.resolve_execution_info(self.root, recorded={"duration_seconds": None, "fit_seconds": None},
            metrics={"fit_seconds": 12.5}, loop={"code_writer": {"code_writer_attempt": 3}},
            workspace={"duration_seconds": 20})
        self.assertEqual(value["duration_seconds"], 20)
        self.assertEqual(value["duration_scope"], "pipeline")
        self.assertEqual(value["fit_seconds"], 12.5)
        self.assertEqual(value["code_writer_retries"], 2)

    def test_training_stage_and_zero_fit_time_are_distinct(self):
        value = records.resolve_execution_info(self.root, recorded={}, metrics={"fit_seconds": 0}, loop={},
            workspace={"command_results": [{"stage": "train", "duration_seconds": 2},
                                            {"stage": "train", "duration_seconds": 3},
                                            {"stage": "predict", "duration_seconds": 9}]})
        self.assertEqual(value["fit_seconds"], 0)
        self.assertEqual(value["training_seconds"], 5)

    def test_telemetry_io_error_does_not_fail_the_experiment(self):
        def unavailable(competition, trial_id):
            raise OSError("storage unavailable")

        @records.track_trial_run(unavailable)
        def execute(competition, trial_id):
            return {"status": "completed"}

        with patch("builtins.print"):
            self.assertEqual(execute("demo", "trial_002"), {"status": "completed"})
