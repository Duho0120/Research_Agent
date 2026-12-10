"""Stage 4: real execution events, not just a score at the end.

Isolated, synthetic fixtures only -- no patient data, no real competition.
Each test names the real gap it closes: execution_core/orchestrator.py used
to collect everything in one lump after the child exited (`capture_output=
True`), so nothing about *how* a trial got its score -- the group-overlap
check, what the model actually was, whether predictions came back in the
right shape -- survived past that one process boundary.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from execution_core import run_trial
from execution_core.observation import ChildObservation, RunObservation


LOADER = '''
def load_samples(data_dir, split):
    groups = {"g1": "train", "g2": "train", "g3": "holdout", "g4": "holdout"}
    rows = []
    for group, assignment in groups.items():
        for i in range(5):
            rows.append({"id": f"{group}-{i}", "x": float(i), "label": i % 2,
                         "group": group, "__split": assignment})
    return rows

def label_keys():
    return ["label"]
'''

MODEL = '''
class _Classifier:
    pass

def fit(train_samples):
    return _Classifier()

def predict_batch(fitted, samples):
    return [{"label": sample["x"] > 2} for sample in samples]
'''


def _workspace(root: Path) -> None:
    (root / "data_loader.py").write_text(LOADER, encoding="utf-8")
    (root / "model.py").write_text(MODEL, encoding="utf-8")


class ObservedTrialRunTest(unittest.TestCase):
    """run_trial(trial_directory=...) journals the attempt it is running."""

    def _run(self, workspace: Path, trial_dir: Path):
        return run_trial(
            workspace, sys.executable, data_dir=workspace, metric="macro_f1",
            timeout=120, write_submission_artifact=False, group_key="group",
            split_strategy="predefined", classification_labels=[0, 1],
            trial_directory=trial_dir, competition="isolated-demo", trial_id="trial_001",
        )

    def test_real_group_split_overlap_check_and_model_identity_land_in_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace, trial = root / "workspace", root / "trial_001"
            workspace.mkdir()
            trial.mkdir()
            _workspace(workspace)

            result = self._run(workspace, trial)
            self.assertEqual(result["status"], "completed")
            self.assertIn("observation", result)
            self.assertEqual(result["observation"]["attempt_id"], result["observation"]["attempt_id"])

            outputs = workspace / "outputs"
            split_manifest = json.loads((outputs / "split_manifest.json").read_text(encoding="utf-8"))
            # The two held-back groups never also appear on the train side --
            # recorded from the actual rows the child split, not asserted from
            # the plan's intent.
            self.assertEqual(split_manifest["group_check"], "passed")
            self.assertEqual(sorted(split_manifest["train_groups"]), ["g1", "g2"])
            self.assertEqual(sorted(split_manifest["holdout_groups"]), ["g3", "g4"])
            self.assertEqual(split_manifest["overlapping_groups"], [])

            pipeline_summary = json.loads((outputs / "pipeline_summary.json").read_text(encoding="utf-8"))
            # The model actually fit, read off the object fit() returned --
            # not left blank the way a contract trial's facts used to be.
            self.assertEqual(pipeline_summary["class_name"], "_Classifier")
            self.assertEqual(pipeline_summary["evidence"], "fit_returned_object")

            predictions = (outputs / "validation_predictions.csv").read_text(encoding="utf-8")
            self.assertIn("sample_id,label_key,truth,prediction", predictions.splitlines()[0])
            checks = (outputs / "prediction_format_check.csv").read_text(encoding="utf-8")
            self.assertIn("passed", checks)

    def test_event_journal_is_durable_and_sequenced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace, trial = root / "workspace", root / "trial_001"
            workspace.mkdir()
            trial.mkdir()
            _workspace(workspace)

            result = self._run(workspace, trial)
            events_path = Path(result["observation"]["events_path"])
            rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
            sequences = [row["sequence"] for row in rows]
            self.assertEqual(sequences, sorted(sequences))
            stages_seen = {row["stage"] for row in rows}
            self.assertTrue({"import_loader", "split", "fit", "predict_holdout"} <= stages_seen)

            summary = json.loads((trial / "internal" / "execution_observation.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["competition"], "isolated-demo")

    def test_a_relative_trial_directory_still_lands_in_the_right_place(self):
        """The child runs with cwd=workspace, not this process's cwd. A
        relative trial_directory must not resolve against the child's
        directory and silently write diagnostics nowhere the caller looks."""
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace, trial = root / "workspace", root / "trial_001"
            workspace.mkdir()
            trial.mkdir()
            _workspace(workspace)

            previous_cwd = os.getcwd()
            os.chdir(root)
            try:
                result = run_trial(
                    "workspace", sys.executable, data_dir="workspace", metric="macro_f1",
                    timeout=120, write_submission_artifact=False, group_key="group",
                    split_strategy="predefined", classification_labels=[0, 1],
                    trial_directory="trial_001", competition="isolated-demo", trial_id="trial_001",
                )
            finally:
                os.chdir(previous_cwd)

            self.assertEqual(result["status"], "completed")
            self.assertTrue((workspace / "outputs" / "split_manifest.json").is_file())
            # And nothing leaked into a wrong nested copy under the workspace.
            self.assertFalse((workspace / "trial_001").exists())

    def test_without_trial_directory_behaves_exactly_as_before(self):
        """The optional parameter changes nothing when a caller omits it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _workspace(root)
            result = run_trial(
                root, sys.executable, data_dir=root, metric="macro_f1", timeout=120,
                write_submission_artifact=False, group_key="group", split_strategy="predefined",
                classification_labels=[0, 1],
            )
            self.assertEqual(result["status"], "completed")
            self.assertNotIn("observation", result)
            self.assertNotIn("_outputs_dir", result)
            self.assertFalse((root / "outputs" / "split_manifest.json").exists())


TRAINING_PROGRESS_MODEL = '''
import json
import sys

class _Classifier:
    pass

def fit(train_samples):
    for epoch in range(3):
        print(json.dumps({"event": "training_progress", "epoch": epoch, "loss": 1.0 / (epoch + 1)}),
              file=sys.stderr, flush=True)
    return _Classifier()

def predict_batch(fitted, samples):
    return [{"label": sample["x"] > 2} for sample in samples]
'''


class TrainingProgressIngestTest(unittest.TestCase):
    """A model that reports real epoch/loss progress to stderr during fit()
    must have that progress survive into the durable journal -- not just a
    final score, and nothing fabricated for a model that reports nothing."""

    def test_model_reported_progress_lands_in_the_durable_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace, trial = root / "workspace", root / "trial_001"
            workspace.mkdir()
            trial.mkdir()
            (workspace / "data_loader.py").write_text(LOADER, encoding="utf-8")
            (workspace / "model.py").write_text(TRAINING_PROGRESS_MODEL, encoding="utf-8")

            result = run_trial(
                workspace, sys.executable, data_dir=workspace, metric="macro_f1",
                timeout=120, write_submission_artifact=False, group_key="group",
                split_strategy="predefined", classification_labels=[0, 1],
                trial_directory=trial, competition="isolated-demo", trial_id="trial_001",
            )
            self.assertEqual(result["status"], "completed")
            summary = json.loads((trial / "internal" / "execution_observation.json").read_text(encoding="utf-8"))
            # The last epoch actually reported, not a count derived from
            # anything the framework assumed about how training would go.
            self.assertEqual(summary["training_progress"]["epoch"], 2)
            self.assertAlmostEqual(summary["training_progress"]["loss"], 1 / 3)

    def test_a_model_that_reports_nothing_leaves_training_progress_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace, trial = root / "workspace", root / "trial_001"
            workspace.mkdir()
            trial.mkdir()
            _workspace(workspace)

            self._run = lambda: run_trial(
                workspace, sys.executable, data_dir=workspace, metric="macro_f1",
                timeout=120, write_submission_artifact=False, group_key="group",
                split_strategy="predefined", classification_labels=[0, 1],
                trial_directory=trial, competition="isolated-demo", trial_id="trial_001",
            )
            result = self._run()
            self.assertEqual(result["status"], "completed")
            summary = json.loads((trial / "internal" / "execution_observation.json").read_text(encoding="utf-8"))
            self.assertIsNone(summary["training_progress"])


class AttemptInterruptionTest(unittest.TestCase):
    """A crashed attempt is visible to the next one, not silently dropped."""

    def test_unfinished_attempt_is_reported_interrupted_to_the_next_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp)
            first = RunObservation(trial, competition="c", trial_id="t1", execution_model="contract")
            # Simulate a crash: no finish() call, process just dies here.
            second = RunObservation(trial, competition="c", trial_id="t1", execution_model="contract")
            self.assertEqual(second.summary["last_event"]["details"]["previous_attempt_status"], "interrupted")
            self.assertEqual(second.summary["previous_attempt_id"], first.attempt_id)

    def test_child_observation_flags_overlapping_groups_as_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            child = ChildObservation(Path(tmp))
            train = [{"id": "a", "group": "shared"}, {"id": "b", "group": "only_train"}]
            holdout = [{"id": "c", "group": "shared"}]
            manifest = child.split(train, holdout, group_key="group", strategy="predefined",
                                    seed=1, ratio=0.5, fingerprint="abc")
            self.assertEqual(manifest["group_check"], "failed")
            self.assertEqual(manifest["overlapping_groups"], ["shared"])


class ContractPipelineObservationTest(unittest.TestCase):
    """The bridge from the loop (contract_execution.py) threads the trial's
    own directory into execution_core, so the journal lands where the rest of
    the trial's artifacts already live -- not in a temp dir that vanishes
    when the process exits."""

    def test_run_contract_pipeline_journals_into_the_real_trial_directory(self):
        import unittest.mock as mock

        from execution_core import metrics as metrics_module
        from research_agent import contract_execution

        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            workspace = Path(ws_tmp)
            _workspace(workspace)
            (workspace / "outputs").mkdir()
            trial_path = Path(exp_tmp) / "trial_001"

            profile = {
                "project_root": str(workspace), "python": sys.executable, "data_dir": str(workspace),
                "artifacts": {}, "execution_model": "contract", "group_key": "group",
                "split_strategy": "predefined", "classification_labels": [0, 1],
                "platform": "local_research",
            }
            spec = metrics_module.resolve("macro_f1")

            with mock.patch.object(contract_execution, "trial_dir", lambda _c, t: trial_path), \
                 mock.patch.object(contract_execution, "validate_execution_profile",
                                    return_value={"status": "ready", "issues": []}), \
                 mock.patch.object(contract_execution, "load_execution_profile", return_value=profile), \
                 mock.patch.object(contract_execution, "provision_metric",
                                    return_value={"status": "ready", "spec": spec, "confidence": "high"}), \
                 mock.patch.object(contract_execution, "log_decision"):
                result = contract_execution.run_contract_pipeline("isolated-demo", "trial_001", run_now=True)

            self.assertEqual("completed", result["status"])
            self.assertIn("observation", result["trial"])
            self.assertTrue((trial_path / "internal" / "execution_observation.json").is_file())
            self.assertTrue((workspace / "outputs" / "split_manifest.json").is_file())

            # Declared vs. actual: every file the framework promises for a
            # contract trial is checked against the real filesystem, not
            # assumed present because the trial completed.
            diagnostics = {item["path"]: item for item in result["artifacts"]["diagnostics"]}
            self.assertEqual(
                {"outputs/pipeline_summary.json", "outputs/split_manifest.json",
                 "outputs/validation_predictions.csv", "outputs/prediction_format_check.csv"},
                set(diagnostics),
            )
            self.assertTrue(all(item["exists"] for item in diagnostics.values()))


if __name__ == "__main__":
    unittest.main()
