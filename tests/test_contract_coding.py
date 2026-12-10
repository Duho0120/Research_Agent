"""Stage 3b-2: asking for model.py, and what happens to the answer.

The legacy coding path reads returned source through twelve checks before
running anything, and every one of them has at some point been satisfied in
letter while skipped in substance. Here two checks remain, both about things
that would waste a run rather than fake a result, and the verdict comes from
executing the code.
"""

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from research_agent import contract_coding
from research_agent.contract_coding import _apply_response, validate_contract_code


GOOD_MODEL = "def fit(train_samples):\n    return None\n\n\ndef predict(fitted, sample):\n    return {'y': 1}\n"


def _handoff(root: Path, allowed=("model.py",)) -> dict:
    return {"project_root": str(root), "allowed_paths": list(allowed)}


class WritableScopeTest(unittest.TestCase):
    """The loader is unlocked only by the axis that is about the loader.

    Rewriting it changes what every past score meant, so it is a decision the
    plan has to make out loud -- the same gate the legacy path applied, kept."""

    def test_dataset_runtime_constraints_are_explicit_and_optional(self):
        common = {'plan': 'Baseline regression', 'primary_axis': '', 'writable': ['model.py'],
                  'loader_sample': None, 'feedback': None}
        plain = contract_coding._build_prompt('demo', **common)
        self.assertNotIn('Required execution constraints for this dataset', plain)
        constrained = contract_coding._build_prompt('demo', runtime_constraints=['Use all rows in bounded batches.'], **common)
        self.assertIn('Use all rows in bounded batches.', constrained)

    def test_model_only_by_default(self):
        self.assertEqual(["model.py"], contract_coding._writable_files(""))
        self.assertEqual(["model.py"], contract_coding._writable_files("feature_engineering"))

    def test_the_data_loading_axis_unlocks_the_loader(self):
        self.assertEqual(
            ["model.py", "data_loader.py"], contract_coding._writable_files("data_loading")
        )

    def test_whatever_is_not_writable_is_named_forbidden(self):
        forbidden = contract_coding._forbidden_files(["model.py"])
        self.assertIn("data_loader.py", forbidden)
        self.assertIn("outputs/metrics.json", forbidden)
        self.assertNotIn("model.py", forbidden)


class ApplyResponseTest(unittest.TestCase):
    def test_a_file_in_scope_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                _handoff(root), {"files": [{"path": "model.py", "content": GOOD_MODEL}]}
            )
            self.assertEqual([], result["issues"])
            self.assertEqual(["model.py"], result["changed_files"])
            self.assertIn("def fit", (root / "model.py").read_text(encoding="utf-8"))

    def test_an_empty_padding_entry_is_ignored(self):
        """Real incident: a correct response was thrown away over one of these.

        The model returned model.py plus a trailing {"path": "", "content": ""}.
        Refusing the whole response cost a 5,000-token call and produced the
        useless verdict wrote_outside_scope:<empty>. An entry asking for
        nothing is a no-op, not a scope violation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                _handoff(root),
                {"files": [{"path": "model.py", "content": GOOD_MODEL}, {"path": "", "content": ""}]},
            )
            self.assertEqual([], result["issues"])
            self.assertEqual(["model.py"], result["changed_files"])

    def test_an_empty_out_of_scope_placeholder_is_ignored(self):
        """A named blank placeholder cannot alter files outside the contract."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                _handoff(root),
                {
                    "files": [
                        {"path": "model.py", "content": GOOD_MODEL},
                        {"path": "README", "content": ""},
                    ]
                },
            )
            self.assertEqual([], result["issues"])
            self.assertEqual(["model.py"], result["changed_files"])
            self.assertFalse((root / "README").exists())

    def test_a_named_file_with_no_content_still_fails(self):
        """Declaring a file and supplying nothing is not padding."""
        with tempfile.TemporaryDirectory() as tmp:
            result = _apply_response(
                _handoff(Path(tmp)), {"files": [{"path": "model.py", "content": "   "}]}
            )
            self.assertEqual(["empty_content:model.py"], result["issues"])

    def test_out_of_scope_writes_nothing_at_all(self):
        """Refused as a unit: a half-applied change leaves a workspace that
        matches neither the previous trial nor this one."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                _handoff(root),
                {
                    "files": [
                        {"path": "model.py", "content": GOOD_MODEL},
                        {"path": "data_loader.py", "content": "x = 1"},
                    ]
                },
            )
            self.assertEqual(["wrote_outside_scope:data_loader.py"], result["issues"])
            self.assertFalse((root / "model.py").exists())


class ApplyPatchTest(unittest.TestCase):
    """Find/replace patching for a continuation trial, ported from
    workspace_code_writer.py's _apply_patch_updates. The point is output
    tokens proportional to the size of the change instead of the size of the
    whole file -- verified for real in execution_core work: patching a real
    151-line model.py cost 400 output tokens against 4,612 for regenerating
    the same file whole."""

    BASE = "def fit(t):\n    degrees = [1, 2, 3]\n    return {'degrees': degrees}\n\n\ndef predict(f, s):\n    return {'y': 1}\n"

    def _handoff_with_base(self, root: Path) -> dict:
        (root / "model.py").write_text(self.BASE, encoding="utf-8")
        return {
            "project_root": str(root),
            "allowed_paths": ["model.py"],
            "base_code_restored": ["model.py"],
        }

    def test_a_unique_find_is_patched_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                self._handoff_with_base(root),
                {
                    "patch_updates": [
                        {"path": "model.py", "find": "degrees = [1, 2, 3]",
                         "replace": "degrees = [1, 2, 3, 4]", "reason": "widen grid"}
                    ]
                },
            )
            self.assertEqual([], result["issues"])
            self.assertEqual(["model.py"], result["changed_files"])
            patched = (root / "model.py").read_text(encoding="utf-8")
            self.assertIn("[1, 2, 3, 4]", patched)
            # Everything else survives untouched -- the whole point of patching
            # over regenerating.
            self.assertIn("def predict(f, s):\n    return {'y': 1}", patched)

    def test_a_non_unique_find_is_rejected_rather_than_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
            handoff = {"project_root": str(root), "allowed_paths": ["model.py"], "base_code_restored": ["model.py"]}
            result = _apply_response(
                handoff, {"patch_updates": [{"path": "model.py", "find": "x = 1", "replace": "x = 2", "reason": "r"}]}
            )
            self.assertEqual(["patch_find_not_unique:model.py"], result["issues"])
            self.assertEqual("x = 1\nx = 1\n", (root / "model.py").read_text(encoding="utf-8"))

    def test_a_missing_find_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                self._handoff_with_base(root),
                {"patch_updates": [{"path": "model.py", "find": "not_in_the_file", "replace": "x", "reason": "r"}]},
            )
            self.assertEqual(["patch_find_not_found:model.py"], result["issues"])

    def test_a_patch_producing_invalid_python_is_rejected_and_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                self._handoff_with_base(root),
                {"patch_updates": [{"path": "model.py", "find": "degrees = [1, 2, 3]", "replace": "degrees = [", "reason": "r"}]},
            )
            self.assertTrue(result["issues"][0].startswith("patch_result_invalid_syntax"))
            self.assertEqual(self.BASE, (root / "model.py").read_text(encoding="utf-8"))

    def test_more_patches_than_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            patches = [
                {"path": "model.py", "find": f"x{i}", "replace": f"y{i}", "reason": "r"}
                for i in range(contract_coding.PATCH_BUDGET + 1)
            ]
            result = _apply_response(self._handoff_with_base(root), {"patch_updates": patches})
            self.assertTrue(result["issues"][0].startswith("too_many_patch_updates"))

    def test_a_path_with_restored_base_code_cannot_be_rewritten_whole(self):
        """The escape hatch that made patching pointless: rewrite the whole
        file via `files` instead of bothering with find/replace. Blocked the
        same way workspace_code_writer.py blocks full_file_update in
        patch-only mode."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = _apply_response(
                self._handoff_with_base(root),
                {"files": [{"path": "model.py", "content": "def fit(t): return None\ndef predict(f,s): return {}\n"}]},
            )
            self.assertEqual(
                ["full_file_rewrite_not_allowed_for_patched_path:model.py"], result["issues"]
            )

    def test_a_new_file_with_no_restored_base_still_uses_files(self):
        """data_loader.py, freshly unlocked by the data_loading axis, has no
        prior content to find text in -- there is nothing to patch."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            handoff = {
                "project_root": str(root),
                "allowed_paths": ["model.py", "data_loader.py"],
                "base_code_restored": ["model.py"],
            }
            (root / "model.py").write_text(self.BASE, encoding="utf-8")
            result = _apply_response(
                handoff,
                {
                    "patch_updates": [{"path": "model.py", "find": "degrees = [1, 2, 3]", "replace": "degrees = [1, 2]", "reason": "r"}],
                    "files": [{"path": "data_loader.py", "content": "def load_samples(d, s): return []\n"}],
                },
            )
            self.assertEqual([], result["issues"])
            self.assertEqual(["data_loader.py", "model.py"], sorted(result["changed_files"]))

    def test_no_patches_and_no_files_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = _apply_response(self._handoff_with_base(Path(tmp)), {"patch_updates": [], "files": []})
            self.assertEqual(["response_declared_no_changes"], result["issues"])


class StaticCheckTest(unittest.TestCase):
    """Only what would waste a run. Whether the model is any good is the
    trial's job, and asking source code that question is what kept failing."""

    def test_a_valid_model_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.py").write_text(GOOD_MODEL, encoding="utf-8")
            self.assertEqual([], validate_contract_code(root, _handoff(root), ["model.py"]))

    def test_a_missing_function_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.py").write_text("def fit(t):\n    return None\n", encoding="utf-8")
            self.assertEqual(
                ["model_missing_function:predict"],
                validate_contract_code(root, _handoff(root), ["model.py"]),
            )

    def test_a_file_that_cannot_be_imported_is_caught_before_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.py").write_text("def fit(:\n", encoding="utf-8")
            issues = validate_contract_code(root, _handoff(root), ["model.py"])
            self.assertTrue(issues[0].startswith("model_does_not_parse"), issues)

    def test_a_constant_predictor_is_not_rejected_here(self):
        """Deliberately allowed through. It is caught by running it, where a
        source check can be talked around and an observation cannot."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.py").write_text(
                "def fit(t):\n    return None\n\n\ndef predict(f, s):\n    return {'x': 0.0}\n",
                encoding="utf-8",
            )
            self.assertEqual([], validate_contract_code(root, _handoff(root), ["model.py"]))


class PromptTest(unittest.TestCase):
    """One prompt string, built once.

    Real incident: the legacy path rendered the audit copy and the API payload
    from separate code, and a section that appeared in the report was never in
    the request -- for several trials, unnoticed."""

    def _prompt(self, **kwargs) -> str:
        defaults = {"plan": "PLAN-MARKER", "primary_axis": "feature_engineering",
                    "writable": ["model.py"], "loader_sample": None, "feedback": None}
        return contract_coding._build_prompt("demo", **{**defaults, **kwargs})

    def test_the_contract_and_the_plan_are_both_in_it(self):
        prompt = self._prompt()
        self.assertIn("def fit(train_samples", prompt)
        self.assertIn("def predict(fitted", prompt)
        self.assertIn("sparse_output=False", prompt)
        self.assertIn("PLAN-MARKER", prompt)

    def test_the_loader_contract_appears_only_when_the_loader_is_writable(self):
        self.assertNotIn("def load_samples", self._prompt())
        self.assertIn("def load_samples", self._prompt(writable=["model.py", "data_loader.py"]))

    def test_rejection_feedback_carries_the_stage_and_the_traceback(self):
        prompt = self._prompt(
            feedback={"failed_stage": "fit", "issues": ["execution_failed:fit"], "error": "ZeroDivisionError-MARKER"}
        )
        self.assertIn("Failed at stage: fit", prompt)
        self.assertIn("ZeroDivisionError-MARKER", prompt)

    def test_the_scoring_axis_is_told_the_metric_is_not_negotiable(self):
        prompt = self._prompt(primary_axis="scoring_logic")
        self.assertIn("the metric is fixed by the competition", prompt)

    def test_the_saved_request_is_the_string_that_was_sent(self):
        handoff = {"prompt": "EXACT-TEXT", "allowed_paths": ["model.py"], "primary_change_axis": ""}
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(contract_coding, "trial_dir", return_value=Path(tmp)):
                with unittest.mock.patch.object(contract_coding, "log_decision"):
                    path = contract_coding.write_contract_coding_request("demo", "trial_001", handoff)
            self.assertEqual("EXACT-TEXT\n", path.read_text(encoding="utf-8"))

    def test_response_format_asks_for_patches_when_there_is_base_code(self):
        prompt = self._prompt(base_code={"model.py": "def fit(t): pass\n"})
        self.assertIn("patch_updates", prompt)
        self.assertIn("Do not rewrite the file", prompt)
        self.assertNotIn('"content": "<the complete file>"', prompt)

    def test_response_format_asks_for_the_whole_file_with_no_base_code(self):
        prompt = self._prompt()
        self.assertIn('"content": "<the complete file>"', prompt)
        self.assertNotIn("patch_updates", prompt)


class BaseCodeRestoreTest(unittest.TestCase):
    """The base trial's code is restored into the workspace and shown to the
    writer, so a continuation plan is built against what is actually there.

    Real incident: without this, trial_005's plan was built from an empty
    base_summary and asked the writer to tune a LogisticRegression that never
    existed -- the real model was a polynomial extrapolator -- because nothing
    in the prompt said what code was actually running."""

    def _snapshot(self, competition: str, trial_id: str, content: str):
        from research_agent.code_snapshot import save_trial_code_snapshot

        with tempfile.TemporaryDirectory() as project_tmp:
            project_root = Path(project_tmp)
            (project_root / "model.py").write_text(content, encoding="utf-8")
            save_trial_code_snapshot(
                contract_coding.trial_dir(competition, trial_id),
                project_root,
                ["model.py"],
                allowed_paths=["model.py"],
            )

    def test_the_base_trials_code_is_written_into_the_new_workspace(self):
        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with unittest.mock.patch.object(contract_coding, "trial_dir", lambda _c, t: Path(exp_tmp) / t):
                self._snapshot("demo", "trial_004", "MARKER = 'polyfit-source'\n")

                workspace = Path(ws_tmp)
                with unittest.mock.patch.object(
                    contract_coding, "load_execution_profile",
                    return_value={"project_root": str(workspace)},
                ):
                    handoff = contract_coding.build_contract_handoff(
                        "demo", "trial_005", plan="p", source_trial_id="trial_004"
                    )

            self.assertEqual(["model.py"], handoff["base_code_restored"])
            self.assertEqual([], handoff["base_code_issues"])
            self.assertIn("MARKER = 'polyfit-source'", (workspace / "model.py").read_text(encoding="utf-8"))

    def test_the_restored_source_appears_in_the_prompt_not_a_blank_slate(self):
        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with unittest.mock.patch.object(contract_coding, "trial_dir", lambda _c, t: Path(exp_tmp) / t):
                self._snapshot("demo", "trial_004", "def fit(t):\n    return {'degree': 2}\n")
                with unittest.mock.patch.object(
                    contract_coding, "load_execution_profile",
                    return_value={"project_root": ws_tmp},
                ):
                    handoff = contract_coding.build_contract_handoff(
                        "demo", "trial_005", plan="tune the degree", source_trial_id="trial_004"
                    )

            self.assertIn("degree", handoff["prompt"])
            self.assertIn("modifying one file", handoff["prompt"])
            self.assertNotIn("from scratch", handoff["prompt"])

    def test_no_source_trial_is_a_from_scratch_baseline(self):
        with tempfile.TemporaryDirectory() as ws_tmp:
            with unittest.mock.patch.object(
                contract_coding, "load_execution_profile", return_value={"project_root": ws_tmp}
            ):
                handoff = contract_coding.build_contract_handoff("demo", "trial_001", plan="p")
        self.assertEqual([], handoff["base_code_restored"])
        self.assertEqual([], handoff["base_code_issues"])
        self.assertIn("from scratch", handoff["prompt"])

    def test_a_missing_snapshot_falls_back_to_scratch_with_a_visible_issue(self):
        """Not silently guessed around: a source trial that predates this
        mechanism, or is a legacy trial, has no snapshot to restore."""
        with tempfile.TemporaryDirectory() as exp_tmp, tempfile.TemporaryDirectory() as ws_tmp:
            with unittest.mock.patch.object(contract_coding, "trial_dir", lambda _c, t: Path(exp_tmp) / t):
                with unittest.mock.patch.object(
                    contract_coding, "load_execution_profile", return_value={"project_root": ws_tmp}
                ):
                    handoff = contract_coding.build_contract_handoff(
                        "demo", "trial_003", plan="p", source_trial_id="trial_002_legacy"
                    )
        self.assertEqual([], handoff["base_code_restored"])
        self.assertEqual(["no_base_snapshot:model.py:trial_002_legacy"], handoff["base_code_issues"])
        self.assertIn("from scratch", handoff["prompt"])


class CodeWriterTest(unittest.TestCase):
    def test_no_api_permission_blocks_without_calling_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(contract_coding, "trial_dir", return_value=Path(tmp)):
                with unittest.mock.patch.object(contract_coding, "log_decision"):
                    result = contract_coding.run_contract_code_writer(
                        "demo", "trial_001", {"prompt": "x", "project_root": tmp, "allowed_paths": []},
                        allow_api=False,
                    )
        self.assertEqual("blocked", result["status"])
        self.assertEqual(["api_call_not_enabled"], result["issues"])

    def test_a_response_is_applied_and_recorded(self):
        class Client:
            def create_response(self, _payload):
                return {
                    "output_text": json.dumps(
                        {"files": [{"path": "model.py", "content": GOOD_MODEL}], "summary": "ok"}
                    )
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with unittest.mock.patch.object(contract_coding, "trial_dir", return_value=root):
                with unittest.mock.patch.object(contract_coding, "log_decision"):
                    result = contract_coding.run_contract_code_writer(
                        "demo", "trial_001", _handoff(root) | {"prompt": "x"}, client=Client()
                    )
            self.assertEqual("accepted", result["status"])
            self.assertEqual(["model.py"], result["changed_files"])
            self.assertTrue((root / "contract_coding_result.json").is_file())


if __name__ == "__main__":
    unittest.main()
