"""Where a trial's code change landed, relative to what makes predictions.

A score bit-identical to the base has two causes that need opposite responses,
and both happened for real on 236716 within three trials of each other.
"""

import unittest

from research_agent.change_scope import classify_change_scope


BASE = '''
def _helper(x):
    return x * 2


def fit(train_samples):
    return {"params": {"degree": 2}}


def predict(fitted, sample):
    return {"y": _helper(sample["x"]) * fitted["params"]["degree"]}
'''


class ChangeScopeTest(unittest.TestCase):
    def test_dead_module_level_code_is_unused(self):
        """trial_013: added `USE_AUG = False`, referenced nowhere. A whole
        trial and one of five daily DACON submissions spent on dead code."""
        new = "USE_AUG = False  # nothing reads this\n" + BASE
        result = classify_change_scope(BASE, new)
        self.assertEqual("unused", result["scope"])

    def test_a_change_only_inside_fit_is_fit_only(self):
        """trial_014: a working augmentation that genuinely augmented 3,962 of
        8,000 samples, yet every prediction was byte-identical because the
        grid search still selected the same parameters."""
        new = BASE.replace(
            'def fit(train_samples):\n    return {"params": {"degree": 2}}',
            'def _augment(s):\n    return s\n\n\ndef fit(train_samples):\n'
            '    data = [_augment(s) for s in train_samples]\n'
            '    return {"params": {"degree": 2}}',
        )
        result = classify_change_scope(BASE, new)
        self.assertEqual("fit_only", result["scope"])
        self.assertFalse(result["reaches_predict"])
        self.assertIn("fit", result["changed_functions"])

    def test_a_change_in_a_helper_predict_calls_is_on_the_predict_path(self):
        new = BASE.replace("return x * 2", "return x * 3")
        result = classify_change_scope(BASE, new)
        self.assertEqual("predict_path", result["scope"])
        self.assertTrue(result["reaches_predict"])

    def test_the_call_graph_follows_more_than_one_hop(self):
        """Regression: normalizing function text for comparison stripped its
        indentation, so re-parsing it for calls raised IndentationError and
        every call set came back empty -- the graph silently collapsed to just
        the entry point, and a real predict-path change read as `unused`."""
        base = (
            "def _inner(x):\n    return x\n\n\n"
            "def _outer(x):\n    return _inner(x)\n\n\n"
            "def fit(t):\n    return None\n\n\n"
            "def predict(f, s):\n    return _outer(s)\n"
        )
        new = base.replace("def _inner(x):\n    return x", "def _inner(x):\n    return x + 1")
        result = classify_change_scope(base, new)
        self.assertEqual("predict_path", result["scope"])

    def test_reindenting_a_function_is_not_a_change(self):
        new = BASE.replace("    return x * 2", "        return x * 2").replace(
            "def _helper(x):", "def _helper(x):\n    "
        )
        result = classify_change_scope(BASE, new)
        self.assertNotIn("_helper", result["changed_functions"])

    def test_unparseable_source_reports_unknown_rather_than_guessing(self):
        result = classify_change_scope(BASE, "def broken(:\n")
        self.assertEqual("unknown", result["scope"])
        self.assertIsNone(result["reaches_predict"])


if __name__ == "__main__":
    unittest.main()
