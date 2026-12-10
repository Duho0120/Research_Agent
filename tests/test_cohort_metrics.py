import unittest
from execution_core.metrics import compute


class CohortMetricsTest(unittest.TestCase):
    def test_balanced_accuracy_averages_class_recalls(self):
        truths=[{'y':value} for value in ['Low','Low','High']]
        predictions=[{'y':'Low'} for _ in truths]
        self.assertEqual(compute('balanced_accuracy',predictions,truths,['y']),0.5)

    def test_official_weighted_skill_formula_and_missing_weights(self):
        truths=[{'y':2.0,'weight':1.0},{'y':4.0,'weight':3.0}]
        predictions=[{'y':1.0},{'y':2.0}]
        self.assertAlmostEqual(compute('weighted_rmse_score',predictions,truths,['y']),0.75**0.5)
        with self.assertRaises(KeyError):
            compute('weighted_rmse_score',predictions,[{'y':2},{'y':4}],['y'])
