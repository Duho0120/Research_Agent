import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from research_agent.demo_one_cycle import _profile_demo_parquet, _infer_demo_task_type


class CohortLoaderTest(unittest.TestCase):
    def test_snapshot_verifies_official_ids_and_prediction_values(self):
        from scripts.verify_kaggle_cohort import verify_snapshot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / 'template.csv'
            snapshot = root / 'submission.csv'
            template.write_text('id,loan_paid_back\n1,0\n2,0\n')
            snapshot.write_text('id,loan_paid_back\n1,0.2\n2,0.8\n')
            self.assertEqual(verify_snapshot(snapshot, template, 'loan_paid_back')['rows'], 2)
            snapshot.write_text('id,loan_paid_back\n2,0.2\n1,0.8\n')
            with self.assertRaises(ValueError):
                verify_snapshot(snapshot, template, 'loan_paid_back')
            snapshot.write_text('id,loan_paid_back\n1,nan\n2,0.8\n')
            with self.assertRaises(ValueError):
                verify_snapshot(snapshot, template, 'loan_paid_back')

    def test_parquet_loader_retains_all_rows_and_keeps_weights_out_of_features(self):
        path = Path(__file__).parents[1] / 'scripts' / 'cohort_ts_loader.py'
        spec = importlib.util.spec_from_file_location('cohort_ts_test', path)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {'id': ['a', 'b'], 'code': ['c', 'c'], 'sub_code': ['s', 's'],
                    'sub_category': ['cat', 'cat'], 'horizon': [1, 2], 'ts_index': [1, 2],
                    'feature_a': [3.0, 4.0], 'feature_b': [5.0, 6.0]}
            pq.write_table(pa.table(data), root / 'test.parquet')
            data.update(y_target=[0.1, 0.2], weight=[2.0, 3.0])
            pq.write_table(pa.table(data), root / 'train.parquet')
            train = loader.load_samples(str(root), 'train')
            test = loader.load_samples(str(root), 'test')
            self.assertEqual(len(train), 2)
            self.assertEqual(len(test), 2)
            self.assertEqual(train[0]['prediction'], 0.1)
            self.assertEqual(train[0]['weight'], 2.0)
            self.assertEqual(train[0]['numeric_features'].dtype, np.float32)
            np.testing.assert_equal(train[0]['numeric_features'], [3.0, 5.0])
            self.assertNotIn('weight', test[0])
            self.assertNotIn('prediction', test[0])
            self.assertEqual(loader.submission_columns(), ['id', 'prediction'])
            profile = _profile_demo_parquet(root / 'train.parquet', root,
                                           target_column='prediction', source_target_column='y_target', id_column='id')
            self.assertEqual(profile['row_count'], 2)
            self.assertEqual(profile['role'], 'train')
            target = next(column for column in profile['column_profiles'] if column['name'] == 'prediction')
            self.assertEqual(target['baseline_use'], 'exclude')
            self.assertEqual(target['source_column'], 'y_target')
            aligned = _profile_demo_parquet(root / 'train.parquet', root, target_column='prediction',
                                           source_target_column='y_target', id_column='id',
                                           feature_vector_key='numeric_features', metric_context_keys=['weight'])
            self.assertIn('prediction', aligned['columns'])
            self.assertNotIn('y_target', aligned['columns'])
            self.assertNotIn('feature_a', aligned['columns'])
            vector = next(column for column in aligned['column_profiles'] if column['name'] == 'numeric_features')
            self.assertEqual(vector['dimensions'], 2)
            self.assertEqual(vector['baseline_use'], 'include_numeric_vector')
            weight = next(column for column in aligned['column_profiles'] if column['name'] == 'weight')
            self.assertEqual(weight['baseline_use'], 'exclude')
            self.assertEqual(_infer_demo_task_type(profile, 'prediction', metric='weighted_rmse_score'),
                             'tabular_regression_or_ranking')
