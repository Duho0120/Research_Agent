"""Inspect actual TS training labels and the framework's chronological cutoff."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_agent.paths import project_root, trial_dir
from research_agent.trial_artifacts import read_trial_json

data = project_root() / 'demo_workspaces' / 'ts-forecasting' / 'data'
frame = pd.read_parquet(data / 'train.parquet', columns=['y_target', 'weight', 'ts_index'])
times = np.sort(frame.ts_index.unique())
cutoff = times[-max(1, round(len(times)*0.2))]
for name, rows in [('train', frame[frame.ts_index < cutoff]), ('holdout', frame[frame.ts_index >= cutoff])]:
    target = rows.y_target.to_numpy()
    print(json.dumps({'split': name, 'rows': len(rows), 'cutoff': int(cutoff),
                      'label_finite': int(np.isfinite(target).sum()), 'label_nonzero': int(np.count_nonzero(target)),
                      'label_min': float(np.nanmin(target)), 'label_max': float(np.nanmax(target)),
                      'label_mean': float(np.nanmean(target)), 'label_std': float(np.nanstd(target)),
                      'weight_min': float(rows.weight.min()), 'weight_max': float(rows.weight.max())}), flush=True)
sample = next(pq.ParquetFile(data / 'train.parquet').iter_batches(batch_size=1000)).to_pandas()
print(json.dumps({'numeric_feature_count': len([column for column in sample if column.startswith('feature_')]),
                  'sample_feature_ranges': {column: [float(sample[column].min()), float(sample[column].max())]
                                            for column in ['feature_a', 'feature_b', 'feature_c', 'feature_ch']}}), flush=True)
for trial in ['trial_001', 'trial_002']:
    coding = read_trial_json(trial_dir('ts-forecasting', trial), 'contract_coding_result.json')
    print(json.dumps({'trial': trial, 'coding': {key: coding.get(key) for key in ['status','error','issues','summary']}}), flush=True)
