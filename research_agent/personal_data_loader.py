"""Immutable manifest reader copied into a personal experiment workspace."""
import csv
import hashlib
import json
import math
from pathlib import Path
from execution_core.observation import report_task


def label_keys():
    return ['label']


def _context_value(value):
    if value is None or not str(value).strip():return None
    try:numeric=float(value)
    except ValueError:return value
    if not math.isfinite(numeric):raise ValueError('Nonfinite preprocessing context value')
    return numeric


def load_samples(data_dir, split):
    if split != 'train':
        raise ValueError('Personal experiments evaluate labeled train/holdout data.')
    manifest = json.loads((Path(data_dir) / 'manifest.json').read_text(encoding='utf-8'))
    metadata=manifest.get('input_contract',{}).get('metadata_columns',[])
    targets={record.get('target',manifest.get('target_column')) for record in manifest['files']}
    if targets.intersection(metadata+manifest['feature_columns']):raise ValueError('Target columns cannot be model inputs or preprocessing context')
    samples = []
    report_task('csv_integrity', '스켈레톤 CSV 무결성 확인' if manifest['layout']=='skeleton' else 'CSV 무결성 확인', 'started', files_total=len(manifest['files']))
    for number, record in enumerate(manifest['files'],1):
        path = Path(record['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Registered data changed. Prepare a new data version before running: ' + path.name)
        report_task('csv_integrity', 'CSV 무결성 확인', 'running', files_processed=number)
    report_task('csv_integrity', 'CSV 무결성 확인', 'completed', files_processed=len(manifest['files']))
    name = '시계열 시퀀스 구성' if manifest['layout']=='skeleton' else '표 데이터 샘플 구성'
    observed = {'input_features':manifest['feature_columns']}
    if manifest['layout']=='skeleton': observed.update(window_size=manifest['window_size'],stride=manifest['step_size'])
    report_task('sample_construction', name, 'started', **observed)
    for number, record in enumerate(manifest['files'],1):
        path = Path(record['path'])
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if any(column not in row for row in rows for column in metadata):
            raise ValueError('Required preprocessing context column is missing')
        if manifest['layout'] == 'skeleton':
            rows.sort(key=lambda row: int(float(row['frame_idx'])))
            window = manifest['window_size']
            for start in range(0, len(rows) - window + 1, manifest['step_size']):
                segment = rows[start:start + window]
                samples.append({
                    'id': record['id'] + ':' + str(start), 'group': record['group'], '__split': record['split'],
                    'sequence': [[float(row[column]) for column in manifest['feature_columns']] for row in segment],
                    'label': int(float(segment[-1][manifest['target_column']])),
                    **({'context':{column:[_context_value(row[column]) for row in segment] for column in metadata}} if metadata else {}),
                })
        else:
            for index, row in enumerate(rows):
                label = row[record['target']]
                if manifest['task_type'] == 'regression':
                    label = float(label)
                samples.append({'id': record['id'] + ':' + str(index), '__split': record['row_splits'][index],
                                **{column: row[column] for column in manifest['feature_columns']}, 'label': label,
                                **({'context':{column:_context_value(row[column]) for column in metadata}} if metadata else {})})
        report_task('sample_construction', name, 'running', files_processed=number, n_samples=len(samples))
    report_task('sample_construction', name, 'completed', n_samples=len(samples), **observed)
    return samples


def preview_sample(data_dir):
    samples = load_samples(data_dir, 'train')
    return samples[0] if samples else None
