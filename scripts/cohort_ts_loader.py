"""Memory-conscious adapter; labels and scoring weights never enter features."""
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq


def label_keys():
    return ['prediction']


def submission_columns():
    return ['id', 'prediction']


def id_column():
    return 'id'


def _samples(batch, training):
    frame = batch.to_pandas()
    features = [column for column in frame if column.startswith('feature_')]
    matrix = frame[features].to_numpy(dtype=np.float32, copy=True)
    fields = ['id', 'code', 'sub_code', 'sub_category', 'horizon', 'ts_index']
    rows = frame[fields].to_dict(orient='records')
    for index, row in enumerate(rows):
        for key in ['code', 'sub_code', 'sub_category']:
            if isinstance(row[key], str):
                row[key] = sys.intern(row[key])
        row['numeric_features'] = matrix[index]
    if training:
        for row, label, weight in zip(rows, frame['y_target'], frame['weight']):
            row['prediction'] = float(label)
            row['weight'] = float(weight)
    return rows


def load_samples(data_dir, split):
    if split not in {'train', 'test'}:
        raise ValueError('Unknown dataset split')
    rows = []
    parquet = pq.ParquetFile(Path(data_dir) / (split + '.parquet'))
    for batch in parquet.iter_batches(batch_size=65536):
        rows.extend(_samples(batch, split == 'train'))
    return rows


def preview_sample(data_dir):
    batch = next(pq.ParquetFile(Path(data_dir) / 'train.parquet').iter_batches(batch_size=1))
    return _samples(batch, True)[0]
