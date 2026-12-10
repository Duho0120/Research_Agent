"""Locked adapter for official Playground CSV files."""
import json
from pathlib import Path

import pandas as pd

TARGET = json.loads((Path(__file__).parent / 'dataset_contract.json').read_text())['target']


def label_keys():
    return [TARGET]


def submission_columns():
    return ['id', TARGET]


def id_column():
    return 'id'


def load_samples(data_dir, split):
    if split not in {'train', 'test'}:
        raise ValueError('Unknown dataset split')
    rows = []
    for frame in pd.read_csv(Path(data_dir) / (split + '.csv'), chunksize=50000):
        rows.extend(frame.to_dict(orient='records'))
    return rows


def preview_sample(data_dir):
    return pd.read_csv(Path(data_dir) / 'train.csv', nrows=1).to_dict(orient='records')[0]
