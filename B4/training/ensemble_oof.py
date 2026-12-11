"""Validate and reuse complete OOF scores without fitting on validation data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..models.ensemble import MEMBER_NAMES, member_configs, combine_scores
from .cross_validation import folds_for


def reuse_ensemble_oof(records, config, root, n_splits=5):
    if not config.ensemble:
        raise ValueError('OOF reuse is only available for the fixed ensemble')
    root = Path(root)
    expected = records.copy()
    expected['fold'] = 0
    for number, (_, indices) in enumerate(folds_for(records, n_splits), 1):
        expected.loc[indices, 'fold'] = number
    expected['key'] = expected.path.map(lambda p: str(Path(p).resolve()))
    expected = expected.set_index('key')
    labels = sorted(expected.label.unique())
    columns = [f'score_{label}' for label in labels]
    matrices, sources = [], []
    for name, wanted in zip(MEMBER_NAMES, member_configs(config)):
        directory = root / name
        config_path = directory / 'config.json'
        if Config(**json.loads(config_path.read_text(encoding='utf-8'))) != wanted:
            raise ValueError(f'Configuration mismatch: {directory}')
        path = directory / 'oof_predictions.csv'
        frame = pd.read_csv(path)
        frame['key'] = frame.path.map(lambda p: str(Path(p).resolve()))
        if frame.key.duplicated().any() or set(frame.key) != set(expected.index):
            raise ValueError(f'Missing, extra or duplicated OOF files: {directory}')
        frame = frame.set_index('key').loc[expected.index]
        for column, reference in (('speaker', 'speaker'), ('true_label', 'label'), ('fold', 'fold')):
            if not np.array_equal(frame[column].to_numpy(), expected[reference].to_numpy()):
                raise ValueError(f'OOF {column} mismatch: {directory}')
        values = frame[columns].to_numpy(dtype=float)
        predicted = np.asarray(labels)[values.argmax(axis=1)]
        if not np.array_equal(predicted, frame.predicted_label.to_numpy()):
            raise ValueError(f'Scores do not reproduce predictions: {directory}')
        metrics = json.loads((directory / 'metrics.json').read_text())
        correct = predicted == expected.label.to_numpy()
        if (metrics['status'] != 'ok' or metrics['total'] != len(expected)
                or metrics['correct'] != int(correct.sum())):
            raise ValueError(f'Incomplete/inconsistent metrics: {directory}')
        matrices.append(values)
        sources.append({'name': name, 'path': str(path.resolve()),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest()})
    scores = combine_scores(matrices)
    predicted = np.asarray(labels)[scores.argmax(axis=1)]
    rows = pd.DataFrame({'path': expected.path.map(str).to_numpy(),
                         'speaker': expected.speaker.to_numpy(),
                         'true_label': expected.label.to_numpy(),
                         'predicted_label': predicted, 'fold': expected.fold.to_numpy(),
                         'correct': predicted == expected.label.to_numpy()})
    for i, column in enumerate(columns):
        rows[column] = scores[:, i]
    return rows, sources
