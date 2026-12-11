import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from ..data import build_features, feature_key, scale_sequences
from ..models import VowelHMM

LABELS = ('a', 'e', 'i', 'o', 'u')

def folds_for(df, n_splits=5):
    groups = df['speaker'].astype(str).to_numpy()
    labels = df['label'].astype(str).to_numpy()
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(df)), labels, groups))
    for train, val in folds:
        if set(groups[train]) & set(groups[val]):
            raise AssertionError('Speaker leakage in GroupKFold')
    return folds

@threadpool_limits.wrap(limits=1)
def evaluate_cv(df, config, n_splits=5, folds=None, predictions=False, feature_cache=None):
    folds = folds if folds is not None else folds_for(df, n_splits)
    labels = df['label'].astype(str).to_numpy()
    if feature_cache is None:
        sequences = build_features(df, config)
    else:
        key = feature_key(config, df)
        if key not in feature_cache:
            feature_cache[key] = build_features(df, config)
        sequences = feature_cache[key]
    scores, rows = [], []
    for fold_number, (train_idx, val_idx) in enumerate(folds, 1):
        train_sequences, val_sequences, _ = scale_sequences(
            [sequences[i] for i in train_idx], [sequences[i] for i in val_idx],
            config.use_scaler)
        model = VowelHMM(config).fit(train_sequences, labels[train_idx])
        correct = 0
        for i, sequence in zip(val_idx, val_sequences):
            likelihoods = model.score_one(sequence)
            if not np.isfinite(list(likelihoods.values())).all():
                raise ValueError('Non-finite HMM scores')
            predicted = max(likelihoods, key=likelihoods.get)
            correct += predicted == labels[i]
            if predictions:
                row = df.iloc[i]
                other = max(value for label, value in likelihoods.items() if label != labels[i])
                rows.append({'path': str(row.path), 'speaker': row.speaker,
                             'true_label': labels[i], 'predicted_label': predicted,
                             'fold': fold_number, 'correct': predicted == labels[i],
                             **{f'score_{label}': likelihoods[label] for label in LABELS},
                             'score_margin': likelihoods[labels[i]] - other})
        scores.append(correct / len(val_idx))
    result = {'mean_accuracy': float(np.mean(scores)),
              'std_accuracy': float(np.std(scores)), 'fold_scores': scores}
    if predictions:
        result['predictions'] = pd.DataFrame(rows)
    return result
