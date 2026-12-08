import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from ..data import build_features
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

def evaluate_cv(df, config, n_splits=5, folds=None, predictions=False):
    folds = folds if folds is not None else folds_for(df, n_splits)
    labels = df['label'].astype(str).to_numpy()
    sequences = build_features(df, config)
    scores, rows = [], []
    for fold_number, (train_idx, val_idx) in enumerate(folds, 1):
        model = VowelHMM(config).fit([sequences[i] for i in train_idx], labels[train_idx])
        correct = 0
        for i in val_idx:
            likelihoods = model.score_one(sequences[i])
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
