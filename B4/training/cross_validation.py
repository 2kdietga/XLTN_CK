"""Speaker-independent cross-validation for B4 word HMMs."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from ..data import build_features, feature_key, scale_sequences
from ..models import model_class


def folds_for(df, n_splits=5):
    if n_splits < 2:
        raise ValueError('n_splits must be at least 2')
    groups = df['speaker'].astype(str).to_numpy()
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f'Need at least {n_splits} speakers for GroupKFold')
    labels = df['label'].astype(str).to_numpy()
    folds = list(GroupKFold(n_splits=n_splits).split(
        np.zeros(len(df)), labels, groups))
    for train_idx, val_idx in folds:
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise AssertionError('Speaker leakage in GroupKFold')
    return folds


@threadpool_limits.wrap(limits=1)
def evaluate_cv(df, config, n_splits=5, folds=None, predictions=False,
                feature_cache=None, on_fold=None):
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
    bank = None
    if config.vtln or config.warp_augmentation:
        from ..features.adaptation import feature_bank, prepare_fold
        bank = feature_bank(df, config, feature_cache)
    for fold_number, (train_idx, val_idx) in enumerate(folds, 1):
        targets = labels[train_idx]
        train_seq = [sequences[i] for i in train_idx]
        val_seq = [sequences[i] for i in val_idx]
        if bank is not None:
            train_seq,val_seq,targets,_ = prepare_fold(bank,train_idx,val_idx,labels,config)
        train_seq, val_seq, _ = scale_sequences(train_seq,val_seq,config.use_scaler)
        model_factory = model_class(config)
        fit_options = {}
        if config.voice_branches:
            speakers = df.iloc[train_idx].speaker.to_numpy()
            fit_options['speakers'] = np.tile(speakers, 3 if config.warp_augmentation else 1)
        model = model_factory(config).fit(train_seq, targets, **fit_options)
        correct = 0
        batch_scores = model.score_many(val_seq) if hasattr(model, 'score_many') else map(model.score_one, val_seq)
        for i, likelihoods in zip(val_idx, batch_scores):
            values = np.asarray(list(likelihoods.values()), dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite HMM scores in fold {fold_number}')
            predicted = max(likelihoods, key=likelihoods.get)
            correct += predicted == labels[i]
            if predictions:
                row = df.iloc[i]
                rows.append({'path': str(row.path), 'speaker': row.speaker,
                             'true_label': labels[i], 'predicted_label': predicted,
                             'fold': fold_number, 'correct': predicted == labels[i],
                             'score_margin': likelihoods[labels[i]] - max(
                                 value for label, value in likelihoods.items()
                                 if label != labels[i]),
                             **{f'score_{label}': value
                                for label, value in likelihoods.items()}})
        scores.append(correct / len(val_idx))
        if on_fold is not None:
            on_fold(fold_number, scores[-1])

    result = {'mean_accuracy': float(np.mean(scores)),
              'std_accuracy': float(np.std(scores)), 'fold_scores': scores}
    if predictions:
        result['predictions'] = pd.DataFrame(rows)
    return result
