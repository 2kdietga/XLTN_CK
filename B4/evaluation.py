import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from B3.data import build_features
from B3.data import scale_sequences
from B3.evaluation import save_json
from B3.data import extract_speech
from B3.training.cross_validation import folds_for
from .visualization import plot_confusion, plot_em, plot_viterbi


def evaluate_test(train, test, config, out, seed=42):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b3_config = config.to_b3()
    train_sequences = build_features(train, b3_config)
    test_sequences = build_features(test, b3_config)
    if config.ablation_mode == 'bakis_tempered':
        from B3.models.ablation_bakis_hmm import activate
        from B3.training import cross_validation
        activate()
        model_cls = cross_validation.VowelHMM
    else:
        from B3.models.gmm_hmm import VowelHMM
        model_cls = VowelHMM
    model = model_cls(b3_config).fit(train_sequences, train.label.to_numpy())
    joblib.dump({'config': config, 'model': model, 'scaler': None}, out / 'model.joblib')

    labels = sorted(train.label.unique())
    rows = []
    for row, sequence in zip(test.itertuples(index=False), test_sequences):
        scores = model.score_one(sequence)
        predicted = max(scores, key=scores.get)
        rows.append({'path': str(row.path), 'speaker': row.speaker,
                     'true_label': row.label, 'predicted_label': predicted,
                     'correct': predicted == row.label,
                     **{f'score_{label}': float(scores[label]) for label in labels}})
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    matrix = confusion_matrix(predictions.true_label, predictions.predicted_label, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(out / 'confusion_matrix.csv')
    plot_confusion(matrix, labels, out / 'confusion_matrix.png')
    save_json(out / 'test_metrics.json', {'accuracy': float(predictions.correct.mean()),
              'correct': int(predictions.correct.sum()), 'total': len(predictions),
              'n_words': len(labels)})

    history = model.convergence()
    save_json(out / 'em_history.json', history)
    plot_em(history, out / 'em_convergence.png')
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(test), size=min(5, len(test)), replace=False)
    sample_rows = []
    vdir = out / 'viterbi'
    vdir.mkdir(exist_ok=True)
    for number, index in enumerate(chosen, 1):
        row = predictions.iloc[int(index)]
        sequence = test_sequences[int(index)]
        logp, states = model.viterbi(sequence, row.predicted_label)
        speech, sr = extract_speech(row.path)
        plot_viterbi(speech, sr, states, row, config, vdir / f'sample_{number:02d}.png')
        sample_rows.append({'path': row.path, 'true_label': row.true_label,
                            'predicted_label': row.predicted_label, 'correct': bool(row.correct),
                            'log_probability': float(logp), 'frames': len(states),
                            'states': np.asarray(states).astype(int).tolist()})
    save_json(out / 'viterbi_samples.json', sample_rows)
    return predictions


def cross_validation_report(train, config, out, n_splits=2):
    """Write out-of-fold predictions and word-level errors for diagnosis."""
    from B3.training import cross_validation
    if config.ablation_mode == 'bakis_tempered':
        from B3.models.ablation_bakis_hmm import activate
        activate()
    else:
        from B3.models.gmm_hmm import VowelHMM
        cross_validation.VowelHMM = VowelHMM
    model_cls = cross_validation.VowelHMM
    b3_config = config.to_b3()
    sequences = build_features(train, b3_config)
    labels = train.label.to_numpy()
    folds = folds_for(train, n_splits=n_splits)
    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        train_seq, val_seq, _ = scale_sequences(
            [sequences[i] for i in train_idx], [sequences[i] for i in val_idx], False)
        model = model_cls(b3_config).fit(train_seq, labels[train_idx])
        for i, seq in zip(val_idx, val_seq):
            scores = model.score_one(seq)
            predicted = max(scores, key=scores.get)
            row = train.iloc[i]
            rows.append({'path': str(row.path), 'speaker': row.speaker,
                         'true_label': labels[i], 'predicted_label': predicted,
                         'correct': predicted == labels[i], 'fold': fold})
    pred = pd.DataFrame(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / 'oof_predictions.csv', index=False)
    labels_sorted = sorted(train.label.unique())
    matrix = confusion_matrix(pred.true_label, pred.predicted_label, labels=labels_sorted)
    pd.DataFrame(matrix, index=labels_sorted, columns=labels_sorted).to_csv(out / 'oof_confusion_matrix.csv')
    plot_confusion(matrix, labels_sorted, out / 'oof_confusion_matrix.png')
    per_word = pred.groupby('true_label').correct.agg(['sum', 'count', 'mean']).sort_values('mean')
    per_word.to_csv(out / 'oof_accuracy_by_word.csv')
    pairs = (pred[~pred.correct].groupby(['true_label', 'predicted_label']).size()
             .sort_values(ascending=False).rename('count').reset_index())
    pairs.to_csv(out / 'most_confused_word_pairs.csv', index=False)
    save_json(out / 'oof_metrics.json', {'accuracy': float(pred.correct.mean()),
              'correct': int(pred.correct.sum()), 'total': len(pred), 'folds': n_splits,
              'mean_fold_accuracy': float(pred.groupby('fold').correct.mean().mean()),
              'std_fold_accuracy': float(pred.groupby('fold').correct.mean().std(ddof=0))})
    return pred
