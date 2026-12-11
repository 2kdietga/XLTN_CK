"""Final-set evaluation and speaker-separated diagnostic reports for B4."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .data import build_features, extract_speech, scale_sequences
from .models import model_class
from .training.cross_validation import folds_for
from .visualization import plot_confusion, plot_em, plot_viterbi


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False),
                          encoding='utf-8')


def _metrics(predictions, folds=None):
    result = {'accuracy': float(predictions.correct.mean()),
              'correct': int(predictions.correct.sum()),
              'total': int(len(predictions)),
              'n_words': int(predictions.true_label.nunique())}
    if folds is not None:
        result['folds'] = int(folds)
        fold_acc = predictions.groupby('fold').correct.mean()
        result['mean_fold_accuracy'] = float(fold_acc.mean())
        result['std_fold_accuracy'] = float(fold_acc.std(ddof=0))
    return result


def _write_confusion(predictions, labels, out, prefix=''):
    matrix = confusion_matrix(predictions.true_label,
                              predictions.predicted_label, labels=labels)
    name = f'{prefix}confusion_matrix'
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(out / f'{name}.csv')
    plot_confusion(matrix, labels, out / f'{name}.png')


def evaluate_test(train, test, config, out, seed=42):
    """Fit on all supplied training speakers and evaluate the held-out set."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_seq = build_features(train, config)
    test_seq = build_features(test, config)
    targets = train.label.to_numpy()
    selector = None
    if config.vtln or config.warp_augmentation:
        from .features.adaptation import feature_bank, prepare_fold
        combined = pd.concat([train, test], ignore_index=True)
        bank = feature_bank(combined, config)
        train_seq, test_seq, targets, selector = prepare_fold(
            bank, np.arange(len(train)), np.arange(len(train),len(combined)),
            combined.label.to_numpy(), config)
    train_seq, test_seq, scaler = scale_sequences(
        train_seq, test_seq, config.use_scaler)
    model = model_class(config)(config).fit(train_seq, targets)
    joblib.dump({'config': config, 'model': model, 'scaler': scaler, 'vtln_selector': selector},
                out / 'model.joblib')

    labels = sorted(train.label.unique())
    rows = []
    for row, sequence in zip(test.itertuples(index=False), test_seq):
        scores = model.score_one(sequence)
        values = np.asarray(list(scores.values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite HMM scores for {row.path}')
        predicted = max(scores, key=scores.get)
        rows.append({'path': str(row.path), 'speaker': row.speaker,
                     'true_label': row.label, 'predicted_label': predicted,
                     'correct': predicted == row.label,
                     **{f'score_{label}': float(scores[label]) for label in labels}})
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    _write_confusion(predictions, labels, out)
    save_json(out / 'test_metrics.json', _metrics(predictions))

    history = model.convergence()
    save_json(out / 'em_history.json', history)
    plot_em(history, out / 'em_convergence.png')
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(test), size=min(5, len(test)), replace=False)
    sample_rows, vdir = [], out / 'viterbi'
    vdir.mkdir(exist_ok=True)
    for number, index in enumerate(chosen, 1):
        prediction = predictions.iloc[int(index)]
        sequence = test_seq[int(index)]
        logp, states = model.viterbi(sequence, prediction.predicted_label)
        speech, sr = extract_speech(prediction.path, config)
        plot_viterbi(speech, sr, states, prediction, config,
                     vdir / f'sample_{number:02d}.png')
        sample_rows.append({'path': prediction.path,
                            'true_label': prediction.true_label,
                            'predicted_label': prediction.predicted_label,
                            'correct': bool(prediction.correct),
                            'log_probability': float(logp), 'frames': len(states),
                            'states': np.asarray(states).astype(int).tolist()})
    save_json(out / 'viterbi_samples.json', sample_rows)
    return predictions


def cross_validation_report(train, config, out, n_splits=5):
    """Export OOF predictions, word errors, and confusion matrix."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from .training.cross_validation import evaluate_cv
    result = evaluate_cv(train, config, n_splits=n_splits, predictions=True)
    predictions = result['predictions']
    predictions.to_csv(out / 'oof_predictions.csv', index=False)
    labels_sorted = sorted(train.label.unique())
    _write_confusion(predictions, labels_sorted, out, prefix='oof_')
    per_word = (predictions.groupby('true_label').correct.agg(['sum', 'count', 'mean'])
                .sort_values(['mean', 'true_label']))
    per_word.to_csv(out / 'oof_accuracy_by_word.csv')
    pairs = (predictions[~predictions.correct]
             .groupby(['true_label', 'predicted_label']).size()
             .sort_values(ascending=False).rename('count').reset_index())
    pairs.to_csv(out / 'most_confused_word_pairs.csv', index=False)
    save_json(out / 'oof_metrics.json', _metrics(predictions, n_splits))
    return predictions
