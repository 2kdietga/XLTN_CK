"""Final-set evaluation and speaker-separated diagnostic reports for B4."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .data import build_features, extract_speech, scale_sequences
from .models import model_class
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


@threadpool_limits.wrap(limits=1)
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
    fit_options = {}
    if config.voice_branches:
        fit_options['speakers'] = np.tile(train.speaker.to_numpy(),
                                         3 if config.warp_augmentation else 1)
    model = model_class(config)(config).fit(train_seq, targets, **fit_options)
    joblib.dump({'config': config, 'model': model, 'scaler': scaler, 'vtln_selector': selector},
                out / 'model.joblib')

    labels = sorted(train.label.unique())
    rows = []
    batch_scores = model.score_many(test_seq) if hasattr(model, 'score_many') else map(model.score_one, test_seq)
    for row, scores in zip(test.itertuples(index=False), batch_scores):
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
    # Store the decoded path for every test utterance. The assignment figure
    # requirement is met by plotting five random examples below.
    all_paths = []
    for index, prediction in predictions.iterrows():
        logp, states = model.viterbi(test_seq[index], prediction.predicted_label)
        all_paths.append({'path': prediction.path,
                          'speaker': prediction.speaker,
                          'true_label': prediction.true_label,
                          'predicted_label': prediction.predicted_label,
                          'correct': bool(prediction.correct),
                          'log_probability': float(logp),
                          'frames': len(states),
                          'states': json.dumps(np.asarray(states, dtype=int).tolist())})
    pd.DataFrame(all_paths).to_csv(out / 'viterbi_state_paths.csv', index=False,
                                   encoding='utf-8-sig')

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(test), size=min(5, len(test)), replace=False)
    sample_rows, vdir = [], out / 'viterbi'
    vdir.mkdir(exist_ok=True)
    for number, index in enumerate(chosen, 1):
        prediction = predictions.iloc[int(index)]
        sequence = test_seq[int(index)]
        path_row = all_paths[int(index)]
        states = np.asarray(json.loads(path_row['states']), dtype=int)
        logp = path_row['log_probability']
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
    result = evaluate_cv(train, config, n_splits=n_splits, predictions=True,
                         on_fold=lambda n, acc: print(f'Fold {n}/{n_splits}: {acc:.2%}', flush=True))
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
