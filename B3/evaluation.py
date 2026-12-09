import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from .data import build_features, extract_speech, scale_sequences
from .models import VowelHMM
from .training.cross_validation import LABELS, evaluate_cv
from .visualization import plot_confusion, plot_em, plot_viterbi

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')

def save_matrix(df, out):
    matrix = confusion_matrix(df.true_label, df.predicted_label, labels=LABELS)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(out / 'confusion_matrix.csv')
    plot_confusion(matrix, out / 'confusion_matrix.png')

def validate(df, config, out, folds=None):
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate_cv(df, config, folds=folds, predictions=True)
    predictions = result.pop('predictions')
    if len(predictions) != len(df) or predictions.path.nunique() != len(df):
        raise AssertionError('OOF must predict each train file exactly once')
    if not np.isclose(predictions.correct.mean(), np.average(result['fold_scores'], weights=[sum(predictions.fold == i) for i in range(1, len(result['fold_scores']) + 1)])):
        raise AssertionError('OOF accuracy does not match fold scores')
    predictions.to_csv(out / 'predictions.csv', index=False)
    predictions[~predictions.correct].sort_values('score_margin').to_csv(out / 'worst_predictions.csv', index=False)
    predictions[predictions.correct].nsmallest(10, 'score_margin').to_csv(out / 'low_margin_correct.csv', index=False)
    pd.DataFrame({'fold': range(1, len(result['fold_scores']) + 1),
                  'accuracy': result['fold_scores']}).to_csv(out / 'fold_scores.csv', index=False)
    predictions.groupby('true_label').correct.agg(['sum', 'count', 'mean']).to_csv(out / 'errors_by_vowel.csv')
    predictions.groupby('speaker').correct.agg(['sum', 'count', 'mean']).sort_values('mean').to_csv(out / 'accuracy_by_speaker.csv')
    save_matrix(predictions, out)
    save_json(out / 'metrics.json', {**result, 'accuracy': float(predictions.correct.mean()),
              'correct': int(predictions.correct.sum()), 'incorrect': int((~predictions.correct).sum())})
    return result

@threadpool_limits.wrap(limits=1)
def evaluate_test(train, test, config, out, seed=42):
    out.mkdir(parents=True, exist_ok=True)
    train_sequences, sequences, scaler = scale_sequences(
        build_features(train, config), build_features(test, config), config.use_scaler)
    model = VowelHMM(config).fit(train_sequences, train.label.to_numpy())
    joblib.dump({'config': config, 'model': model, 'scaler': scaler}, out / 'model.joblib')
    rows = []
    for row, sequence in zip(test.itertuples(index=False), sequences):
        scores = model.score_one(sequence)
        predicted = max(scores, key=scores.get)
        rows.append({'path': str(row.path), 'speaker': row.speaker, 'true_label': row.label,
                     'predicted_label': predicted, 'correct': predicted == row.label,
                     **{f'score_{label}': scores[label] for label in LABELS}})
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    save_matrix(predictions, out)
    save_json(out / 'test_metrics.json', {'accuracy': float(predictions.correct.mean()),
              'correct': int(predictions.correct.sum()), 'total': len(predictions)})
    history = model.convergence()
    save_json(out / 'em_history.json', history)
    plot_em(history, out / 'em_convergence.png')
    rng = np.random.default_rng(seed)
    chosen = [int(rng.choice(np.flatnonzero(test.label.to_numpy() == label))) for label in LABELS]
    samples = []
    vdir = out / 'viterbi'
    vdir.mkdir(exist_ok=True)
    for number, index in enumerate(chosen, 1):
        sequence = sequences[index]
        prediction = predictions.iloc[index]
        logp, states = model.viterbi(sequence, prediction.predicted_label)
        if len(states) != len(sequence):
            raise AssertionError('Viterbi and MFCC frame counts differ')
        samples.append({'path': prediction.path, 'true_label': prediction.true_label,
                        'predicted_label': prediction.predicted_label, 'correct': bool(prediction.correct),
                        'log_probability': float(logp), 'states': states.tolist(),
                        'frames': len(sequence)})
        speech, sr = extract_speech(prediction.path)
        plot_viterbi(speech, sr, states, prediction, config,
                     vdir / f'sample_{number:02d}.png')
    save_json(out / 'viterbi_samples.json', samples)
    return predictions
