"""B1: evaluate FFT vowel recognition with Euclidean nearest prototypes.
Run from repo root: python -m B1.testing PATH_TO_TEST
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature
from B1.training import VOWELS, list_vowel_files

ROOT = Path(__file__).resolve().parents[1]


def load_model(path):
    """Read the exact NPZ format written by B1.training."""
    with np.load(path, allow_pickle=False) as model:
        labels = tuple(model['labels'].tolist())
        if labels != VOWELS:
            raise ValueError(f'Unexpected model label order: {labels}')
        if int(model['sample_rate']) != 16000:
            raise ValueError('Expected model sample rate of 16000 Hz')
        if tuple(model['n_fft_values'].tolist()) != N_FFT_VALUES:
            raise ValueError('Unexpected FFT configurations in model')
        templates = {n: model[f'fft_{n}'] for n in N_FFT_VALUES}
    for n, matrix in templates.items():
        if matrix.shape != (len(VOWELS), n) or not np.isfinite(matrix).all():
            raise ValueError(f'Invalid template matrix for N_FFT={n}')
    return templates


def predict_vowel(feature, templates):
    """Compute all five Euclidean distances; return nearest template label."""
    feature = np.asarray(feature, dtype=float)
    if feature.shape != (templates.shape[1],) or not np.isfinite(feature).all():
        raise ValueError('Invalid FFT feature vector')
    distances = np.sqrt(np.sum((templates - feature) ** 2, axis=1))
    return VOWELS[int(np.argmin(distances))], distances


def evaluate(test_root, templates):
    files = list_vowel_files(test_root)
    rows = []
    errors = []
    matrices = {n: np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
                for n in N_FFT_VALUES}
    for speaker, true_label, path in files:
        try:
            # Same preprocessing and FFT functions as training; no test tuning.
            data = preprocess_vowel(path)
            if data['sample_rate'] != 16000:
                raise ValueError('Expected 16000 Hz')
            frames = data['frames']
            flags = '; '.join(data['flags'])
            file_rows = []
            for n in N_FFT_VALUES:
                feature = mean_fft_feature(frames, n)
                predicted, distances = predict_vowel(feature, templates[n])
                row = {'file': path.relative_to(Path(test_root)).as_posix(),
                       'speaker': speaker, 'n_fft': n, 'true_label': true_label,
                       'predicted_label': predicted,
                       'correct': 'CORRECT' if predicted == true_label else 'WRONG',
                       'frames': len(frames), 'status': 'CHECK' if flags else 'OK',
                       'flags': flags}
                row.update({f'distance_{v}': float(d) for v, d in zip(VOWELS, distances)})
                file_rows.append(row)
            for row in file_rows:
                matrices[row['n_fft']][VOWELS.index(true_label),
                                       VOWELS.index(row['predicted_label'])] += 1
            rows.extend(file_rows)
        except Exception as exc:
            errors.append(f'{path}: {exc}')
    if errors:
        raise RuntimeError('Testing stopped: no WAV is silently skipped.\n' + '\n'.join(errors))
    summary = []
    for n, cm in matrices.items():
        total = int(cm.sum())
        correct = int(np.trace(cm))
        summary.append({'n_fft': n, 'total': total, 'correct': correct,
                        'wrong': total - correct, 'accuracy_percent': 100 * correct / total})
    return rows, matrices, summary


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(cm, n_fft, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    diagonal = np.diag(cm)
    wrong_by_vowel = cm.sum(axis=1) - diagonal
    most_correct = [VOWELS[i] for i in np.flatnonzero(diagonal == diagonal.max())]
    most_wrong = ([VOWELS[i] for i in np.flatnonzero(wrong_by_vowel == wrong_by_vowel.max())]
                  if wrong_by_vowel.max() > 0 else [])
    off = cm.copy()
    np.fill_diagonal(off, 0)
    max_pair = int(off.max())
    pairs = [(VOWELS[i], VOWELS[j]) for i, j in np.argwhere(off == max_pair)] if max_pair else []
    labels = [f'/{v}/' for v in VOWELS]
    csv_rows = [dict(true_label=v, **{label: int(count) for label, count in zip(VOWELS, row)})
                for v, row in zip(VOWELS, cm)]
    write_csv(out / f'confusion_matrix_{n_fft}.csv', csv_rows, ['true_label', *VOWELS])
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, cmap='Blues', vmin=0)
    fig.colorbar(image, ax=ax, label='Number of recordings')
    ax.set(xticks=range(5), yticks=range(5), xticklabels=labels, yticklabels=labels,
           xlabel='Predicted label', ylabel='True label',
           title=f'Confusion matrix - N_FFT={n_fft} | Accuracy={100*np.trace(cm)/cm.sum():.2f}%')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
            if i == j and VOWELS[i] in most_correct:
                ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False, edgecolor='green', linewidth=2.5))
            if max_pair and i != j and cm[i, j] == max_pair:
                ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False, edgecolor='red', linewidth=2.5))
    for label, tick in zip(VOWELS, ax.get_yticklabels()):
        if label in most_wrong:
            tick.set_color('red')
            tick.set_fontweight('bold')
    fig.text(.5, .015, 'Green box: highest correct count | Red box: largest confusion\nRed row label: most misclassified vowel', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .07, 1, 1])
    fig.savefig(out / f'confusion_matrix_{n_fft}.png', dpi=180)
    plt.close(fig)
    print('Most correct vowel(s):', ', '.join(most_correct), f'({diagonal.max()} correct)')
    print('Most misclassified vowel(s):', ', '.join(most_wrong) or 'None', f'({wrong_by_vowel.max()} wrong)')
    print('Largest off-diagonal confusion:', ', '.join(f'{a} -> {b}' for a, b in pairs) or 'None', f'({max_pair} files)')
    write_csv(out / f'per_vowel_{n_fft}.csv', [
        {'vowel': v, 'total': int(cm[i].sum()), 'correct': int(diagonal[i]),
         'wrong': int(wrong_by_vowel[i]), 'accuracy_percent': 100*diagonal[i]/cm[i].sum()}
        for i, v in enumerate(VOWELS)], ['vowel', 'total', 'correct', 'wrong', 'accuracy_percent'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test_root', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'B1/results/training/fft_templates.npz')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/testing')
    args = parser.parse_args()
    templates = load_model(args.model)
    rows, matrices, summary = evaluate(args.test_root, templates)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fields = ['file', 'speaker', 'n_fft', 'true_label', 'predicted_label', 'correct',
              'frames', 'status', 'flags', *[f'distance_{v}' for v in VOWELS]]
    write_csv(out / 'predictions.csv', rows, fields)
    write_csv(out / 'accuracy_summary.csv', summary, ['n_fft', 'total', 'correct', 'wrong', 'accuracy_percent'])
    # Deterministic tie-break: smaller N_FFT if correct counts tie.
    best = max(summary, key=lambda r: (r['correct'], -r['n_fft']))
    best_n = best['n_fft']
    print('Total TEST WAV:', best['total'])
    print('Speakers:', len({r['speaker'] for r in rows}))
    print('CHECK:', sum(r['status'] == 'CHECK' and r['n_fft'] == best_n for r in rows))
    print('\nN_FFT | CORRECT | WRONG | ACCURACY')
    for r in summary:
        print(f"{r['n_fft']:5d} | {r['correct']:7d} | {r['wrong']:5d} | {r['accuracy_percent']:.2f}%")
    print(f'\nBest N_FFT: {best_n}')
    print('Confusion matrix (rows=true, columns=predicted; order a e i o u):')
    print(matrices[best_n])
    save_confusion_matrix(matrices[best_n], best_n, out)
    print('Output:', out.resolve())


if __name__ == '__main__':
    main()
