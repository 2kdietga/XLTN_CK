"""B1 improved FFT: fixed pre-emphasis + L2, selected on TRAIN-only CV.
Run: python -m B1.improved_fft PATH_TO_TRAIN PATH_TO_TEST
Baseline models/results are not overwritten.
"""
import argparse
from pathlib import Path

import numpy as np
from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES
from B1.training import VOWELS, list_vowel_files
from B1.validation import extract_variants, ALPHA, write_csv
from B1.testing import predict_vowel, save_confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
VARIANT = 'preemphasis_l2'


def extract_dataset(root, expected_speakers):
    files = list_vowel_files(root)
    speakers = {s for s, _, _ in files}
    if len(speakers) != expected_speakers or len(files) != expected_speakers * len(VOWELS):
        raise ValueError(f'Expected {expected_speakers} speakers / {expected_speakers*len(VOWELS)} WAV: {root}')
    features = {n: [] for n in N_FFT_VALUES}
    rows = []
    for speaker, vowel, path in files:
        data = preprocess_vowel(path)
        if data['sample_rate'] != 16000:
            raise ValueError(f'Expected 16 kHz: {path}')
        frames = data['frames']
        for n in N_FFT_VALUES:
            vec = extract_variants(frames, n)[VARIANT]
            if vec.shape != (n,) or not np.isfinite(vec).all():
                raise ValueError(f'Invalid FFT feature: {path}')
            features[n].append(vec)
        flags = '; '.join(data['flags'])
        rows.append({'speaker': speaker, 'vowel': vowel,
                     'file': path.relative_to(root).as_posix(), 'frames': len(frames),
                     'status': 'CHECK' if flags else 'OK', 'flags': flags})
    return {n: np.stack(v) for n, v in features.items()}, rows


def save_training(out, templates, rows, features):
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'fft_templates.npz', labels=np.array(VOWELS), sample_rate=16000,
             n_fft_values=np.array(N_FFT_VALUES), variant=VARIANT, alpha=ALPHA,
             counts=np.array([sum(r['vowel'] == v for r in rows) for v in VOWELS]),
             **{f'fft_{n}': matrix for n, matrix in templates.items()})
    np.savez(out / 'train_features.npz', labels=np.array([r['vowel'] for r in rows]),
             speakers=np.array([r['speaker'] for r in rows]),
             files=np.array([r['file'] for r in rows]), variant=VARIANT,
             **{f'fft_{n}': matrix for n, matrix in features.items()})
    write_csv(out / 'training_details.csv', rows)
    for n, matrix in templates.items():
        fig, ax = plt.subplots(figsize=(11, 5))
        frequency = np.arange(n // 2 + 1) * 16000 / n
        for v, vector in zip(VOWELS, matrix):
            ax.plot(frequency, vector[:n//2+1], label=f'/{v}/')
        ax.set(title=f'Five mean vowel spectra - pre-emphasis + L2 - N_FFT={n}',
               xlabel='Frequency (Hz)', ylabel='Normalized FFT magnitude')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'vowel_templates_{n}.png', dpi=160)
        plt.close(fig)


def run(train_root, test_root, output_dir, train_speakers=28, test_speakers=14):
    train_root, test_root, output_dir = map(Path, (train_root, test_root, output_dir))
    if train_root.resolve() == test_root.resolve():
        raise ValueError('TRAIN and TEST roots must differ')
    # Check speaker IDs before any training/testing. Dataset folders use unique IDs.
    train_ids = {s for s, _, _ in list_vowel_files(train_root)}
    test_ids = {s for s, _, _ in list_vowel_files(test_root)}
    if train_ids & test_ids:
        raise ValueError(f'Speaker overlap: {sorted(train_ids & test_ids)}')
    X, train_rows = extract_dataset(train_root, train_speakers)
    labels = np.array([r['vowel'] for r in train_rows])
    # Exactly the same representation and centroid rule as validation.py.
    # Do not L2-normalize the resulting centroids again.
    templates = {n: np.stack([X[n][labels == v].mean(axis=0) for v in VOWELS])
                 for n in N_FFT_VALUES}
    save_training(output_dir / 'training', templates, train_rows, X)
    print(f'Variant: {VARIANT} | alpha={ALPHA}')
    print(f'TRAIN WAV: {len(train_rows)} | Speakers: {train_speakers} | CHECK: '
          f'{sum(r["status"] == "CHECK" for r in train_rows)}')
    for n, matrix in templates.items():
        print(f'N_FFT={n}: templates shape={matrix.shape}')
    # Frozen templates and feature configuration; no selection on TEST.
    Y, test_rows = extract_dataset(test_root, test_speakers)
    out = output_dir / 'testing'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'test_features.npz', labels=np.array([r['vowel'] for r in test_rows]),
             speakers=np.array([r['speaker'] for r in test_rows]),
             files=np.array([r['file'] for r in test_rows]), variant=VARIANT,
             **{f'fft_{n}': matrix for n, matrix in Y.items()})
    predictions, summary, matrices = [], [], {}
    for n in N_FFT_VALUES:
        cm = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
        for r, feature in zip(test_rows, Y[n]):
            pred, distances = predict_vowel(feature, templates[n])
            true = r['vowel']
            cm[VOWELS.index(true), VOWELS.index(pred)] += 1
            row = {'file': r['file'], 'speaker': r['speaker'], 'n_fft': n,
                   'true_label': true, 'predicted_label': pred,
                   'correct': 'CORRECT' if pred == true else 'WRONG',
                   'frames': r['frames'], 'status': r['status'], 'flags': r['flags']}
            row.update({f'distance_{v}': float(d) for v, d in zip(VOWELS, distances)})
            predictions.append(row)
        matrices[n] = cm
        correct, total = int(np.trace(cm)), int(cm.sum())
        summary.append({'n_fft': n, 'total': total, 'correct': correct,
                        'wrong': total-correct, 'accuracy_percent': 100*correct/total})
    write_csv(out / 'predictions.csv', predictions)
    write_csv(out / 'accuracy_summary.csv', summary)
    print(f'\nTEST WAV: {len(test_rows)} | Speakers: {test_speakers} | CHECK: '
          f'{sum(r["status"] == "CHECK" for r in test_rows)}')
    print('N_FFT | CORRECT | WRONG | ACCURACY')
    for r in summary:
        print(f'{r["n_fft"]:5d} | {r["correct"]:7d} | {r["wrong"]:5d} | {r["accuracy_percent"]:.2f}%')
    # N_FFT=512 was fixed by CV tie-break, report it independently of TEST ranking.
    print('\nCV-selected N_FFT: 512')
    print(matrices[512])
    # Required descriptive best-TEST confusion matrix (not used for tuning).
    best = max(summary, key=lambda r: (r['correct'], -r['n_fft']))['n_fft']
    print(f'Best descriptive TEST N_FFT: {best}')
    for n in sorted({512, best}):
        print(f'Confusion matrix N_FFT={n} (rows=true, columns=predicted):')
        print(matrices[n])
        save_confusion_matrix(matrices[n], n, out)
    print('Output:', output_dir.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_root', type=Path)
    parser.add_argument('test_root', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/improved_fft')
    args = parser.parse_args()
    run(args.train_root, args.test_root, args.output_dir)


if __name__ == '__main__':
    main()
