"""B1: compare FFT feature variants using speaker-disjoint TRAIN-only CV.
Run from repo root: python -m B1.validation PATH_TO_TRAIN
No TEST data is read, and existing FFT models/results are not overwritten.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature
from B1.training import list_vowel_files, VOWELS

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('raw', 'l2', 'preemphasis', 'preemphasis_l2')
ALPHA = 0.97
N_FOLDS = 4
SEED = 42


def l2_normalize(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('Invalid or zero FFT norm')
    return vector / norm


def preemphasize_frames(frames):
    # Existing B1 frames are consecutive, non-overlapping, 25 ms each.
    x = np.asarray(frames, dtype=np.float64).reshape(-1)
    y = x.copy()
    y[1:] = x[1:] - ALPHA * x[:-1]
    return y.reshape(frames.shape)


def extract_variants(frames, n_fft):
    raw = mean_fft_feature(frames, n_fft)
    emphasized = mean_fft_feature(preemphasize_frames(frames), n_fft)
    return {'raw': raw, 'l2': l2_normalize(raw),
            'preemphasis': emphasized,
            'preemphasis_l2': l2_normalize(emphasized)}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(train_root, output_dir):
    files = list_vowel_files(train_root)
    speakers = sorted({speaker for speaker, _, _ in files})
    if len(speakers) != 28 or len(files) != 140:
        raise ValueError(f'Expected TRAIN only: 28 speakers / 140 WAV, got '
                         f'{len(speakers)} / {len(files)}')
    print('TRAIN WAV:', len(files), '| Speakers:', len(speakers))
    random.Random(SEED).shuffle(speakers)
    folds = [set(speakers[i::N_FOLDS]) for i in range(N_FOLDS)]
    groups = np.array([s for s, _, _ in files])
    labels = np.array([v for _, v, _ in files])
    cache = {(variant, n): [] for variant in VARIANTS for n in N_FFT_VALUES}
    checks = 0
    for speaker, vowel, path in files:
        data = preprocess_vowel(path)
        if data['sample_rate'] != 16000:
            raise ValueError(f'Expected 16000 Hz: {path}')
        checks += bool(data['flags'])
        for n in N_FFT_VALUES:
            for variant, vec in extract_variants(data['frames'], n).items():
                if vec.shape != (n,) or not np.all(np.isfinite(vec)):
                    raise ValueError(f'Invalid FFT feature: {path}')
                cache[variant, n].append(vec)
    print('CHECK:', checks, '| No files skipped')
    summary, details = [], []
    for variant in VARIANTS:
        for n in N_FFT_VALUES:
            X = np.stack(cache[variant, n])
            correct_total = total = 0
            fold_acc = []
            for fold, held_out in enumerate(folds, 1):
                val = np.isin(groups, list(held_out))
                train = ~val
                assert not set(groups[train]) & set(groups[val])
                templates = np.stack([X[train & (labels == v)].mean(axis=0) for v in VOWELS])
                distances = np.linalg.norm(X[val, None, :] - templates[None, :, :], axis=2)
                pred = np.asarray(VOWELS)[np.argmin(distances, axis=1)]
                correct = int(np.sum(pred == labels[val]))
                size = int(val.sum())
                correct_total += correct
                total += size
                fold_acc.append(100 * correct / size)
                details.append({'variant': variant, 'n_fft': n, 'fold': fold,
                                'train_speakers': len(set(groups[train])),
                                'val_speakers': len(held_out),
                                'held_out_speakers': ';'.join(sorted(held_out)),
                                'correct': correct, 'total': size,
                                'accuracy_pct': round(fold_acc[-1], 4)})
            summary.append({'variant': variant, 'n_fft': n, 'correct': correct_total,
                            'total': total, 'accuracy_pct': round(100 * correct_total / total, 4),
                            'fold_std_pct': round(float(np.std(fold_acc)), 4)})
    print('\nTRAIN-only 4-fold speaker-disjoint validation (not TEST accuracy)')
    print(f'{"VARIANT":<19} {"N_FFT":>6} {"CORRECT":>9} {"ACCURACY":>10}')
    for row in summary:
        print(f'{row["variant"]:<19} {row["n_fft"]:>6} '
              f'{row["correct"]:>4}/{row["total"]:<4} {row["accuracy_pct"]:>9.2f}%')
    # Choose one common feature variant for all three required N_FFT values.
    # Ties prefer earlier, simpler variants; compare exact correct counts.
    ranked = []
    for variant in VARIANTS:
        rows = [r for r in summary if r['variant'] == variant]
        correct = sum(r['correct'] for r in rows)
        total = sum(r['total'] for r in rows)
        ranked.append({'variant': variant, 'mean_cv_accuracy_pct': round(100 * correct / total, 4),
                       'correct_across_fft': correct, 'total_across_fft': total})
    winner = max(ranked, key=lambda r: r['correct_across_fft'])
    print('\nMean CV accuracy across all three FFT sizes:')
    for row in ranked:
        print(f'{row["variant"]:<19} {row["mean_cv_accuracy_pct"]:.2f}%')
    print('Recommended variant:', winner['variant'])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / 'validation_summary.csv', summary)
    write_csv(output_dir / 'validation_folds.csv', details)
    write_csv(output_dir / 'validation_variants.csv', ranked)
    print('Output:', output_dir.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_root', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/validation')
    args = parser.parse_args()
    run(args.train_root, args.output_dir)
