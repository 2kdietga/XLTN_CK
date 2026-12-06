"""B1: train five vowel FFT prototypes using the training dataset only.
Run from repo root: python -m B1.training PATH_TO_TRAIN
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature

ROOT = Path(__file__).resolve().parents[1]
VOWELS = ('a', 'e', 'i', 'o', 'u')


def list_vowel_files(dataset_root):
    """Return (speaker_id, vowel, path) for complete speaker directories."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    speakers = defaultdict(dict)
    for path in sorted(root.rglob('*')):
        label = path.stem.lower()
        if not path.is_file() or path.suffix.lower() != '.wav' or label not in VOWELS:
            continue
        speaker = path.parent.relative_to(root).as_posix()
        if label in speakers[speaker]:
            raise ValueError(f'Duplicate vowel {speaker}/{label}')
        speakers[speaker][label] = path
    if not speakers:
        raise ValueError(f'No vowel WAVs found: {root}')
    for speaker, files in speakers.items():
        missing = set(VOWELS) - files.keys()
        if missing:
            raise ValueError(f'{speaker}: missing {sorted(missing)}')
    return [(speaker, vowel, files[vowel])
            for speaker, files in sorted(speakers.items()) for vowel in VOWELS]


def train_prototypes(train_root):
    """Average frames per recording, then average recordings per vowel."""
    files = list_vowel_files(train_root)
    features = {n: {v: [] for v in VOWELS} for n in N_FFT_VALUES}
    rows = []
    errors = []
    for speaker, vowel, path in files:
        try:
            # Reuse B1's audited preprocessing settings, once per WAV.
            data = preprocess_vowel(path)
            if data['sample_rate'] != 16000:
                raise ValueError('Expected 16000 Hz')
            frames = data['frames']
            vectors = {n: mean_fft_feature(frames, n) for n in N_FFT_VALUES}
            if any(vec.shape != (n,) or not np.all(np.isfinite(vec))
                   for n, vec in vectors.items()):
                raise ValueError('Invalid FFT feature')
            for n, vector in vectors.items():
                features[n][vowel].append(vector)
            flags = '; '.join(data['flags'])
            rows.append({'speaker': speaker, 'vowel': vowel,
                         'file': path.relative_to(Path(train_root)).as_posix(),
                         'frames': len(frames), 'status': 'CHECK' if flags else 'OK',
                         'flags': flags})
        except Exception as exc:
            errors.append(f'{path}: {exc}')
    if errors:
        raise RuntimeError('Training stopped: no WAV is silently skipped.\n' + '\n'.join(errors))
    prototypes = {n: np.stack([np.mean(np.stack(features[n][v]), axis=0)
                               for v in VOWELS]) for n in N_FFT_VALUES}
    return prototypes, rows


def save_results(prototypes, rows, output_dir):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = np.array([sum(r['vowel'] == v for r in rows) for v in VOWELS])
    # Model rows follow VOWELS; columns are full magnitude FFT bins.
    np.savez(output_dir / 'fft_templates.npz', labels=np.array(VOWELS),
             sample_rate=16000, n_fft_values=np.array(N_FFT_VALUES),
             counts=counts, **{f'fft_{n}': x for n, x in prototypes.items()})
    with (output_dir / 'training_details.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['speaker', 'vowel', 'file', 'frames', 'status', 'flags'])
        writer.writeheader()
        writer.writerows(rows)
    for n, matrix in prototypes.items():
        fig, ax = plt.subplots(figsize=(11, 5))
        freq = np.arange(n // 2 + 1) * 16000 / n
        for label, vector in zip(VOWELS, matrix):
            ax.plot(freq, vector[:n // 2 + 1], label=f'/{label}/', linewidth=1.1)
        ax.set(title=f'Five mean vowel spectra — N_FFT={n}', xlabel='Frequency (Hz)', ylabel='FFT magnitude')
        ax.legend()
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(output_dir / f'vowel_templates_{n}.png', dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_root', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/training')
    args = parser.parse_args()
    prototypes, rows = train_prototypes(args.train_root)
    print('Total TRAIN WAV:', len(rows))
    print('Speakers:', len({r['speaker'] for r in rows}))
    for v in VOWELS:
        print(f'/{v}/: {sum(r["vowel"] == v for r in rows)} vectors')
    print('OK:', sum(r['status'] == 'OK' for r in rows))
    print('CHECK:', sum(r['status'] == 'CHECK' for r in rows))
    for n, matrix in prototypes.items():
        print(f'N_FFT={n}: templates shape={matrix.shape}')
    save_results(prototypes, rows, args.output_dir)
    print('Output:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
