"""Visualize two original FFT coordinates from B1 improved results.
Run from repository root: python -m B1.visualization
The coordinates are selected using TRAIN only, not TEST.
This script does not modify the trained model or recognition results.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

VOWELS = ('a', 'e', 'i', 'o', 'u')
ROOT = Path(__file__).resolve().parents[1]


def read_features(path, n_fft):
    with np.load(path, allow_pickle=False) as f:
        x = f[f'fft_{n_fft}']
        labels = f['labels'].astype(str)
    if x.shape != (len(labels), n_fft) or not np.isfinite(x).all():
        raise ValueError(f'Invalid features: {path}')
    if set(labels) != set(VOWELS):
        raise ValueError(f'Expected all five vowels: {path}')
    return x, labels


def select_bins(x, labels, n_fft, sample_rate):
    # Fisher score: between-class variation / within-class variation.
    # Exclude DC and the mirror half of the real-signal FFT.
    z = x[:, :n_fft // 2 + 1]
    mean = z.mean(axis=0)
    between = np.zeros(z.shape[1])
    within = np.zeros(z.shape[1])
    for v in VOWELS:
        group = z[labels == v]
        mu = group.mean(axis=0)
        between += len(group) * (mu - mean) ** 2
        within += ((group - mu) ** 2).sum(axis=0)
    scores = between / np.maximum(within, 1e-15)
    scores[0] = -np.inf
    k1 = int(np.argmax(scores))
    # Use a different frequency region, rather than adjacent bins.
    # 250 Hz is a visualization heuristic, not a classifier parameter.
    eligible = np.abs(np.arange(len(scores)) - k1) * sample_rate / n_fft >= 250
    eligible[0] = False
    k2 = int(np.argmax(np.where(eligible, scores, -np.inf)))
    return k1, k2, scores


def run(model_dir, output_dir, n_fft=512):
    model_dir, output_dir = Path(model_dir), Path(output_dir)
    x, train_labels = read_features(model_dir / 'training/train_features.npz', n_fft)
    with np.load(model_dir / 'training/fft_templates.npz', allow_pickle=False) as f:
        templates = f[f'fft_{n_fft}']
        template_labels = f['labels'].astype(str)
        sample_rate = int(f['sample_rate'].item())
    if templates.shape != (5, n_fft) or set(template_labels) != set(VOWELS):
        raise ValueError('Invalid templates')
    k1, k2, scores = select_bins(x, train_labels, n_fft, sample_rate)
    # Only read TEST after selecting the dimensions.
    y, test_labels = read_features(model_dir / 'testing/test_features.npz', n_fft)
    bins = (k1, k2)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, features, labels in [('train', x, train_labels), ('test', y, test_labels)]:
        fig, ax = plt.subplots(figsize=(8, 6))
        for v, color in zip(VOWELS, plt.get_cmap('tab10').colors):
            points = features[labels == v]
            center = templates[template_labels == v][0]
            ax.scatter(points[:, k1], points[:, k2], color=color, alpha=.72,
                       s=36, label=f'/{v}/')
            ax.scatter(center[k1], center[k2], color=color, marker='X', s=160,
                       edgecolors='black', linewidths=.7, zorder=5)
        combined = np.vstack([x[:, bins], y[:, bins], templates[:, bins]])
        for i, setter in enumerate([ax.set_xlim, ax.set_ylim]):
            lo, hi = combined[:, i].min(), combined[:, i].max()
            pad = max((hi - lo) * .08, 1e-6)
            setter(lo-pad, hi+pad)
        ax.set(xlabel=f'FFT bin {k1} ({k1*sample_rate/n_fft:.2f} Hz)',
               ylabel=f'FFT bin {k2} ({k2*sample_rate/n_fft:.2f} Hz)',
               title=f'{name.upper()} - 2D FFT projection (N_FFT={n_fft}, {len(features)} WAV)')
        ax.grid(alpha=.2)
        ax.legend(title='True vowel')
        fig.text(.5, .015, 'Dots: WAV features | X: TRAIN mean templates | 2D projection only', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .045, 1, 1))
        fig.savefig(output_dir / f'fft_{name}_2d.png', dpi=180)
        plt.close(fig)
    with (output_dir / 'selected_dimensions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['fft_bin', 'frequency_hz', 'train_fisher_score'])
        for k in bins:
            writer.writerow([k, k*sample_rate/n_fft, float(scores[k])])
    print('TRAIN WAV:', len(x), '| TEST WAV:', len(y))
    print('Selected TRAIN-only FFT bins:', k1, k2)
    print('Frequencies (Hz):', k1*sample_rate/n_fft, k2*sample_rate/n_fft)
    print('Output:', output_dir.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'B1/results/improved_fft')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/visualization')
    parser.add_argument('--n-fft', type=int, choices=(512, 1024, 2048), default=512)
    args = parser.parse_args()
    run(args.model_dir, args.output_dir, args.n_fft)
