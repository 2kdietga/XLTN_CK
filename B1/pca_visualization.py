"""B1: PCA visualization for FFT vowel features.
Run:
    python -m B1.pca_visualization TRAIN_ROOT TEST_ROOT --n-fft 512
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from B1.training import list_vowel_files, VOWELS
from B1.preprocessing import preprocess_vowel
from B1.fft_features import mean_fft_feature

ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    'a': 'tab:blue',
    'e': 'tab:orange',
    'i': 'tab:green',
    'o': 'tab:red',
    'u': 'tab:purple',
}


def extract_features(dataset_root, n_fft=512, use_l2=True):
    """Extract one FFT feature vector per WAV file."""
    items = list_vowel_files(dataset_root)

    X = []
    y = []
    rows = []

    for speaker, vowel, path in items:
        data = preprocess_vowel(path)
        frames = data['frames']

        vec = mean_fft_feature(frames, n_fft)

        if use_l2:
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm

        X.append(vec)
        y.append(vowel)
        rows.append({
            'speaker': speaker,
            'vowel': vowel,
            'file': str(path),
            'flags': '; '.join(data['flags'])
        })

    return np.array(X), np.array(y), rows


def compute_class_prototypes(X, y):
    """Mean feature vector of each vowel."""
    prototypes = []
    for v in VOWELS:
        prototypes.append(X[y == v].mean(axis=0))
    return np.vstack(prototypes)


def plot_pca(X_2d, y, proto_2d, out_path, title):
    fig, ax = plt.subplots(figsize=(10, 7))

    for v in VOWELS:
        mask = (y == v)
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=45,
            alpha=0.75,
            label=f'/{v}/',
            color=COLORS[v]
        )

    for i, v in enumerate(VOWELS):
        ax.scatter(
            proto_2d[i, 0],
            proto_2d[i, 1],
            s=220,
            marker='X',
            color=COLORS[v],
            edgecolors='black',
            linewidths=1.2
        )

    ax.set_title(title)
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.grid(alpha=0.25)
    ax.legend(title='True vowel')
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train_root', type=Path)
    parser.add_argument('test_root', type=Path)
    parser.add_argument('--n-fft', type=int, default=512, choices=[512, 1024, 2048])
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'B1/results/pca_visualization')
    parser.add_argument('--no-l2', action='store_true', help='Disable L2 normalization')
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    use_l2 = not args.no_l2

    # Extract features
    X_train, y_train, rows_train = extract_features(args.train_root, n_fft=args.n_fft, use_l2=use_l2)
    X_test, y_test, rows_test = extract_features(args.test_root, n_fft=args.n_fft, use_l2=use_l2)

    # Compute prototypes from TRAIN only
    proto_train = compute_class_prototypes(X_train, y_train)

    # Fit PCA on TRAIN only
    pca = PCA(n_components=2, random_state=0)
    X_train_2d = pca.fit_transform(X_train)
    X_test_2d = pca.transform(X_test)
    proto_2d = pca.transform(proto_train)

    # Save plots
    plot_pca(
        X_train_2d,
        y_train,
        proto_2d,
        output_dir / f'pca_train_{args.n_fft}.png',
        f'TRAIN - PCA of FFT features (N_FFT={args.n_fft}, {len(X_train)} WAV)'
    )

    plot_pca(
        X_test_2d,
        y_test,
        proto_2d,
        output_dir / f'pca_test_{args.n_fft}.png',
        f'TEST - PCA of FFT features (N_FFT={args.n_fft}, {len(X_test)} WAV)'
    )

    # Print summary
    explained = pca.explained_variance_ratio_
    print('TRAIN WAV:', len(X_train))
    print('TEST WAV:', len(X_test))
    print('N_FFT:', args.n_fft)
    print('L2 normalization:', use_l2)
    print('Explained variance ratio:')
    print(f'  PC1: {explained[0] * 100:.2f}%')
    print(f'  PC2: {explained[1] * 100:.2f}%')
    print(f'  Total: {(explained[0] + explained[1]) * 100:.2f}%')
    print('Output:', output_dir.resolve())


if __name__ == '__main__':
    main()  