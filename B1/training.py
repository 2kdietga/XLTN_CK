
"""B1: Train FFT vowel prototypes with optional improvements.

Examples:
    python -m B1.training TRAIN_ROOT
    python -m B1.training TRAIN_ROOT --pre-emphasis-alpha 0.97
    python -m B1.training TRAIN_ROOT --l2-normalize
    python -m B1.training TRAIN_ROOT --pre-emphasis-alpha 0.97 --l2-normalize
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
EPS = 1e-12


def normalize_l2(vector):
    """Normalize one feature vector to unit L2 norm."""
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))

    if not np.isfinite(norm) or norm <= EPS:
        raise ValueError("Cannot L2-normalize a zero or invalid vector")

    return vector / norm


def get_variant_name(pre_emphasis_alpha, l2_normalize):
    if pre_emphasis_alpha is not None and l2_normalize:
        return "combined"

    if pre_emphasis_alpha is not None:
        return "preemphasis_only"

    if l2_normalize:
        return "l2_only"

    return "baseline"


def list_vowel_files(dataset_root):
    """Return (speaker_id, vowel, path) for complete speaker directories."""
    root = Path(dataset_root)

    if not root.is_dir():
        raise FileNotFoundError(root)

    speakers = defaultdict(dict)

    for path in sorted(root.rglob('*')):
        label = path.stem.lower()

        if (
            not path.is_file()
            or path.suffix.lower() != '.wav'
            or label not in VOWELS
        ):
            continue

        speaker = path.parent.relative_to(root).as_posix()

        if label in speakers[speaker]:
            raise ValueError(f"Duplicate vowel {speaker}/{label}")

        speakers[speaker][label] = path

    if not speakers:
        raise ValueError(f"No vowel WAVs found: {root}")

    for speaker, files in speakers.items():
        missing = set(VOWELS) - files.keys()

        if missing:
            raise ValueError(f"{speaker}: missing {sorted(missing)}")

    return [
        (speaker, vowel, files[vowel])
        for speaker, files in sorted(speakers.items())
        for vowel in VOWELS
    ]


def train_prototypes(
    train_root,
    pre_emphasis_alpha=None,
    l2_normalize=False
):
    """
    Train five vowel prototypes.

    Processing:
        WAV -> preprocessing -> optional Pre-emphasis
        -> stable frames -> FFT -> optional L2
        -> average recordings per vowel.
    """

    files = list_vowel_files(train_root)

    features = {
        n: {v: [] for v in VOWELS}
        for n in N_FFT_VALUES
    }

    rows = []
    errors = []

    for speaker, vowel, path in files:

        try:
            data = preprocess_vowel(
                path,
                pre_emphasis_alpha=pre_emphasis_alpha
            )

            if data['sample_rate'] != 16000:
                raise ValueError("Expected 16000 Hz")

            frames = data['frames']

            vectors = {}

            for n in N_FFT_VALUES:

                vector = mean_fft_feature(frames, n)

                if l2_normalize:
                    vector = normalize_l2(vector)

                if (
                    vector.shape != (n,)
                    or not np.all(np.isfinite(vector))
                ):
                    raise ValueError(
                        f"Invalid FFT feature, N_FFT={n}"
                    )

                vectors[n] = vector

                features[n][vowel].append(vector)

            flags = '; '.join(data['flags'])

            rows.append({
                'speaker': speaker,
                'vowel': vowel,
                'file': path.relative_to(
                    Path(train_root)
                ).as_posix(),
                'frames': len(frames),
                'status': 'CHECK' if flags else 'OK',
                'flags': flags
            })

        except Exception as exc:
            errors.append(f'{path}: {exc}')

    if errors:
        raise RuntimeError(
            'Training stopped: no WAV is silently skipped.\n'
            + '\n'.join(errors)
        )

    prototypes = {}

    for n in N_FFT_VALUES:

        class_prototypes = []

        for vowel in VOWELS:

            sample_vectors = np.stack(
                features[n][vowel]
            )

            # Average recordings of the same vowel.
            prototype = np.mean(
                sample_vectors,
                axis=0
            )

            # Normalize the final class prototype as well.
            if l2_normalize:
                prototype = normalize_l2(prototype)

            class_prototypes.append(prototype)

        prototypes[n] = np.stack(class_prototypes)

    return prototypes, rows


def save_results(
    prototypes,
    rows,
    output_dir,
    pre_emphasis_alpha=None,
    l2_normalize=False
):
    """Save trained templates, details and spectrum plots."""

    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = np.array([
        sum(r['vowel'] == v for r in rows)
        for v in VOWELS
    ])

    alpha_value = (
        np.nan
        if pre_emphasis_alpha is None
        else pre_emphasis_alpha
    )

    # Save model and experiment configuration.
    np.savez(
        output_dir / 'fft_templates.npz',
        labels=np.array(VOWELS),
        sample_rate=16000,
        n_fft_values=np.array(N_FFT_VALUES),
        counts=counts,
        pre_emphasis_alpha=alpha_value,
        l2_normalize=np.array(l2_normalize),
        **{
            f'fft_{n}': matrix
            for n, matrix in prototypes.items()
        }
    )

    # Save training audit details.
    with (
        output_dir / 'training_details.csv'
    ).open(
        'w',
        encoding='utf-8-sig',
        newline=''
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                'speaker',
                'vowel',
                'file',
                'frames',
                'status',
                'flags'
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    # Plot five vowel prototypes.
    for n, matrix in prototypes.items():

        fig, ax = plt.subplots(figsize=(11, 5))

        freq = np.arange(n // 2 + 1) * 16000 / n

        for label, vector in zip(VOWELS, matrix):

            ax.plot(
                freq,
                vector[:n // 2 + 1],
                label=f'/{label}/',
                linewidth=1.1
            )

        ax.set(
            title=f'Five mean vowel spectra - N_FFT={n}',
            xlabel='Frequency (Hz)',
            ylabel='FFT magnitude'
        )

        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            output_dir / f'vowel_templates_{n}.png',
            dpi=160
        )

        plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        'train_root',
        type=Path
    )

    parser.add_argument(
        '--pre-emphasis-alpha',
        type=float,
        default=None,
        help='Enable Pre-emphasis, for example 0.97'
    )

    parser.add_argument(
        '--l2-normalize',
        action='store_true',
        help='Enable L2 normalization'
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if (
        args.pre_emphasis_alpha is not None
        and not 0 <= args.pre_emphasis_alpha < 1
    ):
        parser.error('Pre-emphasis alpha must be in [0, 1)')

    variant = get_variant_name(
        args.pre_emphasis_alpha,
        args.l2_normalize
    )

    output_dir = args.output_dir

    if output_dir is None:
        output_dir = (
            ROOT / 'B1/results/ablation'
            / variant / 'training'
        )

    prototypes, rows = train_prototypes(
        args.train_root,
        pre_emphasis_alpha=args.pre_emphasis_alpha,
        l2_normalize=args.l2_normalize
    )

    print('\n========== TRAINING SUMMARY ==========')
    print('Variant:', variant)
    print('Pre-emphasis alpha:', args.pre_emphasis_alpha)
    print('L2 normalization:', args.l2_normalize)

    print('Total TRAIN WAV:', len(rows))

    print(
        'Speakers:',
        len({r['speaker'] for r in rows})
    )

    for v in VOWELS:
        print(
            f'/{v}/:',
            sum(r['vowel'] == v for r in rows),
            'vectors'
        )

    print(
        'OK:',
        sum(r['status'] == 'OK' for r in rows)
    )

    print(
        'CHECK:',
        sum(r['status'] == 'CHECK' for r in rows)
    )

    for n, matrix in prototypes.items():
        print(
            f'N_FFT={n}: templates shape={matrix.shape}'
        )

    save_results(
        prototypes,
        rows,
        output_dir,
        pre_emphasis_alpha=args.pre_emphasis_alpha,
        l2_normalize=args.l2_normalize
    )

    print('Output:', output_dir.resolve())


if __name__ == '__main__':
    main()
