
"""B1: Evaluate FFT vowel recognition using Euclidean distance.

Examples:
    python -m B1.testing TEST_ROOT --model MODEL_PATH
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature
from B1.training import (
    VOWELS,
    list_vowel_files,
    normalize_l2,
    get_variant_name
)


ROOT = Path(__file__).resolve().parents[1]


def load_model(path):
    """Load FFT templates and the preprocessing configuration."""

    with np.load(path, allow_pickle=False) as model:

        labels = tuple(model['labels'].tolist())

        if labels != VOWELS:
            raise ValueError(
                f'Unexpected model label order: {labels}'
            )

        if int(model['sample_rate']) != 16000:
            raise ValueError(
                'Expected model sample rate of 16000 Hz'
            )

        if tuple(model['n_fft_values'].tolist()) != N_FFT_VALUES:
            raise ValueError(
                'Unexpected FFT configurations in model'
            )

        templates = {
            n: model[f'fft_{n}'].copy()
            for n in N_FFT_VALUES
        }

        # Support older Baseline models without metadata.
        if 'pre_emphasis_alpha' in model.files:

            alpha = float(
                model['pre_emphasis_alpha'].item()
            )

            if not np.isfinite(alpha):
                alpha = None

        else:
            alpha = None

        if 'l2_normalize' in model.files:
            use_l2 = bool(
                model['l2_normalize'].item()
            )
        else:
            use_l2 = False

    for n, matrix in templates.items():

        if (
            matrix.shape != (len(VOWELS), n)
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(
                f'Invalid template matrix for N_FFT={n}'
            )

    config = {
        'pre_emphasis_alpha': alpha,
        'l2_normalize': use_l2
    }

    return templates, config


def predict_vowel(feature, templates):
    """Compute Euclidean distance to five vowel prototypes."""

    feature = np.asarray(feature, dtype=float)

    if (
        feature.shape != (templates.shape[1],)
        or not np.isfinite(feature).all()
    ):
        raise ValueError('Invalid FFT feature vector')

    distances = np.sqrt(
        np.sum(
            (templates - feature) ** 2,
            axis=1
        )
    )

    predicted = VOWELS[int(np.argmin(distances))]

    return predicted, distances


def evaluate(
    test_root,
    templates,
    pre_emphasis_alpha=None,
    l2_normalize=False
):
    """Evaluate all TEST recordings using the TRAIN configuration."""

    files = list_vowel_files(test_root)

    rows = []
    errors = []

    matrices = {
        n: np.zeros(
            (len(VOWELS), len(VOWELS)),
            dtype=int
        )
        for n in N_FFT_VALUES
    }

    for speaker, true_label, path in files:

        try:

            # Use the same preprocessing configuration as TRAIN.
            data = preprocess_vowel(
                path,
                pre_emphasis_alpha=pre_emphasis_alpha
            )

            if data['sample_rate'] != 16000:
                raise ValueError('Expected 16000 Hz')

            frames = data['frames']
            flags = '; '.join(data['flags'])

            file_rows = []

            for n in N_FFT_VALUES:

                feature = mean_fft_feature(
                    frames,
                    n
                )

                if l2_normalize:
                    feature = normalize_l2(feature)

                predicted, distances = predict_vowel(
                    feature,
                    templates[n]
                )

                row = {
                    'file': path.relative_to(
                        Path(test_root)
                    ).as_posix(),

                    'speaker': speaker,
                    'n_fft': n,
                    'true_label': true_label,
                    'predicted_label': predicted,

                    'correct': (
                        'CORRECT'
                        if predicted == true_label
                        else 'WRONG'
                    ),

                    'frames': len(frames),

                    'status': (
                        'CHECK' if flags else 'OK'
                    ),

                    'flags': flags
                }

                row.update({
                    f'distance_{v}': float(d)
                    for v, d in zip(VOWELS, distances)
                })

                file_rows.append(row)

            for row in file_rows:

                matrices[row['n_fft']][
                    VOWELS.index(true_label),
                    VOWELS.index(row['predicted_label'])
                ] += 1

            rows.extend(file_rows)

        except Exception as exc:

            errors.append(
                f'{path}: {exc}'
            )

    if errors:
        raise RuntimeError(
            'Testing stopped: no WAV is silently skipped.\n'
            + '\n'.join(errors)
        )

    summary = []

    for n, cm in matrices.items():

        total = int(cm.sum())
        correct = int(np.trace(cm))

        summary.append({
            'n_fft': n,
            'total': total,
            'correct': correct,
            'wrong': total - correct,
            'accuracy_percent': (
                100 * correct / total
                if total else 0
            )
        })

    return rows, matrices, summary


def write_csv(path, rows, fields):

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        'w',
        encoding='utf-8-sig',
        newline=''
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(cm, n_fft, out):

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    diagonal = np.diag(cm)

    wrong_by_vowel = cm.sum(axis=1) - diagonal

    most_correct = [
        VOWELS[i]
        for i in np.flatnonzero(
            diagonal == diagonal.max()
        )
    ]

    most_wrong = (
        [
            VOWELS[i]
            for i in np.flatnonzero(
                wrong_by_vowel == wrong_by_vowel.max()
            )
        ]
        if wrong_by_vowel.max() > 0
        else []
    )

    off = cm.copy()
    np.fill_diagonal(off, 0)

    max_pair = int(off.max())

    pairs = (
        [
            (VOWELS[i], VOWELS[j])
            for i, j in np.argwhere(off == max_pair)
        ]
        if max_pair else []
    )

    labels = [f'/{v}/' for v in VOWELS]

    # Save confusion matrix CSV.
    csv_rows = [
        dict(
            true_label=v,
            **{
                label: int(count)
                for label, count in zip(VOWELS, row)
            }
        )
        for v, row in zip(VOWELS, cm)
    ]

    write_csv(
        out / f'confusion_matrix_{n_fft}.csv',
        csv_rows,
        ['true_label', *VOWELS]
    )

    # Draw confusion matrix.
    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(
        cm,
        cmap='Blues',
        vmin=0
    )

    fig.colorbar(
        image,
        ax=ax,
        label='Number of recordings'
    )

    accuracy = (
        100 * np.trace(cm) / cm.sum()
        if cm.sum() else 0
    )

    ax.set(
        xticks=range(5),
        yticks=range(5),
        xticklabels=labels,
        yticklabels=labels,
        xlabel='Predicted label',
        ylabel='True label',
        title=(
            f'Confusion Matrix - N_FFT={n_fft}'
            f' | Accuracy={accuracy:.2f}%'
        )
    )

    threshold = cm.max() * 0.5

    for i in range(5):
        for j in range(5):

            value = cm[i, j]

            text_color = (
                'white'
                if value > threshold and value > 0
                else 'black'
            )

            ax.text(
                j,
                i,
                str(value),
                ha='center',
                va='center',
                color=text_color,
                fontsize=12,
                fontweight='bold'
            )

            if (
                i == j
                and VOWELS[i] in most_correct
            ):
                ax.add_patch(
                    Rectangle(
                        (j - .47, i - .47),
                        .94,
                        .94,
                        fill=False,
                        edgecolor='green',
                        linewidth=2.5
                    )
                )

            if (
                max_pair
                and i != j
                and cm[i, j] == max_pair
            ):
                ax.add_patch(
                    Rectangle(
                        (j - .47, i - .47),
                        .94,
                        .94,
                        fill=False,
                        edgecolor='red',
                        linewidth=2.5
                    )
                )

    for label, tick in zip(
        VOWELS,
        ax.get_yticklabels()
    ):
        if label in most_wrong:
            tick.set_color('red')
            tick.set_fontweight('bold')

    fig.text(
        .5,
        .015,
        'Green box: highest correct count | '
        'Red box: largest confusion\n'
        'Red row label: most misclassified vowel',
        ha='center',
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, .07, 1, 1]
    )

    fig.savefig(
        out / f'confusion_matrix_{n_fft}.png',
        dpi=180
    )

    plt.close(fig)

    print(
        'Most correct vowel(s):',
        ', '.join(most_correct),
        f'({diagonal.max()} correct)'
    )

    print(
        'Most misclassified vowel(s):',
        ', '.join(most_wrong) or 'None',
        f'({wrong_by_vowel.max()} wrong)'
    )

    print(
        'Largest off-diagonal confusion:',
        ', '.join(
            f'{a} -> {b}' for a, b in pairs
        ) or 'None',
        f'({max_pair} files)'
    )

    per_vowel_rows = []

    for i, v in enumerate(VOWELS):

        total = int(cm[i].sum())

        per_vowel_rows.append({
            'vowel': v,
            'total': total,
            'correct': int(diagonal[i]),
            'wrong': int(wrong_by_vowel[i]),
            'accuracy_percent': (
                100 * diagonal[i] / total
                if total else 0
            )
        })

    write_csv(
        out / f'per_vowel_{n_fft}.csv',
        per_vowel_rows,
        [
            'vowel',
            'total',
            'correct',
            'wrong',
            'accuracy_percent'
        ]
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        'test_root',
        type=Path
    )

    parser.add_argument(
        '--model',
        type=Path,
        required=True
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None
    )

    parser.add_argument(
        '--report-n-fft',
        type=int,
        choices=N_FFT_VALUES,
        default=512,
        help='N_FFT used for the main confusion matrix'
    )

    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    templates, config = load_model(args.model)

    alpha = config['pre_emphasis_alpha']
    use_l2 = config['l2_normalize']

    variant = get_variant_name(
        alpha,
        use_l2
    )

    output_dir = args.output_dir

    if output_dir is None:
        output_dir = (
            ROOT / 'B1/results/ablation'
            / variant / 'testing'
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows, matrices, summary = evaluate(
        args.test_root,
        templates,
        pre_emphasis_alpha=alpha,
        l2_normalize=use_l2
    )

    fields = [
        'file',
        'speaker',
        'n_fft',
        'true_label',
        'predicted_label',
        'correct',
        'frames',
        'status',
        'flags',
        *[f'distance_{v}' for v in VOWELS]
    ]

    write_csv(
        output_dir / 'predictions.csv',
        rows,
        fields
    )

    write_csv(
        output_dir / 'accuracy_summary.csv',
        summary,
        [
            'n_fft',
            'total',
            'correct',
            'wrong',
            'accuracy_percent'
        ]
    )

    print('\n========== TESTING SUMMARY ==========')

    print('Variant:', variant)
    print('Model:', args.model)
    print('Pre-emphasis alpha:', alpha)
    print('L2 normalization:', use_l2)

    print(
        'Total TEST WAV:',
        len({r['file'] for r in rows if r['n_fft'] == args.report_n_fft})
    )

    print('\nN_FFT | CORRECT | WRONG | ACCURACY')

    for r in summary:
        print(
            f"{r['n_fft']:5d} | "
            f"{r['correct']:7d} | "
            f"{r['wrong']:5d} | "
            f"{r['accuracy_percent']:.2f}%"
        )

    selected_n = args.report_n_fft

    print(f'\nConfusion Matrix - N_FFT={selected_n}')

    print(
        'Rows=true, columns=predicted; '
        'order a e i o u:'
    )

    print(matrices[selected_n])

    save_confusion_matrix(
        matrices[selected_n],
        selected_n,
        output_dir
    )

    print('\nOutput:', output_dir.resolve())


if __name__ == '__main__':
    main()
