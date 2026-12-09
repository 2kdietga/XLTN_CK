
"""B1: Preprocess isolated vowel WAV files.

Pipeline:
1. Remove silence.
2. Select the longest speech region.
3. Optionally apply Pre-emphasis.
4. Extract the middle third (stable region).
5. Split into 25 ms frames.

Run from repository root:
    python -m B1.preprocessing DATASET_ROOT
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from common.silence_removal import process_wav


ROOT = Path(__file__).resolve().parents[1]

VOWELS = ('a', 'e', 'i', 'o', 'u')

FRAME_MS = 25
MIN_SILENCE_MS = 300
MIN_SPEECH_MS = 50

PREEMPHASIS_ALPHA = 0.97


def apply_pre_emphasis(signal: np.ndarray, alpha: float = PREEMPHASIS_ALPHA):
    """
    Apply Pre-emphasis filter.

    y[n] = x[n] - alpha * x[n-1]
    """

    signal = np.asarray(signal, dtype=np.float64)

    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in range [0, 1)")

    if len(signal) == 0:
        return signal.copy()

    emphasized = np.empty_like(signal)

    emphasized[0] = signal[0]

    emphasized[1:] = (
        signal[1:] - alpha * signal[:-1]
    )

    return emphasized


def preprocess_vowel(
    wav_path,
    *,
    min_silence_ms=MIN_SILENCE_MS,
    threshold_db=None,
    min_speech_ms=MIN_SPEECH_MS,
    pre_emphasis_alpha=None
):
    """
    Return:
        segmentation
        stable audio
        time bounds
        25 ms frames

    pre_emphasis_alpha=None:
        Baseline (no Pre-emphasis).

    pre_emphasis_alpha=0.97:
        Apply Pre-emphasis.
    """

    result = process_wav(
        wav_path,
        frame_ms=FRAME_MS,
        min_silence_ms=min_silence_ms,
        threshold_db=threshold_db,
        min_speech_ms=min_speech_ms
    )

    fs = result.sample_rate

    if fs != 16000:
        raise ValueError(
            f'Expected 16000 Hz, got {fs}'
        )

    if (
        not result.speech_chunks
        or np.ptp(result.log_ste_db) < 1e-8
    ):
        raise ValueError(
            'No distinguishable speech region'
        )

    # Select the longest speech region
    index = max(
        range(len(result.speech_chunks)),
        key=lambda i: len(result.speech_chunks[i])
    )

    vowel = np.asarray(
        result.speech_chunks[index],
        dtype=np.float64
    )

    start, end = result.speech_segments[index]

    # Apply Pre-emphasis BEFORE extracting stable region
    if pre_emphasis_alpha is not None:

        vowel = apply_pre_emphasis(
            vowel,
            alpha=pre_emphasis_alpha
        )

    # Extract middle third of speech
    n = len(vowel)

    left = n // 3
    right = (2 * n) // 3

    stable = vowel[left:right]

    # 25 ms = 400 samples at 16 kHz
    frame_length = round(
        fs * FRAME_MS / 1000
    )

    # Split into non-overlapping frames
    count = len(stable) // frame_length

    if count == 0:
        raise ValueError(
            'Middle third is shorter than one FFT frame'
        )

    frames = stable[:count * frame_length].reshape(
        count,
        frame_length
    )

    # Quality flags
    flags = []

    if len(result.speech_segments) != 1:
        flags.append('MULTIPLE_SPEECH_REGIONS')

    if not result.silence_segments:
        flags.append('NO_SILENCE')

    if (
        start == 0
        or not any(
            s >= end for s, _ in result.silence_segments
        )
    ):
        flags.append('CHECK_EDGE_SILENCE')

    return {
        'segmentation': result,

        'sample_rate': fs,

        'speech_bounds': (start, end),

        'stable_bounds': (
            start + left / fs,
            start + right / fs
        ),

        'stable_audio': stable,

        'frames': frames,

        'flags': flags,

        'pre_emphasis_alpha': pre_emphasis_alpha
    }


def audit_dataset(
    dataset_root,
    output_path,
    min_silence_ms=MIN_SILENCE_MS,
    min_speech_ms=MIN_SPEECH_MS
):
    """
    Audit original a/e/i/o/u WAV files.
    Generated WAV files are excluded.
    """

    dataset_root = Path(dataset_root)

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    files = sorted(
        p for p in dataset_root.rglob('*')
        if (
            p.is_file()
            and p.suffix.lower() == '.wav'
            and p.stem.lower() in VOWELS
        )
    )

    if not files:
        raise ValueError(
            'No original vowel WAV files found'
        )

    rows = []

    for path in files:

        row = {
            'file': path.relative_to(
                dataset_root
            ).as_posix(),

            'speaker': path.parent.name,

            'vowel': path.stem.lower()
        }

        try:

            # Audit uses Baseline preprocessing
            data = preprocess_vowel(
                path,
                min_silence_ms=min_silence_ms,
                min_speech_ms=min_speech_ms
            )

            seg = data['segmentation']

            start, end = data['speech_bounds']

            a, b = data['stable_bounds']

            row.update(
                sample_rate=data['sample_rate'],

                threshold_db=round(
                    seg.threshold_db, 3
                ),

                speech_segments=len(
                    seg.speech_segments
                ),

                speech_start_s=round(start, 6),

                speech_end_s=round(end, 6),

                stable_start_s=round(a, 6),

                stable_end_s=round(b, 6),

                fft_frames=len(data['frames']),

                status=(
                    'CHECK'
                    if data['flags']
                    else 'OK'
                ),

                note='; '.join(data['flags'])
            )

        except Exception as exc:

            row.update(
                status='ERROR',
                note=str(exc)
            )

        rows.append(row)

    # Export audit CSV
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        'file',
        'speaker',
        'vowel',
        'sample_rate',
        'threshold_db',
        'speech_segments',
        'speech_start_s',
        'speech_end_s',
        'stable_start_s',
        'stable_end_s',
        'fft_frames',
        'status',
        'note'
    ]

    with output_path.open(
        'w',
        newline='',
        encoding='utf-8-sig'
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)

    print('Total WAV:', len(rows))

    print(
        'Speakers:',
        len({p.parent for p in files})
    )

    for status in ('OK', 'CHECK', 'ERROR'):

        print(
            f'{status}:',
            sum(
                r['status'] == status
                for r in rows
            )
        )

    for row in rows:

        if row['status'] != 'OK':

            print(
                row['status'],
                row['file'],
                row['note']
            )

    print('CSV:', output_path)

    return rows


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        'dataset_root',
        type=Path
    )

    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'B1/results/preprocessing/train_audit.csv'
    )

    parser.add_argument(
        '--min-silence-ms',
        type=float,
        default=MIN_SILENCE_MS
    )

    parser.add_argument(
        '--min-speech-ms',
        type=float,
        default=MIN_SPEECH_MS
    )

    args = parser.parse_args()

    audit_dataset(
        args.dataset_root,
        args.output,
        args.min_silence_ms,
        args.min_speech_ms
    )
