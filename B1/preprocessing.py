"""B1: get the middle third of an isolated vowel and split into FFT frames.
Run from repository root: python -m B1.preprocessing DATASET_ROOT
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


def preprocess_vowel(wav_path, *, min_silence_ms=MIN_SILENCE_MS,
                     threshold_db=None, min_speech_ms=MIN_SPEECH_MS):
    """Return segmentation, stable audio, time bounds and full FFT frames.

    If several speech regions are found, retain the longest contiguous one
    and flag it for inspection. Never concatenate separate regions for B1.
    """
    result = process_wav(wav_path, frame_ms=FRAME_MS,
                         min_silence_ms=min_silence_ms,
                         threshold_db=threshold_db,
                         min_speech_ms=min_speech_ms)
    fs = result.sample_rate
    if fs != 16000:
        raise ValueError(f'Expected 16000 Hz, got {fs}')
    if not result.speech_chunks or np.ptp(result.log_ste_db) < 1e-8:
        raise ValueError('No distinguishable speech region')

    index = max(range(len(result.speech_chunks)),
                key=lambda i: len(result.speech_chunks[i]))
    vowel = result.speech_chunks[index]
    start, end = result.speech_segments[index]
    n = len(vowel)
    left, right = n // 3, (2 * n) // 3
    stable = vowel[left:right]

    # 25 ms = 400 samples at 16 kHz; no overlapping frames.
    frame_length = round(fs * FRAME_MS / 1000)
    count = len(stable) // frame_length
    if count == 0:
        raise ValueError('Middle third is shorter than one FFT frame')
    frames = stable[:count * frame_length].reshape(count, frame_length)

    flags = []
    if len(result.speech_segments) != 1:
        flags.append('MULTIPLE_SPEECH_REGIONS')
    if not result.silence_segments:
        flags.append('NO_SILENCE')
    if start == 0 or not any(s >= end for s, _ in result.silence_segments):
        flags.append('CHECK_EDGE_SILENCE')

    return {
        'segmentation': result,
        'sample_rate': fs,
        'speech_bounds': (start, end),
        'stable_bounds': (start + left / fs, start + right / fs),
        'stable_audio': stable,
        'frames': frames,
        'flags': flags,
    }


def audit_dataset(dataset_root, output_path, min_silence_ms=MIN_SILENCE_MS,
                  min_speech_ms=MIN_SPEECH_MS):
    """Audit only original a/e/i/o/u WAV files, never generated WAVs."""
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    files = sorted(p for p in dataset_root.rglob('*')
                   if p.is_file() and p.suffix.lower() == '.wav'
                   and p.stem.lower() in VOWELS)
    if not files:
        raise ValueError('No original vowel WAV files found')
    rows = []
    for path in files:
        row = {'file': path.relative_to(dataset_root).as_posix(),
               'speaker': path.parent.name, 'vowel': path.stem.lower()}
        try:
            data = preprocess_vowel(path, min_silence_ms=min_silence_ms,
                                    min_speech_ms=min_speech_ms)
            seg = data['segmentation']
            start, end = data['speech_bounds']
            a, b = data['stable_bounds']
            row.update(sample_rate=data['sample_rate'],
                       threshold_db=round(seg.threshold_db, 3),
                       speech_segments=len(seg.speech_segments),
                       speech_start_s=round(start, 6), speech_end_s=round(end, 6),
                       stable_start_s=round(a, 6), stable_end_s=round(b, 6),
                       fft_frames=len(data['frames']),
                       status='CHECK' if data['flags'] else 'OK',
                       note='; '.join(data['flags']))
        except Exception as exc:
            row.update(status='ERROR', note=str(exc))
        rows.append(row)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['file', 'speaker', 'vowel', 'sample_rate', 'threshold_db',
              'speech_segments', 'speech_start_s', 'speech_end_s',
              'stable_start_s', 'stable_end_s', 'fft_frames', 'status', 'note']
    with output_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('Total WAV:', len(rows))
    print('Speakers:', len({p.parent for p in files}))
    for status in ('OK', 'CHECK', 'ERROR'):
        print(f'{status}:', sum(r['status'] == status for r in rows))
    for row in rows:
        if row['status'] != 'OK':
            print(row['status'], row['file'], row['note'])
    print('CSV:', output_path)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_root', type=Path)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'B1/results/preprocessing/train_audit.csv')
    parser.add_argument('--min-silence-ms', type=float, default=MIN_SILENCE_MS)
    parser.add_argument('--min-speech-ms', type=float, default=MIN_SPEECH_MS)
    args = parser.parse_args()
    audit_dataset(args.dataset_root, args.output, args.min_silence_ms,
                  args.min_speech_ms)
