"""Silero VAD based trimming for isolated spoken words in B4.

The Silero 16 kHz sequence ONNX model is run directly through ONNX Runtime so
B4 does not need to import PyTorch. Only leading/trailing silence is removed;
all audio between the first and last detected speech frame is preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .silence_removal import read_wav_file


@dataclass
class B4WordSegment:
    sample_rate: int
    waveform: np.ndarray
    audio: np.ndarray
    start_sample: int
    end_sample: int
    speech_probabilities: np.ndarray
    speech_intervals: list[tuple[float, float]]

    @property
    def start_s(self):
        return self.start_sample / self.sample_rate

    @property
    def end_s(self):
        return self.end_sample / self.sample_rate

    @property
    def duration_s(self):
        return len(self.audio) / self.sample_rate


@lru_cache(maxsize=1)
def _silero_session():
    """Load the official Silero sequence ONNX model once per process."""
    if find_spec('onnxruntime') is None:
        raise ImportError(
            'B4 Silero VAD needs onnxruntime. Install it with '
            '".venv312\\Scripts\\python.exe -m pip install onnxruntime".'
        )
    import onnxruntime as ort

    from importlib.metadata import distribution
    model_path = Path(distribution('silero-vad').locate_file(
        'silero_vad/data/silero_vad_16k_sequence.onnx'))
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=options,
                                providers=['CPUExecutionProvider'])


def _speech_probabilities(audio: np.ndarray) -> np.ndarray:
    """Run Silero sequence inference, carrying its recurrent state."""
    session = _silero_session()
    x = np.ascontiguousarray(audio, dtype=np.float32)
    frame_size, context_size = 512, 64  # Silero model's 16 kHz input format.
    count = (x.size + frame_size - 1) // frame_size
    hidden = np.zeros((1, 1, 128), dtype=np.float32)
    cell = np.zeros((1, 1, 128), dtype=np.float32)
    probabilities = []
    previous = np.zeros(context_size, dtype=np.float32)
    for block_start in range(0, count, 512):
        block_count = min(512, count - block_start)
        sample_start = block_start * frame_size
        samples = x[sample_start:min(x.size, (block_start + block_count) * frame_size)]
        frames = np.zeros((block_count, frame_size), dtype=np.float32)
        frames.reshape(-1)[:samples.size] = samples
        contexts = np.empty((block_count, context_size), dtype=np.float32)
        contexts[0] = previous
        if block_count > 1:
            contexts[1:] = frames[:-1, -context_size:]
        previous = frames[-1, -context_size:].copy()
        values, hidden, cell = session.run(
            ['speech_probs', 'hn', 'cn'],
            {'input': np.concatenate((contexts, frames), axis=1),
             'h': hidden, 'c': cell})
        probabilities.append(values)
    return np.concatenate(probabilities).reshape(-1) if probabilities else np.zeros(0)


def _intervals_from_probabilities(probabilities, sample_rate, threshold,
                                  min_speech_ms, min_silence_ms):
    """Apply Silero-style hysteresis and merge short gaps between speech runs."""
    frame_samples = 512
    negative_threshold = threshold - 0.15
    active = False
    start = 0
    runs = []
    for i, probability in enumerate(probabilities):
        if not active and probability >= threshold:
            active, start = True, i
        elif active and probability < negative_threshold:
            runs.append((start, i + 1))
            active = False
    if active:
        runs.append((start, len(probabilities)))
    if not runs:
        return []

    max_gap = int(round(min_silence_ms * sample_rate / 1000 / frame_samples))
    merged = [list(runs[0])]
    for left, right in runs[1:]:
        if left - merged[-1][1] <= max_gap:
            merged[-1][1] = right
        else:
            merged.append([left, right])
    min_frames = int(np.ceil(min_speech_ms * sample_rate / 1000 / frame_samples))
    return [(a, b) for a, b in merged if b - a >= min_frames]


def trim_b4_word(waveform, sample_rate, *, threshold=0.20,
                 min_speech_ms=30.0, min_silence_ms=120.0,
                 pad_ms=40.0, region='all') -> B4WordSegment:
    """Trim only outer silence using Silero VAD speech probabilities."""
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite mono waveform')
    if sample_rate != 16000:
        raise ValueError(f'B4 Silero model expects 16000 Hz, got {sample_rate}')
    if not np.any(x):
        raise ValueError('Waveform contains only zeros')

    # Prevent recording gain from determining VAD sensitivity; normalize peak
    # while retaining the already DC-corrected signal from read_wav_file.
    peak = float(np.max(np.abs(x)))
    normalized = x / peak if peak > 0 else x
    probabilities = _speech_probabilities(normalized)
    runs = _intervals_from_probabilities(probabilities, sample_rate, threshold,
                                         min_speech_ms, min_silence_ms)
    if not runs:
        raise ValueError('Silero VAD did not find a speech interval')
    if region == 'primary':
        # Isolated-word files may also contain a distant breath or click.
        # Rank speech regions by integrated model confidence, not label data.
        runs = [max(runs, key=lambda ab: float(probabilities[ab[0]:ab[1]].sum()))]
    elif region != 'all':
        raise ValueError('region must be all or primary')
    frame_samples = 512
    intervals = [(a * frame_samples / sample_rate,
                  min(b * frame_samples, x.size) / sample_rate) for a, b in runs]
    pad = int(round(pad_ms * sample_rate / 1000))
    start = max(0, runs[0][0] * frame_samples - pad)
    end = min(x.size, runs[-1][1] * frame_samples + pad)
    if end <= start:
        raise ValueError('Silero VAD returned an empty speech interval')
    return B4WordSegment(int(sample_rate), x.copy(), x[start:end].copy(),
                         start, end, probabilities, intervals)


def process_b4_word(path, **kwargs) -> B4WordSegment:
    """Read a B4 WAV and trim its leading/trailing silence with Silero."""
    sample_rate, waveform = read_wav_file(Path(path))
    return trim_b4_word(waveform, sample_rate, **kwargs)
