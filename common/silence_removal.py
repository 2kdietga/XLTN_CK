# -*- coding: utf-8 -*-
"""Reusable Speech/Silence segmentation helpers for the XLTN project.

Default pipeline (compatible with the previous training1.py approach):
    WAV -> mono/DC removal/peak normalization -> 25 ms STE -> Log-STE
        -> threshold -> optional short-speech filtering
        -> fill short internal silence gaps -> speech segments

Threshold options:
    1. Pass threshold_db to use a fixed threshold (recommended after calibration).
    2. Leave threshold_db=None to estimate a threshold with Otsu's method.

This module does not train a LAB-based threshold. LAB parsing and threshold
calibration belong in the experiment/training script, while this module keeps
signal loading and segmentation reusable by every team member.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf

PathLike = Union[str, Path]
Segment = Tuple[float, float]


@dataclass
class SegmentationResult:
    """All intermediate and final results from one segmentation run."""

    sample_rate: int
    threshold_db: float
    frame_ms: float
    hop_ms: float
    min_silence_ms: float
    ste: np.ndarray
    log_ste_db: np.ndarray
    frame_start_samples: np.ndarray
    frame_length: int
    speech_mask: np.ndarray
    speech_segments: List[Segment]
    silence_segments: List[Segment]
    speech_chunks: List[np.ndarray]
    silence_chunks: List[np.ndarray]
    speech_audio: np.ndarray
    silence_audio: np.ndarray
    min_speech_ms: float = 0.0


def read_wav_file(
    file_path: PathLike,
    *,
    remove_dc: bool = True,
    normalize: bool = True,
) -> Tuple[int, np.ndarray]:
    """Read a WAV file and return ``(sample_rate, mono_signal)``.

    soundfile handles common PCM WAV formats, including 24-bit files.
    Stereo/multi-channel audio is converted to mono by averaging channels.
    """
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file WAV: {file_path}")

    signal, sample_rate = sf.read(str(file_path), dtype="float64", always_2d=False)

    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)
    elif signal.ndim != 1:
        raise ValueError(f"Định dạng tín hiệu không hỗ trợ: shape={signal.shape}")

    signal = np.asarray(signal, dtype=np.float64)
    if signal.size == 0:
        raise ValueError(f"File WAV rỗng: {file_path}")

    if remove_dc:
        signal = signal - np.mean(signal)

    if normalize:
        peak = float(np.max(np.abs(signal)))
        if peak > 0.0:
            signal = signal / peak

    return int(sample_rate), signal


def extract_ste(
    signal: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Calculate Short-Time Energy for each frame.

    By default, frames do not overlap, matching the previous implementation.
    Returns ``(ste, frame_start_samples, frame_length_samples)``.
    The final incomplete frame is ignored, as in the previous implementation.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal phải là mảng mono 1 chiều.")
    if signal.size == 0:
        raise ValueError("Tín hiệu rỗng.")
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("sample_rate và frame_ms phải lớn hơn 0.")

    if hop_ms is None:
        hop_ms = frame_ms
    if hop_ms <= 0:
        raise ValueError("hop_ms phải lớn hơn 0.")

    frame_length = int(round(sample_rate * frame_ms / 1000.0))
    hop_length = int(round(sample_rate * hop_ms / 1000.0))
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("Kích thước frame/hop không hợp lệ.")
    if signal.size < frame_length:
        raise ValueError("Tín hiệu ngắn hơn một frame.")

    frame_starts = np.arange(
        0, signal.size - frame_length + 1, hop_length, dtype=np.int64
    )
    ste = np.empty(frame_starts.size, dtype=np.float64)

    for index, start in enumerate(frame_starts):
        frame = signal[start : start + frame_length]
        ste[index] = np.mean(frame ** 2)

    return ste, frame_starts, frame_length


def compute_log_ste(ste: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Convert STE to dB: ``10 * log10(STE + epsilon)``."""
    ste = np.asarray(ste, dtype=np.float64)
    if np.any(ste < 0):
        raise ValueError("STE không được chứa giá trị âm.")
    return 10.0 * np.log10(ste + epsilon)


def estimate_threshold_otsu(log_ste_db: np.ndarray, bins: int = 256) -> float:
    """Estimate a Speech/Silence threshold from Log-STE using Otsu's method.

    This is an unsupervised fallback for datasets without LAB annotations.
    For a final experiment, inspect the plots and calibrate the threshold on
    training data rather than assuming Otsu is always optimal.
    """
    values = np.asarray(log_ste_db, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Không có Log-STE hợp lệ để ước lượng threshold.")

    low = float(np.min(values))
    high = float(np.max(values))
    if np.isclose(low, high):
        return low

    histogram, edges = np.histogram(values, bins=bins, range=(low, high))
    probabilities = histogram.astype(np.float64)
    probabilities /= np.sum(probabilities)
    centers = (edges[:-1] + edges[1:]) / 2.0

    weight_left = np.cumsum(probabilities)
    mean_left = np.cumsum(probabilities * centers)
    mean_total = mean_left[-1]
    weight_right = 1.0 - weight_left

    valid = (weight_left > 0.0) & (weight_right > 0.0)
    between_class_variance = np.zeros_like(centers)
    mean_left_valid = mean_left[valid] / weight_left[valid]
    mean_right_valid = (
        mean_total - mean_left[valid]
    ) / weight_right[valid]
    between_class_variance[valid] = (
        weight_left[valid]
        * weight_right[valid]
        * (mean_left_valid - mean_right_valid) ** 2
    )

    best_index = int(np.argmax(between_class_variance))
    return float(centers[best_index])


def classify_speech(log_ste_db: np.ndarray, threshold_db: float) -> np.ndarray:
    """Classify frames: Log-STE >= threshold means Speech."""
    return np.asarray(log_ste_db) >= float(threshold_db)


def fill_short_silence_gaps(
    speech_mask: np.ndarray,
    frame_step_ms: float,
    min_silence_ms: float = 200.0,
) -> np.ndarray:
    """Fill short Silence gaps only when surrounded by Speech on both sides.

    Leading and trailing silence are preserved. A gap is filled only when its
    duration is strictly shorter than ``min_silence_ms``.
    """
    mask = np.asarray(speech_mask, dtype=bool).copy()
    if mask.ndim != 1:
        raise ValueError("speech_mask phải là mảng 1 chiều.")
    if frame_step_ms <= 0 or min_silence_ms < 0:
        raise ValueError("frame_step_ms phải > 0 và min_silence_ms phải >= 0.")

    min_silence_frames = int(np.ceil(min_silence_ms / frame_step_ms))
    index = 0
    n_frames = len(mask)

    while index < n_frames:
        if mask[index]:
            index += 1
            continue

        start = index
        while index < n_frames and not mask[index]:
            index += 1
        end = index

        gap_length = end - start
        has_speech_left = start > 0 and mask[start - 1]
        has_speech_right = end < n_frames and mask[end]

        if (
            has_speech_left
            and has_speech_right
            and gap_length < min_silence_frames
        ):
            mask[start:end] = True

    return mask


# Backwards-compatible name used in the previous training1.py.
def remove_short_silences(
    speech_mask: np.ndarray,
    frame_ms: float,
    min_silence_ms: float = 200.0,
) -> np.ndarray:
    """Compatibility wrapper; fills short internal silence gaps."""
    return fill_short_silence_gaps(speech_mask, frame_ms, min_silence_ms)


def mask_to_segments(
    speech_mask: np.ndarray,
    frame_start: np.ndarray,
    frame_length: int,
    sample_rate: int,
    signal_length: int,
) -> List[Segment]:
    """Convert a frame-level Speech mask into ``[(start_s, end_s), ...]``.

    Frame windows marked Speech are mapped back to samples. Adjacent or
    overlapping windows are merged automatically.
    """
    speech_mask = np.asarray(speech_mask, dtype=bool)
    frame_start = np.asarray(frame_start, dtype=np.int64)

    if speech_mask.ndim != 1 or frame_start.ndim != 1:
        raise ValueError("speech_mask và frame_start phải là mảng 1 chiều.")
    if len(speech_mask) != len(frame_start):
        raise ValueError("speech_mask và frame_start phải có cùng độ dài.")
    if frame_length <= 0 or sample_rate <= 0 or signal_length < 0:
        raise ValueError("frame_length, sample_rate hoặc signal_length không hợp lệ.")

    sample_mask = np.zeros(signal_length, dtype=bool)
    for is_speech, start in zip(speech_mask, frame_start):
        if not is_speech:
            continue
        left = max(0, int(start))
        right = min(signal_length, int(start) + frame_length)
        if right > left:
            sample_mask[left:right] = True

    return _sample_mask_to_segments(sample_mask, sample_rate)


def _sample_mask_to_segments(mask: np.ndarray, sample_rate: int) -> List[Segment]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []

    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(float(start / sample_rate), float(end / sample_rate))
            for start, end in zip(starts, ends)]


def _extract_chunks(signal: np.ndarray, segments: Sequence[Segment], sample_rate: int) -> List[np.ndarray]:
    chunks: List[np.ndarray] = []
    for start_s, end_s in segments:
        start = max(0, int(round(start_s * sample_rate)))
        end = min(len(signal), int(round(end_s * sample_rate)))
        if end > start:
            chunks.append(np.asarray(signal[start:end], dtype=np.float64).copy())
    return chunks


def _concatenate_chunks(chunks: Sequence[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(chunks).astype(np.float64, copy=False)


def remove_short_speech_regions(
    speech_mask: np.ndarray,
    frame_step_ms: float = 25.0,
    min_speech_ms: float = 50.0,
    *,
    frame_ms: Optional[float] = None,
) -> np.ndarray:
    """Remove contiguous speech runs shorter than min_speech_ms.

    Set min_speech_ms=0 to disable. For overlapping frames, a run of
    k frames spans frame_ms + (k - 1) * frame_step_ms.
    """
    mask = np.asarray(speech_mask, dtype=bool).copy()
    if mask.ndim != 1:
        raise ValueError("speech_mask phải là mảng 1 chiều.")
    width = frame_step_ms if frame_ms is None else frame_ms
    if (not np.isfinite([frame_step_ms, min_speech_ms, width]).all()
            or frame_step_ms <= 0 or width <= 0 or min_speech_ms < 0):
        raise ValueError("Thông số thời lượng Speech không hợp lệ.")
    if min_speech_ms == 0:
        return mask

    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < len(mask) and mask[i]:
            i += 1
        duration_ms = width + (i - start - 1) * frame_step_ms
        if duration_ms < min_speech_ms:
            mask[start:i] = False
    return mask


def split_speech_silence(
    signal: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: Optional[float] = None,
    threshold_method: str = "otsu",
    frame_ms: float = 25.0,
    hop_ms: Optional[float] = None,
    min_silence_ms: float = 200.0,
    min_speech_ms: float = 0.0,
) -> SegmentationResult:
    """Split a mono signal into Speech and Silence using Log-STE.

    Args:
        signal: mono audio as a 1-D NumPy array.
        sample_rate: sampling rate in Hz (e.g. 16000).
        threshold_db: fixed Log-STE threshold. If None, estimate automatically.
        threshold_method: currently supports ``"otsu"`` when threshold is None.
        frame_ms: frame duration; default 25 ms.
        hop_ms: frame step. None means no overlap (hop = frame duration).
        min_silence_ms: fill internal silence gaps shorter than this duration.
        min_speech_ms: remove speech runs shorter than this duration before
            filling gaps. Default 0 disables this optional filter.

    Returns:
        SegmentationResult containing speech/silence intervals, chunks, and
        concatenated Speech-only and Silence-only signals.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal phải là mono 1 chiều. Hãy dùng read_wav_file trước.")
    if signal.size == 0:
        raise ValueError("Tín hiệu rỗng.")

    effective_hop_ms = frame_ms if hop_ms is None else hop_ms
    ste, frame_starts, frame_length = extract_ste(
        signal, sample_rate, frame_ms=frame_ms, hop_ms=effective_hop_ms
    )
    log_ste = compute_log_ste(ste)

    if threshold_db is None:
        if threshold_method.lower() != "otsu":
            raise ValueError("threshold_method hiện chỉ hỗ trợ 'otsu'.")
        threshold_db = estimate_threshold_otsu(log_ste)
    threshold_db = float(threshold_db)

    speech_mask = classify_speech(log_ste, threshold_db)

    # Remove isolated short speech candidates before filling silence gaps.
    # Use the actual rounded frame and hop durations in milliseconds.
    speech_mask = remove_short_speech_regions(
        speech_mask,
        frame_step_ms=round(sample_rate * effective_hop_ms / 1000.0) * 1000.0 / sample_rate,
        min_speech_ms=min_speech_ms,
        frame_ms=frame_length * 1000.0 / sample_rate,
    )
    speech_mask = fill_short_silence_gaps(
        speech_mask,
        frame_step_ms=effective_hop_ms,
        min_silence_ms=min_silence_ms,
    )

    speech_segments = mask_to_segments(
        speech_mask,
        frame_starts,
        frame_length,
        sample_rate,
        len(signal),
    )

    # Build a sample-level mask so Speech and Silence chunks cover the input
    # without overlap or missing samples.
    sample_speech_mask = np.zeros(len(signal), dtype=bool)
    for start_s, end_s in speech_segments:
        start = max(0, int(round(start_s * sample_rate)))
        end = min(len(signal), int(round(end_s * sample_rate)))
        sample_speech_mask[start:end] = True

    silence_segments = _sample_mask_to_segments(~sample_speech_mask, sample_rate)
    speech_chunks = _extract_chunks(signal, speech_segments, sample_rate)
    silence_chunks = _extract_chunks(signal, silence_segments, sample_rate)

    return SegmentationResult(
        sample_rate=int(sample_rate),
        threshold_db=threshold_db,
        frame_ms=float(frame_ms),
        hop_ms=float(effective_hop_ms),
        min_silence_ms=float(min_silence_ms),
        ste=ste,
        log_ste_db=log_ste,
        frame_start_samples=frame_starts,
        frame_length=frame_length,
        speech_mask=speech_mask,
        speech_segments=speech_segments,
        silence_segments=silence_segments,
        speech_chunks=speech_chunks,
        silence_chunks=silence_chunks,
        speech_audio=_concatenate_chunks(speech_chunks),
        silence_audio=_concatenate_chunks(silence_chunks),
        min_speech_ms=float(min_speech_ms),
    )


def process_wav(
    file_path: PathLike,
    **segmentation_kwargs,
) -> SegmentationResult:
    """Convenience function: read a WAV file and split Speech/Silence."""
    sample_rate, signal = read_wav_file(file_path)
    return split_speech_silence(signal, sample_rate, **segmentation_kwargs)


def save_audio(file_path: PathLike, signal: np.ndarray, sample_rate: int) -> None:
    """Save a mono signal to WAV."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("Chỉ lưu tín hiệu mono 1 chiều.")
    if signal.size == 0:
        raise ValueError("Không thể lưu tín hiệu rỗng.")
    sf.write(str(file_path), signal, int(sample_rate))


__all__ = [
    "SegmentationResult",
    "read_wav_file",
    "extract_ste",
    "compute_log_ste",
    "estimate_threshold_otsu",
    "classify_speech",
    "fill_short_silence_gaps",
    "remove_short_silences",
    "remove_short_speech_regions",
    "mask_to_segments",
    "split_speech_silence",
    "process_wav",
    "save_audio",
]
