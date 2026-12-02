# Public functions for the shared common package.
from .silence_removal import (
    SegmentationResult,
    read_wav_file,
    extract_ste,
    compute_log_ste,
    estimate_threshold_otsu,
    classify_speech,
    fill_short_silence_gaps,
    remove_short_silences,
    remove_short_speech_regions,
    mask_to_segments,
    split_speech_silence,
    process_wav,
    save_audio,
)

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
