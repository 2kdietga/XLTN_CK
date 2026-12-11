
"""
Shared utilities for speech recognition tasks B1-B4.
"""

# Audio loading and metadata
from .audio import (
    load_audio,
    get_audio_info,
)
from .mfcc import extract_mfcc

# Dataset loading and management
from .dataset import (
    scan_audio,
    load_labels,
    load_vowel_dataset,
    load_word_dataset,
)

# Speech / silence segmentation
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
    # Audio
    "load_audio",
    "get_audio_info",

    # Dataset
    "scan_audio",
    "load_labels",
    "load_vowel_dataset",
    "load_word_dataset",
    "extract_mfcc",

    # Segmentation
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
