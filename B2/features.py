"""Đọc dữ liệu và chuẩn bị đặc trưng cho BT2."""

import warnings

import numpy as np

from Common.mfcc import extract_mfcc
from Common.silence_removal import process_wav

from .config import (
    MFCC_PARAMS,
    SAMPLE_RATE,
    SEGMENTATION_PARAMS,
    VOWELS,
)


def load_dataset(folder, expected_speakers):
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder}")

    paths = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )

    if not paths:
        raise ValueError(f"Không có file WAV trong: {folder}")

    # Kiểm tra mỗi người có đủ 5 nguyên âm, không trùng nhãn.
    speakers = {}

    for path in paths:
        label = path.stem.lower()

        if label not in VOWELS:
            raise ValueError(f"Tên file không phải nhãn nguyên âm: {path}")

        speaker = path.parent.name
        labels = speakers.setdefault(speaker, [])

        if label in labels:
            raise ValueError(f"Trùng nguyên âm {label} của người {speaker}")

        labels.append(label)

    if len(speakers) != expected_speakers:
        raise ValueError(
            f"{folder}: có {len(speakers)} người, "
            f"cấu hình yêu cầu {expected_speakers}."
        )

    for speaker, labels in speakers.items():
        if set(labels) != set(VOWELS):
            raise ValueError(f"Người {speaker} thiếu nguyên âm: {labels}")

    records = []

    for index, path in enumerate(paths, start=1):
        print(f"[{index}/{len(paths)}] {path.parent.name}/{path.name}")

        result = process_wav(path, **SEGMENTATION_PARAMS)

        if result.sample_rate != SAMPLE_RATE:
            raise ValueError(f"{path}: cần âm thanh {SAMPLE_RATE} Hz.")

        if not result.speech_chunks:
            raise ValueError(f"{path}: không phát hiện vùng tiếng nói.")

        # Mỗi file chứa một nguyên âm.
        # Nếu phát hiện nhiều vùng, dùng vùng liên tục dài nhất.
        if len(result.speech_chunks) > 1:
            warnings.warn(
                f"{path.parent.name}/{path.name}: phát hiện "
                f"{len(result.speech_chunks)} vùng; chọn vùng dài nhất."
            )

        region_index = max(
            range(len(result.speech_chunks)),
            key=lambda i: len(result.speech_chunks[i]),
        )

        vowel_audio = result.speech_chunks[region_index]
        region_start, region_end = result.speech_segments[region_index]

        # Chia vùng nguyên âm thành 3 phần và lấy phần giữa.
        left = len(vowel_audio) // 3
        right = 2 * len(vowel_audio) // 3
        stable_audio = vowel_audio[left:right]

        try:
            frames = extract_mfcc(
                stable_audio,
                result.sample_rate,
                **MFCC_PARAMS,
            )
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

        if not np.all(np.isfinite(frames)):
            raise ValueError(f"{path}: MFCC chứa giá trị không hợp lệ.")

        records.append({
            "file": path.relative_to(folder).as_posix(),
            "speaker": path.parent.name,
            "label": path.stem.lower(),
            "frames": frames,
            "mean": frames.mean(axis=0),
            "speech_start_s": region_start,
            "speech_end_s": region_end,
            "stable_start_s": region_start + left / result.sample_rate,
            "stable_end_s": region_start + right / result.sample_rate,
            "threshold_db": result.threshold_db,
            "n_speech_regions": len(result.speech_chunks),
            "n_frames": len(frames),
        })

    return records