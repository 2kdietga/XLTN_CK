
"""
Module đọc và kiểm tra dữ liệu âm thanh dùng chung cho B1-B4.
"""

from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path,
    expected_sr: int | None = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Đọc file WAV và kiểm tra định dạng.

    Parameters
    ----------
    path : str | Path
        Đường dẫn file âm thanh.

    expected_sr : int | None, default=16000
        Sample rate mong đợi.
        None: chấp nhận mọi sample rate.

    mono : bool, default=True
        True: yêu cầu âm thanh mono.
        False: cho phép âm thanh nhiều kênh.

    Returns
    -------
    waveform : np.ndarray
        Tín hiệu âm thanh dạng float32.
        Mono: shape (n_samples,)
        Multi-channel: shape (n_samples, n_channels)

    sr : int
        Sample rate thực tế của file.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file âm thanh: {path}"
        )

    if path.suffix.lower() != ".wav":
        raise ValueError(
            f"Chỉ hỗ trợ file WAV: {path}"
        )

    waveform, sr = sf.read(
        path,
        dtype="float32",
        always_2d=True
    )

    if expected_sr is not None and sr != expected_sr:
        raise ValueError(
            f"{path.name}: sample rate = {sr} Hz, "
            f"mong đợi {expected_sr} Hz"
        )

    channels = waveform.shape[1]

    if mono and channels != 1:
        raise ValueError(
            f"{path.name}: có {channels} kênh, yêu cầu mono"
        )

    if waveform.size == 0:
        raise ValueError(
            f"File âm thanh rỗng: {path}"
        )

    if not np.all(np.isfinite(waveform)):
        raise ValueError(
            f"Tín hiệu chứa NaN hoặc Inf: {path}"
        )

    if channels == 1:
        waveform = waveform[:, 0]

    return waveform, sr


def get_audio_info(
    path: str | Path,
    expected_sr: int | None = 16000,
) -> dict:
    """
    Đọc metadata mà không tải toàn bộ waveform.

    Parameters
    ----------
    path : str | Path
        Đường dẫn file WAV.

    expected_sr : int | None, default=16000
        Sample rate mong đợi.
        None: bỏ qua kiểm tra sample rate.

    Returns
    -------
    dict
        Thông tin định dạng và thời lượng âm thanh.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file âm thanh: {path}"
        )

    if path.suffix.lower() != ".wav":
        raise ValueError(
            f"Chỉ hỗ trợ file WAV: {path}"
        )

    info = sf.info(path)

    if expected_sr is not None and info.samplerate != expected_sr:
        raise ValueError(
            f"{path.name}: sample rate = {info.samplerate} Hz, "
            f"mong đợi {expected_sr} Hz"
        )

    return {
        "path": str(path),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration": info.duration,
        "format": info.format,
        "subtype": info.subtype,
    }
