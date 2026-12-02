"""Trích xuất MFCC dùng chung cho BT2, BT3, BT4."""

import librosa
import numpy as np


def extract_mfcc(
    signal,
    sample_rate,
    *,
    n_mfcc=13,
    frame_ms=25.0,
    hop_ms=10.0,
    n_fft=512,
    n_mels=40,
):
    """
    Input:
        signal: tín hiệu mono, mảng một chiều.

    Output:
        Ma trận (M, n_mfcc).
        M là số khung; mỗi hàng là vector MFCC của một khung.

    Hàm không cắt khoảng lặng và không lấy trung bình.
    """
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Tín hiệu phải là mảng mono không rỗng.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Tín hiệu chứa NaN hoặc giá trị vô hạn.")

    if sample_rate <= 0 or frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("Sample rate, frame và hop phải lớn hơn 0.")

    frame_length = round(sample_rate * frame_ms / 1000)
    hop_length = round(sample_rate * hop_ms / 1000)

    if frame_length < 1 or hop_length < 1:
        raise ValueError("Frame hoặc hop quá nhỏ.")

    if n_fft < frame_length:
        raise ValueError("n_fft phải lớn hơn hoặc bằng số mẫu mỗi khung.")

    if not 1 <= n_mfcc <= n_mels:
        raise ValueError("Cần 1 <= n_mfcc <= n_mels.")

    if len(signal) < frame_length:
        raise ValueError("Tín hiệu ngắn hơn một khung MFCC.")

    # Chia thành khung đầy đủ: shape = (frame_length, M).
    frames = librosa.util.frame(
        signal,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    # Nhân cửa sổ Hamming cho từng khung.
    windowed = frames * np.hamming(frame_length)[:, None]

    # FFT 512 điểm; với khung 400 mẫu, phần còn lại được thêm số 0.
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=0)
    power_spectrum = np.abs(spectrum) ** 2

    # Phổ công suất -> phổ Mel -> log -> MFCC.
    mel_spectrum = librosa.feature.melspectrogram(
        S=power_spectrum,
        sr=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=sample_rate / 2,
        htk=False,
        norm="slaney",
    )

    log_mel = librosa.power_to_db(
        mel_spectrum,
        ref=1.0,
        top_db=None,
    )

    coefficients = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=n_mfcc,
        dct_type=2,
        norm="ortho",
        lifter=0,
    )

    return coefficients.T.copy()