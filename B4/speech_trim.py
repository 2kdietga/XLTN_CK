# -*- coding: utf-8 -*-
"""Cắt vùng phát âm từ đơn bằng ngưỡng kép thích nghi (V3, BT4).

Phụ thuộc: numpy, soundfile. Không dùng thư viện VAD/mô hình học sẵn.
Không phụ thuộc biến notebook hay module silence_removal.py.

Cách dùng (đặt file này trong common/):
    from common.speech_trim import process_wav
    result = process_wav('data/data_4/train/G/G36.wav')
    speech = result['audio']
    sr = result['sample_rate']
    print(result['start_s'], result['end_s'])

Hoặc khi common đã có trong sys.path:
    from speech_trim import read_wav_file, detect_speech_v3
    sr, signal = read_wav_file('example.wav')
    result = detect_speech_v3(signal, sr)

process_wav khử DC, chuẩn hóa peak trước khi dò biên, giống notebook đã thử.
detect_speech_v3 không tự khử DC/chuẩn hóa; đầu vào nên đi qua read_wav_file.
Các thời điểm/biên đều quy về file đầu vào. Chỉ cắt hai đầu, không nối mẫu
âm thanh từ các đoạn rời; giữ nguyên khoảng nghỉ bên trong vùng được chọn.
Không tự ghi đè file. ValueError nghĩa là cần kiểm tra riêng, không âm thầm
thay bằng file gốc. Kết quả là vùng ước lượng, không bảo đảm biên chuẩn tay.
"""
from pathlib import Path
import numpy as np
import soundfile as sf

__all__ = ['read_wav_file', 'detect_speech_v3', 'process_wav']


def read_wav_file(file_path, *, remove_dc=True, normalize=True):
    """Trả về (sample_rate, mono_signal float64). Không đổi sample rate."""
    signal, sr = sf.read(str(Path(file_path)), dtype='float64', always_2d=False)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise ValueError('Tín hiệu phải mono không rỗng và hữu hạn.')
    if remove_dc:
        signal = signal - signal.mean()
    if normalize:
        peak = np.max(np.abs(signal))
        if peak > 0:
            signal = signal / peak
    return int(sr), signal


def _runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def detect_speech_v3(
    signal, sr, *, frame_ms=25.0, hop_ms=10.0,
    min_core_ms=40.0, join_core_ms=180.0,
    stop_silence_ms=60.0, pad_ms=25.0,
    high_drop_db=15.0, low_drop_db=30.0,
    neighborhood_ms=300.0, guard_ms=30.0,
    local_margin_db=6.0,
):
    """Dò vùng tiếng nói bằng cấu hình V3 đã kiểm tra trong notebook.

    Bước làm:
      1. Log-STE, median 3 khung, nền = median của 30% khung thấp nhất.
      2. Tìm lõi vượt ngưỡng cao ít nhất min_core_ms.
      3. Chọn lõi bằng tổng STE vượt nền / sqrt(số khung).
      4. Nối lõi kề cách <= join_core_ms, điểm >= 10% lõi chính.
      5. Dò biên với ngưỡng nền địa phương riêng cho hai phía.
      6. Dừng khi dưới ngưỡng liên tục stop_silence_ms, thêm pad_ms.

    Không dùng nhãn/người nói để dò biên. Không huấn luyện trên cả dataset.
    Trả dict: audio, sample_rate, start/end (chỉ số mẫu, end exclusive),
    start_s/end_s, frame_time, energy_db, noise_db, high_db, low_db,
    left/right_threshold_db, left/right_noise_db, cores, selected_cores,
    frame_starts, frame_length. NaN local noise: không đủ khung đo nền.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise ValueError('Tín hiệu phải mono không rỗng và hữu hạn.')
    if not np.any(signal):
        raise ValueError('Tín hiệu toàn số 0.')
    values = [sr, frame_ms, hop_ms, min_core_ms, join_core_ms,
              stop_silence_ms, pad_ms, high_drop_db, low_drop_db,
              neighborhood_ms, guard_ms, local_margin_db]
    if not np.isfinite(values).all():
        raise ValueError('Tham số phải hữu hạn.')
    if sr <= 0 or int(sr) != sr or frame_ms <= 0 or hop_ms <= 0:
        raise ValueError('Sample rate phải nguyên dương; frame/hop phải dương.')
    if hop_ms > frame_ms:
        raise ValueError('hop_ms phải <= frame_ms.')
    if min(min_core_ms, stop_silence_ms, neighborhood_ms) <= 0:
        raise ValueError('Thời lượng lõi, dừng, cửa sổ nền phải dương.')
    if min(join_core_ms, pad_ms, guard_ms, local_margin_db) < 0:
        raise ValueError('Tham số thời lượng/biên nền không được âm.')
    if not 0 < high_drop_db < low_drop_db:
        raise ValueError('Cần 0 < high_drop_db < low_drop_db.')
    if guard_ms >= neighborhood_ms:
        raise ValueError('guard_ms phải nhỏ hơn neighborhood_ms.')

    sr = int(sr)
    frame_length = round(sr * frame_ms / 1000)
    hop_samples = round(sr * hop_ms / 1000)
    if frame_length < 1 or hop_samples < 1:
        raise ValueError('Frame/hop nhỏ hơn một mẫu.')
    if len(signal) < frame_length:
        raise ValueError('Tín hiệu ngắn hơn một khung.')
    starts = np.arange(0, len(signal) - frame_length + 1, hop_samples, dtype=np.int64)
    ste = np.array([np.mean(signal[s:s + frame_length] ** 2) for s in starts])
    raw_db = 10 * np.log10(ste + 1e-12)
    padded = np.pad(raw_db, (1, 1), mode='edge')
    energy = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    noise_db = float(np.median(energy[energy <= np.percentile(energy, 30)]))
    peak_db = float(energy.max())
    if peak_db - noise_db < 10:
        raise ValueError('Chênh lệch năng lượng với nền quá nhỏ, cần xem riêng.')
    high_db = max(noise_db + 10, peak_db - high_drop_db)
    low_db = max(noise_db + 6, peak_db - low_drop_db)
    noise_power = 10 ** (noise_db / 10)

    cores = []
    for a, b in _runs(energy >= high_db):
        duration_ms = (starts[b - 1] + frame_length - starts[a]) / sr * 1000
        if duration_ms >= min_core_ms:
            excess = np.maximum(ste[a:b] - noise_power, 0)
            cores.append({'a': int(a), 'b': int(b),
                          'score': float(excess.sum() / np.sqrt(b - a))})
    if not cores:
        raise ValueError('Không tìm được lõi tiếng nói đủ dài.')
    main = max(range(len(cores)), key=lambda i: cores[i]['score'])
    selected = {main}
    first = last = main
    min_neighbor_score = 0.10 * cores[main]['score']

    def gap_ms(left, right):
        left_end = starts[left['b'] - 1] + frame_length
        return max(0, starts[right['a']] - left_end) / sr * 1000

    while first > 0:
        neighbor = first - 1
        if (gap_ms(cores[neighbor], cores[first]) <= join_core_ms
                and cores[neighbor]['score'] >= min_neighbor_score):
            selected.add(neighbor)
            first = neighbor
        else:
            break
    while last < len(cores) - 1:
        neighbor = last + 1
        if (gap_ms(cores[last], cores[neighbor]) <= join_core_ms
                and cores[neighbor]['score'] >= min_neighbor_score):
            selected.add(neighbor)
            last = neighbor
        else:
            break
    a, b = cores[first]['a'], cores[last]['b']
    actual_hop_ms = hop_samples / sr * 1000
    neighborhood = max(1, round(neighborhood_ms / actual_hop_ms))
    guard = max(1, round(guard_ms / actual_hop_ms))
    left_values = energy[max(0, a - neighborhood):max(0, a - guard)]
    right_values = energy[min(len(energy), b + guard):min(len(energy), b + neighborhood)]

    def side_threshold(values):
        values = values[values < high_db]
        if values.size < 5:
            return low_db, np.nan
        local_noise = float(np.percentile(values, 60))
        threshold = max(low_db, min(local_noise + local_margin_db, high_db - 3))
        return threshold, local_noise

    left_threshold, left_noise = side_threshold(left_values)
    right_threshold, right_noise = side_threshold(right_values)
    stop_frames = max(1, int(np.ceil(stop_silence_ms / actual_hop_ms)))
    left_frame, quiet = a, 0
    for i in range(a - 1, -1, -1):
        if energy[i] >= left_threshold:
            left_frame, quiet = i, 0
        else:
            quiet += 1
            if quiet >= stop_frames:
                break
    right_frame, quiet = b - 1, 0
    for i in range(b, len(energy)):
        if energy[i] >= right_threshold:
            right_frame, quiet = i, 0
        else:
            quiet += 1
            if quiet >= stop_frames:
                break
    pad = round(sr * pad_ms / 1000)
    start = max(0, int(starts[left_frame]) - pad)
    end = min(len(signal), int(starts[right_frame]) + frame_length + pad)
    return {
        'audio': signal[start:end].copy(), 'sample_rate': sr,
        'start': start, 'end': end, 'start_s': start / sr, 'end_s': end / sr,
        'frame_time': (starts + frame_length / 2) / sr,
        'energy_db': energy, 'noise_db': noise_db,
        'high_db': high_db, 'low_db': low_db,
        'left_threshold_db': left_threshold, 'right_threshold_db': right_threshold,
        'left_noise_db': left_noise, 'right_noise_db': right_noise,
        'cores': cores, 'selected_cores': selected,
        'frame_starts': starts, 'frame_length': frame_length,
    }


def process_wav(file_path, **kwargs):
    """Đọc/khử DC/chuẩn hóa và cắt V3. kwargs truyền vào detect_speech_v3."""
    sr, signal = read_wav_file(file_path)
    return detect_speech_v3(signal, sr, **kwargs)
