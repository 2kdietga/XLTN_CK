"""Đường dẫn và cấu hình thí nghiệm BT2."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "data_123"

# Dữ liệu trong ZIP có hai cấp thư mục cùng tên.
TRAIN_DIR = (
    DATA_DIR
    / "NguyenAmHuanLuyen-16k"
    / "NguyenAmHuanLuyen-16k"
)

TEST_DIR = (
    DATA_DIR
    / "NguyenAmKiemThu-16k"
    / "NguyenAmKiemThu-16k"
)

OUTPUT_DIR = ROOT_DIR / "B2" / "outputs"

VOWELS = ("a", "e", "i", "o", "u")

EXPECTED_TRAIN_SPEAKERS = 28
EXPECTED_TEST_SPEAKERS = 14

SAMPLE_RATE = 16000

MFCC_PARAMS = {
    "n_mfcc": 13,
    "frame_ms": 25.0,
    "hop_ms": 10.0,
    "n_fft": 512,
    "n_mels": 40,
}

# Dùng nguyên cấu hình mặc định của module thành viên đã làm.
SEGMENTATION_PARAMS = {
    "threshold_db": None,
    "frame_ms": 25.0,
    "min_silence_ms": 200.0,
}

K_VALUES = (2, 3, 4, 5)
RANDOM_STATE = 42