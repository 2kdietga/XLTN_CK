
import csv
import re
from pathlib import Path
import pandas as pd
VOWELS = {"a", "e", "i", "o", "u"}


def scan_audio(root):
    """
    Quét đệ quy tất cả file WAV trong thư mục.

    Returns:
        list[Path]: Danh sách đường dẫn WAV.
    """
    root = Path(root)

    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {root}")

    return sorted(
        (p for p in root.rglob("*")
         if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: str(p).lower()
    )


def load_labels(csv_path):
    """
    Đọc CSV có hai cột: id, labels.

    Giữ nguyên ID dạng chuỗi, ví dụ '01', '02'.
    """
    csv_path = Path(csv_path)

    labels = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if not {"id", "labels"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV phải có cột 'id' và 'labels'")

        for row in reader:
            label_id = row["id"].strip()
            label = row["labels"].strip()

            if not label_id or not label:
                raise ValueError(f"Nhãn không hợp lệ: {row}")

            if label_id in labels:
                raise ValueError(f"ID trùng: {label_id}")

            labels[label_id] = label

    return labels


def load_vowel_dataset(root):
    """
    Dataset B1-B3:
        <speaker>/a.wav
        <speaker>/e.wav
        ...

    Returns:
        list[dict]
    """
    records = []

    for path in scan_audio(root):
        label = path.stem.lower()

        if label not in VOWELS:
            continue

        records.append({
            "path": path,
            "speaker": path.parent.name,
            "label_id": label,
            "label": label,
        })

    return pd.DataFrame(records)


def load_word_dataset(root, csv_path):
    """
    Dataset B4:
        A/A01.wav
        A/A02.wav
        ...
        T/T52.wav

    CSV:
        id,labels
        01,Chủ
        02,Về
        ...

    Returns:
        list[dict]
    """
    labels = load_labels(csv_path)
    records = []

    for path in scan_audio(root):
        speaker = path.parent.name

        # Ví dụ A01.wav -> A, 01
        match = re.fullmatch(
            r"([A-Za-z])(\d{2})",
            path.stem
        )

        if match is None:
            raise ValueError(f"Tên file B4 không hợp lệ: {path}")

        file_speaker, label_id = match.groups()

        if file_speaker.upper() != speaker.upper():
            raise ValueError(
                f"Speaker không khớp: {path}"
            )

        if label_id not in labels:
            raise ValueError(
                f"Không tìm thấy nhãn {label_id}: {path}"
            )

        records.append({
            "path": path,
            "speaker": speaker,
            "label_id": label_id,
            "label": labels[label_id],
        })

    return records
