"""Vẽ hình khảo sát tập train và minh họa quy trình BT2."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from Common.mfcc import extract_mfcc
from Common.silence_removal import process_wav, read_wav_file

from .config import (
    TRAIN_DIR,
    OUTPUT_DIR,
    EXPECTED_TRAIN_SPEAKERS,
    SEGMENTATION_PARAMS,
    MFCC_PARAMS,
    VOWELS,
)
from .features import load_dataset


FIGURE_DIR = OUTPUT_DIR / "slide_figures"

COLORS = {
    "a": "#E45756",
    "e": "#F2A541",
    "i": "#54A24B",
    "o": "#4C78A8",
    "u": "#B279A2",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_figure(fig, filename):
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {path}")


def plot_file_pipeline(relative_path):
    """Vẽ tín hiệu, Log-STE và MFCC của một file train."""
    path = TRAIN_DIR / relative_path

    # Hai hàm đều đọc với tiền xử lý mặc định giống nhau.
    sample_rate, signal = read_wav_file(path)
    result = process_wav(path, **SEGMENTATION_PARAMS)

    region_index = max(
        range(len(result.speech_chunks)),
        key=lambda i: len(result.speech_chunks[i]),
    )

    vowel_audio = result.speech_chunks[region_index]
    speech_start, speech_end = result.speech_segments[region_index]

    left = len(vowel_audio) // 3
    right = 2 * len(vowel_audio) // 3

    stable_start = speech_start + left / sample_rate
    stable_end = speech_start + right / sample_rate
    stable_audio = vowel_audio[left:right]

    mfcc = extract_mfcc(
        stable_audio,
        sample_rate,
        **MFCC_PARAMS,
    )

    # Hình 1: tín hiệu và năng lượng dùng để phân đoạn.
    fig, axes = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True
    )

    audio_times = np.arange(len(signal)) / sample_rate

    axes[0].plot(
        audio_times,
        signal,
        color="#52606D",
        linewidth=0.6,
        rasterized=True,
    )

    # Hiển thị tất cả vùng phát hiện để nhìn rõ trường hợp nhiều vùng.
    for start, end in result.speech_segments:
        axes[0].axvspan(
            start, end,
            color="#54A24B",
            alpha=0.18,
        )

    # Viền đứt thể hiện vùng được chọn.
    axes[0].axvline(
        speech_start, color="#27823B", linestyle="--"
    )
    axes[0].axvline(
        speech_end, color="#27823B", linestyle="--"
    )

    axes[0].axvspan(
        stable_start,
        stable_end,
        color="#F2A541",
        alpha=0.65,
    )

    axes[0].set_ylabel("Biên độ")
    axes[0].set_title(
        f"Tín hiệu và vùng được chọn — {relative_path}"
    )

    axes[0].legend(handles=[
        Patch(
            facecolor="#54A24B",
            alpha=0.3,
            label="Vùng tiếng nói phát hiện",
        ),
        Patch(
            facecolor="#F2A541",
            alpha=0.65,
            label="1/3 giữa của vùng dài nhất",
        ),
    ], loc="upper right")

    frame_times = (
        result.frame_start_samples / sample_rate
    )

    axes[1].plot(
        frame_times,
        result.log_ste_db,
        color="#4C78A8",
        linewidth=1.5,
        label="Log-STE",
    )

    axes[1].axhline(
        result.threshold_db,
        color="#E45756",
        linestyle="--",
        label=f"Ngưỡng Otsu: {result.threshold_db:.2f} dB",
    )

    axes[1].axvspan(
        stable_start,
        stable_end,
        color="#F2A541",
        alpha=0.25,
    )

    axes[1].set(
        xlabel="Thời gian (giây)",
        ylabel="Năng lượng (dB)",
    )
    axes[1].legend(loc="best")

    for ax in axes:
        ax.grid(alpha=0.2)

    fig.tight_layout()

    name = Path(relative_path).with_suffix("").as_posix()
    name = name.replace("/", "_")

    save_figure(fig, f"pipeline_{name}.png")

    # Hình 2: MFCC thực tế của vùng ổn định.
    fig, ax = plt.subplots(figsize=(11, 5))

    image = ax.imshow(
        mfcc.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
    )

    ax.set(
        title=(
            f"MFCC vùng ổn định — {relative_path}\n"
            f"{len(mfcc)} khung × {mfcc.shape[1]} hệ số"
        ),
        xlabel="Chỉ số khung trong vùng ổn định",
        ylabel="Hệ số MFCC",
    )

    ax.set_yticks(range(mfcc.shape[1]))
    ax.set_yticklabels([
        f"C{i}" for i in range(mfcc.shape[1])
    ])

    fig.colorbar(image, ax=ax, label="Giá trị hệ số")
    fig.tight_layout()

    save_figure(fig, f"mfcc_{name}.png")

def plot_pca_before_after(records):
    """So sánh PCA của MFCC gốc và MFCC chuẩn hóa trên train.

    Chỉ dùng khảo sát và làm slide.
    Mỗi chấm là vector trung bình của một file.
    """
    # Thống kê từ các khung của toàn bộ train.
    all_frames = np.concatenate([
        record["frames"] for record in records
    ], axis=0)

    feature_mean = all_frames.mean(axis=0)
    feature_std = all_frames.std(axis=0)
    feature_std = np.where(feature_std < 1e-8, 1.0, feature_std)

    # Vector đại diện mỗi file trước chuẩn hóa.
    raw_vectors = np.stack([
        record["mean"] for record in records
    ])

    # Chuẩn hóa từng khung rồi lấy trung bình mỗi file,
    # giống thứ tự xử lý trong thí nghiệm validation.
    standardized_vectors = np.stack([
        (
            (record["frames"] - feature_mean) / feature_std
        ).mean(axis=0)
        for record in records
    ])

    labels = np.array([
        record["label"] for record in records
    ])

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    datasets = [
        ("Trước chuẩn hóa", raw_vectors),
        ("Sau chuẩn hóa", standardized_vectors),
    ]

    for ax, (title, vectors) in zip(axes, datasets):
        # PCA riêng cho từng phương án.
        pca = PCA(n_components=2)
        points = pca.fit_transform(vectors)
        variance = pca.explained_variance_ratio_ * 100

        for vowel in VOWELS:
            subset = points[labels == vowel]

            ax.scatter(
                subset[:, 0],
                subset[:, 1],
                color=COLORS[vowel],
                label=f"/{vowel}/",
                s=42,
                alpha=0.75,
                edgecolors="white",
                linewidths=0.4,
            )

            center = subset.mean(axis=0)

            ax.scatter(
                center[0],
                center[1],
                color=COLORS[vowel],
                marker="X",
                s=180,
                edgecolors="black",
                linewidths=1,
                zorder=5,
            )

        ax.set(
            title=title,
            xlabel=f"PC1 ({variance[0]:.1f}% phương sai)",
            ylabel=f"PC2 ({variance[1]:.1f}% phương sai)",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=10)

    fig.suptitle(
        "MFCC của 140 file train trước và sau chuẩn hóa",
        fontsize=17,
    )

    fig.text(
        0.5, 0.02,
        "Chấm: một file. Dấu X: mẫu trung bình của nguyên âm.\n"
        "PCA tính riêng: hai hình không cùng hệ tọa độ. "
        "Không so trực tiếp khoảng cách giữa hai hình.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    save_figure(fig, "train_pca_before_after.png")

    # Hình bổ sung: xác nhận tác động của chuẩn hóa lên thang đo.
    standardized_frames = (
        all_frames - feature_mean
    ) / feature_std

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, values, title, color in [
        (
            axes[0],
            all_frames.std(axis=0),
            "Trước chuẩn hóa",
            "#4C78A8",
        ),
        (
            axes[1],
            standardized_frames.std(axis=0),
            "Sau chuẩn hóa",
            "#F2A541",
        ),
    ]:
        ax.bar(range(len(values)), values, color=color)
        ax.set_xticks(
            range(len(values)),
            labels=[f"C{i}" for i in range(len(values))],
        )
        ax.set(
            title=title,
            xlabel="Hệ số MFCC",
            ylabel="Độ lệch chuẩn trên các khung",
        )
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Thang biến thiên của các hệ số trước và sau chuẩn hóa",
        fontsize=16,
    )

    fig.text(
        0.5, 0.01,
        "Thống kê trên toàn bộ khung train; hai biểu đồ dùng thang trục dọc riêng.\n"
        "Độ lệch chuẩn bằng 1 sau chuẩn hóa là tính chất của phép biến đổi, "
        "không phải bằng chứng tăng accuracy.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.13, 1, 0.92))
    save_figure(fig, "train_std_before_after.png")

def plot_durations(records):
    """So sánh độ dài vùng ổn định của 5 nguyên âm."""
    groups = [
        [
            record["stable_end_s"] - record["stable_start_s"]
            for record in records
            if record["label"] == vowel
        ]
        for vowel in VOWELS
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    boxes = ax.boxplot(
        groups,
        positions=np.arange(1, 6),
        patch_artist=True,
        widths=0.5,
        showfliers=False,
    )

    # Jitter cố định chỉ để tránh các điểm vẽ đè lên nhau.
    rng = np.random.default_rng(42)

    for index, vowel in enumerate(VOWELS):
        color = COLORS[vowel]
        boxes["boxes"][index].set_facecolor(color)
        boxes["boxes"][index].set_alpha(0.25)

        values = groups[index]
        x = index + 1 + rng.uniform(
            -0.12, 0.12, size=len(values)
        )

        ax.scatter(
            x, values,
            color=color,
            s=30,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xticks(
        np.arange(1, 6),
        labels=[f"/{v}/" for v in VOWELS],
    )
    ax.set(
        title="Độ dài vùng ổn định trên tập train",
        xlabel="Nguyên âm",
        ylabel="Độ dài (giây)",
    )
    ax.grid(axis="y", alpha=0.25)

    fig.text(
        0.5, 0.01,
        "Mỗi chấm là một file; hộp thể hiện phân bố độ dài.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, "train_stable_durations.png")


def plot_pca(records):
    """Chiếu vector trung bình mỗi file từ 13 chiều xuống 2D."""
    vectors = np.stack([
        record["mean"] for record in records
    ])

    labels = np.array([
        record["label"] for record in records
    ])

    # Chỉ dùng để trực quan hóa.
    # Không thay đổi đặc trưng hay mô hình nhận dạng hiện tại.
    pca = PCA(n_components=2)
    points = pca.fit_transform(vectors)

    variance = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(11, 7))

    for vowel in VOWELS:
        mask = labels == vowel
        subset = points[mask]

        ax.scatter(
            subset[:, 0],
            subset[:, 1],
            color=COLORS[vowel],
            label=f"/{vowel}/",
            s=55,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
        )

        # Vị trí chiếu của mẫu trung bình nguyên âm.
        center = subset.mean(axis=0)

        ax.scatter(
            center[0],
            center[1],
            color=COLORS[vowel],
            marker="X",
            s=230,
            edgecolors="black",
            linewidths=1.2,
            zorder=5,
        )

    ax.set(
        title="Phân bố MFCC trung bình của 140 file train",
        xlabel=f"PC1 ({variance[0]:.1f}% phương sai)",
        ylabel=f"PC2 ({variance[1]:.1f}% phương sai)",
    )
    ax.grid(alpha=0.2)
    ax.legend(title="Nguyên âm")

    fig.text(
        0.5, 0.01,
        "Chấm: một file. Dấu X: mẫu trung bình của nguyên âm.\n"
        "PCA chỉ dùng để vẽ; nhận dạng vẫn thực hiện trên 13 chiều.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure(fig, "train_mfcc_pca.png")


def plot_mean_vectors(records):
    """Vẽ 5 mẫu trung bình, mỗi người có trọng số bằng nhau."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for vowel in VOWELS:
        vectors = np.stack([
            record["mean"]
            for record in records
            if record["label"] == vowel
        ])

        mean_vector = vectors.mean(axis=0)

        ax.plot(
            range(len(mean_vector)),
            mean_vector,
            color=COLORS[vowel],
            marker="o",
            linewidth=2,
            label=f"/{vowel}/",
        )

    ax.set_xticks(range(MFCC_PARAMS["n_mfcc"]))
    ax.set_xticklabels([
        f"C{i}" for i in range(MFCC_PARAMS["n_mfcc"])
    ])

    ax.set(
        title="5 vector MFCC trung bình từ tập train",
        xlabel="Hệ số MFCC",
        ylabel="Giá trị hệ số",
    )
    ax.grid(alpha=0.25)
    ax.legend(ncol=5)
    fig.tight_layout()

    save_figure(fig, "train_mean_mfcc_vectors.png")

def plot_two_mfcc_dimensions(records, dim_x=2, dim_y=3):
    """Vẽ trực tiếp hai hệ số MFCC, không dùng PCA."""
    vectors = np.stack([
        record["mean"] for record in records
    ])

    labels = np.array([
        record["label"] for record in records
    ])

    n_dimensions = vectors.shape[1]

    if not (
        0 <= dim_x < n_dimensions
        and 0 <= dim_y < n_dimensions
        and dim_x != dim_y
    ):
        raise ValueError("Cần chọn hai hệ số MFCC khác nhau, hợp lệ.")

    fig, ax = plt.subplots(figsize=(10, 7))

    for vowel in VOWELS:
        subset = vectors[labels == vowel]

        ax.scatter(
            subset[:, dim_x],
            subset[:, dim_y],
            color=COLORS[vowel],
            label=f"/{vowel}/",
            s=55,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set(
        title=(
            f"Biểu diễn nguyên âm bằng hai hệ số "
            f"MFCC C{dim_x} và C{dim_y}"
        ),
        xlabel=f"Giá trị hệ số C{dim_x}",
        ylabel=f"Giá trị hệ số C{dim_y}",
    )

    ax.legend(title="Nhãn nguyên âm")
    ax.grid(alpha=0.25)

    fig.text(
        0.5, 0.01,
        "Mỗi chấm: MFCC trung bình của một file train.\n"
        "Chỉ vẽ hai hệ số; nhận dạng vẫn sử dụng đủ 13 hệ số.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.07, 1, 1))

    save_figure(
        fig,
        f"train_mfcc_C{dim_x}_C{dim_y}.png",
    )

def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("Đọc và trích xuất đặc trưng tập train...")
    records = load_dataset(
        TRAIN_DIR,
        EXPECTED_TRAIN_SPEAKERS,
    )

    # Lưu bảng khảo sát để đối chiếu với hình.
    statistics = pd.DataFrame([
        {
            "file": record["file"],
            "vowel": record["label"],
            "speech_regions": record["n_speech_regions"],
            "stable_duration_s": (
                record["stable_end_s"]
                - record["stable_start_s"]
            ),
            "n_mfcc_frames": record["n_frames"],
        }
        for record in records
    ])

    statistics.to_csv(
        FIGURE_DIR / "train_inspection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Chọn một file thông thường để minh họa quy trình.
    normal = next(
        (
            record
            for record in records
            if record["n_speech_regions"] == 1
        ),
        None,
    )

    if normal is not None:
        plot_file_pipeline(normal["file"])

    # Vẽ tất cả file train có nhiều vùng tiếng nói để kiểm tra.
    flagged = [
        record for record in records
        if record["n_speech_regions"] > 1
    ]

    for record in flagged:
        plot_file_pipeline(record["file"])

    plot_durations(records)
    plot_pca(records)
    plot_mean_vectors(records)
    plot_pca_before_after(records)
    plot_two_mfcc_dimensions(records, dim_x=2, dim_y=3)

    print("\n=== KHẢO SÁT TRAIN ===")
    print(f"Tổng số file: {len(records)}")
    print(f"File có nhiều vùng tiếng nói: {len(flagged)}")

    print(
        statistics.groupby("vowel")[
            ["stable_duration_s", "n_mfcc_frames"]
        ].agg(["min", "median", "max"]).round(3)
    )

    print(f"\nẢnh được lưu tại: {FIGURE_DIR}")


if __name__ == "__main__":
    main()