"""Đánh giá chéo theo người nói, chỉ sử dụng tập train.

Chạy từ thư mục gốc:
    python -m B2.validate
"""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    TRAIN_DIR,
    OUTPUT_DIR,
    EXPECTED_TRAIN_SPEAKERS,
    MFCC_PARAMS,
    SEGMENTATION_PARAMS,
    RANDOM_STATE,
    K_VALUES,
)
from .features import load_dataset
from .model import (
    predict,
    train_mean_model,
    train_kmeans_model,
)


CV_DIR = OUTPUT_DIR / "validation"
N_FOLDS = 4

METHOD_NAMES = {
    "raw": "MFCC gốc",
    "standardized": "MFCC chuẩn hóa",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_figure(fig, filename):
    fig.savefig(
        CV_DIR / filename,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_feature_spread(records):
    """Khảo sát độ biến thiên trên toàn bộ train.

    Thống kê này chỉ dùng để vẽ hình.
    Không dùng các giá trị này để chuẩn hóa trong CV.
    """
    all_frames = np.concatenate([
        record["frames"] for record in records
    ], axis=0)

    means = all_frames.mean(axis=0)
    stds = all_frames.std(axis=0)

    pd.DataFrame({
        "coefficient": [
            f"C{i}" for i in range(all_frames.shape[1])
        ],
        "mean": means,
        "std": stds,
    }).to_csv(
        CV_DIR / "mfcc_coefficient_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        np.arange(len(stds)),
        stds,
        color="#4C78A8",
    )

    ax.set_xticks(
        np.arange(len(stds)),
        labels=[f"C{i}" for i in range(len(stds))],
    )

    ax.set(
        title="Độ biến thiên từng hệ số MFCC trên tập train",
        xlabel="Hệ số MFCC",
        ylabel="Độ lệch chuẩn trên các khung",
    )

    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    save_figure(fig, "mfcc_coefficient_std.png")


def fit_standardization(train_records):
    """Chỉ học thông số từ phần huấn luyện của một fold."""
    frames = np.concatenate([
        record["frames"] for record in train_records
    ], axis=0)

    mean = frames.mean(axis=0)
    std = frames.std(axis=0)

    # Hệ số hằng không cần chia cho số gần 0.
    std = np.where(std < 1e-8, 1.0, std)

    return mean, std


def transform_records(records, mean, std):
    """Tạo bản đặc trưng mới, không sửa records gốc."""
    transformed = []

    for record in records:
        frames = (record["frames"] - mean) / std

        transformed.append({
            "file": record["file"],
            "speaker": record["speaker"],
            "label": record["label"],
            "frames": frames,
            "mean": frames.mean(axis=0),
        })

    return transformed


def plot_cv_results(summary, fold_results):
    """Vẽ accuracy trung bình và độ dao động giữa 4 fold."""
    fig, ax = plt.subplots(figsize=(11, 6))

    ks = [1, *K_VALUES]
    positions = np.arange(len(ks))
    width = 0.36

    for offset, method, color in [
        (-width / 2, "raw", "#4C78A8"),
        (width / 2, "standardized", "#F2A541"),
    ]:
        part = (
            summary[summary["method"] == method]
            .set_index("K")
            .loc[ks]
        )

        ax.bar(
            positions + offset,
            part["mean_accuracy"],
            width,
            yerr=part["std_accuracy"],
            capsize=4,
            color=color,
            alpha=0.8,
            label=METHOD_NAMES[method],
        )

        # Hiển thị kết quả từng fold, tránh chỉ nhìn trung bình.
        for index, k in enumerate(ks):
            values = fold_results[
                (fold_results["method"] == method)
                & (fold_results["K"] == k)
            ]["accuracy_percent"].to_numpy()

            x = (
                positions[index]
                + offset
                + np.linspace(-0.07, 0.07, len(values))
            )

            ax.scatter(
                x, values,
                s=25,
                color="black",
                alpha=0.65,
                zorder=5,
            )

    ax.set_xticks(
        positions,
        labels=["Trung bình", "K=2", "K=3", "K=4", "K=5"],
    )

    ax.set(
        title="So sánh trên validation theo người nói",
        xlabel="Mô hình",
        ylabel="Độ chính xác (%)",
        ylim=(0, 105),
    )

    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right")

    fig.text(
        0.5, 0.01,
        "Cột: trung bình 4 fold. Thanh sai số: ±1 độ lệch chuẩn.\n"
        "Chấm đen: kết quả từng fold; không phải khoảng tin cậy.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure(fig, "cv_accuracy_comparison.png")


def main():
    CV_DIR.mkdir(parents=True, exist_ok=True)

    records = load_dataset(
        TRAIN_DIR,
        EXPECTED_TRAIN_SPEAKERS,
    )

    # Hình khảo sát độ biến thiên trên train.
    plot_feature_spread(records)

    # Vẽ thêm hai file có số khung ít nhất và nhiều nhất.
    from .visualize_train import (
        FIGURE_DIR,
        plot_file_pipeline,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    shortest = min(records, key=lambda r: r["n_frames"])
    longest = max(records, key=lambda r: r["n_frames"])

    for record in [shortest, longest]:
        print(
            f"Vẽ trường hợp cực trị: {record['file']} "
            f"({record['n_frames']} khung)"
        )
        plot_file_pipeline(record["file"])

    # Chia fold theo người nói, cố định để so sánh công bằng.
    speakers = np.array(sorted({
        record["speaker"] for record in records
    }))

    if len(speakers) % N_FOLDS != 0:
        raise ValueError("Cần số người chia hết cho 4 trong bản này.")

    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(speakers)
    speaker_folds = np.array_split(speakers, N_FOLDS)

    split_rows = []
    result_rows = []
    prediction_rows = []

    for fold, validation_speakers in enumerate(
        speaker_folds, start=1
    ):
        validation_speakers = set(validation_speakers.tolist())

        train_records = [
            record for record in records
            if record["speaker"] not in validation_speakers
        ]

        validation_records = [
            record for record in records
            if record["speaker"] in validation_speakers
        ]

        train_speakers = {
            record["speaker"] for record in train_records
        }

        assert train_speakers.isdisjoint(validation_speakers)
        assert len(train_records) == 105
        assert len(validation_records) == 35

        print(
            f"\n=== FOLD {fold}/{N_FOLDS}: "
            f"{len(train_records)} train, "
            f"{len(validation_records)} validation ==="
        )

        for speaker in sorted(validation_speakers):
            split_rows.append({
                "fold": fold,
                "validation_speaker": speaker,
            })

        mean, std = fit_standardization(train_records)

        np.savez(
            CV_DIR / f"scaler_fold{fold}.npz",
            mean=mean,
            std=std,
        )

        datasets = {
            "raw": (
                train_records,
                validation_records,
            ),
            "standardized": (
                transform_records(train_records, mean, std),
                transform_records(validation_records, mean, std),
            ),
        }

        for method, (train_part, validation_part) in datasets.items():
            for k in [1, *K_VALUES]:
                if k == 1:
                    model = train_mean_model(train_part)
                else:
                    model = train_kmeans_model(train_part, k)

                correct = 0

                for record in validation_part:
                    predicted, distance = predict(
                        record["mean"], model
                    )

                    is_correct = predicted == record["label"]
                    correct += int(is_correct)

                    prediction_rows.append({
                        "fold": fold,
                        "method": method,
                        "K": k,
                        "file": record["file"],
                        "speaker": record["speaker"],
                        "actual": record["label"],
                        "predicted": predicted,
                        "correct": is_correct,
                        "distance": distance,
                    })

                total = len(validation_part)
                accuracy = 100 * correct / total

                result_rows.append({
                    "fold": fold,
                    "method": method,
                    "K": k,
                    "correct": correct,
                    "total": total,
                    "accuracy_percent": accuracy,
                })

                print(
                    f"{method:12s} K={k}: "
                    f"{correct}/{total} = {accuracy:.2f}%"
                )

    fold_results = pd.DataFrame(result_rows)

    summary = (
        fold_results.groupby(["method", "K"], as_index=False)
        .agg(
            mean_accuracy=("accuracy_percent", "mean"),
            std_accuracy=("accuracy_percent", "std"),
            min_accuracy=("accuracy_percent", "min"),
            max_accuracy=("accuracy_percent", "max"),
            correct=("correct", "sum"),
            total=("total", "sum"),
        )
    )

    # Mỗi file có một dự đoán validation cho mỗi cấu hình.
    summary["pooled_accuracy"] = (
        100 * summary["correct"] / summary["total"]
    )

    raw = (
        summary[summary["method"] == "raw"]
        .set_index("K")["mean_accuracy"]
    )

    standardized = (
        summary[summary["method"] == "standardized"]
        .set_index("K")["mean_accuracy"]
    )

    comparison = pd.DataFrame({
        "raw_accuracy": raw,
        "standardized_accuracy": standardized,
    })

    comparison["change_percentage_points"] = (
        comparison["standardized_accuracy"]
        - comparison["raw_accuracy"]
    )

    tables = {
        "speaker_folds.csv": pd.DataFrame(split_rows),
        "fold_results.csv": fold_results,
        "cv_summary.csv": summary,
        "validation_predictions.csv": pd.DataFrame(prediction_rows),
        "normalization_comparison.csv": comparison.reset_index(),
    }

    for filename, table in tables.items():
        table.to_csv(
            CV_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    with (CV_DIR / "cv_experiment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "n_folds": N_FOLDS,
            "split_by": "speaker",
            "random_state": RANDOM_STATE,
            "mfcc": MFCC_PARAMS,
            "segmentation": SEGMENTATION_PARAMS,
            "k_values": list(K_VALUES),
            "standardization": (
                "Mean/std of training frames within each fold only"
            ),
            "test_used": False,
        }, file, ensure_ascii=False, indent=2)

    plot_cv_results(summary, fold_results)

    print("\n=== CV SUMMARY ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== EFFECT OF STANDARDIZATION ===")
    print(comparison.round(3).to_string())

    print(f"\nKết quả được lưu tại: {CV_DIR}")


if __name__ == "__main__":
    main()