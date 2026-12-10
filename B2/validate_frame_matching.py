"""So sánh hai cách nhận dạng bằng cùng một bộ tâm K-means.

Chỉ dùng tập train và các fold đã lưu.
Chạy: python -m B2.validate_frame_matching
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
    K_VALUES,
    VOWELS,
    MFCC_PARAMS,
    SEGMENTATION_PARAMS,
    RANDOM_STATE,
)
from .features import load_dataset
from .model import predict, train_kmeans_model
from .validate import fit_standardization, transform_records


EXPERIMENT_DIR = OUTPUT_DIR / "frame_matching"
FOLDS_PATH = OUTPUT_DIR / "validation" / "speaker_folds.csv"

MATCHERS = ("mean_vector", "frame_average")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def predict_by_frames(frames, model):
    """Mỗi nguyên âm nhận một điểm: trung bình khoảng cách gần nhất.

    frames: (M, 13)
    model[vowel]: (K, 13)

    Điểm càng nhỏ càng tốt.
    """
    if len(frames) == 0:
        raise ValueError("Không có khung MFCC để nhận dạng.")

    scores = {}

    for vowel in VOWELS:
        centers = model[vowel]

        # Mỗi khung được so với K tâm của nguyên âm đang xét.
        # differences có shape (M, K, 13).
        differences = frames[:, None, :] - centers[None, :, :]

        # Khoảng cách Euclidean: shape (M, K).
        distances = np.sqrt(
            np.sum(differences ** 2, axis=2)
        )

        # Mỗi khung chọn tâm gần nhất của nguyên âm đó.
        nearest_distances = distances.min(axis=1)

        # Trung bình qua tất cả khung của file.
        scores[vowel] = float(nearest_distances.mean())

    # Nếu bằng điểm, giữ thứ tự VOWELS.
    label = min(VOWELS, key=lambda vowel: scores[vowel])

    return label, scores


def plot_results(summary):
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 6), sharey=True
    )

    positions = np.arange(len(K_VALUES))
    width = 0.36

    for ax, method, title in [
        (axes[0], "raw", "MFCC gốc"),
        (axes[1], "standardized", "MFCC chuẩn hóa"),
    ]:
        for offset, matcher, label, color in [
            (
                -width / 2,
                "mean_vector",
                "Cũ: vector trung bình",
                "#4C78A8",
            ),
            (
                width / 2,
                "frame_average",
                "Mới: so khớp từng khung",
                "#F2A541",
            ),
        ]:
            part = (
                summary[
                    (summary["method"] == method)
                    & (summary["matcher"] == matcher)
                ]
                .set_index("K")
                .loc[list(K_VALUES)]
            )

            bars = ax.bar(
                positions + offset,
                part["mean_accuracy"],
                width,
                yerr=part["std_accuracy"],
                capsize=4,
                label=label,
                color=color,
                alpha=0.85,
            )

            ax.bar_label(
                bars,
                labels=[
                    f"{value:.1f}"
                    for value in part["mean_accuracy"]
                ],
                padding=3,
                fontsize=9,
            )

        ax.set_xticks(
            positions,
            labels=[f"K={k}" for k in K_VALUES],
        )

        ax.set(
            title=title,
            xlabel="Số tâm mỗi nguyên âm",
            ylim=(0, 110),
        )
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Accuracy validation (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.03),
    )

    fig.suptitle(
        "Thay đổi cách so khớp, giữ nguyên bộ tâm K-means",
        fontsize=16,
    )

    fig.text(
        0.5, 0.01,
        "Cột: trung bình 4 fold. Thanh sai số: ±1 độ lệch chuẩn.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.12, 1, 0.93))

    fig.savefig(
        EXPERIMENT_DIR / "frame_matching_comparison.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    if not FOLDS_PATH.is_file():
        raise FileNotFoundError(
            f"Thiếu {FOLDS_PATH}. "
            "Cần chạy B2.validate trước để lưu cách chia fold."
        )

    records = load_dataset(
        TRAIN_DIR,
        EXPECTED_TRAIN_SPEAKERS,
    )

    # Đọc lại đúng fold cũ, không tạo cách chia mới.
    splits = pd.read_csv(
        FOLDS_PATH,
        dtype={"validation_speaker": str},
    )

    speakers = {record["speaker"] for record in records}
    assigned = splits["validation_speaker"].tolist()

    if len(assigned) != len(set(assigned)):
        raise ValueError("Một người xuất hiện trong nhiều fold.")

    if set(assigned) != speakers:
        raise ValueError("Danh sách người trong fold không khớp train.")

    if splits["fold"].nunique() != 4:
        raise ValueError("Thí nghiệm yêu cầu đúng 4 fold đã lưu.")

    result_rows = []
    prediction_rows = []

    for fold, group in splits.groupby("fold", sort=True):
        validation_speakers = set(
            group["validation_speaker"]
        )

        train_records = [
            record for record in records
            if record["speaker"] not in validation_speakers
        ]

        validation_records = [
            record for record in records
            if record["speaker"] in validation_speakers
        ]

        if (
            len(train_records) != 105
            or len(validation_records) != 35
        ):
            raise ValueError("Fold không có đúng 105 train / 35 validation.")

        print(f"\n=== FOLD {fold}/4 ===")

        mean, std = fit_standardization(train_records)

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
            for k in K_VALUES:
                # Chỉ huấn luyện một lần.
                # Cả hai cách nhận dạng dùng chính bộ tâm này.
                model = train_kmeans_model(train_part, k)

                correct = {
                    matcher: 0 for matcher in MATCHERS
                }

                for record in validation_part:
                    old_label, old_distance = predict(
                        record["mean"], model
                    )

                    new_label, scores = predict_by_frames(
                        record["frames"], model
                    )

                    outputs = [
                        (
                            "mean_vector",
                            old_label,
                            old_distance,
                        ),
                        (
                            "frame_average",
                            new_label,
                            scores[new_label],
                        ),
                    ]

                    for matcher, label, score in outputs:
                        is_correct = label == record["label"]
                        correct[matcher] += int(is_correct)

                        row = {
                            "fold": fold,
                            "method": method,
                            "K": k,
                            "matcher": matcher,
                            "file": record["file"],
                            "speaker": record["speaker"],
                            "actual": record["label"],
                            "predicted": label,
                            "correct": is_correct,
                            "score": score,
                        }

                        # Giữ 5 điểm của cách mới để phân tích sau.
                        if matcher == "frame_average":
                            row.update({
                                f"score_{vowel}": scores[vowel]
                                for vowel in VOWELS
                            })

                        prediction_rows.append(row)

                for matcher in MATCHERS:
                    accuracy = (
                        100 * correct[matcher]
                        / len(validation_part)
                    )

                    result_rows.append({
                        "fold": fold,
                        "method": method,
                        "K": k,
                        "matcher": matcher,
                        "correct": correct[matcher],
                        "total": len(validation_part),
                        "accuracy_percent": accuracy,
                    })

                    print(
                        f"{method:12s} K={k} "
                        f"{matcher:14s}: "
                        f"{correct[matcher]}/"
                        f"{len(validation_part)} "
                        f"= {accuracy:.2f}%"
                    )

    fold_results = pd.DataFrame(result_rows)

    summary = (
        fold_results
        .groupby(["method", "K", "matcher"], as_index=False)
        .agg(
            mean_accuracy=("accuracy_percent", "mean"),
            std_accuracy=("accuracy_percent", "std"),
            correct=("correct", "sum"),
            total=("total", "sum"),
        )
    )

    comparison = summary.pivot(
        index=["method", "K"],
        columns="matcher",
        values="mean_accuracy",
    ).rename_axis(columns=None)

    comparison["change_percentage_points"] = (
        comparison["frame_average"]
        - comparison["mean_vector"]
    )

    for filename, table in [
        ("fold_results.csv", fold_results),
        ("cv_summary.csv", summary),
        ("comparison.csv", comparison.reset_index()),
        ("predictions.csv", pd.DataFrame(prediction_rows)),
        ("speaker_folds.csv", splits),
    ]:
        table.to_csv(
            EXPERIMENT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    with (EXPERIMENT_DIR / "experiment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "hypothesis": (
                "Match frame-level KMeans centers "
                "with frame-level validation features"
            ),
            "folds_source": str(FOLDS_PATH),
            "same_centers_for_both_matchers": True,
            "new_score": (
                "Mean Euclidean distance to nearest "
                "center of each vowel across frames"
            ),
            "mfcc": MFCC_PARAMS,
            "segmentation": SEGMENTATION_PARAMS,
            "random_state": RANDOM_STATE,
            "k_values": list(K_VALUES),
            "test_used": False,
        }, file, ensure_ascii=False, indent=2)

    plot_results(summary)

    print("\n=== FRAME MATCHING CV SUMMARY ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== OLD / NEW MATCHING ===")
    print(comparison.round(3).to_string())

    print(f"\nKết quả: {EXPERIMENT_DIR}")


if __name__ == "__main__":
    main()