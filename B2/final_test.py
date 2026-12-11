"""Đánh giá test cuối sau khi chọn phương án bằng validation.

Chạy:
    python -m B2.final_test
"""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .config import (
    TRAIN_DIR,
    TEST_DIR,
    OUTPUT_DIR,
    EXPECTED_TRAIN_SPEAKERS,
    EXPECTED_TEST_SPEAKERS,
    MFCC_PARAMS,
    SEGMENTATION_PARAMS,
    RANDOM_STATE,
    K_VALUES,
    VOWELS,
)
from .features import load_dataset
from .model import (
    predict,
    train_mean_model,
    train_kmeans_model,
)
from .validate import (
    fit_standardization,
    transform_records,
)


FINAL_DIR = OUTPUT_DIR / "final_test"

# Chốt từ validation, không đổi theo kết quả test.
SELECTED_K = 2

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def evaluate(records, model, name):
    matrix = np.zeros((5, 5), dtype=int)
    rows = []

    for record in records:
        predicted, distance = predict(record["mean"], model)
        actual = record["label"]

        matrix[
            VOWELS.index(actual),
            VOWELS.index(predicted),
        ] += 1

        rows.append({
            "file": record["file"],
            "speaker": record["speaker"],
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "result": "Đúng" if actual == predicted else "Sai",
            "distance": distance,
        })

    pd.DataFrame(rows).to_csv(
        FINAL_DIR / f"predictions_{name}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        matrix,
        index=VOWELS,
        columns=VOWELS,
    ).to_csv(
        FINAL_DIR / f"confusion_{name}.csv",
        index_label="actual/predicted",
        encoding="utf-8-sig",
    )

    correct = int(np.trace(matrix))
    accuracy = 100 * correct / len(records)

    return correct, accuracy, matrix


def plot_confusion(matrix, title, filename):
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax)

    labels = [f"/{vowel}/" for vowel in VOWELS]
    ax.set_xticks(range(5), labels=labels)
    ax.set_yticks(range(5), labels=labels)

    ax.set(
        title=title,
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thật",
    )

    for row in range(5):
        for col in range(5):
            value = matrix[row, col]
            color = "white" if value > matrix.max() / 2 else "black"

            ax.text(
                col, row, str(value),
                ha="center", va="center", color=color,
            )

    # Nhận đúng nhiều nhất.
    diagonal = np.diag(matrix)

    if diagonal.max() > 0:
        for index in np.flatnonzero(diagonal == diagonal.max()):
            ax.add_patch(Rectangle(
                (index - 0.48, index - 0.48),
                0.96, 0.96,
                fill=False,
                edgecolor="limegreen",
                linewidth=3,
            ))

    # Cặp nhầm lẫn nhiều nhất.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)

    if errors.max() > 0:
        for row, col in np.argwhere(errors == errors.max()):
            ax.add_patch(Rectangle(
                (col - 0.48, row - 0.48),
                0.96, 0.96,
                fill=False,
                edgecolor="red",
                linewidth=3,
            ))

    fig.text(
        0.5, 0.01,
        "Viền xanh: nhận đúng nhiều nhất. "
        "Viền đỏ: cặp nhầm lẫn nhiều nhất.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(
        FINAL_DIR / filename,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_comparison(comparison):
    positions = np.arange(len(comparison))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    for offset, column, label, color in [
        (-width / 2, "raw", "MFCC gốc", "#4C78A8"),
        (width / 2, "standardized", "MFCC chuẩn hóa", "#F2A541"),
    ]:
        bars = ax.bar(
            positions + offset,
            comparison[column],
            width,
            label=label,
            color=color,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.2f}%"
                for value in comparison[column]
            ],
            padding=3,
            fontsize=10,
        )

    ax.set_xticks(
        positions,
        labels=["Trung bình", "K=2", "K=3", "K=4", "K=5"],
    )

    ax.set(
        title="Kết quả trên cùng 70 file test",
        xlabel="Mô hình",
        ylabel="Độ chính xác (%)",
        ylim=(0, 110),
    )

    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    fig.savefig(
        FINAL_DIR / "test_accuracy_comparison.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_standardized_mean_vectors(model):
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["#E45756", "#F2A541", "#54A24B",
              "#4C78A8", "#B279A2"]

    for vowel, color in zip(VOWELS, colors):
        vector = model[vowel][0]

        ax.plot(
            np.arange(len(vector)),
            vector,
            marker="o",
            linewidth=2,
            color=color,
            label=f"/{vowel}/",
        )

    ax.set_xticks(
        range(MFCC_PARAMS["n_mfcc"]),
        labels=[
            f"C{i}" for i in range(MFCC_PARAMS["n_mfcc"])
        ],
    )

    ax.set(
        title="5 vector MFCC trung bình sau chuẩn hóa",
        xlabel="Hệ số MFCC",
        ylabel="Giá trị trung bình sau chuẩn hóa (Z-score)",
    )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.grid(alpha=0.25)
    ax.legend(ncol=5)

    fig.tight_layout()
    fig.savefig(
        FINAL_DIR / "mfcc_5_vectors_standardized.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Lưu cả giá trị để đối chiếu với hình.
    pd.DataFrame(
        [model[vowel][0] for vowel in VOWELS],
        index=VOWELS,
        columns=[
            f"C{i}" for i in range(MFCC_PARAMS["n_mfcc"])
        ],
    ).to_csv(
        FINAL_DIR / "mfcc_5_vectors_standardized.csv",
        index_label="vowel",
        encoding="utf-8-sig",
    )


def main():
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== TRAIN ===")
    train_records = load_dataset(
        TRAIN_DIR,
        EXPECTED_TRAIN_SPEAKERS,
    )

    print("\n=== TEST ===")
    test_records = load_dataset(
        TEST_DIR,
        EXPECTED_TEST_SPEAKERS,
    )

    train_speakers = {
        record["speaker"] for record in train_records
    }
    test_speakers = {
        record["speaker"] for record in test_records
    }

    if train_speakers & test_speakers:
        raise ValueError("Train và test trùng người nói.")

    # Chỉ học thông số từ toàn bộ train.
    mean, std = fit_standardization(train_records)

    np.savez(
        FINAL_DIR / "scaler_train.npz",
        mean=mean,
        std=std,
    )

    datasets = {
        "raw": (
            train_records,
            test_records,
        ),
        "standardized": (
            transform_records(train_records, mean, std),
            transform_records(test_records, mean, std),
        ),
    }

    rows = []
    evaluations = {}

    for method, (train_part, test_part) in datasets.items():
        for k in [1, *K_VALUES]:
            print(f"\nHuấn luyện: {method}, K={k}")

            if k == 1:
                model = train_mean_model(train_part)

                if method == "standardized":
                    plot_standardized_mean_vectors(model)

            else:
                model = train_kmeans_model(train_part, k)

            name = f"{method}_k{k}"

            correct, accuracy, matrix = evaluate(
                test_part, model, name
            )

            np.savez(
                FINAL_DIR / f"templates_{name}.npz",
                **model,
            )

            evaluations[(method, k)] = (accuracy, matrix)

            rows.append({
                "method": method,
                "model": "Mean" if k == 1 else "KMeans",
                "N_MFCC": MFCC_PARAMS["n_mfcc"],
                "K": k,
                "correct": correct,
                "total": len(test_part),
                "accuracy_percent": accuracy,
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        FINAL_DIR / "test_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison = (
        results.pivot(
            index="K",
            columns="method",
            values="accuracy_percent",
        )
        .reindex([1, *K_VALUES])
        .rename_axis(columns=None)
    )

    comparison["change_percentage_points"] = (
        comparison["standardized"] - comparison["raw"]
    )

    comparison.reset_index().to_csv(
        FINAL_DIR / "test_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_comparison(comparison)

    # Báo cáo riêng hai cấu hình được ưu tiên từ validation.
    for k, description in [
        (1, "Mẫu trung bình chuẩn hóa"),
        (SELECTED_K, f"K-means chuẩn hóa K={SELECTED_K}"),
    ]:
        accuracy, matrix = evaluations[("standardized", k)]

        plot_confusion(
            matrix,
            f"{description}\n"
            f"Chọn theo validation — Test: {accuracy:.2f}%",
            f"confusion_cv_selected_k{k}.png",
        )

    # Theo đề: ma trận của K có accuracy test cao nhất
    # trong K=2,3,4,5. Không dùng kết quả này để đổi SELECTED_K.
    best_test_k = max(
        K_VALUES,
        key=lambda k: evaluations[("standardized", k)][0],
    )

    accuracy, matrix = evaluations[
        ("standardized", best_test_k)
    ]

    plot_confusion(
        matrix,
        f"MFCC chuẩn hóa — K={best_test_k}\n"
        f"Cao nhất trong 4 K trên test: {accuracy:.2f}%",
        "confusion_best_test_k.png",
    )

    with (FINAL_DIR / "experiment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "mfcc": MFCC_PARAMS,
            "segmentation": SEGMENTATION_PARAMS,
            "random_state": RANDOM_STATE,
            "kmeans_n_init": 10,
            "train_files": len(train_records),
            "test_files": len(test_records),
            "scaler_fit_on": "training frames only",
            "selected_k_by_validation": SELECTED_K,
            "best_standardized_k_on_test": int(best_test_k),
        }, file, ensure_ascii=False, indent=2)

    print("\n=== FINAL TEST RESULTS ===")
    print(results.round(3).to_string(index=False))

    print("\n=== BEFORE / AFTER STANDARDIZATION ===")
    print(comparison.round(3).to_string())

    print(f"\nK đã chọn bằng validation: {SELECTED_K}")
    print(f"K chuẩn hóa đạt test cao nhất: {best_test_k}")
    print(f"\nĐã lưu tại: {FINAL_DIR}")


if __name__ == "__main__":
    main()