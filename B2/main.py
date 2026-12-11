"""Chạy từ thư mục gốc bằng: python -m B2.main"""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .config import (
    EXPECTED_TEST_SPEAKERS,
    EXPECTED_TRAIN_SPEAKERS,
    K_VALUES,
    MFCC_PARAMS,
    OUTPUT_DIR,
    RANDOM_STATE,
    SEGMENTATION_PARAMS,
    TEST_DIR,
    TRAIN_DIR,
    VOWELS,
)
from .features import load_dataset
from .model import predict, train_kmeans_model, train_mean_model


def save_csv(rows, filename):
    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
    )


def evaluate(test_records, model, name):
    rows = []
    matrix = np.zeros((5, 5), dtype=int)

    for record in test_records:
        predicted, distance = predict(record["mean"], model)
        actual = record["label"]

        matrix[VOWELS.index(actual), VOWELS.index(predicted)] += 1

        rows.append({
            "file": record["file"],
            "speaker": record["speaker"],
            "actual": actual,
            "predicted": predicted,
            "correct": actual == predicted,
            "result": "Đúng" if actual == predicted else "Sai",
            "distance": distance,
        })

    save_csv(rows, f"predictions_{name}.csv")

    pd.DataFrame(
        matrix,
        index=VOWELS,
        columns=VOWELS,
    ).to_csv(
        OUTPUT_DIR / f"confusion_{name}.csv",
        encoding="utf-8-sig",
        index_label="actual/predicted",
    )

    correct = int(np.trace(matrix))
    accuracy = 100.0 * correct / len(test_records)

    return accuracy, correct, matrix


def plot_mean_vectors(model):
    fig, ax = plt.subplots(figsize=(10, 5))

    for vowel in VOWELS:
        vector = model[vowel][0]
        ax.plot(
            np.arange(len(vector)),
            vector,
            marker="o",
            label=f"/{vowel}/",
        )

    ax.set(
        title="Five mean MFCC vectors from training data",
        xlabel="MFCC coefficient index (C0-C12)",
        ylabel="Coefficient value",
    )
    ax.set_xticks(range(MFCC_PARAMS["n_mfcc"]))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mfcc_5_vectors.png", dpi=180)
    plt.close(fig)


def plot_confusion(matrix, k, accuracy):
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax)

    labels = [f"/{vowel}/" for vowel in VOWELS]
    ax.set_xticks(range(5), labels=labels)
    ax.set_yticks(range(5), labels=labels)
    ax.set(
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Best K={k} | Accuracy={accuracy:.2f}%",
    )

    for row in range(5):
        for col in range(5):
            value = matrix[row, col]
            color = "white" if value > matrix.max() / 2 else "black"
            ax.text(col, row, str(value), ha="center", va="center",
                    color=color)

    # Viền xanh: số nhận đúng lớn nhất trên đường chéo.
    diagonal = np.diag(matrix)
    if diagonal.max() > 0:
        for index in np.flatnonzero(diagonal == diagonal.max()):
            ax.add_patch(Rectangle(
                (index - 0.48, index - 0.48), 0.96, 0.96,
                fill=False, edgecolor="limegreen", linewidth=3,
            ))

    # Viền đỏ: cặp nhầm lẫn nhiều nhất ngoài đường chéo.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)

    if errors.max() > 0:
        for row, col in np.argwhere(errors == errors.max()):
            ax.add_patch(Rectangle(
                (col - 0.48, row - 0.48), 0.96, 0.96,
                fill=False, edgecolor="red", linewidth=3,
            ))

    fig.text(
        0.5, 0.02,
        "Green: most correct | Red: most frequent confusion",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUTPUT_DIR / "confusion_best.png", dpi=180)
    plt.close(fig)


def save_segmentation_info(records, split):
    keys = (
        "file", "speaker", "label",
        "speech_start_s", "speech_end_s",
        "stable_start_s", "stable_end_s",
        "threshold_db", "n_speech_regions", "n_frames",
    )

    save_csv(
        [{key: record[key] for key in keys} for record in records],
        f"segmentation_{split}.csv",
    )


def plot_kmeans_clusters(
    train_records, model, k, dim_x=2, dim_y=3
):
    """Vẽ các cụm khung MFCC của từng nguyên âm.

    Gán cụm trên đủ 13 chiều, chỉ dùng hai chiều để hiển thị.
    """
    figure_dir = OUTPUT_DIR / "kmeans_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    colors = plt.get_cmap("tab10")

    for vowel in VOWELS:
        # Các khung ổn định của cùng nguyên âm trong train.
        frames = np.concatenate([
            record["frames"]
            for record in train_records
            if record["label"] == vowel
        ], axis=0)

        centers = model[vowel]

        if (
            dim_x == dim_y
            or not 0 <= dim_x < frames.shape[1]
            or not 0 <= dim_y < frames.shape[1]
        ):
            raise ValueError("Cần chọn hai chiều MFCC khác nhau, hợp lệ.")

        # Tìm tâm gần nhất trong không gian đầy đủ 13 chiều.
        # Shape: (số khung, K, 13).
        differences = (
            frames[:, None, :] - centers[None, :, :]
        )

        squared_distances = np.sum(
            differences ** 2, axis=2
        )

        cluster_labels = np.argmin(
            squared_distances, axis=1
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        for cluster in range(k):
            mask = cluster_labels == cluster
            points = frames[mask]
            color = colors(cluster % 10)

            ax.scatter(
                points[:, dim_x],
                points[:, dim_y],
                s=30,
                color=color,
                alpha=0.65,
                edgecolors="white",
                linewidths=0.3,
                label=f"Cụm {cluster + 1}: {mask.sum()} khung",
            )

            # Tâm cụm có cùng màu, đánh dấu X lớn.
            ax.scatter(
                centers[cluster, dim_x],
                centers[cluster, dim_y],
                marker="X",
                s=230,
                color=color,
                edgecolors="black",
                linewidths=1.4,
                zorder=5,
            )

        ax.set(
            title=(
                f"K-means nguyên âm /{vowel}/ — K={k}\n"
                f"{len(frames)} vector khung MFCC từ tập train"
            ),
            xlabel=f"Giá trị hệ số C{dim_x}",
            ylabel=f"Giá trị hệ số C{dim_y}",
        )

        ax.grid(alpha=0.2)
        ax.legend(title="Cụm được gán trên 13 chiều")

        fig.text(
            0.5, 0.01,
            "Chấm: một khung MFCC. Dấu X: tâm cụm.\n"
            "Chỉ hiển thị hai hệ số; các cụm có thể chồng lấn "
            "trên hình dù được gán bằng đủ 13 chiều.",
            ha="center",
            fontsize=10,
        )

        fig.tight_layout(rect=(0, 0.08, 1, 1))

        path = figure_dir / (
            f"kmeans_{vowel}_k{k}_C{dim_x}_C{dim_y}.png"
        )

        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)

        print(f"Đã lưu hình cụm: {path}")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== TRAIN DATA ===")
    train_records = load_dataset(TRAIN_DIR, EXPECTED_TRAIN_SPEAKERS)

    print("\n=== TEST DATA ===")
    test_records = load_dataset(TEST_DIR, EXPECTED_TEST_SPEAKERS)

    train_speakers = {record["speaker"] for record in train_records}
    test_speakers = {record["speaker"] for record in test_records}

    if train_speakers & test_speakers:
        raise ValueError("Train và test trùng người nói.")

    save_segmentation_info(train_records, "train")
    save_segmentation_info(test_records, "test")

    # Bản cơ bản: 5 vector trung bình.
    mean_model = train_mean_model(train_records)
    plot_mean_vectors(mean_model)

    accuracy, correct, _ = evaluate(
        test_records, mean_model, "mean"
    )

    summary = [{
        "method": "Mean",
        "N_MFCC": 13,
        "K": 1,
        "correct": correct,
        "total": len(test_records),
        "accuracy_percent": accuracy,
    }]

    # Bản nâng cao: K vector cho mỗi nguyên âm.
    best = None

    for k in K_VALUES:
        print(f"\nTraining K-means: K={k}")
        model = train_kmeans_model(train_records, k)
        if k in (2, 5):
            plot_kmeans_clusters(
                train_records,
                model,
                k,
                dim_x=2,
                dim_y=3,
            )

        accuracy, correct, matrix = evaluate(
            test_records, model, f"k{k}"
        )

        summary.append({
            "method": "KMeans",
            "N_MFCC": 13,
            "K": k,
            "correct": correct,
            "total": len(test_records),
            "accuracy_percent": accuracy,
        })

        # Nếu bằng điểm, giữ K nhỏ hơn do duyệt tăng dần.
        if best is None or accuracy > best["accuracy"]:
            best = {
                "k": k,
                "accuracy": accuracy,
                "matrix": matrix,
            }

        np.savez(
            OUTPUT_DIR / f"centers_k{k}.npz",
            **model,
        )

    save_csv(summary, "accuracy_summary.csv")

    plot_confusion(
        best["matrix"], best["k"], best["accuracy"]
    )

    # Thống kê theo từng nguyên âm của cấu hình K tốt nhất.
    matrix = best["matrix"]
    totals = matrix.sum(axis=1)
    correct_per_vowel = np.diag(matrix)
    wrong_per_vowel = totals - correct_per_vowel

    save_csv([
        {
            "vowel": vowel,
            "correct": int(correct_per_vowel[i]),
            "wrong": int(wrong_per_vowel[i]),
            "total": int(totals[i]),
            "most_correct": bool(
                correct_per_vowel[i] == correct_per_vowel.max()
                and correct_per_vowel[i] > 0
            ),
            "most_errors": bool(
                wrong_per_vowel[i] == wrong_per_vowel.max()
                and wrong_per_vowel[i] > 0
            ),
        }
        for i, vowel in enumerate(VOWELS)
    ], "per_vowel_best.csv")

    with (OUTPUT_DIR / "experiment.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump({
            "train_files": len(train_records),
            "test_files": len(test_records),
            "train_speakers": len(train_speakers),
            "test_speakers": len(test_speakers),
            "mfcc": MFCC_PARAMS,
            "segmentation": SEGMENTATION_PARAMS,
            "random_state": RANDOM_STATE,
            "kmeans_n_init": 10,
            "best_k_on_test": best["k"],
            "best_accuracy_percent": best["accuracy"],
        }, file, ensure_ascii=False, indent=2)

    print("\n=== RESULTS ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nBest K-means: K={best['k']}")
    print(f"Accuracy: {best['accuracy']:.2f}%")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()