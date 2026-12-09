"""B1: PCA 2D analysis for baseline FFT features.

Run:
    python -m B1.pca_2d_analysis TRAIN_ROOT TEST_ROOT --n-fft 512

Output:
    B1/results/pca_analysis/
        pca_train_512.png
        pca_test_512.png
        pca_test_wrong_only_512.png
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from B1.training import list_vowel_files, VOWELS
from B1.preprocessing import preprocess_vowel
from B1.fft_features import mean_fft_feature

ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    "a": "tab:blue",
    "e": "tab:orange",
    "i": "tab:green",
    "o": "tab:red",
    "u": "tab:purple",
}


def extract_dataset_features(dataset_root, n_fft=512):
    """Extract baseline FFT feature for every WAV in a dataset."""
    items = list_vowel_files(dataset_root)

    X = []
    y = []
    files = []
    speakers = []
    flags_list = []

    for speaker, vowel, path in items:
        data = preprocess_vowel(path)
        frames = data["frames"]

        vec = mean_fft_feature(frames, n_fft)

        X.append(vec)
        y.append(vowel)
        files.append(path.relative_to(Path(dataset_root)).as_posix())
        speakers.append(speaker)
        flags_list.append("; ".join(data["flags"]))

    return (
        np.array(X, dtype=np.float64),
        np.array(y),
        files,
        speakers,
        flags_list,
    )


def compute_prototypes(X, y):
    """Compute one mean prototype for each vowel."""
    proto = []
    for v in VOWELS:
        proto.append(np.mean(X[y == v], axis=0))
    return np.vstack(proto)


def load_wrong_predictions(predictions_csv, n_fft=512):
    """Load wrong predictions for a chosen baseline N_FFT."""
    wrong = {}
    predictions_csv = Path(predictions_csv)

    if not predictions_csv.exists():
        return wrong

    with predictions_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["n_fft"]) != n_fft:
                continue
            if row["correct"].strip().upper() == "CORRECT":
                continue

            wrong[row["file"]] = {
                "true_label": row["true_label"],
                "predicted_label": row["predicted_label"],
                "distance_a": float(row["distance_a"]),
                "distance_e": float(row["distance_e"]),
                "distance_i": float(row["distance_i"]),
                "distance_o": float(row["distance_o"]),
                "distance_u": float(row["distance_u"]),
            }
    return wrong


def plot_train_pca(X_train_2d, y_train, proto_2d, explained, output_path):
    fig, ax = plt.subplots(figsize=(10, 7))

    for v in VOWELS:
        mask = (y_train == v)
        ax.scatter(
            X_train_2d[mask, 0],
            X_train_2d[mask, 1],
            s=42,
            alpha=0.75,
            label=f"/{v}/",
            color=COLORS[v]
        )

    for i, v in enumerate(VOWELS):
        ax.scatter(
            proto_2d[i, 0],
            proto_2d[i, 1],
            s=260,
            marker="X",
            color=COLORS[v],
            edgecolors="black",
            linewidths=1.2
        )
        ax.text(
            proto_2d[i, 0] + 0.15,
            proto_2d[i, 1] + 0.15,
            f"μ/{v}/",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title("TRAIN PCA 2D - Baseline FFT Features")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.2f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.2f}%)")
    ax.grid(alpha=0.25)
    ax.legend(title="True vowel")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_test_pca(
    X_test_2d,
    y_test,
    files_test,
    proto_2d,
    explained,
    wrong_map,
    output_path
):
    fig, ax = plt.subplots(figsize=(10.5, 7.5))

    # Plot all test points
    for v in VOWELS:
        mask = (y_test == v)
        ax.scatter(
            X_test_2d[mask, 0],
            X_test_2d[mask, 1],
            s=42,
            alpha=0.60,
            label=f"TEST /{v}/",
            color=COLORS[v]
        )

    # Plot prototypes
    for i, v in enumerate(VOWELS):
        ax.scatter(
            proto_2d[i, 0],
            proto_2d[i, 1],
            s=260,
            marker="X",
            color=COLORS[v],
            edgecolors="black",
            linewidths=1.2
        )
        ax.text(
            proto_2d[i, 0] + 0.15,
            proto_2d[i, 1] + 0.15,
            f"μ/{v}/",
            fontsize=10,
            fontweight="bold"
        )

    # Highlight wrong predictions
    for i, file_rel in enumerate(files_test):
        if file_rel in wrong_map:
            x = X_test_2d[i, 0]
            y = X_test_2d[i, 1]
            info = wrong_map[file_rel]

            ax.scatter(
                x, y,
                s=180,
                facecolors="none",
                edgecolors="black",
                linewidths=1.8,
                marker="o"
            )
            ax.annotate(
                f'{Path(file_rel).stem}: {info["true_label"]}→{info["predicted_label"]}',
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

    ax.set_title("TEST PCA 2D - Baseline FFT Features (Wrong Samples Highlighted)")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.2f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.2f}%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_wrong_only_pca(
    X_test_2d,
    files_test,
    wrong_map,
    proto_2d,
    explained,
    output_path
):
    fig, ax = plt.subplots(figsize=(10, 7))

    # prototypes
    for i, v in enumerate(VOWELS):
        ax.scatter(
            proto_2d[i, 0],
            proto_2d[i, 1],
            s=300,
            marker="X",
            color=COLORS[v],
            edgecolors="black",
            linewidths=1.2
        )
        ax.text(
            proto_2d[i, 0] + 0.15,
            proto_2d[i, 1] + 0.15,
            f"μ/{v}/",
            fontsize=10,
            fontweight="bold"
        )

    # only wrong test samples
    for i, file_rel in enumerate(files_test):
        if file_rel not in wrong_map:
            continue

        info = wrong_map[file_rel]
        true_v = info["true_label"]
        pred_v = info["predicted_label"]

        x = X_test_2d[i, 0]
        y = X_test_2d[i, 1]

        ax.scatter(
            x, y,
            s=80,
            color=COLORS[true_v],
            edgecolors="black",
            linewidths=0.8
        )
        ax.annotate(
            f'{Path(file_rel).stem}\n{true_v}→{pred_v}',
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_title("Only Misclassified TEST Samples in PCA 2D Space")
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.2f}%)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.2f}%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_root", type=Path)
    parser.add_argument("test_root", type=Path)
    parser.add_argument("--n-fft", type=int, default=512, choices=[512, 1024, 2048])
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=ROOT / "B1/results/testing/predictions.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "B1/results/pca_analysis"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Extract features
    X_train, y_train, files_train, speakers_train, flags_train = extract_dataset_features(
        args.train_root, n_fft=args.n_fft
    )
    X_test, y_test, files_test, speakers_test, flags_test = extract_dataset_features(
        args.test_root, n_fft=args.n_fft
    )

    # Compute prototypes from train
    proto = compute_prototypes(X_train, y_train)

    # PCA fit on TRAIN only
    pca = PCA(n_components=2, random_state=0)
    X_train_2d = pca.fit_transform(X_train)
    X_test_2d = pca.transform(X_test)
    proto_2d = pca.transform(proto)

    explained = pca.explained_variance_ratio_

    # Load misclassified samples from baseline predictions
    wrong_map = load_wrong_predictions(args.predictions_csv, n_fft=args.n_fft)

    # Save figures
    plot_train_pca(
        X_train_2d,
        y_train,
        proto_2d,
        explained,
        args.output_dir / f"pca_train_{args.n_fft}.png"
    )

    plot_test_pca(
        X_test_2d,
        y_test,
        files_test,
        proto_2d,
        explained,
        wrong_map,
        args.output_dir / f"pca_test_{args.n_fft}.png"
    )

    plot_wrong_only_pca(
        X_test_2d,
        files_test,
        wrong_map,
        proto_2d,
        explained,
        args.output_dir / f"pca_test_wrong_only_{args.n_fft}.png"
    )

    print("TRAIN WAV:", len(X_train))
    print("TEST WAV:", len(X_test))
    print("Wrong TEST samples:", len(wrong_map))
    print("N_FFT:", args.n_fft)
    print("Explained variance ratio:")
    print(f"  PC1: {explained[0] * 100:.2f}%")
    print(f"  PC2: {explained[1] * 100:.2f}%")
    print(f"  Total: {(explained[0] + explained[1]) * 100:.2f}%")
    print("Output:", args.output_dir.resolve())


if __name__ == "__main__":
    main()