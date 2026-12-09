

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature


ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-12


# =====================================================
# 1. L2 NORMALIZATION
# =====================================================

def l2_normalize(feature):
    """
    X_normalized = X / ||X||2
    """

    feature = np.asarray(feature, dtype=np.float64)

    if not np.all(np.isfinite(feature)):
        raise ValueError("Feature contains invalid values")

    norm = np.linalg.norm(feature, ord=2)

    if norm < EPS:
        raise ValueError("Cannot normalize a zero vector")

    normalized = feature / norm

    return normalized, norm


# =====================================================
# 2. PLOT ANALYSIS
# =====================================================

def plot_l2_analysis(
    original,
    normalized,
    original_norm,
    sample_rate,
    n_fft,
    output_path,
    file_name,
    baseline_prediction=None
):

    bins = n_fft // 2 + 1

    frequencies = (
        np.arange(bins) * sample_rate / n_fft
    )

    raw = original[:bins]
    norm_feature = normalized[:bins]

    # Normalize each curve by its maximum
    # FOR DISPLAY ONLY, to compare spectral shape.
    raw_shape = raw / max(np.max(raw), EPS)
    normalized_shape = (
        norm_feature / max(np.max(norm_feature), EPS)
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9)
    )

    title = f"L2 NORMALIZATION ANALYSIS - {file_name}"

    if baseline_prediction:
        title += f" | Baseline prediction: /{baseline_prediction}/"

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    # -------------------------------------------------
    # A. ORIGINAL FFT VECTOR
    # -------------------------------------------------

    ax = axes[0, 0]

    ax.plot(
        frequencies,
        raw,
        linewidth=1.2
    )

    ax.set_title("A. Original Mean FFT Feature")

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")

    ax.grid(alpha=0.3)

    # -------------------------------------------------
    # B. L2 NORMALIZED FFT VECTOR
    # -------------------------------------------------

    ax = axes[0, 1]

    ax.plot(
        frequencies,
        norm_feature,
        linewidth=1.2
    )

    ax.set_title("B. L2 Normalized FFT Feature")

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized magnitude")

    ax.grid(alpha=0.3)

    # -------------------------------------------------
    # C. SPECTRAL SHAPE COMPARISON
    # -------------------------------------------------

    ax = axes[1, 0]

    ax.plot(
        frequencies,
        raw_shape,
        linewidth=1.6,
        label="Before L2"
    )

    ax.plot(
        frequencies,
        normalized_shape,
        linestyle="--",
        linewidth=1.6,
        label="After L2"
    )

    ax.set_title(
        "C. Relative Spectral Shape Comparison"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative magnitude")

    ax.grid(alpha=0.3)
    ax.legend()

    # -------------------------------------------------
    # D. VECTOR NORM COMPARISON
    # -------------------------------------------------

    ax = axes[1, 1]

    values = [
        original_norm,
        np.linalg.norm(normalized)
    ]

    bars = ax.bar(
        ["Before L2", "After L2"],
        values
    )

    ax.set_title("D. L2 Vector Norm Comparison")

    ax.set_ylabel("L2 Norm")

    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    fig.text(
        0.5,
        0.01,
        "L2 Normalization: X' = X / ||X||2",
        ha="center",
        fontsize=11
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.95]
    )

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# 3. SAVE FEATURE CSV
# =====================================================

def save_feature_csv(
    output_path,
    original,
    normalized,
    n_fft,
    sample_rate
):

    bins = n_fft // 2 + 1

    frequencies = (
        np.arange(bins) * sample_rate / n_fft
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "frequency_hz",
            "original_fft",
            "l2_normalized_fft"
        ])

        for i in range(bins):
            writer.writerow([
                frequencies[i],
                original[i],
                normalized[i]
            ])


# =====================================================
# 4. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "wav_path",
        type=Path
    )

    parser.add_argument(
        "--n-fft",
        type=int,
        choices=N_FFT_VALUES,
        default=512
    )

    parser.add_argument(
        "--baseline-pred",
        type=str,
        default=None
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "B1/results/l2_demo"
    )

    args = parser.parse_args()

    if not args.wav_path.is_file():
        raise FileNotFoundError(args.wav_path)

    # STEP 1: Preprocess WAV
    data = preprocess_vowel(args.wav_path)

    sample_rate = data["sample_rate"]
    frames = data["frames"]

    if sample_rate != 16000:
        raise ValueError("Expected 16000 Hz")

    # STEP 2: Extract mean FFT feature
    original = mean_fft_feature(
        frames,
        args.n_fft
    )

    # STEP 3: Apply L2 normalization
    normalized, original_norm = l2_normalize(
        original
    )

    # STEP 4: Create output directory
    output_dir = args.output_dir
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = (
        f"{args.wav_path.parent.name}_"
        f"{args.wav_path.stem}"
    )

    image_path = (
        output_dir / f"{prefix}_l2_analysis.png"
    )

    csv_path = (
        output_dir / f"{prefix}_l2_features.csv"
    )

    # STEP 5: Plot
    plot_l2_analysis(
        original=original,
        normalized=normalized,
        original_norm=original_norm,
        sample_rate=sample_rate,
        n_fft=args.n_fft,
        output_path=image_path,
        file_name=args.wav_path.name,
        baseline_prediction=args.baseline_pred
    )

    # STEP 6: Save data
    save_feature_csv(
        csv_path,
        original,
        normalized,
        args.n_fft,
        sample_rate
    )

    # STEP 7: Print results
    print("\n========== L2 NORMALIZATION ==========")

    print("File:", args.wav_path)
    print("True vowel:", args.wav_path.stem)
    print("Baseline prediction:", args.baseline_pred)

    print("Sample rate:", sample_rate)
    print("N_FFT:", args.n_fft)
    print("Frames:", len(frames))

    print("Feature dimension:", len(original))

    print(
        "Norm before L2:",
        f"{original_norm:.8f}"
    )

    print(
        "Norm after L2:",
        f"{np.linalg.norm(normalized):.8f}"
    )

    print("\nSaved:")
    print(image_path.resolve())
    print(csv_path.resolve())


if __name__ == "__main__":
    main()
