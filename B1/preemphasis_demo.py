
"""
B1: Visualize Pre-emphasis on a misclassified vowel WAV.

Processing:
1. Load original WAV.
2. Remove silence using existing B1 preprocessing.
3. Extract stable middle-third speech.
4. Apply Pre-emphasis continuously.
5. Split into 25 ms frames.
6. Compare waveform, mean FFT spectrum and filter response.

Run:
python -m B1.preemphasis_demo WAV_PATH --baseline-pred i
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from B1.preprocessing import preprocess_vowel
from B1.fft_features import N_FFT_VALUES, mean_fft_feature


ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-12


# =====================================================
# 1. PRE-EMPHASIS
# =====================================================

def pre_emphasis(signal, alpha=0.97):
    """
    y[n] = x[n] - alpha * x[n-1]

    Apply continuously to the speech signal,
    NOT independently to each frame.
    """

    signal = np.asarray(signal, dtype=np.float64)

    if not 0 <= alpha < 1:
        raise ValueError("Alpha must be in [0, 1)")

    if len(signal) == 0:
        return signal.copy()

    output = np.empty_like(signal)

    output[0] = signal[0]

    output[1:] = (
        signal[1:] - alpha * signal[:-1]
    )

    return output


# =====================================================
# 2. SPECTRUM
# =====================================================

def to_db(magnitude):
    return 20 * np.log10(
        np.maximum(magnitude, EPS)
    )


def get_mean_spectrum(frames, n_fft):
    """
    Use the exact FFT feature extraction
    function already used in B1.
    """

    return mean_fft_feature(frames, n_fft)


# =====================================================
# 3. FREQUENCY RESPONSE
# =====================================================

def get_filter_response(sample_rate, alpha):

    omega = np.linspace(0, np.pi, 1024)

    # H(e^jw) = 1 - alpha * e^(-jw)
    response = np.abs(
        1 - alpha * np.exp(-1j * omega)
    )

    response_db = to_db(response)

    frequencies = (
        omega * sample_rate / (2 * np.pi)
    )

    return frequencies, response_db


# =====================================================
# 4. PLOT COMPARISON
# =====================================================

def plot_comparison(
    original_frames,
    emphasized_frames,
    sample_rate,
    n_fft,
    alpha,
    output_path,
    file_name,
    baseline_prediction=None
):

    # First frame for waveform illustration
    original_frame = original_frames[0]
    emphasized_frame = emphasized_frames[0]

    time_ms = (
        np.arange(len(original_frame))
        / sample_rate * 1000
    )

    # Mean FFT across all frames
    spectrum_before = get_mean_spectrum(
        original_frames, n_fft
    )

    spectrum_after = get_mean_spectrum(
        emphasized_frames, n_fft
    )

    positive_bins = n_fft // 2 + 1

    frequencies = (
        np.arange(positive_bins)
        * sample_rate / n_fft
    )

    before_db = to_db(
        spectrum_before[:positive_bins]
    )

    after_db = to_db(
        spectrum_after[:positive_bins]
    )

    # Theoretical filter response
    filter_freq, filter_db = get_filter_response(
        sample_rate, alpha
    )

    # Create figure
    fig, axes = plt.subplots(
        3, 1,
        figsize=(13, 10)
    )

    title = (
        f"PRE-EMPHASIS ANALYSIS - {file_name}"
    )

    if baseline_prediction:
        title += (
            f" | Baseline prediction: "
            f"/{baseline_prediction}/"
        )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    # -------------------------------------------------
    # A. WAVEFORM
    # -------------------------------------------------

    ax = axes[0]

    ax.plot(
        time_ms,
        original_frame,
        label="Before Pre-emphasis",
        linewidth=1.2
    )

    ax.plot(
        time_ms,
        emphasized_frame,
        label="After Pre-emphasis",
        linewidth=1.2
    )

    ax.set_title(
        "A. Waveform comparison (first 25-ms frame)"
    )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")

    ax.grid(alpha=0.3)
    ax.legend()

    # -------------------------------------------------
    # B. FFT SPECTRUM
    # -------------------------------------------------

    ax = axes[1]

    ax.plot(
        frequencies,
        before_db,
        label="Before Pre-emphasis",
        linewidth=1.5
    )

    ax.plot(
        frequencies,
        after_db,
        label="After Pre-emphasis",
        linewidth=1.5
    )

    ax.set_title(
        f"B. Mean FFT Spectrum - N_FFT={n_fft}"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")

    ax.set_xlim(0, sample_rate / 2)

    ax.grid(alpha=0.3)
    ax.legend()

    # -------------------------------------------------
    # C. FILTER FREQUENCY RESPONSE
    # -------------------------------------------------

    ax = axes[2]

    ax.plot(
        filter_freq,
        filter_db,
        linewidth=1.6,
        label=f"Alpha = {alpha}"
    )

    ax.set_title(
        "C. Pre-emphasis Filter Frequency Response"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")

    ax.set_xlim(0, sample_rate / 2)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# 5. OVERLAY SPECTRUM
# =====================================================

def plot_overlay_spectrum(
    original_frames,
    emphasized_frames,
    sample_rate,
    n_fft,
    output_path,
    file_name
):

    before = get_mean_spectrum(
        original_frames, n_fft
    )

    after = get_mean_spectrum(
        emphasized_frames, n_fft
    )

    bins = n_fft // 2 + 1

    frequencies = (
        np.arange(bins)
        * sample_rate / n_fft
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.plot(
        frequencies,
        to_db(before[:bins]),
        linewidth=1.6,
        label="Before Pre-emphasis"
    )

    ax.plot(
        frequencies,
        to_db(after[:bins]),
        linewidth=1.6,
        label="After Pre-emphasis"
    )

    ax.set_title(
        f"Mean FFT Spectrum Before vs After - {file_name}"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")

    ax.set_xlim(0, sample_rate / 2)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# 6. MAIN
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
        "--alpha",
        type=float,
        default=0.97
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
        default=ROOT / "B1/results/preemphasis_demo"
    )

    parser.add_argument(
        "--min-silence-ms",
        type=float,
        default=300
    )

    parser.add_argument(
        "--min-speech-ms",
        type=float,
        default=50
    )

    args = parser.parse_args()

    if not args.wav_path.is_file():
        raise FileNotFoundError(
            f"WAV not found: {args.wav_path}"
        )

    # -------------------------------------------------
    # STEP 1: ORIGINAL PREPROCESSING
    # -------------------------------------------------

    data = preprocess_vowel(
        args.wav_path,
        min_silence_ms=args.min_silence_ms,
        min_speech_ms=args.min_speech_ms
    )

    sample_rate = data["sample_rate"]

    if sample_rate != 16000:
        raise ValueError(
            "Expected sample rate: 16000 Hz"
        )

    original_frames = data["frames"]

    # Continuous stable speech before framing
    stable_audio = np.asarray(
        data["stable_audio"],
        dtype=np.float64
    )

    # -------------------------------------------------
    # STEP 2: ALIGN AUDIO WITH COMPLETE FRAMES
    # -------------------------------------------------

    frame_count = original_frames.shape[0]
    frame_length = original_frames.shape[1]

    usable_length = (
        frame_count * frame_length
    )

    stable_audio = stable_audio[:usable_length]

    if len(stable_audio) != usable_length:
        raise ValueError(
            "Stable audio and FFT frames do not match"
        )

    # -------------------------------------------------
    # STEP 3: APPLY PRE-EMPHASIS CONTINUOUSLY
    # -------------------------------------------------

    emphasized_audio = pre_emphasis(
        stable_audio,
        alpha=args.alpha
    )

    # -------------------------------------------------
    # STEP 4: SPLIT INTO 25-ms FRAMES
    # -------------------------------------------------

    emphasized_frames = emphasized_audio.reshape(
        frame_count,
        frame_length
    )

    # -------------------------------------------------
    # STEP 5: SAVE IMAGES
    # -------------------------------------------------

    output_dir = args.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    prefix = (
        f"{args.wav_path.parent.name}_"
        f"{args.wav_path.stem}"
    )

    combined_path = (
        output_dir
        / f"{prefix}_preemphasis_analysis.png"
    )

    overlay_path = (
        output_dir
        / f"{prefix}_spectrum_overlay.png"
    )

    plot_comparison(
        original_frames=original_frames,
        emphasized_frames=emphasized_frames,
        sample_rate=sample_rate,
        n_fft=args.n_fft,
        alpha=args.alpha,
        output_path=combined_path,
        file_name=args.wav_path.name,
        baseline_prediction=args.baseline_pred
    )

    plot_overlay_spectrum(
        original_frames,
        emphasized_frames,
        sample_rate,
        args.n_fft,
        overlay_path,
        args.wav_path.name
    )

    # -------------------------------------------------
    # STEP 6: PRINT INFORMATION
    # -------------------------------------------------

    print("\n========== PRE-EMPHASIS ANALYSIS ==========")

    print("File:", args.wav_path)

    print("True vowel:", args.wav_path.stem)

    print(
        "Baseline prediction:",
        args.baseline_pred or "Not specified"
    )

    print("Sample rate:", sample_rate)

    print("Alpha:", args.alpha)

    print("Speech bounds:", data["speech_bounds"])

    print("Stable bounds:", data["stable_bounds"])

    print("Original frames:", original_frames.shape)

    print("Emphasized frames:", emphasized_frames.shape)

    print("N_FFT:", args.n_fft)

    print("Flags:", data["flags"] or "OK")

    print("\nSaved images:")

    print(combined_path.resolve())

    print(overlay_path.resolve())


if __name__ == "__main__":
    main()
