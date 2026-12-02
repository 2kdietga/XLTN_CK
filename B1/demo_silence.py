# -*- coding: utf-8 -*-
"""Quick demo for the shared common.silence_removal module.

Run from the XLTN_CK project root:
    python -m B1.demo_silence "path/to/a.wav"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.silence_removal import process_wav, read_wav_file, save_audio


def main():
    parser = argparse.ArgumentParser(description="Demo Speech/Silence segmentation")
    parser.add_argument("wav_path", help="Path to an input WAV file")
    parser.add_argument("--threshold-db", type=float, default=None,
                        help="Fixed Log-STE threshold; omit to use Otsu")
    parser.add_argument("--frame-ms", type=float, default=25.0)
    parser.add_argument("--min-silence-ms", type=float, default=300.0)
    parser.add_argument("--min-speech-ms", type=float, default=50.0)
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional output WAV path")
    args = parser.parse_args()

    wav_path = Path(args.wav_path)
    result = process_wav(
        wav_path,
        threshold_db=args.threshold_db,
        frame_ms=args.frame_ms,
        min_silence_ms=args.min_silence_ms,
        min_speech_ms=args.min_speech_ms,
    )

    print("\n--- SEGMENTATION RESULT ---")
    print(f"File            : {wav_path}")
    print(f"Sample rate     : {result.sample_rate} Hz")
    print(f"Threshold       : {result.threshold_db:.3f} dB")
    print(f"Frame           : {result.frame_ms:g} ms")
    print(f"Min silence gap : {result.min_silence_ms:g} ms")
    print(f"Min speech      : {result.min_speech_ms:g} ms")
    print(f"Speech segments : {len(result.speech_segments)}")
    for index, (start, end) in enumerate(result.speech_segments, start=1):
        print(f"  {index}. {start:.3f}s -> {end:.3f}s ({end-start:.3f}s)")

    output_path = args.output or (Path(__file__).resolve().parents[1]
                                  / "B1" / "results" / "preprocessing"
                                  / wav_path.parent.name
                                  / (wav_path.stem + "_speech_only.wav"))
    if result.speech_audio.size:
        save_audio(output_path, result.speech_audio, result.sample_rate)
        print(f"Speech-only WAV : {output_path}")
    else:
        print("Không phát hiện Speech; không tạo file output.")

    # Plot original waveform and Log-STE on separate y-axes.
    plot_fs, original_signal = read_wav_file(wav_path)
    time_audio = np.arange(original_signal.size) / plot_fs
    frame_times = result.frame_start_samples / result.sample_rate
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_audio, original_signal, color="0.45", linewidth=0.7,
            alpha=0.65, label="Input waveform")
    ax2 = ax.twinx()
    ax2.plot(frame_times, result.log_ste_db, color="darkorange",
             linewidth=1.3, label="Log-STE (dB)")
    ax2.axhline(result.threshold_db, color="purple", linestyle="--",
                label=f"Threshold {result.threshold_db:.2f} dB")
    for start, end in result.speech_segments:
        ax.axvspan(start, end, alpha=0.18, color="green")
    ax.set_title("Speech regions (green) and Log-STE threshold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax2.set_ylabel("Log-STE (dB)")
    ax2.grid(alpha=0.2)
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    if handles1 or handles2:
        ax2.legend(handles1 + handles2, labels1 + labels2, loc="best")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
