"""B1: extract mean FFT magnitude features from the stable vowel region.
Run from repository root: python -m B1.fft_features PATH_TO_WAV
"""
import argparse
from pathlib import Path
import numpy as np
from B1.preprocessing import preprocess_vowel

N_FFT_VALUES = (512, 1024, 2048)
ROOT = Path(__file__).resolve().parents[1]


def frame_fft(frames, n_fft):
    """Return M x N_FFT full magnitude spectra after Hamming windowing."""
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] == 0:
        raise ValueError('Expected a non-empty 2D frame array')
    if not np.all(np.isfinite(frames)):
        raise ValueError('Frames contain invalid samples')
    if n_fft not in N_FFT_VALUES:
        raise ValueError(f'N_FFT must be one of {N_FFT_VALUES}')
    if n_fft < frames.shape[1]:
        raise ValueError('N_FFT must not be smaller than frame length')
    window = np.hamming(frames.shape[1])
    return np.abs(np.fft.fft(frames * window, n=n_fft, axis=1))


def mean_fft_feature(frames, n_fft):
    """Average M frame magnitude spectra into one N_FFT-dimensional vector."""
    return frame_fft(frames, n_fft).mean(axis=0)


def extract_fft_feature(wav_path, n_fft, *, threshold_db=None, min_silence_ms=300):
    """Return the FFT feature of one WAV; caller may audit separately."""
    data = preprocess_vowel(wav_path, threshold_db=threshold_db,
                            min_silence_ms=min_silence_ms)
    return mean_fft_feature(data['frames'], n_fft)


def main():
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav_path', type=Path)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'B1/results/fft_demo')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    data = preprocess_vowel(args.wav_path)
    frames = data['frames']
    fs = data['sample_rate']
    print('File:', args.wav_path)
    print('Speech bounds (s):', data['speech_bounds'])
    print('Stable bounds (s):', data['stable_bounds'])
    print('Frames shape:', frames.shape)
    print('Flags:', ', '.join(data['flags']) or 'OK')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    features = {}
    for ax, n_fft in zip(axes, N_FFT_VALUES):
        spectra = frame_fft(frames, n_fft)
        feature = spectra.mean(axis=0)
        features[f'fft_{n_fft}'] = feature
        print(f'N_FFT={n_fft}: frame FFT shape={spectra.shape}, feature shape={feature.shape}')
        # Full vector retained for recognition; only nonnegative frequencies plotted.
        freq = np.arange(n_fft // 2 + 1) * fs / n_fft
        ax.plot(freq, feature[:n_fft // 2 + 1])
        ax.set_title(f'Mean magnitude spectrum — N_FFT={n_fft}')
        ax.set_ylabel('Magnitude')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Frequency (Hz)')
    fig.tight_layout()
    prefix = f'{args.wav_path.parent.name}_{args.wav_path.stem}'
    np.savez(args.output_dir / f'{prefix}_fft.npz', **features)
    fig.savefig(args.output_dir / f'{prefix}_fft.png', dpi=150)
    print('Output:', args.output_dir)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()