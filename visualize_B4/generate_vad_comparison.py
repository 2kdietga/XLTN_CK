"""Create slide-ready waveform plots for one identical B4 recording."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from common.silence_removal import read_wav_file, split_speech_silence
from common.b4_silence_removal import trim_b4_word


OUTPUT = Path(__file__).resolve().parent
WAV = ROOT / 'data' / 'data_4' / 'train' / 'P' / 'P43.wav'


def draw_waveform(signal, sample_rate, destination, title, retained=None,
                  subtitle=None):
    time = np.arange(len(signal), dtype=np.float64) / sample_rate
    fig, ax = plt.subplots(figsize=(12, 4.2), layout='constrained')
    ax.plot(time, signal, color='#244a73', linewidth=0.55)
    if retained:
        for index, (start, end) in enumerate(retained):
            ax.axvspan(start, end, color='#79bd8f', alpha=0.28,
                       label='speech kept' if index == 0 else None)
        ax.legend(loc='upper right', frameon=False)
    ax.axhline(0, color='#444444', linewidth=0.5, alpha=0.5)
    ax.set_title(title, fontsize=15, pad=12)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude (normalized)')
    ax.set_xlim(0, max(len(signal) / sample_rate, 1e-3))
    ax.grid(axis='x', alpha=0.18)
    if subtitle:
        fig.text(0.01, -0.03, subtitle, fontsize=9, color='#444444')
    fig.savefig(destination, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    if not WAV.is_file():
        raise FileNotFoundError(f'Expected B4 sample not found: {WAV}')

    sample_rate, waveform = read_wav_file(WAV)
    if sample_rate != 16000:
        raise ValueError(f'B4 Silero requires 16 kHz audio; got {sample_rate}')

    silero = trim_b4_word(
        waveform, sample_rate, threshold=0.2, pad_ms=40.0, region='primary')
    otsu = split_speech_silence(waveform, sample_rate)
    if len(otsu.speech_audio) == 0:
        raise ValueError('Otsu returned an empty speech waveform')

    source_note = (
        'Speaker P · P43.wav · nhãn Sáu · từ bắt đầu bằng phụ âm xát /s/'
    )
    draw_waveform(
        waveform, sample_rate, OUTPUT / '00_original_waveform.png',
        'Waveform gốc — trước mọi phương pháp cắt', subtitle=source_note)
    draw_waveform(
        waveform, sample_rate, OUTPUT / '01_silero_before.png',
        'Silero VAD — waveform trước khi cắt',
        retained=[(silero.start_s, silero.end_s)], subtitle=source_note)
    draw_waveform(
        silero.audio, sample_rate, OUTPUT / '02_silero_after.png',
        'Silero VAD — waveform sau khi cắt primary region',
        subtitle=f'{source_note} · retained {silero.duration_s:.2f} s')
    draw_waveform(
        waveform, sample_rate, OUTPUT / '03_otsu_before.png',
        'Otsu trên log short-time energy — waveform trước khi cắt',
        retained=otsu.speech_segments,
        subtitle=f'{source_note} · threshold {otsu.threshold_db:.1f} dB')
    draw_waveform(
        otsu.speech_audio, sample_rate, OUTPUT / '04_otsu_after.png',
        'Otsu — các đoạn speech sau khi nối',
        subtitle=(f'{source_note} · {len(otsu.speech_segments)} speech segments · '
                  f'{len(otsu.speech_audio) / sample_rate:.2f} s'))

    notes = [
        f'Input WAV: {WAV.relative_to(ROOT)}',
        f'Sample rate: {sample_rate} Hz; input samples: {len(waveform)}',
        f'Silero primary crop: {silero.start_s:.3f}s–{silero.end_s:.3f}s '
        f'({silero.duration_s:.3f}s), padding 40 ms, threshold 0.20',
        f'Otsu threshold: {otsu.threshold_db:.3f} dB; '
        f'speech segments: {otsu.speech_segments}',
        f'Otsu output duration after joining segments: '
        f'{len(otsu.speech_audio) / sample_rate:.3f}s',
        'Both methods received the same mono, DC-removed, peak-normalized waveform.',
        'The low-amplitude onset before the Otsu boundary may include initial /s/ frication; verify by listening because waveform amplitude alone cannot identify phonemes.',
    ]
    (OUTPUT / 'caption_notes.txt').write_text('\n'.join(notes) + '\n', encoding='utf-8')
    for image in sorted(OUTPUT.glob('0*_*.png')):
        print(image)


if __name__ == '__main__':
    main()
