"""Conservative spectral subtraction using only the current file's silence."""
import librosa
import numpy as np


def denoise_segment(segment, strength=1.):
    sr = segment.sample_rate
    length, hop, fft = round(sr*.025), round(sr*.010), 512
    margin = round(sr*.080)
    outside = (segment.waveform[:max(0, segment.start_sample-margin)],
               segment.waveform[min(len(segment.waveform), segment.end_sample+margin):])
    spectra = []
    for samples in outside:
        if len(samples) >= fft:
            spectrum = librosa.stft(samples, n_fft=fft, hop_length=hop,
                                    win_length=length, window='hamming', center=False)
            spectra.append(abs(spectrum)**2)
    if not spectra:
        return segment.audio.copy()
    noise = np.median(np.concatenate(spectra,axis=1),axis=1,keepdims=True) / np.log(2.)
    spectrum = librosa.stft(segment.audio, n_fft=fft, hop_length=hop,
                            win_length=length, window='hamming', center=True)
    power = abs(spectrum)**2
    gain = np.sqrt(np.maximum(1-strength*noise/np.maximum(power,1e-20), .1))
    return librosa.istft(spectrum*gain, n_fft=fft, hop_length=hop, win_length=length,
                         window='hamming', center=True, length=len(segment.audio))
