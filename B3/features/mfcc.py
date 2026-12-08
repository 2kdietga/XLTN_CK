import numpy as np
from common.mfcc import extract_mfcc

class MFCCExtractor:
    def __init__(self, n_mfcc=13, frame_ms=25., hop_ms=10., n_fft=512, n_mels=40):
        self.params = dict(n_mfcc=n_mfcc, frame_ms=frame_ms, hop_ms=hop_ms,
                           n_fft=n_fft, n_mels=n_mels)

    def transform(self, signal, sample_rate):
        x = np.asarray(extract_mfcc(signal, sample_rate, **self.params), dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or not np.isfinite(x).all():
            raise ValueError('Invalid MFCC matrix')
        return x
