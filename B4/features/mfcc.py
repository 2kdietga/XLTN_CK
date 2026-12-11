import numpy as np
from common.mfcc import extract_mfcc

class MFCCExtractor:
    def __init__(self, n_mfcc=13, frame_ms=25., hop_ms=10., n_fft=512, n_mels=40, warp=1.0, fmax=None):
        self.warp = warp
        self.fmax = fmax
        self.params = dict(n_mfcc=n_mfcc, frame_ms=frame_ms, hop_ms=hop_ms,
                           n_fft=n_fft, n_mels=n_mels)

    def transform(self, signal, sample_rate):
        if self.warp == 1.0 and self.fmax is None:
            x = np.asarray(extract_mfcc(signal, sample_rate, **self.params), dtype=np.float64)
        else:
            import librosa
            p = self.params
            length = round(sample_rate*p['frame_ms']/1000)
            hop = round(sample_rate*p['hop_ms']/1000)
            frames = librosa.util.frame(np.asarray(signal), frame_length=length, hop_length=hop)
            power = abs(np.fft.rfft(frames*np.hamming(length)[:,None], n=p['n_fft'], axis=0))**2
            frequencies = np.linspace(0, sample_rate/2, len(power))
            pivot = .8*frequencies[-1]
            source = np.interp(frequencies, [0,pivot,frequencies[-1]],
                               [0,self.warp*pivot,frequencies[-1]])
            warped = np.stack([np.interp(source,frequencies,column) for column in power.T],axis=1)
            mel = librosa.feature.melspectrogram(S=warped, sr=sample_rate,
                    n_fft=p['n_fft'], n_mels=p['n_mels'], htk=False, norm='slaney', fmax=self.fmax)
            x = librosa.feature.mfcc(S=librosa.power_to_db(mel,ref=1.,top_db=None),
                    n_mfcc=p['n_mfcc'],dct_type=2,norm='ortho').T
        if x.ndim != 2 or x.shape[0] == 0 or not np.isfinite(x).all():
            raise ValueError('Invalid MFCC matrix')
        return x
