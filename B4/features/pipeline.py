import numpy as np
from .mfcc import MFCCExtractor
from .delta import DeltaFeatures

class FeaturePipeline:
    """Stateless feature chain. Future train-fitted transforms can be added per CV fold."""
    def __init__(self, config):
        self.config = config
        self.extractor = MFCCExtractor(n_mfcc=13, frame_ms=config.frame_ms,
                                       hop_ms=config.hop_ms, n_fft=config.n_fft,
                                       n_mels=config.n_mels, warp=config.vtln_factor, fmax=config.fmax)
        self.delta = DeltaFeatures(config.n_features, config.delta_width)

    def transform(self, signal, sample_rate):
        signal = np.asarray(signal, dtype=np.float64)
        if self.config.pre_emphasis > 0.0:
            signal = np.append(signal[0], signal[1:] - self.config.pre_emphasis * signal[:-1])
        mfcc = self.extractor.transform(signal, sample_rate)
        if self.config.normalization == 'c0':
            mfcc[:, 0] -= mfcc[:, 0].mean()
        elif self.config.normalization in ('cmn', 'cmvn'):
            mean = mfcc.mean(axis=0, keepdims=True)
            mfcc = mfcc - self.config.cmn_strength * mean
            if self.config.normalization == 'cmvn':
                # A short nearly constant coefficient must not amplify noise.
                mfcc = mfcc / np.maximum(mfcc.std(axis=0, keepdims=True), 0.1)
        if self.config.drop_c0:
            mfcc = mfcc[:, 1:]
        result = self.delta.transform(mfcc)
        if result.shape[1] != self.config.feature_dimension:
            raise AssertionError('Feature dimension mismatch')
        return result
