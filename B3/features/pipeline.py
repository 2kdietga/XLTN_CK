from .mfcc import MFCCExtractor
from .delta import DeltaFeatures

class FeaturePipeline:
    """Stateless feature chain. Future train-fitted transforms can be added per CV fold."""
    def __init__(self, config):
        self.extractor = MFCCExtractor(n_mfcc=13, frame_ms=config.frame_ms,
                                       hop_ms=config.hop_ms, n_fft=config.n_fft,
                                       n_mels=config.n_mels)
        self.delta = DeltaFeatures(config.n_features, config.delta_width)

    def transform(self, signal, sample_rate):
        return self.delta.transform(self.extractor.transform(signal, sample_rate))
