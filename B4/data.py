from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common.dataset import load_word_dataset
from common.b4_silence_removal import process_b4_word
from .features import FeaturePipeline


def load_word_metadata(root, labels_csv='data/data_4/labels.csv'):
    """Load B4 word files through the shared common dataset loader."""
    rows = load_word_dataset(root, labels_csv)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f'No labeled word WAV files found under {root}')
    frame['path'] = frame['path'].map(Path)
    frame['speaker'] = frame['speaker'].astype(str)
    frame['label'] = frame['label'].astype(str)
    return frame.reset_index(drop=True)


def extract_speech(path, config=None):
    """Extract a B4 word with its own Silero VAD segmenter."""
    options = {} if config is None else dict(
        threshold=config.vad_threshold, pad_ms=config.vad_pad_ms,
        region=config.vad_region)
    segment = process_b4_word(path, **options)
    if config is not None and config.denoise_strength:
        from .features.denoise import denoise_segment
        return denoise_segment(segment, config.denoise_strength), segment.sample_rate
    return segment.audio, segment.sample_rate


def build_features(df, config):
    """Build MFCC + delta features after B4 Silero trimming."""
    pipeline = FeaturePipeline(config)
    features = []
    for row in df.itertuples(index=False):
        speech, sr = extract_speech(row.path, config)
        features.append(pipeline.transform(speech, sr))
    return features


def feature_key(config, df):
    """Key raw feature cache by recordings and all feature extraction options."""
    return (tuple(str(path) for path in df['path']), 16000,
            config.n_features, config.frame_ms, config.hop_ms, config.n_fft,
            config.n_mels, config.fmax, config.pre_emphasis, config.drop_c0,
            config.delta_width, config.normalization, config.cmn_strength,
            config.vad_threshold, config.vad_pad_ms, config.vad_region, config.vtln_factor,
            config.denoise_strength)


def scale_sequences(train, other, enabled):
    """Fit a fresh scaler on train frames only for each CV fold."""
    if not enabled:
        return train, other, None
    scaler = StandardScaler().fit(np.concatenate(train, axis=0))
    return ([scaler.transform(x) for x in train],
            [scaler.transform(x) for x in other], scaler)
