from common.dataset import load_vowel_dataset
from common.silence_removal import process_wav
import numpy as np
from sklearn.preprocessing import StandardScaler
from .features import FeaturePipeline


def load_metadata(root):
    df = load_vowel_dataset(root)
    if df.empty:
        raise ValueError(f'No vowel WAV files under {root}')
    return df.reset_index(drop=True)


def extract_speech(path, min_speech_ms=0.0):
    """Return the longest speech region from the normalized segmenter waveform."""
    seg = process_wav(path, min_speech_ms=min_speech_ms)
    if not seg.speech_segments:
        raise ValueError(f'No speech found in {path}')
    index = max(range(len(seg.speech_chunks)), key=lambda i: len(seg.speech_chunks[i]))
    return seg.speech_chunks[index].copy(), seg.sample_rate


def extract_one(path, pipeline, min_speech_ms=0.0):
    speech, sr = extract_speech(path, min_speech_ms)
    return pipeline.transform(speech, sr)


def build_features(df, config):
    pipeline = FeaturePipeline(config)
    return [extract_one(row.path, pipeline) for row in df.itertuples(index=False)]


def feature_key(config, df=None):
    """Only values that change raw MFCC and delta matrices belong in this key."""
    paths = tuple(str(path) for path in df['path']) if df is not None else ()
    return (paths, 16000, config.n_features, config.frame_ms, config.hop_ms,
            config.n_fft, config.n_mels, config.pre_emphasis, config.drop_c0,
            config.delta_width if config.n_features > 13 else None)


def scale_sequences(train, other, enabled):
    """Fit on train frames only; keep a fresh scaler for each CV fold."""
    if not enabled:
        return train, other, None
    scaler = StandardScaler().fit(np.concatenate(train, axis=0))
    return ([scaler.transform(x) for x in train],
            [scaler.transform(x) for x in other], scaler)
