from pathlib import Path
import numpy as np
from common.audio import load_audio
from common.dataset import load_vowel_dataset
from common.silence_removal import process_wav
from .features import FeaturePipeline


def load_metadata(root):
    df = load_vowel_dataset(root)
    if df.empty:
        raise ValueError(f'No vowel WAV files under {root}')
    return df.reset_index(drop=True)


def extract_speech(path, min_speech_ms=0.0):
    signal, sr = load_audio(path)
    seg = process_wav(path, min_speech_ms=min_speech_ms)
    if not seg.speech_segments:
        raise ValueError(f'No speech found in {path}')
    start, end = max(seg.speech_segments, key=lambda pair: pair[1]-pair[0])
    # SegmentationResult speech_segments are seconds, not sample indices.
    speech = signal[max(0, int(round(start*sr))):min(len(signal), int(round(end*sr)))]
    return speech, sr


def extract_one(path, pipeline, min_speech_ms=0.0):
    speech, sr = extract_speech(path, min_speech_ms)
    return pipeline.transform(speech, sr)


def build_features(df, config):
    pipeline = FeaturePipeline(config)
    return [extract_one(row.path, pipeline) for row in df.itertuples(index=False)]
