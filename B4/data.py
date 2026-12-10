from pathlib import Path

import pandas as pd

from common.dataset import load_word_dataset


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
