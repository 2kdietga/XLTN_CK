import numpy as np
import librosa

class DeltaFeatures:
    def __init__(self, n_features=13, width=5):
        if n_features not in (13, 26, 39):
            raise ValueError('Expected 13, 26 or 39 dimensions')
        self.n_features, self.width = n_features, width

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.n_features == 13:
            return x
        # librosa delta needs an odd window not exceeding sequence length.
        width = min(self.width, x.shape[0] if x.shape[0] % 2 else x.shape[0] - 1)
        if width < 3:
            raise ValueError('Too few frames for delta features')
        d1 = librosa.feature.delta(x.T, width=width, order=1, mode='nearest').T
        if self.n_features == 26:
            return np.concatenate((x, d1), axis=1)
        d2 = librosa.feature.delta(x.T, width=width, order=2, mode='nearest').T
        return np.concatenate((x, d1, d2), axis=1)
