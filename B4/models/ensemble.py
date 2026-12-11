"""Fixed equal-weight combination of three complementary GMM-HMMs."""
from dataclasses import replace

import numpy as np

from ..config import Config
from .ablation_bakis_hmm import AblationWordHMM


MEMBER_NAMES = ('warp_augmentation', 'pooled_states5', 'warp_cmvn')


def member_configs(base=None):
    base = Config(n_states=3, n_mixes=2, covariance_type='tied') if base is None else base
    raw = replace(base, ensemble=False, n_states=3, n_mixes=2,
                  covariance_type='tied', normalization='none', pooled_covariance=False,
                  covariance_shrinkage=0.0, warp_augmentation=False)
    return (replace(raw, warp_augmentation=True),
            replace(raw, n_states=5, pooled_covariance=True, covariance_shrinkage=0.5),
            replace(raw, warp_augmentation=True, normalization='cmvn'))


def combine_scores(matrices):
    """Z-score within each utterance/model, then use equal fixed weights.

    Input matrices have the same ordered labels. No true labels or fitted
    validation statistics are involved in this transformation.
    """
    normalized = []
    for scores in matrices:
        scores = np.asarray(scores, dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite ensemble component scores')
        scale = np.maximum(scores.std(axis=-1, keepdims=True), 1e-12)
        normalized.append((scores - scores.mean(axis=-1, keepdims=True)) / scale)
    return np.mean(normalized, axis=0)


class EnsembleWordHMM:
    def __init__(self, config):
        self.config = config
        self.members = []

    def fit(self, sequences, labels):
        self.labels = sorted(set(labels))
        self.members = []
        for config in member_configs(self.config):
            factors = (1.0, 0.9, 1.1) if config.warp_augmentation else (1.0,)
            train = [views[(config.normalization, factor)]
                     for factor in factors for views in sequences]
            targets = list(labels) * len(factors)
            self.members.append(AblationWordHMM(config).fit(train, targets))
        return self

    def score_one(self, views):
        scores = [member.score_one(views[(member.config.normalization, 1.0)])
                  for member in self.members]
        combined = combine_scores([[s[label] for label in self.labels] for s in scores])
        return dict(zip(self.labels, map(float, combined)))

    def predict(self, sequences):
        return [max(scores, key=scores.get) for scores in map(self.score_one, sequences)]

    def viterbi(self, views, label):
        # There is no single Viterbi path for an ensemble. Export the raw
        # augmentation member's path, explicitly identified in saved metadata.
        return self.members[0].viterbi(views[('none', 1.0)], label)

    def convergence(self):
        return {f'{name} / {label}': history
                for name, member in zip(MEMBER_NAMES, self.members)
                for label, history in member.convergence().items()}
