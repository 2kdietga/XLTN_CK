import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from B4.config import Config
from B4.models.ablation_bakis_hmm import AblationBakisHMM
from B4.models.fast_gmm_hmm import FastGMMHMM
from hmmlearn.hmm import GMMHMM


class CovarianceShrinkageTest(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_skipping_unused_kmeans_preserves_fit(self):
        rng = np.random.default_rng(12)
        sequences = [rng.normal(size=(40, 4)) for _ in range(6)]
        config = Config(n_states=3, n_mixes=2, covariance_type='tied', n_iter=4)
        fast = AblationBakisHMM(config).fit(sequences)
        with patch.object(FastGMMHMM, '_init', GMMHMM._init):
            reference = AblationBakisHMM(config).fit(sequences)
        for name in ('means_', 'weights_', 'covars_', 'transmat_', 'startprob_'):
            np.testing.assert_allclose(getattr(fast.model, name), getattr(reference.model, name))
        self.assertAlmostEqual(fast.score(sequences[0]), reference.score(sequences[0]), places=8)

    @threadpool_limits.wrap(limits=1)
    def test_finite_scores_and_positive_covariances(self):
        rng = np.random.default_rng(42)
        sequences = [rng.normal(size=(40, 4)) for _ in range(8)]
        config = Config(n_states=3, n_mixes=2, covariance_type='tied',
                        covariance_shrinkage=0.2, n_iter=5)
        fitted = AblationBakisHMM(config).fit(sequences)
        self.assertTrue(np.isfinite(fitted.score(rng.normal(size=(35, 4)))))
        self.assertGreater(np.linalg.eigvalsh(fitted.model.covars_).min(), 0)
        self.assertTrue(np.allclose(fitted.model.transmat_.sum(axis=1), 1))
        self.assertTrue(np.all(fitted.model.transmat_[np.tril_indices(3, -1)] == 0))

    @threadpool_limits.wrap(limits=1)
    def test_full_shrinkage_is_diagonal_and_keeps_variances(self):
        rng = np.random.default_rng(7)
        sequences = [rng.normal(size=(30, 4)) for _ in range(5)]
        base = Config(n_states=2, n_mixes=1, covariance_type='tied', n_iter=1)
        original = AblationBakisHMM(base).fit(sequences).model.covars_
        shrunk = AblationBakisHMM(replace(base, covariance_shrinkage=1)).fit(sequences).model.covars_
        np.testing.assert_allclose(np.diagonal(original, axis1=1, axis2=2),
                                   np.diagonal(shrunk, axis1=1, axis2=2))
        for matrix in shrunk:
            np.testing.assert_allclose(matrix, np.diag(np.diag(matrix)))

    def test_invalid_strength(self):
        for value in (-0.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                Config(covariance_shrinkage=value)


if __name__ == '__main__':
    unittest.main()
