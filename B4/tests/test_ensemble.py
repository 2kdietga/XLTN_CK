from dataclasses import replace
import pickle
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from B4.config import Config
from B4.models.ensemble import EnsembleWordHMM, combine_scores, member_configs
from B4.models.ablation_bakis_hmm import AblationWordHMM
from B4.training.ensemble_oof import reuse_ensemble_oof


class EnsembleTest(unittest.TestCase):
    def test_reuse_rejects_wrong_fold(self):
        records = pd.DataFrame({'path': ['a.wav', 'b.wav', 'c.wav', 'd.wav'],
                                'speaker': ['A', 'A', 'B', 'B'],
                                'label': ['a', 'b', 'a', 'b']})
        config = Config(n_states=3, n_mixes=2, covariance_type='tied', ensemble=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'warp_augmentation'
            root.mkdir()
            (root / 'config.json').write_text(json.dumps(member_configs(config)[0].to_dict()))
            pd.DataFrame({'path': records.path, 'speaker': records.speaker,
                          'true_label': records.label, 'fold': [99] * 4}).to_csv(
                              root / 'oof_predictions.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'fold mismatch'):
                reuse_ensemble_oof(records, config, directory, n_splits=2)

    def test_normalization_is_per_sample(self):
        scores = [np.array([[1., 2., 4.], [8., 1., 3.]]),
                  np.array([[4., 9., 3.], [1., 4., 6.]])]
        full = combine_scores(scores)
        for i in range(2):
            np.testing.assert_allclose(full[i], combine_scores([s[i] for s in scores]))
        shifted = [scores[0] * 3 + 40, scores[1] * 2 - 5]
        np.testing.assert_allclose(full, combine_scores(shifted))
        with self.assertRaises(ValueError):
            combine_scores([np.array([1., np.nan])])

    @threadpool_limits.wrap(limits=1)
    def test_training_matches_separate_models_and_serializes(self):
        rng = np.random.default_rng(42)
        sequences, labels = [], []
        for label in ('a', 'b'):
            for _ in range(5):
                raw = rng.normal(-2 if label == 'a' else 2, 0.4, size=(35, 4))
                views = {}
                for factor in (.9, 1., 1.1):
                    views[('none', factor)] = raw * factor
                    views[('cmvn', factor)] = (raw - raw.mean(0)) / raw.std(0) * factor
                sequences.append(views)
                labels.append(label)
        config = Config(n_states=3, n_mixes=2, covariance_type='tied', ensemble=True, n_iter=2)
        ensemble = EnsembleWordHMM(config).fit(sequences, labels)
        separate_scores = []
        for member in member_configs(config):
            factors = (1., .9, 1.1) if member.warp_augmentation else (1.,)
            parts = [s[(member.normalization, f)] for f in factors for s in sequences]
            standalone = AblationWordHMM(member).fit(parts, labels * len(factors))
            score = standalone.score_one(sequences[0][(member.normalization, 1.)])
            separate_scores.append([score[label] for label in ('a', 'b')])
        actual = ensemble.score_one(sequences[0])
        np.testing.assert_allclose(list(actual.values()), combine_scores(separate_scores))
        restored = pickle.loads(pickle.dumps(ensemble))
        self.assertEqual(actual, restored.score_one(sequences[0]))
        score, states = restored.viterbi(sequences[0], 'a')
        self.assertTrue(np.isfinite(score))
        self.assertEqual(len(states), 35)


if __name__ == '__main__':
    unittest.main()
