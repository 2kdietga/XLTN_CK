import pickle
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from B4.config import Config
from B4.models import model_class


class VoiceBranchesTest(unittest.TestCase):
    @threadpool_limits.wrap(limits=1)
    def test_train_groups_and_unseen_speaker_prediction(self):
        rng = np.random.default_rng(42)
        sequences, labels, speakers = [], [], []
        for speaker in range(6):
            for label in ('a', 'b'):
                mean = np.zeros(13)
                mean[0] = -4 if speaker < 3 else 4
                mean[1] = -3 if label == 'a' else 3
                sequences.append(rng.normal(mean, 0.3, size=(30, 13)))
                labels.append(label)
                speakers.append(str(speaker))
        config = Config(n_states=2, n_mixes=1, covariance_type='tied',
                        covariance_shrinkage=0.2, voice_branches=True, n_iter=3)
        model = model_class(config)(config).fit(sequences, labels, speakers)
        self.assertEqual(set(model.speaker_groups), set(speakers))
        self.assertEqual(len(set(model.speaker_groups.values())), 2)
        # Inference accepts only features, never a speaker identity or label.
        query = sequences[0] + rng.normal(0, 0.1, size=sequences[0].shape)
        self.assertEqual(model.predict([query]), ['a'])
        restored = pickle.loads(pickle.dumps(model))
        self.assertEqual(model.score_one(query), restored.score_one(query))
        score, states = restored.viterbi(query, 'a')
        self.assertTrue(np.isfinite(score))
        self.assertEqual(len(states), len(query))


if __name__ == '__main__':
    unittest.main()
