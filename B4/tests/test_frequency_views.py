import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from B4.config import Config
from B4.data import build_features, feature_key
from B4.features.pipeline import FeaturePipeline


class FeatureCacheTest(unittest.TestCase):
    def test_fmax_is_part_of_feature_cache_key(self):
        records = pd.DataFrame({'path': ['dummy.wav']})
        low = Config(fmax=4000.0)
        high = Config(fmax=5000.0)
        self.assertNotEqual(feature_key(low, records), feature_key(high, records))

    def test_single_model_builds_expected_mfcc_dimension(self):
        time = np.arange(8000) / 16000
        signal = np.sin(2 * np.pi * 220 * time) + .3 * np.sin(2 * np.pi * 1300 * time)
        config = Config(fmax=4000.0)
        records = pd.DataFrame({'path': ['dummy.wav']})
        with patch('B4.data.extract_speech', return_value=(signal, 16000)):
            actual = build_features(records, config)[0]
        expected = FeaturePipeline(config).transform(signal, 16000)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual.shape[1], 39)


if __name__ == '__main__':
    unittest.main()
