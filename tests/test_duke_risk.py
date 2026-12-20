import unittest

import numpy as np
import pandas as pd

from scripts.validation import weights


class RiskTest(unittest.TestCase):
    def test_tied_censoring_and_death(self):
        data = pd.DataFrame({"time_days": [10, 10, 30, 1095, 1096],
                             "event_type": [1, 0, 2, 1, 1]})
        y, w = weights(data, data)
        np.testing.assert_array_equal(y, [1, 0, 0, 1, 0])
        np.testing.assert_allclose(w, [1, 0, 4/3, 4/3, 4/3])
        self.assertAlmostEqual(np.mean(y*w), 1/5 + 4/5 * 1/3)
        with self.assertRaises(ValueError):
            weights(data.iloc[:-1], data)
