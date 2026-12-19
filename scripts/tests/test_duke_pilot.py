import unittest

import numpy as np
import pandas as pd

from pilot_duke import partitions, trial


class PilotTest(unittest.TestCase):
    def test_nested_training_sets_and_held_out_predictions(self):
        data = pd.DataFrame({"time_days": [200, 400, 1500, 1700] * 30,
                             "event_type": [1, 0, 0, 1] * 30})
        seen = []
        for fraction, train, test in partitions(data, 7):
            self.assertFalse(set(train) & set(test))
            if fraction == .25:
                seen.extend(test)
                held_out = test
            else:
                self.assertTrue(previous < set(train))
                np.testing.assert_array_equal(test, held_out)
            previous = set(train)
        self.assertCountEqual(seen, range(len(data)))
        x = np.column_stack([np.ones(len(data)), data.event_type.eq(1) & data.time_days.lt(300)])
        rows = trial(x, data, 7)[1.]
        self.assertEqual(np.mean(rows["volume"]["auc"]), 1.)
        self.assertEqual(np.mean(rows["group"]["auc"]), .5)
        self.assertLess(rows["volume"]["loss"].mean(), rows["group"]["loss"].mean())
