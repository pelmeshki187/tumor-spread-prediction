import unittest

import numpy as np

from analyze_dynamic import confident_components, filter_small, measure
from local_mri_v2 import sample


class DynamicTests(unittest.TestCase):
    def test_dynamic_sampling(self):
        rng = np.random.default_rng(42)
        image = rng.normal(size=(2, 20, 20, 20)).astype("float32")
        mask = np.zeros((1, 20, 20, 20), dtype=np.int8)
        mask[0, 0, 0, 0] = 1
        mask[0, -1, -1, -1] = 1
        case = (image, mask, np.argwhere(mask[0] == 1))
        negatives = set()
        for _ in range(20):
            (x, y), (bg, z) = sample(case, rng, np.full(3, 8))
            self.assertEqual(x.shape, (2, 8, 8, 8))
            self.assertTrue(y.any())
            self.assertFalse(z.any())
            negatives.add(bg.tobytes())
        self.assertGreater(len(negatives), 1)

    def test_physical_distance_and_empty(self):
        ref = np.zeros((5, 5, 5), bool)
        ref[1, 2, 2] = True
        spacing = np.array([3, 1, 1])
        score = measure(np.roll(ref, 1, axis=0), ref, spacing)
        self.assertEqual(score["hd95_mm"], 3)
        self.assertEqual(score["fp_ml"], .003)
        self.assertEqual(score["dice"], 0)
        empty = measure(np.zeros_like(ref), ref, spacing)
        self.assertIsNone(empty["hd95_mm"])
        self.assertEqual(empty["empty"], 1)

    def test_component_cutoff_is_physical(self):
        pred = np.zeros((8, 8, 8), bool)
        pred[:2, :5, :5] = True
        pred[-1, -1, -1] = True
        self.assertEqual(filter_small(pred, [2, 1, 1]).sum(), 50)
        self.assertFalse(filter_small(pred, [1, 1, 1]).any())

    def test_confidence_keeps_multiple_regions(self):
        prob = np.array([.96, .6, .1, .9, .1, .99]).reshape(1, 1, -1)
        np.testing.assert_array_equal(confident_components(prob).ravel(), [1, 1, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
