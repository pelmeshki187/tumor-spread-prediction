import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.project_data import save_json


class MRI(unittest.TestCase):
    def test_frozen_encoder_survives_package_move(self):
        from scripts.mri.provenance import matches_encoder
        self.assertTrue(matches_encoder(
            "f90730806c94b0a0baea500b2089393c9b61f4f12cd5745877f6e55b36a2f68e"))
        self.assertFalse(matches_encoder("0" * 64))

    def test_shared_gpu_plan_and_cache(self):
        from scripts.mri.nnunet_stage import check_cache, limit_plan

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"plans.json"
            cfg = dict(data_identifier="cache", patch_size=[96, 160, 160], batch_size=3, spacing=[1.25,.68,.68],
                       architecture={"arch_kwargs": {"strides": [[2, 2, 2]]*5}})
            plan = {"configurations": {"3d_fullres": cfg}}
            save_json(path, plan)
            limit_plan(path)
            self.assertEqual(json.loads((root/"plans.original.json").read_text()), plan)
            current = json.loads(path.read_text())["configurations"]["3d_fullres"]
            self.assertEqual(current["patch_size"], [64, 96, 96])
            self.assertEqual(current["batch_size"], 2)
            cache = root/"cache"
            cache.mkdir()
            for name in ("p.b2nd", "p_seg.b2nd", "p_properties.json"):
                with self.assertRaises(ValueError):
                    check_cache(root, path, ["p"])
                (cache/name).write_bytes(b"fixture")
            check_cache(root, path, ["p"])
            cfg["architecture"]["arch_kwargs"]["strides"].append([1, 2, 2])
            save_json(path, plan)
            with self.assertRaises(ValueError):
                limit_plan(path)
            cfg.update(patch_size=[56, 192, 160], spacing=[2., .684, .684])
            cfg["architecture"]["arch_kwargs"]["strides"] = [[1,2,2]] + [[2,2,2]]*3 + [[1,2,2]]
            save_json(path, plan)
            limit_plan(path)
            current = json.loads(path.read_text())["configurations"]["3d_fullres"]
            self.assertEqual(current["patch_size"], [40, 128, 128])

    def test_isolated_false_foci(self):
        from scripts.mri.mask_metrics import compare_masks
        ref = np.zeros((10, 10, 10), bool)
        ref[1:4, 1:4, 1:4] = True
        pred = ref.copy()
        pred[4, 1, 1] = True  # overgrowth, still connected
        pred[5, 2, 1] = True  # only diagonal contact
        pred[7:9, 7:9, 7:9] = True
        grid = np.diag([2., .5, 3., 1.])
        m = compare_masks(ref, pred, grid, grid)
        self.assertEqual(m["false_foci"], 2)
        self.assertAlmostEqual(m["false_foci_ml"], .027)
        self.assertAlmostEqual(m["volume_error_ml"], .030)
        empty = compare_masks(ref, pred & False, grid, grid)
        self.assertEqual(empty["false_foci"], 0)
        self.assertTrue(empty["empty_prediction"])
        self.assertEqual(empty["dice"], 0.)
