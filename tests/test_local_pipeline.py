import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from scripts.duke.predict import compare, read_export, strata
from scripts.mri.mask_metrics import compare_masks, geometry
from scripts.rueda.after_recurrence import combine
from scripts.mri.split import assign
from scripts.validation import folds


class LocalPipeline(unittest.TestCase):
    def test_audited_development_cohort(self):
        from scripts.mri.train import check_cohort
        patients = {"train": ["a", "b"], "val": ["c", "d"]}
        missing = {"train": [], "val": ["d"]}
        cases = [dict(patient_key=k, role=r) for k, r in
                 zip("abc", ["train", "train", "val"])]
        self.assertEqual(check_cohort(cases, patients, missing), {"train": 2, "val": 1})
        for bad in (cases[1:], cases + cases[:1], cases + [dict(role="duke", patient_key="e")],
                    cases[:2] + [dict(role="val", patient_key="d")]):
            with self.assertRaises(ValueError):
                check_cohort(bad, patients, missing)

    def test_partial_and_complete_misses(self):
        from scripts.mri.metrics import summary
        ref = np.zeros((5, 5, 5), bool)
        ref[0, 0, :2] = ref[-1, -1, -1] = True
        pred = np.zeros_like(ref)
        pred[0, 0, 0] = pred[2, 2, 2] = True
        row = compare_masks(ref, pred, np.eye(4), np.eye(4))
        self.assertEqual(row["focus_recall"], .5)
        self.assertEqual(row["precision"], .5)
        self.assertEqual(row["recall"], 1/3)
        self.assertAlmostEqual(row["signed_volume_error_ml"], -.001)
        self.assertGreater(summary([row]*20)["missed"]["ci95"][1], 0)
        pred[0, 0, 0] = False
        self.assertEqual(compare_masks(ref, pred, np.eye(4), np.eye(4))["missed"], 1)

    def test_competing_hazards_against_numerical_integration(self):
        recurrence = np.array([[0., .3, .2], [.1, 0., .7]])
        death = np.array([0., .4, .3])
        for row, estimate in zip(recurrence, combine(recurrence, death)):
            state = [1., 0., 0.]
            for a, b in zip(row, death):
                def rhs(t, v):
                    return [-(a+b)*v[0], a*v[0], b*v[0]]
                state = solve_ivp(rhs, (0, 1), state, rtol=1e-10, atol=1e-12).y[:, -1]
            self.assertAlmostEqual(sum(state), 1.)
            self.assertAlmostEqual(estimate, state[1])
            self.assertLess(estimate, 1-np.exp(-row.sum()))

    def test_physical_geometry(self):
        mask = np.zeros((8, 8, 8), bool)
        mask[1:4, 1:4, 1:4] = True
        affine = np.diag([-2., 3., 4., 1.])
        details, _ = geometry(mask, affine)
        self.assertAlmostEqual(details["volume_ml"], 27*24/1000)
        self.assertAlmostEqual(details["diameter_mm"], np.sqrt(4**2 + 6**2 + 8**2))
        shifted = compare_masks(mask, np.roll(mask, 1, axis=0), affine, affine)
        self.assertAlmostEqual(shifted["hd95_mm"], 2.)
        self.assertAlmostEqual(shifted["dice"], 2/3)
        empty = compare_masks(mask, np.zeros_like(mask), affine, affine)
        self.assertEqual(empty["dice"], 0.)
        self.assertIsNone(empty["hd95_mm"])
        self.assertEqual(empty["relative_volume_error"], 1.)
        with self.assertRaises(ValueError):
            compare_masks(mask, mask, affine, np.eye(4))
        with self.assertRaises(ValueError):
            geometry(mask, np.zeros((4, 4)))

    def test_patient_overlap(self):
        rows = [["A", str(i), str(i), str(i), "verified", "development"] for i in range(31)]
        rows += [["Duke", "other", "0", "0", "verified", "duke"],
                 ["B", "unknown", "31", "31", "pending", "unresolved"]]
        data = pd.DataFrame(rows, columns=["collection", "source_id", "patient_key",
                                         "study_uid", "evidence", "role"])
        result = assign(data)
        self.assertEqual(result, assign(data.sample(frac=1, random_state=4)))
        self.assertEqual(result["duke"], ["0"])
        self.assertEqual(result["excluded"], ["31"])
        guarded = assign(data, {"other", "2"})
        self.assertCountEqual(guarded["excluded"], ["0", "2", "31"])
        self.assertNotIn("0", guarded["duke"])
        self.assertCountEqual(sum(result.values(), []), map(str, range(32)))
        data.loc[1, "study_uid"] = "0"
        with self.assertRaises(ValueError):
            assign(data)

    def test_server_export_and_nested_fit(self):
        rng = np.random.default_rng(42)
        ids = pd.Index([f"fake_{i}" for i in range(80)])
        export = pd.DataFrame(rng.normal(size=(80, 4)), columns=[f"v2_{i}" for i in range(4)])
        export.insert(0, "volume_mm3", np.arange(1, 81))
        export.insert(0, "patient_id", ids)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.csv"
            export.to_csv(path, index=False)
            values = read_export(path, ids)
            for bad in (export.assign(outcome=1), export.assign(patient_id=ids[0]),
                        export.assign(volume_mm3=0)):
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    read_export(path, ids)
        out = pd.DataFrame({"time_days": [200, 300, 1800, 2000]*20,
                            "event_type": [1, 0, 0, 2]*20})
        x = np.column_stack([rng.normal(size=80), values])
        result, pred = compare(x, out, folds(strata(out), 1))
        self.assertIn("D5", result["models"])
        self.assertTrue(np.all((pred["D5"] >= 0) & (pred["D5"] <= 1)))
