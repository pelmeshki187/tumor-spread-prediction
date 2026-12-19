"""Regression tests for the private Duke index and paired prediction exports."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import duke_nested
from duke_d4 import FIELDS, export, measure
from duke_dicom_audit import SCHEMA, register
from project_data import save_json, sha256


class ServerV3(unittest.TestCase):
    def test_shared_gpu_plan_and_cache(self):
        from nnunet_stage import check_cache, limit_plan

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
        from mask_metrics import compare_masks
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

    def test_validation_from_final_masks(self):
        import prepare_mri
        from server_smoke import sample
        from run_experiment import read, score_validation

        with tempfile.TemporaryDirectory() as tmp, patch.object(prepare_mri, "RAW", Path(tmp)):
            root = Path(tmp)
            raw = sample(root)
            for name in ("s1", "s2"):
                weights = root/name/"checkpoint_final.safetensors"
                folder = weights.parent/"validation"
                save_json(folder/"summary.json", {})
                weights.write_bytes(b"synthetic")
                run = root/"runs"/name
                for key in ("p4", "p5"):
                    with self.assertRaises(ValueError):
                        score_validation(raw, run, weights)
                    (folder/f"{key}.nii.gz").write_bytes((raw/"labelsTr"/f"{key}.nii.gz").read_bytes())
                metrics = score_validation(raw, run, weights)
                self.assertEqual(metrics["n"], 2)
                self.assertEqual(metrics["dice"]["mean"], 1.)
            pair = read(root/"runs/comparison_validation.json")
            self.assertFalse(pair["meets_rule"])
            self.assertEqual(pair["s2_minus_s1"]["false_foci_ml"]["mean"], 0.)

    def test_feature_export_requires_matched_review(self):
        import prepare_mri
        from server_smoke import sample

        with tempfile.TemporaryDirectory() as tmp, patch.object(prepare_mri, "RAW", Path(tmp)):
            root = Path(tmp)
            sample(root)
            dataset = root/"duke"
            rois = root/"duke_roi/rois.json"
            cases = json.loads(rois.read_text())["cases"]
            review = root/"qc.csv"
            output = root/"d4.csv"
            pd.DataFrame([dict(patient_id=r["source_id"], study_uid=r["study_uid"],
                               mask_sha256=r["mask_sha256"], aligned=1, same_scale=1)
                          for r in cases[:2]]).to_csv(review, index=False)
            export(dataset, dataset/"references", rois, review, output, .001)
            rows = pd.read_csv(output)
            self.assertEqual(rows.error.iloc[2], "phase_qc_unconfirmed")
            self.assertTrue(rows.error.iloc[:2].isna().any())
            self.assertEqual(sha256(rois), json.loads(output.with_suffix(
                ".provenance.json").read_text())["input_sha256"])

    def test_visit_and_series_ownership(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(SCHEMA)
            pair = [("uid", "a", "pre", "file", 2, "hash")]
            register(db, "p", "a", "index", pair)
            register(db, "p", "a", "index", pair)
            register(db, "p", "b", "index", [])
            register(db, "p", "c", "later", [])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM visits").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM mr_series").fetchone()[0], 1)
            with self.assertRaises(ValueError):
                register(db, "q", "a", "index", pair)
            with self.assertRaises(ValueError):
                register(db, "p", "b", "index", pair)

    def test_two_foci_and_noise(self):
        mask = np.zeros((12, 12, 12), bool)
        mask[:4, :4, :4] = True
        grid = np.diag([2., 1., 1., 1.])
        pre = np.full(mask.shape, 4.)
        first = measure(mask, grid, pre, pre * 1.5, 1)
        mask[-1, -1, -1] = True
        both = measure(mask, grid, pre, pre * 1.5, 1)
        self.assertAlmostEqual(both["volume_mm3"], 130.)
        self.assertAlmostEqual(both["diameter_mm"], np.sqrt(54))
        self.assertEqual(both["sphericity"], first["sphericity"])
        self.assertAlmostEqual(both["enhancement"], .5)
        with self.assertRaises(ValueError):
            measure(mask, grid, pre, pre, 4)

    def test_ensemble_export(self):
        rng = np.random.default_rng(42)
        ids = pd.Index([f"p{i}" for i in range(80)], name="patient_id")
        base = pd.DataFrame(rng.normal(size=(80, 2)), index=ids)
        out = pd.DataFrame({"time_days": [200, 300, 1800, 2000]*20,
                            "event_type": [1, 0, 0, 2]*20}, index=ids)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2, d4 = root/"v2.csv", root/"d4.csv"
            features = pd.DataFrame(rng.normal(size=(80, 4)), index=ids,
                                    columns=[f"v2_{i}" for i in range(4)])
            features.insert(0, "volume_mm3", np.arange(1, 81))
            features.iloc[:-1].to_csv(v2)
            rows = [[key, "study"+key, "a"*64, i+1, 4, .8, .2, ""] for i,key in enumerate(ids)]
            rows[0][-1] = "insufficient_signal"
            pd.DataFrame(rows, columns=FIELDS).to_csv(d4, index=False)
            for path in (v2, d4):
                save_json(path.with_suffix(".provenance.json"),
                          dict(input_sha256="same", csv_sha256=sha256(path)))
            inputs = base, out, None, {"prepared_sha256": "fake"}
            with patch.multiple(duke_nested, DATA=root, ROOT=root), patch.object(
                    duke_nested, "load_prepared", return_value=inputs):
                with patch("sys.argv", ["test", "--v2", str(v2)]):
                    duke_nested.main()
                with patch("sys.argv", ["test", "--v2", str(v2), "--d4", str(d4)]):
                    duke_nested.main()
            folder = root/"derived/duke/server_ensemble"
            self.assertEqual((folder/"oof.csv").read_bytes(),
                             (folder.parent/"server_v2/oof.csv").read_bytes())
            df = pd.read_csv(folder/"branches.csv").pivot(index="patient_id",columns="model",values="risk")
            np.testing.assert_allclose(df.D10, (df.D4+df.D5)/2, equal_nan=True)
            self.assertEqual(df.D10.count(), 78)
            report = json.loads((root/"reports/duke/server_ensemble.json").read_text())
            self.assertIn("D10_vs_D5", report["ensemble"])
            coverage = pd.read_csv(folder/"coverage.csv", index_col="patient_id")
            for name in ("D4", "D5", "D10"):
                self.assertIn(name+"_or_age", report["full_cohort"])
                np.testing.assert_allclose(coverage[name+"_or_age"], df[name].reindex(ids).fillna(coverage.D1))
                np.testing.assert_array_equal(coverage[name+"_fallback"], df[name].reindex(ids).isna())
            self.assertEqual(report["coverage"]["D10"], dict(predicted=78, fallback=2, fallback_events=1))
            self.assertEqual(report["coverage"]["D5"]["fallback"], 1)
            self.assertEqual(report["coverage"]["D3"], report["coverage"]["D5"])
            unknown = pd.read_csv(d4)
            unknown.loc[0, "patient_id"] = "alien"
            unknown.to_csv(d4, index=False)
            save_json(d4.with_suffix(".provenance.json"), dict(input_sha256="same",csv_sha256=sha256(d4)))
            with self.assertRaises(ValueError):
                duke_nested.read_d4(d4, v2, features)
            save_json(d4.with_suffix(".provenance.json"), dict(input_sha256="other",csv_sha256=sha256(d4)))
            with self.assertRaises(ValueError):
                duke_nested.read_d4(d4, v2, features)
