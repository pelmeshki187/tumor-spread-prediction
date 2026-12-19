import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import duke_nested as duke
from project_data import save_json, sha256


class PairedTransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = pd.Index([f"p{i}" for i in range(60)], name="patient_id")
        rng = np.random.default_rng(42)
        self.base = pd.DataFrame(rng.normal(size=(60, 2)), index=self.ids)
        self.out = pd.DataFrame({"time_days": [150, 300, 1800, 900] * 15,
                                 "event_type": [1, 0, 0, 2] * 15}, index=self.ids)
        self.paths = [self.root / name for name in ("reference.csv", "candidate.csv")]
        for i, path in enumerate(self.paths):
            table = pd.DataFrame(rng.normal(size=(59, 3)), index=self.ids[:-1],
                                 columns=["v2_0", "v2_1", "v2_2"])
            table.insert(0, "volume_mm3", np.arange(1, 60))
            table.sample(frac=1, random_state=i).to_csv(path)
            save_json(path.with_suffix(".provenance.json"), dict(
                input_sha256="a"*64, cohort_sha256="b"*64, encoder_checkpoint=str(i)*64,
                csv_sha256=sha256(path), dimensions=3, eligible=59, cohort=60,
                spec="same", split="same"))

    def test_paired_run(self):
        inputs = self.base, self.out, None, {"prepared_sha256": {"fixture": "test"}}
        args = ["test", "--v2", str(self.paths[0]), "--transfer", str(self.paths[1])]
        with patch.multiple(duke, DATA=self.root, ROOT=self.root), patch.object(
                duke, "load_prepared", return_value=inputs), patch("sys.argv", args):
            duke.main()
        report = json.loads((self.root / "reports/duke/server_transfer.json").read_text())
        folder = self.root / "derived/duke/server_transfer"
        coverage = pd.read_csv(folder / "coverage.csv", index_col="patient_id")
        oof = pd.read_csv(folder / "oof.csv", index_col="patient_id")
        self.assertEqual(len(oof), 59)
        self.assertTrue(oof.index.is_unique)
        self.assertEqual(report["coverage"]["D5_transfer"], report["coverage"]["D5"])
        self.assertEqual(report["coverage"]["D5"]["fallback"], 1)
        for key in ("D5", "D5_transfer"):
            expected = oof[key].reindex(coverage.index).fillna(coverage.D1)
            np.testing.assert_allclose(coverage[key + "_or_age"], expected)
        y, w = np.zeros(59), np.zeros(59)
        out = self.out.loc[oof.index]
        for k in range(5):
            test = oof.fold == k
            y[test], w[test] = duke.weights(out[~test], out[test])
        delta = np.mean(w * ((y - oof.D5_transfer)**2 - (y - oof.D5)**2))
        self.assertAlmostEqual(delta, report["transfer_vs_D5"]["delta_vs_D5"])
        self.assertAlmostEqual(report["D3_vs_D1"]["delta_vs_D1"],
                               -report["models"]["D1"]["delta_vs_D3"])

    def test_split_cannot_be_replaced(self):
        path = self.root / "split.json"
        expected = duke.locked_split(path, self.out, {"base": "original"})
        before = path.read_bytes()
        np.testing.assert_array_equal(expected, duke.locked_split(path, self.out, {"base": "original"}))
        with self.assertRaises(ValueError):
            duke.locked_split(path, self.out, {"base": "changed"})
        self.assertEqual(before, path.read_bytes())

    def test_reject_mismatched_metadata(self):
        path = self.paths[1].with_suffix(".provenance.json")
        original = json.loads(path.read_text())
        for field, value in dict(input_sha256="f"*64, cohort_sha256="f"*64,
                                 encoder_checkpoint="0"*64, csv_sha256="f"*64, dimensions=2,
                                 eligible=60, spec="changed", split="changed").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                save_json(path, {**original, field: value})
                duke.paired_exports(*self.paths, self.ids)

    def test_changed_volume_or_coverage(self):
        path = self.paths[1]
        meta = path.with_suffix(".provenance.json")
        table = pd.read_csv(path)
        for changed in (table.assign(volume_mm3=100), table.iloc[1:]):
            changed.to_csv(path, index=False)
            save_json(meta, dict(json.loads(meta.read_text()), csv_sha256=sha256(path),
                                 eligible=len(changed)))
            with self.assertRaisesRegex(ValueError, "identical patients"):
                duke.paired_exports(*self.paths, self.ids)

    def test_effect_orientation(self):
        y = np.tile([0., 1.], 10)
        w = np.ones_like(y)
        for a, b, expected in [(1-y, y, "lower_brier"), (y, 1-y, "higher_brier"),
                               (y, y, "inconclusive")]:
            self.assertEqual(duke.transfer_effect(y, w, a, b)["direction"], expected)


if __name__ == "__main__":
    unittest.main()
