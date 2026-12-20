import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.registry.app import SEED, duke_table, folds, lookup, strata


class RegistryTest(unittest.TestCase):
    def test_histories_are_scoped(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript((Path(__file__).resolve().parents[1] / "scripts/rueda/rueda_schema.sql").read_text())
        db.execute("INSERT INTO patients(metabric_id,followup_end_day) VALUES ('MB-1234',400)")
        db.execute("INSERT INTO events VALUES ('MB-1234','local',20)")
        row = lookup(db, "rueda", "", "MB-1234")
        self.assertEqual(row["local_day"], 20)
        self.assertEqual(row["followup_end_day"], 400)
        self.assertIsNone(lookup(db, "rueda", "", "Breast_MRI_001"))
        self.assertEqual(lookup(db, "rueda", "mb-12", "")["ids"], ["MB-1234"])
        self.assertEqual(lookup(db, "rueda", "' OR 1=1 --", "")["count"], 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "published_proxy"
        self.folder.mkdir()
        ids = pd.Index([f"case{i}" for i in range(60)], name="patient_id")
        out = pd.DataFrame(dict(time_days=[200, 400, 1800, 900]*15,
                                event_type=[1, 0, 0, 2]*15), index=ids)
        base = pd.DataFrame(dict(age_mri_years=50., log1p_tumor_volume_mm3=np.log1p(2000.)), index=ids)
        base.iloc[-1, 1] = np.nan
        self.inputs = base, out, None, {}
        missing = base.log1p_tumor_volume_mm3.isna()
        fold = folds(strata(out), SEED)
        self.cover = pd.DataFrame(dict(fold=fold, D1=.2, D3_fallback=missing,
                                       D3_or_age=np.where(missing, .2, .3)), index=ids)
        self.oof = pd.DataFrame(dict(fold=fold, D0=.1, D1=.2, D2=.25, D3=.3), index=ids).iloc[:-1]

    def read(self, mode="published_proxy"):
        self.cover.to_csv(self.folder / "coverage.csv")
        self.oof.to_csv(self.folder / "oof.csv")
        with patch("scripts.registry.app.load_prepared", return_value=self.inputs):
            return duke_table(self.root, mode)

    def test_missing_volume_has_only_age(self):
        rows, meta = self.read()
        self.assertEqual(meta["benchmark"]["eligible"], 59)
        self.assertTrue(np.isnan(rows.risk.iloc[-1]))
        self.assertEqual(rows.age_risk.iloc[-1], .2)
        self.assertAlmostEqual(rows.volume.iloc[0], 2.)

    def test_legacy_published_coverage(self):
        expected, _ = self.read()
        self.cover = self.cover.rename(columns={"D3_fallback": "fallback"})
        actual, _ = self.read()
        pd.testing.assert_frame_equal(actual, expected)

    def test_conflicting_flags_rejected(self):
        self.cover["fallback"] = False
        with self.assertRaisesRegex(ValueError, "Conflicting D3"):
            self.read()

    def test_inconsistent_prediction_rejected(self):
        self.oof.iloc[0, -1] = .5
        with self.assertRaises(ValueError):
            self.read()

    def test_wrong_fold_rejected(self):
        self.cover.iloc[1, 0] = 8
        with self.assertRaises(ValueError):
            self.read()

    def test_v2_hides_published_volume(self):
        self.folder = self.root / "server_v2"
        self.folder.mkdir()
        self.oof["D5"] = self.oof.D3
        self.cover["D5_fallback"] = self.cover.D3_fallback
        self.cover["D5_or_age"] = self.cover.D3_or_age
        rows, meta = self.read("server_v2")
        self.assertEqual(meta["benchmark"]["reference"], "D3")
        self.assertTrue(rows.volume.isna().all())


if __name__ == "__main__":
    unittest.main()
