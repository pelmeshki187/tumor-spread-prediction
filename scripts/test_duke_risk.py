import sqlite3
import unittest

import numpy as np
import pandas as pd

from run_duke_risk import SCHEMA, weights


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

    def test_trace_and_restore(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("PRAGMA foreign_keys=ON;" + SCHEMA.read_text())
        db.executemany("INSERT INTO studies VALUES(?,?,?)",
                       [(s, s, "a"*64) for s in ("a", "b")])
        db.execute("INSERT INTO series VALUES('uid','a','pre')")
        mask = "INSERT INTO masks VALUES('m',?,'uid','manual',?)"
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute(mask, ("b", "b"*64))
        db.execute(mask, ("a", "b"*64))
        db.execute("INSERT INTO features VALUES('f','a','m','volume','{}')")
        db.execute("INSERT INTO splits VALUES('run','a',0)")
        db.execute("INSERT INTO models VALUES('run','model',0,'{}')")
        insert = "INSERT INTO predictions VALUES('run','model',?,'a','f',1095.75,?)"
        for args in [(1, .2), (0, 1.1)]:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(insert, args)
        db.execute(insert, (0, .2))
        db.commit()
        backup = sqlite3.connect(":memory:")
        self.addCleanup(backup.close)
        db.backup(backup)
        self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(backup.execute(
            "SELECT patient_id, series_uid, risk FROM prediction_inputs"
        ).fetchall(), [("a", "uid", .2)])
