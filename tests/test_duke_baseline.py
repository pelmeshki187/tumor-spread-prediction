"""Check patient separation, leakage barriers and censored metric behavior."""

import unittest

import numpy as np
import pandas as pd

from scripts.duke.prepare import FEATURES, assign_folds, build_tables, volume_value
from scripts.duke.prepare import validate_feature_schema


class PreparationTests(unittest.TestCase):
    def test_missing_volume_is_preserved_and_invalid_volume_rejected(self):
        for value in (None, "NaN", "NA", float("nan")):
            self.assertIsNone(volume_value(value))
        for value in (0, -1, float("inf"), "unexpected"):
            with self.assertRaises(ValueError):
                volume_value(value)

    def test_folds_cover_unique_patients_and_ignore_input_order(self):
        rows = [{"patient_id": f"P{i:03}", "event_type": int(i % 3 == 0)} for i in range(60)]
        mapping = assign_folds(rows)
        self.assertEqual(mapping, assign_folds(list(reversed(rows))))
        self.assertEqual(set(mapping), {r["patient_id"] for r in rows})
        for fold in range(5):
            train = {p for p, f in mapping.items() if f != fold}
            test = {p for p, f in mapping.items() if f == fold}
            self.assertFalse(train & test)
            self.assertEqual(len(train | test), len(rows))
            self.assertEqual(sum(r["event_type"] for r in rows if r["patient_id"] in test), 4)

    def test_outcomes_and_future_fields_do_not_enter_features(self):
        record = {"patient_id": "Breast_MRI_001", "mri": 10, "birth": -20000,
            "presentation": 0, "stage_m": 0, "recurrence": 0, "local": "NP",
            "distant": "NP", "death": "NP", "last_dr_free": 1200, "surgery": 50}
        _, x1, _ = build_tables([record], {record["patient_id"]: 100})
        changed = record | {"distant": 700, "recurrence": 1, "last_dr_free": 600,
                            "future_treatment": "secret outcome-correlated field"}
        _, x2, _ = build_tables([changed], {record["patient_id"]: 100})
        self.assertEqual(x1, x2)
        self.assertEqual(set(x1[0]), {"patient_id", *FEATURES})

    def test_runner_refuses_outcome_column_in_feature_table(self):
        frame = pd.DataFrame({"patient_id": ["P1"], FEATURES[0]: [50], FEATURES[1]: [2], "time_days": [100]})
        with self.assertRaises(ValueError):
            validate_feature_schema(frame)
