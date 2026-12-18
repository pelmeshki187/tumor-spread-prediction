import unittest

import pandas as pd

from auxiliary_outcomes import COMPOSITE, composite, counts, first_event, reconcile


class AuxiliaryOutcomesTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "days": [10, 20, 20, 30, 1095, 1095, 1096, 1200],
            "endpoint": ["censored", "local", "met", "unknown", "met", "censored",
                         "met", "censored"],
            "origin": "surgery",
        })

    def test_competing_events_and_ties(self):
        # After the first censoring each subsequent event through day 1095
        # contributes 1/7. A censoring on the same day follows the event.
        self.assertAlmostEqual(first_event(self.rows)["risk"], 2 / 7)
        self.assertAlmostEqual(first_event(self.rows, unknown_as_met=True)["risk"], 3 / 7)
        summary = counts(self.rows)
        self.assertEqual(summary["events_through_horizon"], {"met": 2, "unknown": 1, "local": 1})
        self.assertEqual(summary["censored_before_horizon"], 1)
        self.assertEqual(summary["at_risk_days_0_365_730_1095"][-1], 4)

    def test_composite_includes_day_1095(self):
        rows = self.rows.replace({"local": COMPOSITE, "unknown": COMPOSITE, "met": COMPOSITE})
        self.assertAlmostEqual(composite(rows)["risk"], 4 / 7)

    def test_followup_must_reach_horizon(self):
        with self.assertRaises(ValueError):
            counts(self.rows.iloc[:4])

    def test_linkage_uses_id_not_order(self):
        result = reconcile(self.rows, self.rows.iloc[::-1], "surgery", 8)
        pd.testing.assert_frame_equal(result, self.rows[["days", "endpoint"]])

    def test_invalid_extracts_fail_closed(self):
        for invalid in (
            self.rows.assign(origin="other"),
            self.rows.assign(days=0),
            self.rows.assign(endpoint="censored"),
            self.rows.rename(index={0: 1}),
            self.rows.rename(index={0: 99}),
            self.rows.iloc[:-1],
        ):
            with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                reconcile(invalid, self.rows, "surgery", 8)


if __name__ == "__main__":
    unittest.main()
