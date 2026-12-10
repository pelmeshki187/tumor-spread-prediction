import unittest

import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator

from estimate_rueda_risk import AFTER_LOCAL_EVENTS, FIRST_EVENTS, estimate_curves, summarize
from prepare_rueda import HORIZON_DAYS


class RuedaRiskTest(unittest.TestCase):
    def test_censoring_and_death_follow_the_manual_example(self):
        outcomes = pd.DataFrame({
            "time_days": [200, 400, 600, 1200],
            "outcome": ["censored", "distant", "death", "censored"],
        })
        curves = estimate_curves(outcomes, AFTER_LOCAL_EVENTS)
        summary = summarize(outcomes, AFTER_LOCAL_EVENTS, curves)

        self.assertEqual(summary["at_risk_by_year"], [4, 3, 1, 1])
        for outcome in ("distant", "death", "event_free"):
            self.assertAlmostEqual(summary["estimates"][outcome]["probability"], 1 / 3)

        times, survival, survival_intervals = kaplan_meier_estimator(
            (outcomes["outcome"] != "censored").to_numpy(),
            outcomes["time_days"].to_numpy(),
            conf_type="log-log",
        )
        index = times.searchsorted(HORIZON_DAYS, side="right") - 1
        self.assertAlmostEqual(summary["estimates"]["event_free"]["probability"], survival[index])
        lower, upper = summary["estimates"]["event_free"]["ci95"]
        self.assertAlmostEqual(lower, survival_intervals[0, index])
        self.assertAlmostEqual(upper, survival_intervals[1, index])
        self.assertLessEqual(lower, 1 / 3)
        self.assertGreaterEqual(upper, 1 / 3)

    def test_simultaneous_relapses_contribute_once_to_the_first_outcome(self):
        outcomes = pd.DataFrame({
            "time_days": [100, 200, 300, 400, 1500],
            "outcome": ["local", "distant", "local_and_distant_same_day", "death", "censored"],
        })
        curves = estimate_curves(outcomes, FIRST_EVENTS)
        estimates = summarize(outcomes, FIRST_EVENTS, curves)["estimates"]

        self.assertEqual(set(estimates), FIRST_EVENTS.keys() | {"event_free"})
        for result in estimates.values():
            self.assertAlmostEqual(result["probability"], 0.2)
        self.assertAlmostEqual(sum(result["probability"] for result in estimates.values()), 1)
