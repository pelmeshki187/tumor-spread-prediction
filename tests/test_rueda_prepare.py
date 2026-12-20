from contextlib import closing
import csv
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.rueda.prepare import prepare_database, REQUIRED_FIELDS


class PrepareRuedaTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.table = Path(directory.name) / "table5.txt"
        self.database = Path(directory.name) / "rueda.sqlite3"

    def source(self, rows):
        with self.table.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_FIELDS), delimiter="\t")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict.fromkeys(REQUIRED_FIELDS, "NA") | {
                    "Stage": 1, "Histological.Type": "IDC", "T": 1500,
                    "LR": 0, "DR": 0, "Death": 0, "TLR": 1500, "TDR": 1500,
                } | row)

    def test_histories_preserve_event_order_and_censoring(self):
        self.source([
            {"METABRIC.ID": "A", "LR": 1, "TLR": 500, "DR": 1, "TDR": 1200},
            {"METABRIC.ID": "B", "LR": 1, "TLR": 600, "DR": 1, "TDR": 600},
            {"METABRIC.ID": "C", "T": 800},
            {"METABRIC.ID": "D", "LR": 1, "TLR": 800, "T": 1000, "Death": 1},
            {"METABRIC.ID": "E", "LR": 1, "TLR": 800, "DR": 1, "TDR": 500},
            {"METABRIC.ID": "F", "LR": 1, "TLR": 800, "T": 800},
        ])
        summary = prepare_database(self.table, self.database)
        self.assertEqual(summary["first_outcomes_at_three_years"], {
            "local": 3, "distant": 1, "local_and_distant_same_day": 1, "early_censoring": 1,
        })
        self.assertEqual(summary["after_local_at_three_years"], {
            "distant": 1, "death": 1, "early_censoring": 1,
        })
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute(
                "SELECT metabric_id, outcome, time_days FROM distant_paths ORDER BY metabric_id"
            ).fetchall(), [
                ("A", "distant_after_local", 1200), ("B", "local_and_distant_same_day", 600),
                ("C", "censored", 800), ("D", "death", 1000),
                ("E", "distant", 500), ("F", "censored", 800),
            ])
            self.assertEqual(connection.execute(
                "SELECT metabric_id, outcome, time_days FROM outcomes_after_local ORDER BY metabric_id"
            ).fetchall(), [("A", "distant", 700), ("D", "death", 200), ("F", "censored", 0)])
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM events WHERE metabric_id = 'C'"
            ).fetchone(), (0,))

    def test_ambiguous_chronologies_excluded_and_existing_snapshot_survives_invalid_input(self):
        self.source([
            {"METABRIC.ID": "A", "Stage": "NA"},
            {"METABRIC.ID": "B", "LR": 1, "TLR": 0},
            {"METABRIC.ID": "C", "DR": 1, "TDR": 1500, "Death": 1},
        ])
        summary = prepare_database(self.table, self.database)
        self.assertEqual(summary["exclusion_reasons_may_overlap"], {
            "recurrence_at_or_before_baseline": 1, "recurrence_and_death_same_day": 1,
        })
        self.assertEqual(summary["included_with_unknown_stage"], 1)
        valid_database = self.database.read_bytes()

        self.source([{"METABRIC.ID": "A"}, {"METABRIC.ID": "A"}])
        with self.assertRaisesRegex(ValueError, r"повторяется METABRIC\.ID"):
            prepare_database(self.table, self.database)
        self.assertEqual(self.database.read_bytes(), valid_database)
