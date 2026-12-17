"""Проверяет таблицу 5 из приложения Rueda и собирает базу SQLite."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from project_data import DATA


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Path(__file__).with_name("rueda_schema.sql")
HORIZON_DAYS = 3 * 365.25
REQUIRED_FIELDS = {
    "METABRIC.ID", "Stage", "Histological.Type", "Age.At.Diagnosis", "ER.Status",
    "Size", "Lymph.Nodes.Positive", "Grade", "T", "Death", "TLR", "LR", "TDR", "DR",
}


def optional_number(value, convert):
    if value in ("", "NA"):
        return None
    result = convert(value)
    if not math.isfinite(result):
        raise ValueError(f"В клиническом поле ожидалось конечное число, получено {value}")
    return result


def read_source(payload):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), delimiter="\t")
    headers = reader.fieldnames or []
    missing = REQUIRED_FIELDS.difference(headers)
    if missing:
        raise ValueError(f"В исходной таблице отсутствуют столбцы {', '.join(sorted(missing))}")
    if len(set(headers)) != len(headers):
        raise ValueError("В заголовке исходной таблицы повторяется имя столбца")

    patients, events = [], []
    exclusions = Counter()
    identifiers = set()
    for line, row in enumerate(reader, start=2):
        if None in row or None in row.values():
            raise ValueError(f"В строке {line} число полей отличается от числа заголовков")
        identifier = row["METABRIC.ID"]
        if identifier in ("", "NA") or identifier in identifiers:
            raise ValueError(f"В строке {line} отсутствует или повторяется METABRIC.ID")
        identifiers.add(identifier)

        stage = optional_number(row["Stage"], int)
        histology = None if row["Histological.Type"] in ("", "NA") else row["Histological.Type"]
        end = optional_number(row["T"], int)
        death, local, distant = (optional_number(row[field], int) for field in ("Death", "LR", "DR"))
        local_day = optional_number(row["TLR"], int) if local == 1 else None
        distant_day = optional_number(row["TDR"], int) if distant == 1 else None
        relapse_days = [day for day in (local_day, distant_day) if day is not None]

        reasons = [
            reason for reason, invalid in (
                ("stage_0_or_4", stage in (0, 4)),
                ("excluded_histology", histology in {"BENIGN", "DCIS", "PHYL"}),
                ("missing_or_nonpositive_followup", end is None or end <= 0),
                ("unknown_death_status", death not in (0, 1)),
                ("unknown_local_status_or_time", local not in (0, 1)
                 or local == 1 and local_day is None),
                ("unknown_distant_status_or_time", distant not in (0, 1)
                 or distant == 1 and distant_day is None),
                ("recurrence_at_or_before_baseline", any(day <= 0 for day in relapse_days)),
                ("recurrence_after_followup", end is not None and any(day > end for day in relapse_days)),
                ("recurrence_and_death_same_day", death == 1 and end in relapse_days),
            ) if invalid
        ]
        if reasons:
            exclusions.update(reasons)
            continue

        patients.append((
            identifier, end, stage, histology,
            optional_number(row["Age.At.Diagnosis"], float),
            None if row["ER.Status"] in ("", "NA") else row["ER.Status"],
            optional_number(row["Size"], float),
            optional_number(row["Lymph.Nodes.Positive"], int),
            optional_number(row["Grade"], int),
        ))
        events.extend(
            (identifier, kind, day)
            for kind, day in (("local", local_day), ("distant", distant_day), ("death", end if death == 1 else None))
            if day is not None
        )

    if not patients:
        raise ValueError("После проверок в исходной таблице не осталось подходящих историй")
    return len(identifiers), patients, events, exclusions


def coverage(rows):
    observed = Counter()
    for outcome, day in rows:
        if day > HORIZON_DAYS:
            outcome = "observed_without_event_to_horizon"
        elif outcome == "censored":
            outcome = "early_censoring"
        observed[outcome] += 1
    return dict(observed)


def prepare_database(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Для исходной таблицы и базы данных нужны разные пути")
    payload = source.read_bytes()
    total, patients, events, exclusions = read_source(payload)
    digest = hashlib.sha256(payload).hexdigest()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        snapshot = Path(temp_dir) / destination.name
        with closing(sqlite3.connect(snapshot)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA.read_text(encoding="utf-8"))
            connection.execute("INSERT INTO source VALUES (?, ?)", (digest, total))
            connection.executemany(
                """INSERT INTO patients
                   (metabric_id, followup_end_day, stage, histology, age_at_diagnosis,
                    er_status, tumor_size_mm, positive_nodes, grade)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                patients,
            )
            connection.executemany("INSERT INTO events VALUES (?, ?, ?)", events)
            first = connection.execute("SELECT outcome, time_days FROM first_outcomes").fetchall()
            after_local = connection.execute("SELECT outcome, time_days FROM outcomes_after_local").fetchall()
            known_stage_and_histology = connection.execute(
                "SELECT COUNT(*) FROM patients WHERE stage IN (1, 2, 3) AND histology IS NOT NULL"
            ).fetchone()[0]
        snapshot.replace(destination)

    return {
        "source_sha256": digest,
        "source_rows": total,
        "included_rows": len(patients),
        "excluded_rows": total - len(patients),
        "exclusion_reasons_may_overlap": exclusions,
        "included_with_unknown_stage": sum(patient[2] is None for patient in patients),
        "known_stage_I_III_and_histology": known_stage_and_histology,
        "event_rows": len(events),
        "first_outcomes_all_time": Counter(outcome for outcome, _ in first),
        "after_local_all_time": Counter(outcome for outcome, _ in after_local),
        "first_outcomes_at_three_years": coverage(first),
        "after_local_at_three_years": coverage(after_local),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DATA / "raw/rueda/table5.txt",
        help="путь к исходной таблице 5 в формате TSV",
    )
    args = parser.parse_args()
    output = DATA / "derived/rueda/rueda.sqlite3"
    print(json.dumps(prepare_database(args.source, output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
