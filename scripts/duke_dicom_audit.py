"""Private index of paired Duke MR series. Read headers without decoding pixels."""
import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from pydicom.errors import InvalidDicomError

from mri_io import dicom_headers, digest
from project_data import DATA

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients(patient TEXT PRIMARY KEY NOT NULL);
CREATE TABLE IF NOT EXISTS visits(
    patient TEXT NOT NULL REFERENCES patients, visit TEXT NOT NULL,
    PRIMARY KEY(patient,visit));
CREATE TABLE IF NOT EXISTS mr_studies(
    study TEXT PRIMARY KEY NOT NULL, patient TEXT NOT NULL, visit TEXT NOT NULL,
    FOREIGN KEY(patient,visit) REFERENCES visits);
CREATE INDEX IF NOT EXISTS by_visit ON mr_studies(patient,visit);
CREATE TABLE IF NOT EXISTS mr_series(
    uid TEXT PRIMARY KEY NOT NULL, study TEXT NOT NULL REFERENCES mr_studies,
    phase TEXT NOT NULL CHECK(phase IN ('pre','post1')), path TEXT NOT NULL,
    slices INTEGER NOT NULL, header_sha256 TEXT NOT NULL, UNIQUE(study,phase));
CREATE TABLE IF NOT EXISTS checks(
    manifest_sha256 TEXT NOT NULL, patient TEXT NOT NULL, study TEXT NOT NULL,
    input_sha256 TEXT NOT NULL, error TEXT,
    PRIMARY KEY(manifest_sha256,study,input_sha256));
"""


def inspect(row, phase, raw):
    folder = (raw / row[phase]).resolve()
    if not folder.is_relative_to(raw.resolve()):
        raise ValueError("Path outside raw data")
    headers = dicom_headers(folder)
    first = headers[0][1]
    if (first.PatientID, first.StudyInstanceUID) != (row["patient_id"], row["study_uid"]):
        raise ValueError("Patient or study mismatch")
    if folder.name.startswith("MR_") and folder.name != "MR_" + first.SeriesInstanceUID:
        raise ValueError("Series UID mismatch")
    grid = np.array([[d.Rows, d.Columns, *d.PixelSpacing, *d.ImageOrientationPatient,
                      *d.ImagePositionPatient] for _, d in headers], dtype=float)
    uids = [str(d.SOPInstanceUID) for _, d in headers]
    checksum = hashlib.sha256(json.dumps([uids, grid.tolist()]).encode()).hexdigest()
    series = (first.SeriesInstanceUID, first.StudyInstanceUID, phase, row[phase], len(headers), checksum)
    return series, grid, set(uids)


def register(db, patient, study, visit, series):
    db.execute("INSERT OR IGNORE INTO patients VALUES(?)", (patient,))
    db.execute("INSERT OR IGNORE INTO visits VALUES(?,?)", (patient, visit))
    db.execute("INSERT OR IGNORE INTO mr_studies VALUES(?,?,?)", (study, patient, visit))
    owner = db.execute("SELECT patient,visit FROM mr_studies WHERE study=?", (study,)).fetchone()
    if owner != (patient, visit):
        raise ValueError("Study already assigned to another visit")
    for item in series:
        if item[1] != study:
            raise ValueError("Series belongs to another study")
        db.execute("INSERT INTO mr_series VALUES(?,?,?,?,?,?) ON CONFLICT(uid) DO NOTHING", item)
        if db.execute("SELECT * FROM mr_series WHERE uid=?", (item[0],)).fetchone() != item:
            raise ValueError("Series identity or geometry changed")


def audit(db, manifest, raw):
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    source = digest(manifest)
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["study_uid"] for r in rows}) != len(rows):
        raise ValueError("Empty manifest or repeated study")
    passed = 0
    for i, row in enumerate(rows, 1):
        patient, study = row["patient_id"], row["study_uid"]
        stamp = hashlib.sha256(json.dumps(row, sort_keys=True).encode())
        try:
            for phase in ("pre", "post1"):
                folder = (raw / row[phase]).resolve()
                if not folder.is_relative_to(raw.resolve()):
                    raise ValueError("Path outside raw data")
                for path in sorted(folder.iterdir()):
                    stat = path.stat()
                    stamp.update(json.dumps([path.name, stat.st_size, stat.st_mtime_ns]).encode())
            cached = db.execute("SELECT 1 FROM checks WHERE manifest_sha256=? AND study=? "
                                "AND input_sha256=? AND error IS NULL",
                                (source, study, stamp.hexdigest())).fetchone()
            if cached:
                passed += 1
                continue
            pre, a, uids = inspect(row, "pre", raw)
            post, b, other = inspect(row, "post1", raw)
            if pre[0] == post[0] or uids & other:
                raise ValueError("Repeated series or slices across phases")
            if a.shape != b.shape or not np.allclose(a, b, atol=1e-4, rtol=0):
                raise ValueError("Phase grid mismatch")
            with db:
                register(db, patient, study, row.get("visit") or "index", [pre, post])
                db.execute("INSERT OR REPLACE INTO checks VALUES(?,?,?,?,NULL)",
                           (source, patient, study, stamp.hexdigest()))
            passed += 1
        except (ValueError, InvalidDicomError, OSError, AttributeError, sqlite3.IntegrityError) as exc:
            with db:
                db.execute("INSERT OR REPLACE INTO checks VALUES(?,?,?,?,?)",
                           (source, patient, study, stamp.hexdigest(), str(exc)))
        if i % 10 == 0:
            print(f"Checked {i}/{len(rows)}, passed {passed}", flush=True)
    return {"total": len(rows), "passed": passed, "review": len(rows)-passed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database)) as connection:
        print(audit(connection, args.manifest, DATA / "raw"))
