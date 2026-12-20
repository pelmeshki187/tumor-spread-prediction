import importlib.util
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.registry import agents
from scripts.registry.incoming import Studies, validate, receive


def envelope(**kwargs):
    meta = dict(confirmed=True, format="nii.gz", sizes=[[1], [1]], age=48, day=0, parent="")
    header = json.dumps(meta | kwargs).encode()
    return len(header).to_bytes(4, "big") + header + b"ab"


class UploadTests(unittest.TestCase):
    def test_receive(self):
        with TemporaryDirectory() as tmp:
            packet = envelope()
            self.assertEqual(receive(io.BytesIO(packet), len(packet), Path(tmp))["age"], 48)
            self.assertEqual((Path(tmp) / "1_0").read_bytes(), b"b")
            for invalid in [
                dict(confirmed=False),
                dict(format="dicom"),
                dict(age=True),
                dict(day=30),
                dict(age=110),
                dict(sizes=[[2], [1]]),
                dict(parent="xx"),
            ]:
                with self.assertRaises(ValueError):
                    validate(json.loads(envelope(**invalid)[4:-2]), 2)

    @patch("scripts.registry.incoming.threading.Thread.start")
    def test_visits(self, _):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = folder / "version"
            model.write_text("test")
            store = Studies(folder / "incoming", model, folder)

            def add(**kwargs):
                packet = envelope(**kwargs)
                return store.add(io.BytesIO(packet), len(packet))

            uid = add()
            with self.assertRaises(ValueError):
                add(parent=uid, day=10)
            with store.db() as db:
                db.execute(
                    "UPDATE studies SET status='ready', result=? WHERE id=?",
                    (json.dumps(dict(volume=2.0, diameter=10.0, files={})), uid),
                )
            second = add(parent=uid, day=10)
            self.assertEqual(store.lookup(patient=second)["visits"][0]["id"], uid)
            with self.assertRaises(sqlite3.IntegrityError):
                add(parent=uid, day=10)
            self.assertEqual(len(list(store.home.glob("MR-*"))), 2)
            self.assertEqual(store.lookup()["count"], 2)
            with self.assertRaises(KeyError):
                store.get("../bad", "study")

    def test_new_risk(self):
        uid = "MR-000000000A"
        p = dict(id=uid, status="ready", study="ready", risk=0.03, visits=[])

        def ask(text, role="risk"):
            return agents.answer(
                dict(cohort="uploads", patient=uid, role=role, message=text),
                {"uploads": dict(version="test")},
                lambda c, i: p if i == uid else None,
            )

        self.assertEqual(ask("Найди " + uid.lower(), "db")["open"], uid)
        self.assertIn("3,00 %", ask("Какой риск?")["text"])
        p.update(risk=None)
        self.assertIn("недоступен", ask("Какой риск?")["text"])
        p.update(study="empty")
        self.assertIn("пустая", ask("Какой риск?")["text"])

    @unittest.skipUnless(importlib.util.find_spec("SimpleITK"), "Server imaging dependencies")
    def test_dicom_conversion(self):
        import numpy as np
        import pydicom
        from pydicom.uid import generate_uid, ExplicitVRLittleEndian, MRImageStorage
        from scripts.registry.process_study import convert

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "format").write_text("dicom")
            (path / "raw").mkdir()
            study = generate_uid()
            for phase in range(2):
                series = generate_uid()
                for z in range(8):
                    ds = pydicom.Dataset()
                    ds.file_meta = pydicom.dataset.FileMetaDataset()
                    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                    ds.SOPClassUID = MRImageStorage
                    ds.StudyInstanceUID = study
                    ds.SeriesInstanceUID = series
                    ds.SOPInstanceUID = generate_uid()
                    ds.Modality = "MR"
                    ds.PatientID = "TEST"
                    ds.Rows = ds.Columns = 16
                    ds.BitsAllocated = ds.BitsStored = 16
                    ds.HighBit = 15
                    ds.PixelRepresentation = 0
                    ds.SamplesPerPixel = 1
                    ds.PhotometricInterpretation = "MONOCHROME2"
                    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                    ds.ImagePositionPatient = [0, 0, z]
                    ds.PixelSpacing = [1, 1]
                    ds.PixelData = (np.arange(256, dtype="uint16") + z + phase).tobytes()
                    ds.save_as(path / "raw" / f"{phase}_{7 - z}", enforce_file_format=True)
            convert(path)
            self.assertEqual(len(list((path / "duke/images").glob("*.nii.gz"))), 2)
            mismatch = path / "raw/1/1_0"
            ds = pydicom.dcmread(mismatch)
            ds.PatientID = "OTHER"
            ds.save_as(mismatch)
            with self.assertRaises(ValueError):
                convert(path)
