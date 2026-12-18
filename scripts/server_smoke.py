"""Small offline integration checks. Run with the isolated server interpreter."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk

import prepare_mri
from mri_io import digest, read_volume
from prepare_roi import prepare
from project_data import save_json


def sample(root, size=16):
    raw = root / "raw"
    raw.mkdir()
    manifest = root / "index.csv"
    walk = root / "crosswalk.csv"
    split = root / "segmentation.json"
    roles = {"train": ["p0", "p1", "p2", "p3"], "val": ["p4", "p5"], "duke": ["p6", "p7", "p8"]}
    with walk.open("w", newline="") as a, manifest.open("w", newline="") as b:
        m, c = csv.writer(b), csv.writer(a)
        m.writerow(prepare_mri.FIELDS)
        c.writerow(["collection", "source_id", "patient_key", "study_uid", "evidence", "role"])
        for i in range(9):
            key = f"p{i}"
            c.writerow(["fake", key, key, key, "synthetic", "duke" if i >= 6 else "development"])
            names = [f"{key}_{part}.nii.gz" for part in ("pre", "post", "mask")]
            m.writerow([key, key, key, *names])
            x = np.random.default_rng(i).normal(size=(24, 24, 24)).astype(np.float32)
            mask = np.zeros_like(x, dtype=np.uint8)
            mask[8:14, 7:14, 8:14] = 1
            for name, array in zip(names, (x, x+mask*(i+1), mask)):
                image = sitk.GetImageFromArray(array)
                image.SetSpacing((1., 1., 1.5))
                sitk.WriteImage(image, str(raw / name))
    save_json(split, {"sha256": digest(walk), "patients": roles})
    prepare_mri.RAW = raw
    rows = prepare_mri.records(manifest, walk, split)
    for mode in ("development", "duke"):
        dest = root / mode
        prepare_mri.prepare(rows, dest, mode, {"split": digest(split)})
        # Reference masks stand in for predictions only in this synthetic fixture.
        labels = dest / ("labelsTr" if mode == "development" else "references")
        save_json(labels/"prediction.json", dict(segmenter_sha256=digest(manifest),
                  index_sha256=digest(dest/"index.json"),
                  masks={p.name: digest(p) for p in labels.glob("*.nii.gz")}))
        prepare(dest, labels, root / (mode + "_roi"), size, 3, manifest)
        (labels/"prediction.json").unlink()
    return root / "development"


class Smoke(unittest.TestCase):
    def test_runner(self):
        import audit_server
        import nnunet_stage
        import run_experiment
        from unittest.mock import patch
        from project_data import ROOT
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            sample(root)
            for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
                os.environ[name] = str(root/name)
            walk, manifest = root/"crosswalk.csv", root/"index.csv"
            pilots, split = root/"manifests/pilot_ids.json", root/"splits/segmentation.json"
            save_json(pilots, [f"pilot{i}" for i in range(170)])
            groups = audit_server.assign(audit_server.pd.read_csv(walk, dtype=str))
            save_json(split, dict(sha256=digest(walk), patients=groups, pilot_sha256=digest(pilots)))
            with patch.object(audit_server, "RAW", root/"raw"):
                audit = audit_server.audit(manifest, walk, split, pilots, root/"manifests/audit.json")
            raw = root/"nnUNet_raw/Dataset501_BreastDCE"
            prepare_mri.prepare(prepare_mri.records(manifest, walk, split), raw, "development",
                                {k: audit[k] for k in ("split", "manifest", "crosswalk")})

            def fake(name, *args):
                if name == "plan_and_preprocess":
                    save_json(root/"nnUNet_preprocessed"/raw.name/"nnUNetResEncUNetMPlans.json", {})
                elif name == "train":
                    path = nnunet_stage.final_weights(501, "M", args[args.index("-tr")+1])
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"synthetic")
                elif name == "predict":
                    dest = args[args.index("-o")+1]
                    dest.mkdir()
                    for p in (raw/"labelsTr").glob("*.nii.gz"):
                        (dest/p.name).write_bytes(p.read_bytes())
                else:
                    self.fail(name)

            with patch.object(nnunet_stage, "invoke", fake), patch.object(run_experiment, "DATA", root), \
                    patch.object(run_experiment, "monitor", return_value=None):
                for name in ("s1", "s2"):
                    cfg = run_experiment.read(ROOT/f"configs/segmentation/{name}.json")
                    run_experiment.execute(cfg, "check", False)
                    self.assertFalse((root/"runs"/name).exists())
                    run_experiment.execute(cfg, "all", False)
                self.assertEqual(run_experiment.read(root/"runs/comparison.json")["paired"], 1)

    def test_audit_and_weights(self):
        import audit_server
        from unittest.mock import patch
        from segmentation_report import report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = sample(root)
            report(root/"development_roi/rois.json")
            quality = json.loads((root/"development_roi/quality.json").read_text())
            self.assertEqual(quality["val/source/fake"]["n"], 2)
            from run_experiment import comparison
            for name in ("s1", "s2", "s2_hard"):
                save_json(root/name/"roi/rois.json", json.loads(
                    (root/"development_roi/rois.json").read_text()))
            comparison(root)
            hard = json.loads((root/"comparison_hard.json").read_text())
            self.assertEqual(hard["paired"], 2)
            self.assertIn("s2_hard_minus_s2", hard)
            comparison_result = json.loads((root/"comparison.json").read_text())
            self.assertEqual(comparison_result["paired"], 2)
            self.assertEqual(comparison_result["s2_minus_s1"]["dice"]["mean"], 0)
            pred = root/"pred"
            save_json(pred/"prediction.json", {"segmenter_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "weights"):
                prepare(dataset, pred, root/"bad", 16, 3, root/"index.csv")
            walk, split, pilots = root/"crosswalk.csv", root/"split.json", root/"pilots.json"
            save_json(pilots, [f"pilot{i}" for i in range(170)])
            groups = audit_server.assign(audit_server.pd.read_csv(walk, dtype=str))
            save_json(split, dict(sha256=digest(walk), patients=groups, pilot_sha256=digest(pilots)))
            with patch.object(audit_server, "RAW", root/"raw"):
                args = (root/"index.csv", walk, split, pilots, root/"audit.json")
                self.assertEqual(len(audit_server.audit(*args)["fingerprints"]), 18)
                (root/"raw/p1_pre.nii.gz").write_bytes((root/"raw/p0_pre.nii.gz").read_bytes())
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    audit_server.audit(*args)

    def test_diversity_penalty(self):
        import torch
        from train_ssl import concentration
        rank_one = torch.arange(8.).reshape(8, 1).repeat(1, 4)
        balanced = torch.eye(8).repeat(2, 1).requires_grad_()
        self.assertAlmostEqual(concentration(rank_one.repeat(2, 1)).item(), 1.)
        score = concentration(balanced)
        self.assertAlmostEqual(score.item(), 1/7)
        score.backward()
        self.assertTrue(torch.isfinite(balanced.grad).all())

    def test_download_boundaries(self):
        from unittest.mock import patch
        import sample_mama
        with tempfile.TemporaryDirectory() as tmp, patch.object(sample_mama.requests, "get") as get:
            target = Path(tmp) / "case.nii.gz"
            get.return_value.status_code = 200
            get.return_value.text = "https://example.invalid/mock"
            response = get.return_value.__enter__.return_value
            response.status_code = 200
            response.headers = {}
            response.iter_content.return_value = [b"1234"]
            with self.assertRaises(ValueError):
                sample_mama.fetch("syn1", "dummy", target, 3)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertNotIn("headers", get.call_args_list[1].kwargs)

    @unittest.skipUnless(os.environ.get("SMOKE_RESENC") == "1", "Optional CUDA ResEnc trial")
    def test_resenc(self):
        from nnunet_stage import stage
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
                (root / name).mkdir()
                os.environ[name] = str(root / name)
            os.environ["nnUNet_compile"] = "false"
            sample(root).rename(root / "nnUNet_raw/Dataset901_BreastDCE")
            stage("plan", 901, processes=1)
            from nnunetv2.run.run_training import get_trainer_from_args
            trainer = get_trainer_from_args("Dataset901_BreastDCE", "3d_fullres", 0,
                                            plans_identifier="nnUNetResEncUNetMPlans")
            trainer.initialize()
            shape = tuple(trainer.configuration_manager.patch_size)
            x = torch.randn(2, 2, *shape)
            y = (x[:, :1] > 0).float()
            targets = [torch.nn.functional.interpolate(y, scale_factor=tuple(s)).long()
                       for s in trainer._get_deep_supervision_scales()]
            first = next(trainer.network.parameters())
            before = first.detach().clone()
            for _ in range(5):
                loss = trainer.train_step({"data": x, "target": targets})["loss"]
                self.assertTrue(torch.isfinite(loss))
                print("ResEnc M", shape, loss.item(), torch.cuda.max_memory_allocated()/2**20)
            self.assertFalse(torch.equal(before, first))
            model = Path(trainer.output_folder_base)
            save_json(model / "plans.json", trainer.plans_manager.plans)
            save_json(model / "dataset.json", trainer.dataset_json)
            trainer.save_checkpoint(str(Path(trainer.output_folder) / "checkpoint_final.safetensors"))
            stage("predict", 901, processes=0, source=root / "duke", output=root / "pred")
            for key in ("p6", "p7", "p8"):
                image, _ = read_volume(root / "pred" / f"{key}.nii.gz")
                self.assertEqual(image.GetSize(), (24, 24, 24))

    def test_training(self):
        import torch
        from train_ssl import run
        from extract_embeddings import export
        from encoder3d import nt_xent
        device = os.environ.get("SMOKE_DEVICE", "cpu")
        z = torch.eye(4)
        self.assertLess(nt_xent(z, z), nt_xent(z, z.roll(1, 0)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = device == "cuda"
            sample(root, 64 if full else 16)
            args = (root / "development_roi", root / "model")
            options = dict(epochs=2, batch=4 if full else 2, width=32 if full else 8, device=device)
            if os.environ.get("SMOKE_MLFLOW") == "1":
                # Exit each trainer process to release SQLite handles before cleanup on Windows.
                for flags in (["--stop-after", "1"], ["--resume"]):
                    subprocess.run([sys.executable, str(Path(__file__).with_name("train_ssl.py")),
                                    *map(str, args), "--mlflow-log", *flags,
                                    *[arg for k,v in options.items() for arg in ("--"+k, str(v))]], check=True)
                history = json.loads((args[1] / "metrics.json").read_text())
            else:
                run(*args, **options, stop_after=1)
                history = run(*args, **options, resume=True)
            self.assertEqual(len(history), 2)
            checkpoint = root / "model/last.pt"
            ids = root / "cohort.csv"
            ids.write_text("patient_id\np6\np7\np8\n")
            output = root / "features.csv"
            export(root / "duke_roi", checkpoint, ids, output, device)
            with output.open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(rows[0]), options["width"]*8+2)
            if device == "cpu":
                continuous = run(args[0], root / "continuous", **{**options, "mlflow_log": False})
                self.assertAlmostEqual(history[-1]["loss"], continuous[-1]["loss"], places=5)

    def test_dicom_physical_order(self):
        from pydicom.uid import generate_uid, ExplicitVRLittleEndian, MRImageStorage
        from pydicom.dataset import FileDataset, FileMetaDataset
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            series, study = generate_uid(), generate_uid()
            for i, z in enumerate([4, 0, 2]):
                path = directory / f"{i}.dcm"
                meta = FileMetaDataset()
                meta.TransferSyntaxUID = ExplicitVRLittleEndian
                meta.MediaStorageSOPClassUID = MRImageStorage
                meta.MediaStorageSOPInstanceUID = generate_uid()
                d = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
                d.SOPClassUID, d.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
                d.PatientID, d.Modality = "fake", "MR"
                d.SeriesInstanceUID, d.StudyInstanceUID = series, study
                d.ImageOrientationPatient, d.ImagePositionPatient = [1,0,0,0,1,0], [0,0,z]
                d.PixelSpacing = [1,1]
                d.Rows = d.Columns = 8
                d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
                d.BitsAllocated = d.BitsStored = 16
                d.HighBit, d.PixelRepresentation = 15, 0
                d.PixelData = np.full((8, 8), z, dtype="<u2").tobytes()
                d.save_as(path, enforce_file_format=True)
            image, ids = read_volume(directory)
            self.assertEqual(ids[1], series)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0], [0, 2, 4])
            d.ImagePositionPatient = [0, 0, 3]
            d.save_as(path)
            with self.assertRaises(ValueError):
                read_volume(directory)

    def test_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
                os.environ[name] = tmp
            from nnunetv2.experiment_planning.verify_dataset_integrity import verify_dataset_integrity
            dataset = sample(root)
            verify_dataset_integrity(str(dataset), num_processes=1)
            info = json.loads((root / "development_roi/rois.json").read_text())
            self.assertEqual(info["failed"], 0)
            self.assertEqual(info["cases"][0]["metrics"]["dice"], 1.)
            self.assertEqual(len(list((dataset / "labelsTr").glob("*"))), 6)


if __name__ == "__main__":
    unittest.main()
