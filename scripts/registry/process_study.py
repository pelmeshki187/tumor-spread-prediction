"""One private job per process. Only checked, re-encoded voxels enter nnU-Net."""

import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import SimpleITK as sitk

from scripts.mri.mri_io import affine, binary, read_volume, same_grid
from scripts.mri.prepare_roi import crop
from scripts.mri.mask_metrics import geometry
from scripts.project_data import sha256
from scripts.registry.final_model import predict


def check(ok, msg="Нарушена целостность модели или данных"):
    if not ok:
        raise ValueError(msg)


def volume(path, fmt):
    if fmt == "dicom":
        import pydicom

        size = 0
        for f in path.iterdir():
            h = pydicom.dcmread(
                f,
                stop_before_pixels=True,
                specific_tags=[
                    "Rows",
                    "Columns",
                    "BitsAllocated",
                    "NumberOfFrames",
                    "SamplesPerPixel",
                    "Modality",
                ],
            )
            check(
                h.Modality == "MR"
                and int(getattr(h, "NumberOfFrames", 1)) == 1
                and h.SamplesPerPixel == 1
                and h.BitsAllocated in (8, 16, 32)
            )
            size += int(h.Rows) * int(h.Columns)
        check(size <= 128_000_000)
    else:
        import nibabel as nib

        image = nib.load(str(path))
        check(len(image.shape) == 3 and math.prod(image.shape) <= 128_000_000)
        check(image.get_data_dtype().kind in "uif" and image.get_data_dtype().itemsize <= 8)
        check(image.header.get_xyzt_units()[0] in ("mm", "unknown"))
        check(int(image.header["sform_code"]) or int(image.header["qform_code"]))
    return read_volume(path)


def convert(folder):
    fmt = (folder / "format").read_text()
    raw = folder / "raw"
    images, identities = [], []
    for i in range(2):
        if fmt == "dicom":
            path = raw / str(i)
            path.mkdir(exist_ok=True)
            for f in raw.glob(f"{i}_*"):
                f.rename(path / f.name)
        else:
            path = raw / f"{i}.{fmt}"
            if not path.exists():
                (raw / f"{i}_0").rename(path)
        image, ids = volume(path, fmt)
        size, spacing = np.array(image.GetSize()), np.array(image.GetSpacing())
        check(size.min() >= 8 and size.max() <= 2048 and spacing.min() >= 0.15 and spacing.max() <= 10)
        check((size * spacing).max() <= 700 and np.prod(size * spacing) < 100_000_000)
        a = sitk.GetArrayViewFromImage(image)
        check(a.min() < a.max())
        identities.append(ids)
        clean = sitk.GetImageFromArray(a.astype(np.float32))
        clean.CopyInformation(image)
        images.append(sitk.DICOMOrient(clean, "LPS"))
    if fmt == "dicom":
        first, second = identities
        check(first[0] == second[0] and first[2] == second[2] and first[1] != second[1])
    same_grid(*images)
    check(not np.array_equal(*[sitk.GetArrayViewFromImage(img) for img in images]))
    out = folder / "duke/images"
    out.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        sitk.WriteImage(image, str(out / f"{folder.name}_000{i}.nii.gz"))


def segment(stage, folder):
    (folder / "stage").write_text("Ожидание свободного GPU")
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        with (stage / "gpu.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(5)
                continue
            (folder / "stage").write_text("Сегментация nnU-Net")
            proc = subprocess.run(
                ["bash", str(Path(__file__).with_name("segment.sh")), str(stage), str(folder)],
                pass_fds=(lock.fileno(),),
            )
            if proc.returncode != 75:
                proc.check_returncode()
                return
        (folder / "stage").write_text("Ожидание свободного GPU")
        time.sleep(15)
    raise RuntimeError("GPU busy")


def matches_export(run, volume_mm3, vector):
    # Re-encoding a NIfTI can change the header and gzip stream without changing the image.
    import pandas as pd

    reference = pd.read_csv(run / "v2.csv", index_col=0).dropna()
    rows = reference.loc[np.isclose(reference.volume_mm3, volume_mm3, rtol=1e-5)]
    return bool(np.isclose(rows.iloc[:, 1:].to_numpy(), vector, atol=1e-5, rtol=1e-4).all(axis=1).any())


def analyze(folder, model_file, version, run, age, day):
    stage = run.parent
    frozen = json.loads((stage / "b501/internal501.freeze.json").read_text())
    check(sha256(model_file) == version)
    model = json.loads(model_file.read_text())
    dev = stage / "development501"
    checkpoint = dev / "runs/s2_hard/v2/last.pt"
    segmenter = (
        dev
        / "models/nnUNet_results/Dataset501_BreastDCE/nnUNetTrainerDCEHard__nnUNetResEncUNetMPlans__3d_fullres/fold_0/checkpoint_final.safetensors"
    )
    check(sha256(segmenter) == frozen["segment"] == model["spec"]["segmenter_sha256"])
    check(sha256(checkpoint) == frozen["encoder"] == model["encoder"])
    check(sha256(run / "v2.csv") == model["source"])
    (folder / "stage").write_text("Проверка фаз и геометрии")
    try:
        original = []
        if (folder / "format").read_text() != "dicom":
            for i in range(2):
                paths = list((folder / "raw").glob(f"{i}[_.]*"))
                original.append(sha256(paths[0]))
        convert(folder)
    except Exception:
        (folder / "error").write_text(
            "Проверьте формат, принадлежность фаз к одному исследованию, размеры и совмещение томов. Нужны две разные 3D-фазы."
        )
        raise
    segment(stage, folder)
    (folder / "stage").write_text("Измерение маски и извлечение признаков")
    uid = folder.name
    paths = [folder / "duke/images" / f"{uid}_000{i}.nii.gz" for i in range(2)]
    mask_path = folder / "pred_duke" / f"{uid}.nii.gz"
    files = {str(i): sha256(p) for i, p in enumerate(paths)}
    files["mask"] = sha256(mask_path)
    images = [read_volume(p)[0] for p in paths]
    label = read_volume(mask_path)[0]
    for img in images:
        same_grid(label, img)
    mask = binary(label)
    result = dict(
        study="empty",
        files=files,
        volume=None,
        diameter=None,
        risk=None,
        version=version[:12],
        training_match=False,
    )
    if mask.any():
        measures, _ = geometry(mask, affine(label))
        result.update(study="ready", volume=measures["volume_ml"], diameter=measures["diameter_mm"])
        old = json.loads((run / "duke/index.json").read_text())["cases"]
        result["training_match"] = any(
            [r["sha256"][k] for k in ("0", "1")] in (original, [files["0"], files["1"]]) for r in old
        )
        if day == 0 and not result["training_match"]:
            import torch
            from scripts.mri.encoder3d import ResNet18

            torch.set_num_threads(3)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            cfg = state["config"]
            check(cfg["spec"] == model["spec"] and cfg["split"] == model["split"] and state["epoch"] == 100)
            net = ResNet18(cfg["width"])
            net.load_state_dict(state["model"])
            enc = net.encoder.eval()
            data, _ = crop(images, label, cfg["spec"]["size"], cfg["spec"]["margin_mm"])
            with torch.inference_mode():
                vector = enc(torch.from_numpy(data)[None])[0].numpy()
            volume_mm3 = 1000 * result["volume"]
            result["training_match"] = matches_export(run, volume_mm3, vector)
            if not result["training_match"]:
                result["risk"] = predict(model, age, volume_mm3, vector)
    (folder / "result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    folder, model, version, run, age, day = sys.argv[1:]
    analyze(Path(folder), Path(model), version, Path(run), float(age), int(day))
