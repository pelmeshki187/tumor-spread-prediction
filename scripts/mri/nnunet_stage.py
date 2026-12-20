"""Pinned nnU-Net 2.9 command line workflow for a single verified fold."""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from scripts.project_data import sha256 as digest
from scripts.project_data import save_json


def invoke(name, *args, shared_gpu=False):
    exe = Path(sys.executable).parent / ("nnUNetv2_" + name + (".exe" if os.name == "nt" else ""))
    env = os.environ.copy()
    if "nnUNetTrainerDCEHard" in args:
        scripts = Path(__file__).resolve().parent
        for key, path in (("nnUNet_extTrainer", scripts / "trainers"), ("PYTHONPATH", scripts.parent.parent)):
            env[key] = os.pathsep.join(filter(None, (str(path), env.get(key))))
    cmd = [str(exe)]
    if shared_gpu:
        cmd = [sys.executable, str(Path(__file__).with_name("nnunet_device.py")), name]
        env["nnUNet_compile"] = "false"
    subprocess.run([*cmd, *map(str, args)], check=True, env=env)


def limit_plan(path):
    """Keep the data spacing and ResEnc topology, checking all downsampling strides."""
    plan = json.loads(path.read_text())
    config = plan["configurations"]["3d_fullres"]
    strides = config["architecture"]["arch_kwargs"]["strides"]
    # Keep about 80 mm through-plane context in both measured configurations.
    depth = config["spacing"][0]
    if math.isclose(depth, 2., rel_tol=1e-4):
        patch = [40, 128, 128]
    elif math.isclose(depth, 1.25, rel_tol=1e-4):
        patch = [64, 96, 96]
    else:
        raise ValueError(f"No measured shared GPU patch for slice spacing {depth}")
    for size, limit, axis in zip(patch, config["patch_size"], zip(*strides, strict=True), strict=True):
        if size > limit or size % math.prod(axis):
            raise ValueError("Measured patch incompatible with this dataset plan")
    save_json(path.with_suffix(".original.json"), plan)
    print("ResEnc M patch", config["patch_size"], "->", patch, "batch 2", flush=True)
    config.update(patch_size=patch, batch_size=2)
    save_json(path, plan)


def check_cache(processed, plan, ids):
    config = json.loads(plan.read_text())["configurations"]["3d_fullres"]
    cache = processed / config["data_identifier"]
    files = {p.name for p in cache.iterdir() if p.is_file() and p.stat().st_size}
    expected = {key + ext for key in ids for ext in (".b2nd", "_seg.b2nd", "_properties.json")}
    if expected != files:
        raise ValueError("Preprocessed cases do not match the fixed split")


def final_weights(number, preset, trainer="nnUNetTrainer"):
    return (Path(os.environ["nnUNet_results"]) / f"Dataset{number:03d}_BreastDCE" /
            f"{trainer}__nnUNetResEncUNet{preset}Plans__3d_fullres/fold_0/checkpoint_final.safetensors")


def stage(action, number, preset="M", processes=2, output=None, source=None, trainer="nnUNetTrainer",
          shared_gpu=False):
    if version("nnunetv2") != "2.9.0":
        raise RuntimeError("Use the tested nnunetv2==2.9.0 environment")
    name = f"Dataset{number:03d}_BreastDCE"
    raw = Path(os.environ["nnUNet_raw"]) / name
    processed = Path(os.environ["nnUNet_preprocessed"]) / name
    index = json.loads((raw / "index.json").read_text())
    splits = json.loads((raw / "splits_final.json").read_text())
    expected = {role: sorted(c["patient_key"] for c in index["cases"] if c["role"] == role)
                for role in ("train", "val")}
    ids = expected["train"] + expected["val"]
    if (splits != [expected] or len(set(ids)) != len(index["cases"]) or not all(expected.values())
            or {p.name for p in (raw / "labelsTr").iterdir()} != {k+".nii.gz" for k in ids}
            or {p.name for p in (raw / "imagesTr").iterdir()} !=
            {f"{k}_{n:04d}.nii.gz" for k in ids for n in range(2)}):
        raise ValueError("Unexpected cases or split")
    plans = f"nnUNetResEncUNet{preset}Plans"
    config = ["-p", plans, "-tr", trainer]
    stamp = {"index": digest(raw / "index.json"), "dataset": digest(raw / "dataset.json"),
             "splits": digest(raw / "splits_final.json"), "plans": plans}
    marker = processed / "verified_inputs.json"
    plan = processed / (plans + ".json")
    if shared_gpu:
        if preset != "M":
            raise ValueError("Only ResEnc M was measured on the shared device")
        stamp["shared_gpu"] = True
    if action == "plan":
        if processed.exists():
            raise FileExistsError("Use a fresh dataset ID to avoid stale preprocessing")
        for r in index["cases"]:
            for channel, checksum in r["sha256"].items():
                key = r["patient_key"]
                path = (raw / "labelsTr" / f"{key}.nii.gz" if channel == "mask" else
                        raw / "imagesTr" / f"{key}_{int(channel):04d}.nii.gz")
                if digest(path) != checksum:
                    raise ValueError(f"Changed input for {key}")
        invoke("plan_and_preprocess", "-d", number, "-pl", "nnUNetPlannerResEnc"+preset,
               "--verify_dataset_integrity", "-c", "3d_fullres", "-npfp", processes, "-np", processes,
               *(["--no_pp"] if shared_gpu else []))
        if not plan.is_file():
            raise RuntimeError("Missing ResEnc plans")
        if shared_gpu:
            limit_plan(plan)
            invoke("preprocess", "-d", number, "-plans_name", plans, "-c", "3d_fullres", "-np", processes)
            check_cache(processed, plan, ids)
        stamp["plan_sha256"] = digest(plan)
        save_json(processed / "splits_final.json", splits)
        save_json(marker, stamp)
        return
    stamp["plan_sha256"] = digest(plan)
    if json.loads(marker.read_text()) != stamp or json.loads(
            (processed / "splits_final.json").read_text()) != splits:
        raise ValueError("Inputs or validation fold changed")
    if shared_gpu:
        check_cache(processed, plan, ids)
    device = {"shared_gpu": True} if shared_gpu else {}
    if action == "predict":
        if source is None or output is None or output.exists():
            raise ValueError("Supply --source and a new --output directory")
        info = json.loads((source / "index.json").read_text())
        if info["sources"]["split"] != index["sources"]["split"]:
            raise ValueError("Different patient split")
        folder = source / ("imagesTr" if info["mode"] == "development" else "images")
        checkpoint = final_weights(number, preset, trainer)
        weight_hash = digest(checkpoint)
        input_hash = digest(source/"index.json")
        for case in info["cases"]:
            for channel in ("0", "1"):
                image = folder / f"{case['patient_key']}_{int(channel):04d}.nii.gz"
                if digest(image) != case["sha256"][channel]:
                    raise ValueError("Prediction input changed")
        invoke("predict", "-i", folder, "-o", output, "-d", number, "-c", "3d_fullres",
               "-f", 0, *config, "-chk", checkpoint.name, "-npp", processes, "-nps", processes, **device)
        if weight_hash != digest(checkpoint) or input_hash != digest(source/"index.json"):
            raise RuntimeError("Inputs changed during inference")
        save_json(output/"prediction.json", dict(segmenter_sha256=weight_hash, index_sha256=input_hash,
                  training=stamp, masks={p.name: digest(p) for p in output.glob("*.nii.gz")}))
    else:
        flags = []
        if action == "resume":
            flags = ["--val" if final_weights(number, preset, trainer).exists() else "--c"]
        invoke("train", number, "3d_fullres", 0, *config, *flags, **device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "train", "resume", "predict"])
    parser.add_argument("--id", type=int, default=501, dest="number")
    parser.add_argument("--preset", choices=["M", "L"], default="M")
    parser.add_argument("--trainer", choices=["nnUNetTrainer", "nnUNetTrainerDiceTopK10Loss",
                                              "nnUNetTrainerDCEHard"],
                        default="nnUNetTrainerDCEHard")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--shared-gpu", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    stage(**vars(parser.parse_args()))
