"""Run a reviewed server experiment. Default operation only prints the plan."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from project_data import DATA, ROOT, save_json, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_cohort(cases, patients, missing):
    counts = {}
    for role in ("train", "val"):
        expected = set(patients[role]) - set(missing[role])
        actual = [c["patient_key"] for c in cases if c["role"] == role]
        if not expected or len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Prepared {role} differs from audited cohort")
        counts[role] = len(actual)
    if sum(counts.values()) != len(cases):
        raise ValueError("Unexpected patient role")
    return counts


def verify(raw, audit):
    info = read(raw/"index.json")
    if (audit["duplicate_phases"] or info["mode"] != "development" or not info["cases"]
            or any(info["sources"][k] != audit[k] for k in ("split", "manifest", "crosswalk"))):
        raise ValueError("Audit and prepared dataset do not match")
    split = DATA/"splits/segmentation.json"
    if (sha256(split) != audit["split"] or read(split)["pilot_sha256"] != audit["pilots"]
            or sha256(DATA/"manifests/pilot_ids.json") != audit["pilots"]):
        raise ValueError("Split or pilot list changed")
    patients = read(split)["patients"]
    counts = check_cohort(info["cases"], patients, audit["missing"])
    from audit_server import fingerprint, read_volume
    for case in info["cases"]:
        key = case["patient_key"]
        if sha256(raw/"labelsTr"/f"{key}.nii.gz") != case["sha256"]["mask"]:
            raise ValueError("Prepared reference mask changed")
        for i, phase in enumerate(("pre", "post1")):
            path = raw/"imagesTr"/f"{key}_{i:04d}.nii.gz"
            if audit["fingerprints"].get(fingerprint(read_volume(path)[0])) != [key, phase]:
                raise ValueError("Unaudited volume")
    return counts


def monitor(path):
    try:
        return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used",
                                 "--format=csv,noheader,nounits", "-l", "5", "-f", str(path)])
    except FileNotFoundError:
        return None


def comparison(runs):
    compare_pair(runs, "s1", "s2", "comparison")
    compare_pair(runs, "s2", "s2_hard", "comparison_hard")


def compare_pair(runs, baseline, candidate, filename):
    from segmentation_report import summary
    files = [runs/name/"roi/rois.json" for name in (baseline, candidate)]
    if not all(p.is_file() for p in files):
        return
    a, b = map(read, files)
    if a["index_sha256"] != b["index_sha256"]:
        raise ValueError("Different validation cohorts")
    rows = [{r["patient_key"]: r for r in data["cases"] if r["role"] == "val"}
            for data in (a, b)]
    if not rows[0] or rows[0].keys() != rows[1].keys():
        raise ValueError("Validation IDs differ")
    fields = ("dice", "recall", "volume_error_ml")
    pairs = [(r, rows[1][k]) for k, r in rows[0].items()
             if "metrics" in r and "metrics" in rows[1][k]]
    changes = [{f: y["metrics"][f]-x["metrics"][f] for f in fields} for x, y in pairs]
    result = dict(total=len(rows[0]), paired=len(pairs))
    result[f"{candidate}_minus_{baseline}"] = summary(changes)
    left, right = baseline.upper(), candidate.upper()
    lines = [f"# {left} и {right} на валидации", "", f"Общих оценок {len(pairs)} из {len(rows[0])}.",
             "", f"| Метрика | {left} | {right} | {right} − {left} |", "|---|---:|---:|---:|"]
    if pairs:
        for field in fields:
            values = [sum(p[i]["metrics"][field] for p in pairs)/len(pairs) for i in (0, 1)]
            lines.append(f"| {field} | {values[0]:.4f} | {values[1]:.4f} | {values[1]-values[0]:+.4f} |")
    for name, group in zip((baseline, candidate), rows):
        result[name] = summary([{**r, **r.get("metrics", {})} for r in group.values()])
    lines.append(f"| Отказы | {result[baseline]['failed']} | {result[candidate]['failed']} | |")
    save_json(runs/f"{filename}.json", result)
    (runs/f"{filename}.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(cfg, action, resume):
    from nnunet_stage import stage, final_weights
    from prepare_roi import prepare
    from segmentation_report import report
    opts = dict(number=cfg["id"], preset=cfg["preset"], trainer=cfg["trainer"],
                processes=cfg["processes"])
    raw = Path(os.environ["nnUNet_raw"])/f"Dataset{cfg['id']:03d}_BreastDCE"
    audit = DATA/"manifests/audit.json"
    counts = verify(raw, read(audit))
    if action == "check":
        print("Verified audited development data", counts)
        return
    root = DATA/"runs"/cfg["name"]
    root.mkdir(exist_ok=True, parents=True)
    identity = dict(config=cfg, index=sha256(raw/"index.json"), audit=sha256(audit),
                    split=read(audit)["split"], git=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    scripts={p.name: sha256(p) for p in (ROOT/"scripts").glob("*.py")})
    if cfg["trainer"] == "nnUNetTrainerDCEHard":
        trainer_path = ROOT / "scripts/trainers/nnUNetTrainerDCEHard.py"
        identity["scripts"][trainer_path.name] = sha256(trainer_path)
    lock = root/"experiment.json"
    if lock.exists() and read(lock) != identity:
        raise ValueError("Experiment inputs changed. Use a fresh run.")
    save_json(lock, identity)
    weights = final_weights(opts["number"], opts["preset"], opts["trainer"])
    pred, roi = root/"pred", root/"roi"
    start = time.monotonic()
    run = root/f"{action}-{time.time_ns()}"
    gpu = monitor(run.with_suffix(".csv"))
    result = dict(action=action, resume=resume, success=False)
    try:
        if action in ("all", "segment"):
            if not resume and not (Path(os.environ["nnUNet_preprocessed"])/raw.name).exists():
                stage("plan", **opts)
            if weights.exists() or (not resume and weights.parent.exists()):
                raise FileExistsError("Training output exists. Use score or resume.")
            if resume and not (weights.parent/"checkpoint_latest.safetensors").exists():
                raise FileNotFoundError("No latest checkpoint")
            stage("resume" if resume else "train", **opts)
            result["checkpoint"] = sha256(weights)
        if action in ("all", "score"):
            if not pred.exists():
                stage("predict", source=raw, output=pred, **opts)
            prepare(raw, pred, roi, 64, 12., weights)
            report(roi/"rois.json")
            result["validation"] = read(roi/"quality.json")["val/all"]
            comparison(root.parent)
        if action == "ssl":
            if read(roi/"rois.json")["spec"]["segmenter_sha256"] != sha256(weights):
                raise ValueError("Segmenter changed")
            cmd = [sys.executable, str(ROOT/"scripts/train_ssl.py"), str(roi), str(root/"v2")]
            for k, v in cfg["ssl"].items():
                cmd.extend(["--"+k, str(v)])
            subprocess.run(cmd + (["--resume"] if resume else []), check=True)
            result["checkpoint"] = sha256(root/"v2/last.pt")
        result["success"] = True
    finally:
        if gpu:
            gpu.terminate()
            gpu.wait()
        log = run.with_suffix(".csv")
        if log.exists():
            values = [s.split(",")[-1].strip() for s in log.read_text().splitlines()]
            result["sampled_device_peak_mib"] = max((int(v) for v in values if v.isdigit()), default=None)
        result["seconds"] = time.monotonic()-start
        save_json(run.with_suffix(".json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--action", choices=["check", "all", "segment", "score", "ssl"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    if args.resume and args.action in ("score", "check"):
        parser.error("Use score or check without --resume")
    print(cfg, args.action, "execute" if args.execute else "dry run")
    if args.execute:
        execute(cfg, args.action, args.resume)
