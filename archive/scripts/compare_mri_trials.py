"""Reproduce the two small technical comparisons and aggregate without patient IDs."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from project_data import DATA, ROOT, save_json

VARIANTS = {"pre_post1": (0, 0), "augmented": (1, 0), "post1_only": (0, 1), "hard_negatives": (0, 0)}


def invoke(name, *args):
    subprocess.run([sys.executable, str(Path(__file__).with_name(name)), *map(str, args)], check=True)


def collect(cohort, rerun):
    base = DATA / "runs" / (cohort + "_technical")
    segmentation = {}
    for variant, (aug, post) in VARIANTS.items():
        scores = []
        for seed in (42, 43):
            flags = (["--augment"] if aug else []) + (["--post-only"] if post else [])
            hard = variant == "hard_negatives"
            if hard:
                flags.append("--hard-negatives")
            if rerun:
                invoke("ispy_trial.py", "--cohort", cohort, "--mixed", "--steps", 100, "--seed", seed, *flags)
            stem = f"mixed_100_{seed}_aug{aug}_post{post}" + ("_hard" if hard else "")
            record = json.loads((base / (stem+".json")).read_text())
            if record.get("hard_negatives", False) != hard or len(record["validation"]) != 2:
                raise ValueError("Unexpected validation set or sampling")
            if (record["train"], record["reserved"], record["seed"], record["steps"],
                record["augment"], record["post_only"], record["mixed"]) != (8, 2, seed, 100, aug, post, True):
                raise ValueError("Incompatible trial settings")
            scores.append(record["validation"])
        segmentation[variant] = {
            "mean_" + metric: statistics.mean(case[metric] for sample in scores for case in sample)
            for metric in ("dice", "precision", "recall")
        }
        segmentation[variant]["dice_per_seed"] = [statistics.mean(case["dice"] for case in sample)
                                                   for sample in scores]
    ssl = {}
    for penalty in (0, 1):
        if rerun:
            invoke("ssl_trial.py", "--cohort", cohort, "--batch", 8, "--epochs", 40, "--diversity", penalty)
        probe = json.loads((base / f"ssl_probe_b8_e40_d{penalty}.json").read_text())
        if (probe["epochs"], probe["batch"], probe["diversity"]) != (40, 8, penalty):
            raise ValueError("Incompatible SSL settings")
        ssl[str(penalty)] = {"rank": probe["trained"]["effective_rank"],
                             "val_retrieved": probe["trained"]["val"]["retrieved"],
                             "val_margin": probe["trained"]["val"]["similarity_margin"]}
    return {"segmentation": segmentation, "ssl": ssl}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Repeat all training before summarizing")
    args = parser.parse_args()
    cohorts = {name: collect(name, args.rerun) for name in ("ispy", "mama")}
    ids = set()
    for folder in ("ispy_technical/nnUNet_raw/Dataset902_BreastDCE",
                   "mama_technical/nnUNet_raw/Dataset903_BreastDCE"):
        index = json.loads((DATA / "runs" / folder / "index.json").read_text())
        ids.update(r["source_id"] for r in index["cases"])
    for source in DATA.glob("raw/breastdcedl_ispy_*/source.json"):
        ids.update(json.loads(source.read_text())["cases"])
    save_json(DATA / "manifests/pilot_ids.json", sorted(ids))
    save_json(ROOT / "reports/mri/mri_trials.json", {
        "scope": "8 train and 2 reused validation volumes per cohort. Technical comparison only.",
        "seeds": [42, 43], "ssl_seed": 42,
        "cohorts": cohorts,
    })
