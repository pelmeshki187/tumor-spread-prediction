"""Publish only aggregate results from the paired local continuations."""
import json

from project_data import DATA, ROOT, save_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(cohort):
    trial = DATA / "runs" / (cohort + "_technical")
    folder = trial / "v3"
    base = read(ROOT / "reports/mri/dynamic64_1000.json")[cohort]["raw_50"]
    depth = read(folder / "depth1000.json")
    scores = {"v2": base, "v2_depth": depth["mean"]}
    modes = ("control", "hard")
    if cohort == "ispy":
        modes += ("aug", "expand", "longer", "refine")
    for mode in modes:
        steps = 2000 if mode in ("longer", "refine") else 1500
        run = folder / f"{mode}_64_{steps}"
        final = read(run / "metrics.json")[-1]
        if final["step"] != steps or len(final["cases"]) != 2:
            raise ValueError("Incomplete continuation")
        scores[mode] = final["mean"]
        scores[mode + "_depth"] = read(run / "depth.json")["mean"]
        if cohort == "ispy" and mode in ("control", "hard"):
            scores[mode + "_plane256"] = read(run / "plane256.json")["mean"]
    for variant, values in scores.items():
        print(cohort, variant, *(round(values[k], 4) for k in
              ("dice", "precision", "recall", "ratio", "fp_ml", "hd95_mm")))
    return dict(train=8, expanded_train=24 if cohort == "ispy" else None,
                validation=2, seed=42, threshold=.5, depth_limit=depth["limit"],
                loo_exceeded=depth["missed"], physical_units_verified=False, scores=scores)


if __name__ == "__main__":
    save_json(ROOT / "reports/mri/pilot_v3.json", {c: compare(c) for c in ("ispy", "mama")})
