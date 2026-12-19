"""Compare paired seed-42 trials. Only aggregate values leave data/."""
import argparse
import json

import numpy as np
import blosc2
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree

from project_data import DATA, ROOT, save_json


def measure(pred, ref, spacing):
    n, m = int(pred.sum()), int(ref.sum())
    tp = int((pred & ref).sum())
    hd = None
    if n:
        a, b = [np.argwhere(x ^ binary_erosion(x)) * spacing for x in (ref, pred)]
        hd = max(float(np.percentile(cKDTree(x).query(y)[0], 95)) for x, y in ((a, b), (b, a)))
    ml = float(np.prod(spacing)) / 1000
    ids, _ = label(pred)
    sizes = np.bincount(ids.ravel())
    sizes[np.unique(ids[ref])] = 0
    sizes[0] = 0
    return dict(dice=2*tp/(n+m), precision=tp/max(n, 1), recall=tp/m,
                detached_fp_ml=float(sizes.sum())*ml, largest_detached_ml=float(sizes.max())*ml,
                ratio=n/m, absolute_relative_error=abs(n-m)/m, fp_ml=(n-tp)*ml,
                volume_error_ml=abs(n-m)*ml, hd95_mm=hd, empty=int(not n))


def aggregate(rows):
    return {k: (float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows)
                else None) for k in rows[0]}


def filter_small(pred, spacing):
    ids, _ = label(pred)
    keep = np.bincount(ids.ravel()) * np.prod(spacing) >= 100
    keep[0] = False
    return keep[ids]


def confident_components(prob):
    """Keep all 0.5 components containing a high-confidence core."""
    ids, count = label(prob > .5)
    keep = np.zeros(count+1, dtype=bool)
    keep[ids[prob > .95]] = True
    return keep[ids]


def preview(folder, index, ref, pred, spacing, dest):
    """Two rows per case: slices with most reference and most false positives."""
    key = json.loads((folder / "splits_final.json").read_text())[0]["val"][index]
    source = folder / "nnUNetPlans_3d_fullres" / key
    mask = blosc2.open(str(source) + "_seg.b2nd", mode="r")
    assert np.array_equal(mask[0] == 1, ref)
    post = np.asarray(blosc2.open(str(source) + ".b2nd", mode="r")[1]).reshape(ref.shape)
    canvas = Image.new("RGB", (1080, 800), "#121821")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "Post1   /   green: TP    orange: FP    cyan: FN    /    threshold 0.50")
    for row, target in enumerate((ref, pred & ~ref)):
        for axis in range(3):
            axes = tuple(j for j in range(3) if j != axis)
            pos = int(target.sum(axis=axes).argmax())
            img, a, b = [v.take(pos, axis) for v in (post, ref, pred)]
            gray = np.clip((img + 2)*42, 0, 255).astype(np.uint8)
            rgb = np.repeat(gray[..., None], 3, axis=2)
            rgb[a & b] = [70, 235, 110]
            rgb[b & ~a] = [255, 115, 40]
            rgb[a & ~b] = [30, 200, 255]
            size = np.array(img.shape) * spacing[list(axes)]
            tile = Image.fromarray(rgb).resize(tuple(np.maximum(1, size[::-1]*350/size.max()).astype(int)))
            x, y = axis*360, 32+row*382
            draw.text((x+12, y), f"{'Reference' if not row else 'FP'} max | axis {axis} | {pos}")
            canvas.paste(tile, (x+(360-tile.width)//2, y+20+(350-tile.height)//2))
    canvas.save(dest)


def analyze(cohort, steps):
    trial = DATA / "runs" / (cohort + "_technical")
    out = trial / "dynamic64"
    plans, = (trial / "nnUNet_preprocessed").glob("*/nnUNetResEncUNetMPlans.json")
    spacing = np.array(json.loads(plans.read_text())["configurations"]["3d_fullres"]["spacing"])
    old = json.loads((trial / "mixed_100_42_aug0_post0.json").read_text())["validation"]
    new = json.loads((out / f"{steps}.json").read_text())
    rows = {}
    for i, baseline in enumerate(old):
        with np.load(out / f"{steps}_{i}.npz") as data:
            prob, ref = data["prob"], data["ref"]
        assert ref.sum() == baseline["reference_voxels"] > 0
        for threshold in range(10, 100, 5):
            pred = prob > threshold/100
            if threshold == 50:
                preview(plans.parent, i, ref, pred, spacing, out / f"{steps}_{i}.png")
                score = measure(pred, ref, spacing)
                assert abs(score["dice"] - new["validation"][i]["dice"]) < 1e-6
                rows.setdefault("filtered_50", []).append(measure(filter_small(pred, spacing), ref, spacing))
                rows.setdefault("core_95", []).append(measure(confident_components(prob), ref, spacing))
                rows.setdefault("raw_50", []).append(score)
            n, m, tp = int(pred.sum()), int(ref.sum()), int((pred & ref).sum())
            rows.setdefault(str(threshold), []).append(dict(dice=2*tp/(n+m), precision=tp/max(n, 1),
                recall=tp/m, ratio=n/m, absolute_relative_error=abs(n-m)/m, empty=int(not n)))
    save_json(out / f"scores_{steps}.json", rows)
    result = {k: aggregate(v) for k, v in rows.items()}
    result["baseline"] = aggregate([dict(dice=r["dice"], precision=r["precision"], recall=r["recall"],
        ratio=r["predicted_voxels"]/r["reference_voxels"],
        absolute_relative_error=abs(r["predicted_voxels"]/r["reference_voxels"]-1)) for r in old])
    result["peak_mib"] = new["peak_mib"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    scores = {c: analyze(c, args.steps) for c in ("mama", "ispy")}
    save_json(ROOT / "reports/mri" / f"dynamic64_{args.steps}.json", scores)
    for cohort, values in scores.items():
        best = max((k for k in values if k.isdigit()), key=lambda k: values[k]["dice"])
        print(cohort, values["baseline"], values["raw_50"], values["filtered_50"], best, values[best])
