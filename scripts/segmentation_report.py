"""Patient bootstrap and private error galleries. One row per patient."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mask_metrics import overlap
from project_data import DATA, ROOT, save_json


def summary(rows):
    result = dict(n=len(rows), failed=sum("error" in r for r in rows))
    for field in ("dice", "recall", "precision", "missed", "focus_recall",
                  "signed_relative_error", "signed_volume_error_ml", "volume_error_ml", "hd95_mm",
                  "empty_prediction", "false_foci", "false_foci_ml", "diameter_error_mm",
                  "relative_volume_error"):
        values = [r[field] for r in rows if r.get(field) is not None]
        if values:
            rng = np.random.default_rng(42)
            boot = rng.choice(values, (2000, len(values))).mean(axis=1)
            result[field] = dict(n=len(values), mean=float(np.mean(values)),
                                 ci95=np.quantile(boot, [.025, .975]).tolist() if len(values)>1 else None)
            if field == "missed":
                # Wilson stays informative even when there are no observed misses.
                n, p, z = len(values), result[field]["mean"], 1.96
                center = p + z*z/(2*n)
                radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
                result[field]["ci95"] = np.clip(
                    np.array([center-radius, center+radius])/(1+z*z/n), 0, 1).tolist()
    return result


def aggregate(rows, size):
    groups = {}
    for r in rows:
        role = r["role"]
        tags = ["all", "source/"+r["collection"]]
        if r.get(size) is not None:
            tags.append("size/"+r[size])
        for tag in tags:
            groups.setdefault(role+"/"+tag, []).append(r)
    return {k: summary(v) for k, v in sorted(groups.items())}


def gallery(image, ref, pred, path):
    # Three rows: maximal reference, missed area and extra area.
    canvas = Image.new("RGB", (768, 840))
    draw = ImageDraw.Draw(canvas)
    for i, (name, area) in enumerate(zip(("Reference", "Missed", "Extra"),
                                        (ref, ref & ~pred, pred & ~ref))):
        z = int((area if area.any() else ref).sum(axis=(0, 1)).argmax())
        x, a, b = image[..., z].astype(float), ref[..., z], pred[..., z]
        lo, hi = np.percentile(x, [1, 99.8])
        rgb = np.repeat(np.clip((x-lo)*255/max(hi-lo, 1e-6), 0, 255).astype("uint8")[..., None], 3, 2)
        truth, errors = rgb.copy(), rgb.copy()
        truth[a] = (65, 224, 142)
        errors[a & b], errors[a & ~b], errors[b & ~a] = (65, 224, 142), (255, 65, 65), (55, 142, 255)
        draw.text((8, i*280+4), f"{name}   z={z}   |   Post 1                         Reference                                      TP / FN / FP")
        for j, panel in enumerate((rgb, truth, errors)):
            view = Image.fromarray(panel)
            view.thumbnail((256, 256))
            canvas.paste(view, (j*256+(256-view.width)//2, i*280+24))
    canvas.save(path)


def pilot():
    folder = DATA / "runs/ispy_technical/scratch/errors"
    rows = []
    for key in json.loads((folder/"run.json").read_text())["keys"]:
        with np.load(folder/(key+".npz")) as data:
            image, ref, pred = (data[k] for k in ("image", "ref", "pred"))
        gallery(image, ref, pred, folder/(key+".png"))
        rows.append(dict(key=key, role="test", collection="ISPY1", **overlap(ref, pred)))
    cutoff = float(np.median([r["reference_voxels"] for r in rows]))
    for r in rows:
        r["size"] = "small" if r["reference_voxels"] <= cutoff else "large"
    rows.sort(key=lambda r: r["recall"])
    save_json(folder/"cases.json", rows)
    links = []
    for i, r in enumerate(rows):
        links.append(f'<h3>#{i+1} Dice {r["dice"]:.3f} | Recall {r["recall"]:.3f} | '
                     f'Объём {r["reference_voxels"]} → {r["predicted_voxels"]} '
                     f'({r["signed_relative_error"]:+.1%}) | Очаги {r["detected"]}/{r["foci"]}</h3>'
                     f'<img loading="lazy" src="{r["key"]}.png">')
    (folder/"index.html").write_text('<meta charset="utf-8"><style>body{background:#121721;color:white;'
        'font:16px system-ui;max-width:800px;margin:auto}img{max-width:100%}</style>'
        '<h1>I-SPY 1 · ошибки сегментации</h1>Объём в вокселях. Зелёным отмечено совпадение, '
        'красным пропуск, синим лишняя ткань. Срезы по максимуму площади каждой категории.'
        + ''.join(links), encoding="utf-8")
    save_json(ROOT/"reports/mri/ispy_errors.json", dict(median_voxels=cutoff, groups=aggregate(rows, "size")))


def report(path):
    rows = []
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        row = {**case, **case.get("metrics", {})}
        if "reference" in row:
            v = row["reference"]["volume_ml"]
            row["size"] = "<1ml" if v < 1 else "1-10ml" if v < 10 else ">=10ml"
        rows.append(row)
    save_json(path.with_name("quality.json"), aggregate(rows, "size"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rois", type=Path)
    args = parser.parse_args()
    report(args.rois) if args.rois else pilot()
