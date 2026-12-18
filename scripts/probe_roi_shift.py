"""Local NACT reference-mask sensitivity probe. Never export weights to V2."""
import argparse
import csv
import gc
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import normalize

from encoder3d import ResNet18
from mri_io import binary, read_volume
from prepare_roi import crop
from project_data import DATA
from ssl_trial import crops
from train_ssl import run

DATASET = DATA / "runs/mama_technical/nnUNet_raw/Dataset903_BreastDCE"


def variants(key, margin_mm=12, *, with_step=False, dataset=DATASET):
    mask = read_volume(dataset / "labelsTr" / f"{key}.nii.gz")[0]
    images = [read_volume(dataset / "imagesTr" / f"{key}_{i:04d}.nii.gz")[0]
              for i in range(2)]
    points = np.argwhere(binary(mask))[:, ::-1]
    center = (points.min(0) + points.max(0)) / 2
    # Physical coordinates relative to the original center in the mask basis.
    mm = (points - center) * mask.GetSpacing()
    offsets = [(0, 0, 0)] + [tuple(axis * d) for axis in np.eye(3, dtype=int)
                            for d in (-10, -5, 5, 10)]
    for offset in offsets:
        roi, step = crop(images, mask, 64, margin_mm, offset_mm=offset)
        # Outer faces are half a voxel beyond the first and last centers.
        local = mm - offset
        inside = ((local >= -32 * step) & (local < 32 * step)).all(axis=1)
        item = offset, roi, inside.mean()
        yield (*item, step) if with_step else item


def load_variants(key, margin_mm, dataset, variant_dir):
    path = variant_dir / f"{key}.npz" if variant_dir else None
    if path and path.exists():
        with np.load(path) as data:
            if str(data["dataset"]) != str(dataset.resolve()) or int(data["margin"]) != margin_mm:
                raise ValueError("Wrong ROI cache")
            return data["offsets"], data["arrays"], data["coverage"], data["steps"]
    values = tuple(zip(*variants(key, margin_mm, with_step=True, dataset=dataset)))
    if path:
        offsets, arrays, coverage, steps = values
        np.savez(path, dataset=str(dataset.resolve()), margin=margin_mm, offsets=offsets,
                 arrays=arrays, coverage=coverage, steps=steps)
    return values


@torch.inference_mode()
def measure(rows, out, device, *, margin_mm=12, cache=None, dataset=DATASET, variant_dir=None,
            encoder=None):
    if encoder is None:
        net = ResNet18(32)
        net.load_state_dict(torch.load(out / "last.pt", weights_only=True, map_location="cpu")["model"])
        encoder = net.encoder
    encoder = encoder.to(device).eval()

    def encode(arrays):
        x = torch.from_numpy(np.stack(arrays))
        features = torch.cat([encoder(part.to(device)).cpu().double() for part in x.split(2)])
        if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
            raise ValueError("Invalid features")
        return normalize(features)

    keys = [r["patient_key"] for r in rows]
    root = cache or out / "rois"
    originals = [np.load(root / f"{key}.npy") for key in keys]
    gallery = encode(originals)
    results = []
    for i, key in enumerate(keys):
        offsets, arrays, coverage, steps = load_variants(key, margin_mm, dataset, variant_dir)
        np.testing.assert_allclose(arrays[0], originals[i], atol=1e-5, rtol=0)
        scores = (encode(arrays) @ gallery.T).clamp(-1, 1)
        if scores[0, i] < .9999 or coverage[0] != 1:
            raise ValueError("Failed zero-shift check")
        for (x, y, z), fraction, score, step in zip(offsets, coverage, scores, steps):
            nearest = int(score.argmax())
            results.append(dict(patient_key=key, role=rows[i]["role"], dx_mm=x, dy_mm=y,
                                dz_mm=z, distance_mm=abs(x+y+z), cosine=float(score[i]),
                                nearest=keys[nearest], hit=int(nearest == i), coverage=fraction))
            if cache is not None:
                gap = float(score[i] - torch.cat((score[:i], score[i+1:])).max())
                results[-1].update(step_mm=step, gap=gap, tie=int(gap == 0),
                                   hit=int(gap > 0))
    return results


def report(results, args, batch, elapsed, peak):
    lines = ["# Устойчивость признаков 3D ResNet18 на NACT", "",
             f"{torch.cuda.get_device_name(0)}, {args.epochs} эпох, seed {args.seed}, batch {batch}.",
             f"Весь запуск {elapsed:.1f} с. Пик выделенной памяти CUDA {peak:.1f} МиБ.",
             "Две фазы pre и post1, 64³, отступ 12 мм. Эталонные маски.",
             "Оси сдвига заданы сеткой МРТ. Охват измерен по центрам вокселей маски.",
             "Нулевой сдвиг прошёл проверку ROI с абсолютным допуском 1e-5.",
             "", "| Выборка | Пациенток | мм | Медиана cos | Мин. cos | Top-1 из 10 | Мин. охват |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for role in ("train", "val"):
        for d in (0, 5, 10):
            group = [r for r in results if r["role"] == role and r["distance_mm"] == d]
            n = len({r["patient_key"] for r in group})
            sims = [r["cosine"] for r in group]
            hits = sum(r["hit"] for r in group)
            cov = min(r["coverage"] for r in group)
            lines.append(f"| {role} | {n} | {d} | {median(sims):.6f} | {min(sims):.6f} | "
                         f"{hits}/{len(group)} ({hits/len(group):.1%}) | {cov:.3%} |")
    lines += ["", "На каждом ненулевом расстоянии учтены шесть направлений на одну МРТ. "
              "Это повторные измерения одних и тех же пациенток."]
    for role in ("train", "val"):
        full = [r["cosine"] for r in results if r["role"] == role and r["distance_mm"]
                and r["coverage"] == 1]
        if full and min(full) < .999999:
            lines += ["", f"В {role} признаки менялись даже при полном охвате опухоли "
                      f"(минимум cos {min(full):.6f})."]
    if batch != args.batch:
        lines += ["", "После нехватки VRAM при batch 8 обучение начато заново с batch 4."]
    lines += ["", "Техническая проверка на двух валидационных случаях. Пилотные веса не переносить в V2. "
              "Сравнить отступ 12 мм с большим на автоматических масках валидационной группы."]
    (args.out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--batch", type=int, choices=[4, 8], default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    root = args.out / "rois"
    root.mkdir(parents=True, exist_ok=True)
    rows = crops(DATASET, root)
    if (sorted(r["role"] for r in rows) != ["train"]*8 + ["val"]*2
            or len({r["patient_key"] for r in rows}) != 10):
        raise ValueError("Unexpected pilot split")

    def train(batch):
        return run(root, args.out / f"batch{batch}", epochs=args.epochs, batch=batch, width=32, seed=args.seed,
                   workers=0, diversity=0., device=args.device)

    batch = args.batch
    try:
        history = train(batch)
    except torch.cuda.OutOfMemoryError:
        if batch != 8:
            raise
        batch = 4
    if batch != args.batch:
        gc.collect()
        torch.cuda.empty_cache()
        history = train(batch)
    (args.out / f"batch{batch}" / "last.pt").rename(args.out / "last.pt")
    results = measure(rows, args.out, args.device)
    if len(results) != 130:
        raise ValueError("Incomplete probe")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    peak = max(torch.cuda.max_memory_allocated()/2**20, max(h["peak_mib"] for h in history))
    report(results, args, batch, perf_counter()-start, peak)


if __name__ == "__main__":
    main()
