"""Paired sensitivity to removing post1 enhancement on frozen I-SPY 1 ROIs."""
import argparse
import json
from pathlib import Path
from statistics import median, mean
from time import perf_counter

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
from scipy.signal import correlate
from torch.nn.functional import normalize

from encoder3d import ResNet18
from mri_io import binary, digest, read_volume, same_grid
from prepare_roi import crop
from probe_roi_transfer import MARGINS, SEEDS, check_inputs, write_csv

GROUPS = ("trained", "random")


def prepare(dataset, key, margin):
    label = read_volume(dataset / "labelsTr" / f"{key}.nii.gz")[0]
    images = [read_volume(dataset / "imagesTr" / f"{key}_{i:04d}.nii.gz")[0] for i in range(2)]
    roi, step, grid = crop(images, label, 64, margin, return_grid=True)

    def transfer(source):
        result = sitk.Resample(source, grid, sitk.Transform(), sitk.sitkNearestNeighbor,
                               0, sitk.sitkUInt8)
        same_grid(grid, result)
        for getter in ("GetOrigin", "GetSpacing", "GetDirection"):
            if getattr(grid, getter)() != getattr(result, getter)():
                raise ValueError("ROI geometry mismatch")
        return binary(result)

    mask = transfer(label)
    covered = np.ones_like(mask)
    for image in images:
        ones = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        ones.CopyInformation(image)
        covered &= transfer(ones)
    if not mask.any() or not covered[mask].all():
        raise ValueError(f"Invalid tumor coverage for {key}")
    return roi, step, mask, covered


def controls(pre, mask, covered):
    # Valid correlation enumerates only translations with the entire bounding box inside.
    points = np.argwhere(mask)
    lo, hi = points.min(0), points.max(0)
    kernel = mask[tuple(slice(a, b+1) for a, b in zip(lo, hi))].astype(float)
    blocked = correlate((mask | ~covered).astype(float), kernel, mode="valid", method="fft")
    positions = np.argwhere(np.rint(blocked) == 0)
    positions = positions[((positions-lo) % 2 == 0).all(1)]
    if not len(positions):
        return [], 0
    sums = correlate(pre.astype(float), kernel, mode="valid", method="fft")[tuple(positions.T)]
    shifts = positions - lo
    error = abs(sums - pre[mask].sum(dtype=float))
    # Resolve numerical FFT ties at the cutoff using direct sums.
    cutoff = np.partition(error, min(2, len(error)-1))[min(2, len(error)-1)]
    finalists = []
    for shift in shifts[error <= cutoff + 1e-7]:
        moved = np.zeros_like(mask)
        moved[tuple((points + shift).T)] = True
        if moved.sum() != len(points) or (moved & (mask | ~covered)).any():
            raise ValueError("Invalid control")
        diff = abs(pre[moved].mean(dtype=float) - pre[mask].mean(dtype=float))
        finalists.append((diff, int(shift @ shift), tuple(shift)))
    selected = []
    for _, _, offset in sorted(finalists)[:3]:
        moved = np.zeros_like(mask)
        moved[tuple((points + offset).T)] = True
        selected.append((offset, moved))
    return selected, len(positions)


def edit(roi, mask):
    changed = roi.copy()
    changed[1, mask] = roi[0, mask]
    if (changed[0].tobytes() != roi[0].tobytes() or
            changed[1, ~mask].tobytes() != roi[1, ~mask].tobytes()):
        raise ValueError("Unexpected change outside post1 mask")
    return changed, float(np.linalg.norm(changed[1, mask].astype(float) - roi[1, mask]))


def montage(path, key, margin, roi, regions):
    canvas = Image.new("RGB", (1040, 612), "#101922")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    draw.text((12, 9), f"I-SPY 1   /   {key}   /   {margin} mm      |      post1 above, edited post1 below",
              font=font)
    low, high = np.percentile(roi, [.5, 99.5])
    for i, (name, _, mask) in enumerate(regions):
        z = int(mask.sum((1, 2)).argmax())
        x = 12 + i*257
        color = (255, 166, 72) if not i else (69, 236, 211)
        draw.text((x, 43), f"{name}    z = {z}", fill=color, font=font)
        edge = mask[z] & ~binary_erosion(mask[z])
        for j, channel in enumerate((roi[1], edit(roi, mask)[0][1])):
            gray = np.clip((channel[z]-low)*255/(high-low), 0, 255).astype("uint8")
            rgb = np.repeat(gray[..., None], 3, axis=2)
            rgb[edge] = color
            canvas.paste(Image.fromarray(rgb).resize((248, 248), Image.Resampling.NEAREST),
                         (x, 72+j*256))
    draw.text((12, 581), "Largest cross-section per mask   /   common intensity scale   /   grid indices start at 0",
              fill="#bdd0dd", font=font)
    canvas.save(path)


def distances(encoder, arrays, device):
    encoder = encoder.to(device).eval()
    # Identical singleton passes for original and repeat.
    features = torch.cat([encoder(torch.from_numpy(x[None]).to(device)).cpu().double()
                          for x in arrays])
    if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
        raise ValueError("Invalid embedding")
    features = normalize(features)
    d = 1 - (features[0] * features[1:]).sum(1).clamp(-1, 1)
    if abs(d[0]) >= 1e-6:
        raise ValueError("Unchanged ROI failed")
    return d.tolist()


def evaluate(case, margin, args, networks, results, paired):
    key = case["patient_key"]
    roi, step, mask, covered = prepare(args.dataset, key, margin)
    selected, count = controls(roi[0], mask, covered)
    reason = "" if count >= 3 else f"Only {count} valid full-size nonoverlapping translations"
    regions = [("tumor", (0, 0, 0), mask)]
    regions += [(f"control{i}", offset, part) for i, (offset, part) in enumerate(selected, 1)]
    picture = args.out / f"montage_{margin}.png"
    if not reason and not picture.exists():
        montage(picture, key, margin, roi, regions)
    base = dict(patient_key=key, role=case["role"], margin_mm=margin, step_mm=step,
                candidates=count, skip_reason=reason)
    arrays = [roi, roi.copy()]
    info = [dict(variant="repeat", dx_vox=0, dy_vox=0, dz_vox=0, voxels=0,
                 volume_mm3=0, mean_pre=None, e=0.)]
    for name, (z, y, x), part in regions:
        changed, e = edit(roi, part)
        arrays.append(changed)
        info.append(dict(variant=name, dx_vox=x, dy_vox=y, dz_vox=z, voxels=int(part.sum()),
                         volume_mm3=part.sum()*step**3, mean_pre=roi[0, part].mean(dtype=float), e=e))
    pair = dict(base, e_tumor=info[1]["e"], e_control_median=None)
    for i in range(1, 4):
        pair[f"e_control{i}"] = info[i+1]["e"] if i+1 < len(info) else None
    if not reason:
        pair["e_control_median"] = median(v["e"] for v in info[2:])
    pair["adjusted_skip_reason"] = reason or ("zero e" if any(v["e"] == 0 for v in info[1:]) else "")
    for group in GROUPS:
        raw, adjusted = [], []
        for seed in SEEDS:
            ds = distances(networks[group, seed], arrays, args.device)
            ratios = []
            for v, d in zip(info, ds):
                ratio = d/v["e"]**2 if v["e"] > 0 else None
                ratios.append(ratio)
                results.append(dict(base, group=group, seed=seed, **v, d=d, d_over_e2=ratio))
            if not reason:
                raw.append(ds[1] - median(ds[2:]))
            if not pair["adjusted_skip_reason"]:
                adjusted.append(ratios[1] - median(ratios[2:]))
        pair[group] = mean(raw) if raw else None
        pair[group+"_adjusted"] = mean(adjusted) if adjusted else None
    for suffix in ("", "_adjusted"):
        a, b = [pair[g+suffix] for g in GROUPS]
        pair["trained_minus_random"+suffix] = a-b if a is not None else None
    paired.append(pair)
    print(margin, key, count, flush=True)


def report(out, pairs, elapsed, peak):
    lines = ["# Чувствительность энкодера к замене post1 на pre", "",
             "I-SPY 1, 10 МРТ с эталонными масками. Для каждой сети и seed из расстояния "
             "до варианта с заменой внутри опухоли вычтена медиана трёх контролей. "
             "Затем разницы усреднены по seed 42–44 внутри пациентки. Положительная разница "
             "означает более сильную реакцию на опухоль. Парное сравнение вычитает результат "
             "случайной сети из результата SimCLR на той же МРТ.",
             "", "d = 1 − cos в float64. Поправка делит каждое d на e² до вычисления разниц, "
             "где e — норма L2 изменения исходного нормированного ROI. Повторной нормировки нет. "
             "Контроли подобраны по средней pre среди допустимых сдвигов с шагом 2 вокселя. "
             "При равенстве выбран меньший сдвиг. Для монтажа взята первая пригодная МРТ."]
    for m in MARGINS:
        group = [r for r in pairs if r["margin_mm"] == m]
        valid = [r for r in group if not r["skip_reason"]]
        lines += ["", f"## Отступ {m} мм · пригодны {len(valid)} из 10", ""]
        for r in group:
            if r["adjusted_skip_reason"]:
                lines.append(f"- {r['patient_key']} — {r['adjusted_skip_reason']}")
        if len(valid) < 10:
            lines += ["", "Неполная выборка увеличивает неопределённость. Пропуски не заменены нулями."]
        if not valid:
            continue
        lines += ["", f"Медиана e в опухоли — {median(r['e_tumor'] for r in valid):.3f}, "
                  f"медиана индивидуальных медиан e в контролях — {median(r['e_control_median'] for r in valid):.3f}.",
                  "", "| Сравнение | Медиана Δd | Δd > 0 | Медиана Δ(d/e²) | После поправки > 0 | Смен знака у пациенток |",
                  "|---|---:|---:|---:|---:|---:|"]
        flipped = []
        for field, name in (("trained", "SimCLR"), ("random", "Случайная"),
                            ("trained_minus_random", "SimCLR − случайная")):
            raw = [r[field] for r in valid]
            adj = [r[field+"_adjusted"] for r in valid if r[field+"_adjusted"] is not None]
            flips = sum(r[field]*r[field+"_adjusted"] < 0 for r in valid if r[field+"_adjusted"] is not None)
            if adj and median(raw)*median(adj) < 0:
                flipped.append(name)
            value = f"{median(adj):+.5e}" if adj else "—"
            lines.append(f"| {name} | {median(raw):+.5e} | {sum(x>0 for x in raw)}/{len(raw)} | "
                         f"{value} | {sum(x>0 for x in adj)}/{len(adj)} | {flips} |")
        if flipped:
            lines += ["", "Медиана меняет знак после поправки у следующих сравнений — "
                      + ", ".join(flipped) + ". Вывод зависит от величины вмешательства и остаётся неопределённым."]
        lines += ["", f"![Сверху исходная post1, снизу после замены. Оранжевый контур — опухоль, "
                  f"бирюзовые — контроли.](montage_{m}.png)"]
    lines += ["", "## Ограничения", "",
              "Даже при близкой средней pre тип ткани может различаться. Более сильное изменение изображения "
              "само по себе может увеличить d. При смене знака у отдельных пациенток интерпретация неопределённа. "
              "Пилот измеряет чувствительность к изменению контраста и не доказывает способность прогнозировать "
              "рецидив. Оба отступа сохраняются до проверки на автоматических масках.",
              "", f"{torch.cuda.get_device_name(0)} · {elapsed:.1f} с · пик CUDA {peak:.1f} МиБ. "
              "Все повторы неизменённого ROI прошли проверку |d| < 1e-6."]
    (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    for name in ("weights", "dataset", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cases, hashes = check_inputs(args.dataset, args.weights)
    channels = json.loads((args.dataset / "dataset.json").read_text())["channel_names"]
    if channels != {"0": "pre", "1": "post1"}:
        raise ValueError("Unexpected phase order")
    args.out.mkdir(parents=True, exist_ok=False)
    networks, results, pairs = {}, [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        networks["random", seed] = ResNet18(32).encoder.eval()
    for m in MARGINS:
        for seed in SEEDS:
            net = ResNet18(32)
            path = args.weights / f"m{m}" / f"seed{seed}/last.pt"
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
            networks["trained", seed] = net.encoder.eval()
        for case in cases:
            evaluate(case, m, args, networks, results, pairs)
    if any(digest(p) != h for p, h in hashes.items()):
        raise ValueError("Inputs changed")
    write_csv(args.out / "results.csv", results)
    write_csv(args.out / "by_patient.csv", pairs)
    report(args.out, pairs, perf_counter()-start, torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    main()
