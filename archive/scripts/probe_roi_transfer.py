"""Frozen NACT encoders on I-SPY 1. Technical retrieval only."""
import argparse
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from mri_io import digest
from probe_roi_shift import measure
from ssl_trial import crops

MARGINS = (12, 20)
SEEDS = (42, 43, 44)
RULE = ("При 10 мм нужны рост Top-1 минимум у 6 из 10 пациенток и положительная "
        "средняя парная разница. При 5 мм средний Top-1 не должен снизиться. "
        "Только при выполнении всех условий продвигаем 20 мм, иначе сравниваем оба отступа.")


def check_inputs(dataset, weights):
    index = dataset / "index.json"
    cases = json.loads(index.read_text())["cases"]
    keys = {r["patient_key"] for r in cases}
    if (dataset.name != "Dataset902_BreastDCE" or len(keys) != 10
            or not all(k.startswith("ISPY1_") for k in keys)
            or Counter(r["role"] for r in cases) != {"train": 8, "val": 2}):
        raise ValueError("Unexpected I-SPY cohort")
    for folder, suffixes in (("imagesTr", ("_0000", "_0001")), ("labelsTr", ("",))):
        files = {p.name for p in (dataset / folder).glob("*.nii.gz") if p.is_file()}
        if files != {k + s + ".nii.gz" for k in keys for s in suffixes}:
            raise ValueError(folder)
    hashes = {index: digest(index)}
    for m in MARGINS:
        root = weights / f"m{m}"
        manifest = root / "rois/rois.json"
        train_keys = {r["patient_key"] for r in json.loads(manifest.read_text())["cases"]}
        if len(train_keys) != 10 or not all(k.startswith("NACT_") for k in train_keys):
            raise ValueError("Expected NACT weights")
        for seed in SEEDS:
            path = root / f"seed{seed}/last.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            config = json.loads(path.with_name("config.json").read_text())
            expected = dict(seed=seed, width=32, epochs=40, batch=8, workers=0, diversity=0,
                            device="cuda", rois=digest(manifest))
            if (state["epoch"] != 40 or state["config"] != config
                    or any(config[k] != v for k, v in expected.items())
                    or config["spec"]["margin_mm"] != m or config["spec"]["size"] != 64):
                raise ValueError(path)
            hashes[path] = digest(path)
            del state
    if len(set(hashes.values())) != 7:
        raise ValueError("Duplicate inputs")
    return cases, hashes


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, cases):
    ids = {(r["margin_mm"], r["seed"], r["patient_key"], r["dx_mm"], r["dy_mm"], r["dz_mm"])
           for r in rows}
    if len(ids) != 780 or len(rows) != 780 or sum(r["distance_mm"] == 0 for r in rows) != 60:
        raise ValueError("Incomplete series")
    for r in rows:
        if any(not isfinite(x) for x in r.values() if not isinstance(x, str)):
            raise ValueError("Nonfinite result")
    paired = []
    for case in cases:
        key = case["patient_key"]
        for d in (5, 10):
            row = dict(patient_key=key, role=case["role"], distance_mm=d)
            for m in MARGINS:
                hits = []
                for seed in SEEDS:
                    group = [r for r in rows if (r["patient_key"], r["distance_mm"], r["margin_mm"],
                             r["seed"]) == (key, d, m, seed)]
                    if len(group) != 6:
                        raise ValueError("Missing direction")
                    hits.append(sum(r["gap"] > 0 for r in group))
                    row[f"top1_m{m}_s{seed}"] = hits[-1] / 6
                    row[f"median_gap_m{m}_s{seed}"] = median(r["gap"] for r in group)
                row[f"top1_m{m}"] = sum(hits) / 18
                row[f"step_mm_m{m}"] = group[0]["step_mm"]
            row["delta_pp"] = 100 * (row["top1_m20"] - row["top1_m12"])
            paired.append(row)
    return paired


def direction(r):
    return next(f"{axis.upper()}{int(r['d'+axis+'_mm']):+d}" for axis in "xyz" if r["d"+axis+"_mm"])


def report(rows, paired, seconds, peak):
    lines = ["# Перенос NACT → I-SPY 1", "", RULE, "",
             "10 МРТ с эталонными масками. Исходные роли train (8) и val (2) сохранены. "
             "Все случаи использованы только для оценки. Шесть сетей NACT работали в режиме eval. "
             "Top-1 требует gap > 0. Для каждой МРТ усреднены доли по шести направлениям "
             "и трём seed. Единица сравнения - пациентка.", "",
             "| Сдвиг | 12 мм | 20 мм | Разница, п.п. | Лучше | Без изменений | Хуже |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    changes = {}
    for d in (5, 10):
        group = [r for r in paired if r["distance_mm"] == d]
        a, b = [mean(r[f"top1_m{m}"] for r in group) for m in MARGINS]
        delta = [r["delta_pp"] for r in group]
        up = sum(v > 0 for v in delta)
        changes[d] = sum(round(v * 18 / 100) for v in delta)
        lines.append(f"| {d} мм | {a:.2%} | {b:.2%} | {mean(delta):+.2f} | {up} | "
                     f"{delta.count(0)} | {sum(v < 0 for v in delta)} |")
    advance = up >= 6 and changes[10] > 0 and changes[5] >= 0
    lines += ["", "**Решение** - " + ("проверить 20 мм на автоматических масках." if advance
              else "оставить оба отступа для сравнения на автоматических масках."),
              "", "## Ошибки", ""]
    for m in MARGINS:
        subset = [r for r in rows if r["margin_mm"] == m and r["distance_mm"]]
        worst = min(subset, key=lambda r: r["gap"])
        errors = [r for r in subset if not r["hit"]]
        counts = Counter(direction(r) for r in errors)
        lines += [f"- {m} мм. Минимальный gap {worst['gap']:+.6f} у {worst['patient_key']}, "
                  f"seed {worst['seed']}, сдвиг {direction(worst)} мм по сетке МРТ. "
                  f"Ближайшая МРТ - {worst['nearest']}. Ошибки по направлениям (из 30 на каждое) - "
                  + (", ".join(f"{k} ({v})" for k,v in counts.most_common()) or "нет") + "."]
    for d in (5, 10):
        drops = sorted((r for r in paired if r["distance_mm"] == d and r["delta_pp"] < 0),
                       key=lambda r: r["delta_pp"])
        lines += ["", f"Снижение Top-1 при {d} мм с увеличением отступа - " +
                  (", ".join(f"{r['patient_key']} ({r['delta_pp']:+.2f} п.п.)" for r in drops) or "нет") + "."]
    a, b = [mean(r[f"step_mm_m{m}"] for r in paired) for m in MARGINS]
    lines += ["", "## Контроль", "",
              f"Средний шаг сетки 64³ вырос с {a:.4f} до {b:.4f} мм (+{b-a:.4f} мм). "
              f"Минимальный охват - {min(r['coverage'] for r in rows):.3%}. "
              f"Ничьих - {sum(r['tie'] for r in rows)}. Все 60 нулевых сдвигов прошли проверки "
              "ROI (допуск 1e-5), сходства (≥ 0,9999) и охвата (100%).",
              "", f"{torch.cuda.get_device_name(0)}. Подготовка и оценка заняли {seconds:.1f} с. "
              f"Пик выделенной памяти CUDA - {peak:.1f} МиБ. SHA-256 входов сохранены в sha256.txt.",
              "", "Окружающие ткани могут влиять на узнавание МРТ. Технический тест на десяти "
              "пациентках не доказывает полезность признаков для прогноза рецидива."]
    return "\n".join(lines)+"\n"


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
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "sha256.txt").write_text("".join(f"{h}  {p.as_posix()}\n" for p,h in hashes.items()))
    rows = []
    for m in MARGINS:
        cache = args.out / f"m{m}"
        variants = cache / "variants"
        variants.mkdir(parents=True)
        gallery = crops(args.dataset, cache, margin_mm=m)
        for seed in SEEDS:
            folder = args.weights / f"m{m}" / f"seed{seed}"
            scores = measure(gallery, folder, args.device, margin_mm=m, cache=cache,
                             dataset=args.dataset, variant_dir=variants)
            rows.extend(dict(seed=seed, margin_mm=m, **r) for r in scores)
            print(m, seed, len(rows), flush=True)
    if any(digest(p) != h for p,h in hashes.items()):
        raise ValueError("Inputs changed during inference")
    paired = aggregate(rows, cases)
    write_csv(args.out / "results.csv", rows)
    write_csv(args.out / "by_patient.csv", paired)
    summary = report(rows, paired, perf_counter()-start, torch.cuda.max_memory_allocated()/2**20)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
