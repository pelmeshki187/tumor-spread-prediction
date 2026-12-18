"""Paired frozen SimCLR and random ResNet18 retrieval on I-SPY 1."""
import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

from encoder3d import ResNet18
from mri_io import digest
from probe_roi_shift import measure
from probe_roi_transfer import MARGINS, SEEDS, check_inputs, write_csv
from ssl_trial import crops

GROUPS = ("trained", "random")
COMPARISONS = tuple(product(MARGINS, (10, 5)))


def identity(r):
    return (r["patient_key"], int(r["margin_mm"]), int(r["seed"]),
            int(r["dx_mm"]), int(r["dy_mm"]), int(r["dz_mm"]))


def validate(rows, reference):
    with reference.open(newline="", encoding="utf-8") as f:
        previous = list(csv.DictReader(f))
    expected = {identity(r): int(r["hit"]) for r in previous}
    if len(previous) != 780 or len(expected) != 780:
        raise ValueError("Invalid reference")
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        if len(subset) != 780 or {identity(r) for r in subset} != expected.keys():
            raise ValueError(f"Missing or duplicate variants in {group}")
        for r in subset:
            if not all(isfinite(x) for x in r.values() if not isinstance(x, str)):
                raise ValueError("Nonfinite measurement")
            if r["hit"] != int(r["gap"] > 0):
                raise ValueError("Invalid Top-1")
            if group == "trained" and r["hit"] != expected[identity(r)]:
                raise ValueError(f"Reference mismatch at {identity(r)}")
    zeros = [r for r in rows if r["distance_mm"] == 0]
    if len(zeros) != 120 or any(r["cosine"] < .9999 or r["coverage"] != 1 for r in zeros):
        raise ValueError("Zero-shift control failed")


def by_patient(rows, cases):
    pairs = []
    for case, (m, d) in product(cases, COMPARISONS):
        key = case["patient_key"]
        pair = dict(patient_key=key, role=case["role"], margin_mm=m, distance_mm=d)
        for group in GROUPS:
            hits = [r["hit"] for r in rows if r["patient_key"] == key and r["group"] == group
                    and r["margin_mm"] == m and r["distance_mm"] == d]
            if len(hits) != 18:
                raise ValueError("Incomplete patient comparison")
            pair[group + "_hits"] = sum(hits)
            pair[group + "_top1"] = sum(hits) / 18
        pair["delta_pp"] = (pair["trained_hits"] - pair["random_hits"]) * 100 / 18
        pairs.append(pair)
    return pairs


def summary(rows, pairs, elapsed, peak):
    lines = ["# I-SPY 1 · SimCLR на NACT и случайная инициализация", "",
             "Главное сравнение — сдвиг 10 мм. В каждой группе Top-1 требует gap > 0. "
             "Для каждой из 10 пациенток учтены 6 направлений и 3 seed с одинаковым весом. "
             "Разница в процентных пунктах равна Top-1 SimCLR минус Top-1 случайной сети. "
             "Числа в последних трёх столбцах относятся к пациенткам.", "",
             "| Отступ, мм | Сдвиг, мм | SimCLR | Случайная | Средняя разница, п.п. | Лучше | Хуже | Равно |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    findings = []
    for m, d in COMPARISONS:
        part = [r for r in pairs if r["margin_mm"] == m and r["distance_mm"] == d]
        a, b = [sum(r[g + "_hits"] for r in part) for g in GROUPS]
        diff = [r["trained_hits"] - r["random_hits"] for r in part]
        lines.append(f"| {m} | {d} | {a/180:.2%} | {b/180:.2%} | {(a-b)*100/180:+.2f} | "
                     f"{sum(x>0 for x in diff)} | {sum(x<0 for x in diff)} | {diff.count(0)} |")
        label = f"- Отступ {m} мм, сдвиг {d} мм."
        if a <= b:
            findings.append(label + " Преимущество обучения по среднему Top-1 не показано.")
        else:
            # Remove all 18 observations of each patient together.
            loo = [(a-b-x)*100/(9*18) for x in diff]
            findings.append(label + f" При исключении по одной пациентке выигрыш сохраняется "
                            f"в {sum(x>0 for x in loo)} из 10 случаев. Диапазон разницы "
                            f"от {min(loo):+.2f} до {max(loo):+.2f} п.п.")
    lines += ["", "## Проверка по пациенткам", "", *findings, "", "## По seed", "",
              "| Отступ, мм | Сдвиг, мм | Seed | SimCLR из 60 | Случайная из 60 | Разница, п.п. |",
              "|---:|---:|---:|---:|---:|---:|"]
    for (m, d), seed in product(COMPARISONS, SEEDS):
        a, b = [sum(r["hit"] for r in rows if r["group"] == g and r["seed"] == seed
                    and r["margin_mm"] == m and r["distance_mm"] == d) for g in GROUPS]
        lines.append(f"| {m} | {d} | {seed} | {a} ({a/60:.2%}) | {b} ({b/60:.2%}) | {(a-b)*100/60:+.2f} |")
    lines += ["", "## Контроль", "",
              "Все 780 значений Top-1 обученных сетей совпали с задачей 03. "
              "120 нулевых сдвигов прошли проверку сходства ≥ 0,9999, охвата 100% и ROI с допуском 1e-5. "
              "Они исключены из сравнений. Для каждого seed одна случайная сеть использована при обоих отступах. "
              "Обе группы использовали общий кэш ROI, режим eval и только энкодер без дообучения.",
              "", f"{torch.cuda.get_device_name(0)}. Подготовка и оценка заняли {elapsed:.1f} с. "
              f"Пик выделенной памяти CUDA — {peak:.1f} МиБ.",
              "", "Оба отступа остаются для проверки на автоматических масках. "
              "Узнавание МРТ не измеряет качество прогноза рецидива."]
    return "\n".join(lines)+"\n"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    for name in ("weights", "dataset", "reference", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cases, hashes = check_inputs(args.dataset, args.weights)
    hashes[args.reference] = digest(args.reference)
    args.out.mkdir(parents=True, exist_ok=False)
    galleries = {}
    for m in MARGINS:
        cache = args.out / f"m{m}"
        (cache / "variants").mkdir(parents=True)
        galleries[m] = crops(args.dataset, cache, margin_mm=m)
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        random_encoder = ResNet18(32).encoder
        for m in MARGINS:
            cache = args.out / f"m{m}"
            folder = args.weights / f"m{m}" / f"seed{seed}"
            for group in GROUPS:
                scores = measure(galleries[m], folder, args.device, margin_mm=m, cache=cache,
                                 dataset=args.dataset, variant_dir=cache / "variants",
                                 encoder=random_encoder if group == "random" else None)
                rows.extend(dict(group=group, seed=seed, margin_mm=m, **r) for r in scores)
            print(seed, m, len(rows), flush=True)
    validate(rows, args.reference)
    if any(digest(p) != h for p, h in hashes.items()):
        raise ValueError("Input changed during evaluation")
    pairs = by_patient(rows, cases)
    write_csv(args.out / "results.csv", rows)
    write_csv(args.out / "by_patient.csv", pairs)
    report = summary(rows, pairs, perf_counter()-start, torch.cuda.max_memory_allocated()/2**20)
    (args.out / "summary.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
