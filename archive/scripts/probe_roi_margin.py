"""Paired NACT margin pilot, reference masks only."""
import argparse
import csv
import gc
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from probe_roi_shift import DATASET, measure
from project_data import DATA, save_json
from ssl_trial import crops
from train_ssl import run


def identity(r):
    return r["patient_key"], int(r["dx_mm"]), int(r["dy_mm"]), int(r["dz_mm"])


def report(out, rows, timings, args, batch):
    with (DATA / "runs/rtx3060_roi_shift/results.csv").open() as f:
        baseline = {identity(r): r for r in csv.DictReader(f)}
    repeat = [r for r in rows if r["margin_mm"] == 12 and r["seed"] == 42]
    delta = max(abs(r["cosine"] - float(baseline[identity(r)]["cosine"])) for r in repeat)
    changes = sum(r["nearest"] != baseline[identity(r)]["nearest"] for r in repeat)
    val = [r for r in rows if r["role"] == "val"]
    totals = [sum(r["hit"] for r in val if r["margin_mm"] == m and r["distance_mm"] == 5)
              for m in (12, 20)]
    lines = ["# NACT · сравнение отступов 12 и 20 мм", "",
             "Две валидационные МРТ. Направления и seed - повторные измерения. "
             "Top-1 засчитывается при строго положительной разнице между косинусным сходством "
             "со своей МРТ и лучшей чужой в галерее из 10 оригиналов одной сети.",
             f"Ничьих по всей серии - {sum(r['tie'] for r in rows)}. "
             f"Минимальный охват опухоли - {min(r['coverage'] for r in rows):.3%}."]
    wins = []
    for key in sorted({r["patient_key"] for r in val}):
        case = [r for r in val if r["patient_key"] == key]
        a, b = [next(r["step_mm"] for r in case if r["margin_mm"] == m) for m in (12, 20)]
        lines += ["", f"## {key}", "", f"Шаг сетки 64³ вырос с {a:.4f} до {b:.4f} мм "
                  f"(+{b-a:.4f} мм, +{b/a-1:.1%}).", "",
                  "| Seed | Сдвиг, мм | Попадания 12 мм | Медиана Δ, 12 мм | Попадания 20 мм | Медиана Δ, 20 мм |",
                  "|---:|---:|---:|---:|---:|---:|"]
        count = 0
        for seed in args.seeds:
            for d in (5, 10):
                cells, gaps = [], []
                for m in (12, 20):
                    group = [r for r in case if (r["seed"], r["distance_mm"], r["margin_mm"]) == (seed, d, m)]
                    gaps.append(median(r["gap"] for r in group))
                    cells.append(f"{sum(r['hit'] for r in group)}/6 | {gaps[-1]:+.8f}")
                lines.append(f"| {seed} | {d} | {cells[0]} | {cells[1]} |")
                count += int(d == 10 and gaps[1] > gaps[0])
        wins.append(count)
        lines += ["", f"При сдвиге 10 мм медиана Δ выросла в {count} из 3 пар."]
    choice = 20 if min(wins) >= 2 and totals[1] >= totals[0] else 12
    lines += ["", "## Решение", "",
              f"При сдвиге 5 мм суммарный Top-1 на val составил {totals[0]}/36 для 12 мм "
              f"и {totals[1]}/36 для 20 мм. Для проверки 20 мм нужны минимум две улучшившиеся "
              "пары из трёх у каждой пациентки при 10 мм и отсутствие снижения Top-1 при 5 мм.",
              f"По этому критерию для следующей проверки на автоматических масках выбран отступ **{choice} мм**.",
              "Больший отступ даёт больше контекста при меньшей детализации. По двум МРТ нельзя "
              "выбрать окончательный отступ или судить о рецидиве. Веса не переносить в V2.",
              "", "## Контроль", "",
              f"12 мм, seed 42 против первого теста по 130 вариантам. Максимальное абсолютное "
              f"изменение cos - {delta:.8g}, смен ближайшего оригинала - {changes}.",
              f"Все нулевые сдвиги прошли проверку ROI (1e-5), сходства (≥ 0,9999) и охвата (100%).",
              "", f"{torch.cuda.get_device_name(0)}, batch {batch}, {args.epochs} эпох, width 32, workers 0, diversity 0. "
              "Время включает обучение и оценку без подготовки общего кэша. Пик выделенной памяти PyTorch.",
              "", "| Отступ, мм | Seed | Время, с | VRAM, МиБ |", "|---:|---:|---:|---:|"]
    for t in timings:
        lines.append("| {margin_mm} | {seed} | {seconds:.2f} | {peak_mib:.1f} |".format(**t))
    if batch != args.batch:
        lines.append("\nПосле нехватки памяти вся серия повторена с batch 4.")
    (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def series(args, out, batch):
    out.mkdir(parents=True, exist_ok=False)
    results, timings = [], []
    expected = json.loads((DATASET / "index.json").read_text())["cases"]
    split = [(r["patient_key"], r["role"]) for r in expected]
    if sorted(role for _, role in split) != ["train"]*8 + ["val"]*2:
        raise ValueError("Unexpected split")
    for m in args.margins:
        cache = out / f"m{m}" / "rois"
        cache.mkdir(parents=True)
        cases = crops(DATASET, cache, margin_mm=m)
        if [(r["patient_key"], r["role"]) for r in cases] != split:
            raise ValueError("Changed case order")
        for seed in args.seeds:
            folder = cache.parent / f"seed{seed}"
            start = perf_counter()
            # run resets torch RNG before model initialization and loader iteration.
            history = run(cache, folder, epochs=args.epochs, batch=batch, width=32,
                          seed=seed, workers=0, diversity=0., device=args.device)
            rows = measure(cases, folder, args.device, margin_mm=m, cache=cache)
            peak = max(torch.cuda.max_memory_allocated()/2**20, max(h["peak_mib"] for h in history))
            stats = dict(seed=seed, margin_mm=m, seconds=perf_counter()-start, peak_mib=peak)
            save_json(folder / "metrics.json", stats)
            timings.append(stats)
            results.extend(dict(seed=seed, margin_mm=m, **r) for r in rows)
            print(stats, flush=True)
    ids = {(r["margin_mm"], r["seed"], identity(r)) for r in results}
    if len(ids) != 780 or len(results) != 780 or any(
            not isfinite(v) for r in results for v in r.values() if not isinstance(v, str)):
        raise ValueError("Incomplete or nonfinite output")
    with (out / "results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    report(out, results, timings, args, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--margins", nargs=2, type=int, default=[12, 20])
    parser.add_argument("--seeds", nargs=3, type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, choices=[4, 8], default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sorted(args.margins) != [12, 20] or sorted(args.seeds) != [42, 43, 44]:
        parser.error("Expected margins 12 20 and seeds 42 43 44")
    if args.out.exists():
        parser.error("Output already exists. Choose a new --out to preserve prior results.")
    try:
        series(args, args.out, args.batch)
        return
    except torch.cuda.OutOfMemoryError:
        if args.batch != 8:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    series(args, args.out.with_name(args.out.name + "_b4"), 4)


if __name__ == "__main__":
    main()
