"""Оценивает трёхлетний риск рецидива в группе Rueda с начала наблюдения и после локорегионарного рецидива."""

from contextlib import closing
import json
import sqlite3

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sksurv.nonparametric import cumulative_incidence_competing_risks

from scripts.project_data import DATA, ROOT
from scripts.rueda.prepare import HORIZON_DAYS


FIRST_EVENTS = {
    "local": "Локорегионарный рецидив",
    "distant": "Отдалённый рецидив",
    "local_and_distant_same_day": "Оба рецидива в один день",
    "death": "Смерть до рецидива",
}
AFTER_LOCAL_EVENTS = {
    "distant": "Отдалённый рецидив",
    "death": "Смерть до отдалённого рецидива",
}
PATH_EVENTS = {
    "distant": "Отдалённый первым",
    "distant_after_local": "Отдалённый после локорегионарного",
    "local_and_distant_same_day": "Оба рецидива в один день",
    "death": AFTER_LOCAL_EVENTS["death"],
}
COLORS = {
    "distant_after_local": "#006d77",
    "local": "#006d77",
    "distant": "#284c9b",
    "local_and_distant_same_day": "#8f479e",
    "death": "#ad4c14",
}


def estimate_curves(outcomes, event_labels):
    if outcomes.empty:
        raise ValueError("В выборке нет наблюдений для оценки риска")

    event_codes = {"censored": 0}
    event_codes.update({name: code for code, name in enumerate(event_labels, start=1)})
    codes = outcomes["outcome"].map(event_codes)
    if codes.isna().any():
        raise ValueError("В выборке есть исход неизвестного типа")
    missing_events = event_labels.keys() - set(outcomes["outcome"])
    if missing_events:
        raise ValueError(f"В выборке не зарегистрированы события {', '.join(sorted(missing_events))}")

    return cumulative_incidence_competing_risks(
        codes.to_numpy(dtype=int),
        outcomes["time_days"].to_numpy(),
        conf_level=0.95,
        conf_type="log-log",
        var_type="Aalen",
    )


def summarize(outcomes, event_labels, curves, horizon=HORIZON_DAYS):
    times, probabilities, intervals = curves
    horizon_index = times.searchsorted(horizon, side="right") - 1
    if horizon_index < 0 or horizon > times[-1]:
        raise ValueError("Наблюдение длилось меньше трёх лет. Данных для оценки риска за этот срок недостаточно.")

    estimates = {
        event: {
            "probability": float(probabilities[code, horizon_index]),
            "ci95": intervals[code, :, horizon_index].tolist(),
        }
        for code, event in enumerate(event_labels, start=1)
    }
    estimates["event_free"] = {
        "probability": float(1 - probabilities[0, horizon_index]),
        # Возвращаем нижнюю границу первой независимо от порядка в библиотеке.
        "ci95": sorted((1 - intervals[0, :, horizon_index]).tolist()),
    }

    return {
        "histories": len(outcomes),
        "at_risk_by_year": [
            int((outcomes["time_days"] >= year * 365.25).sum()) for year in range(4)
        ],
        "estimates": estimates,
    }


def save_plot(path, title, time_origin, event_labels, summary, curves):
    times, probabilities, intervals = curves
    within_horizon = times <= HORIZON_DAYS
    years = np.r_[0, times[within_horizon] / 365.25, 3]
    figure = Figure(figsize=(8, 4.9), layout="constrained")
    axis = figure.subplots()

    for code, (event, label) in enumerate(event_labels.items(), start=1):
        risks = probabilities[code, within_horizon]
        lower = intervals[code, 0, within_horizon]
        upper = intervals[code, 1, within_horizon]
        color = COLORS[event]
        axis.step(years, np.r_[0, risks, risks[-1]], where="post", label=label, color=color)
        axis.fill_between(
            years, np.r_[0, lower, lower[-1]], np.r_[0, upper, upper[-1]],
            step="post", color=color, alpha=0.15,
        )

    counts = " / ".join(str(count) for count in summary["at_risk_by_year"])
    axis.set(
        title=f"{title}\nЧисло историй: {summary['histories']}",
        xlabel=f"Годы {time_origin}\nПациенток под риском в начале и через 1 / 2 / 3 года: {counts}",
        ylabel="Накопленная вероятность",
        xlim=(0, 3),
        xticks=(0, 1, 2, 3),
    )
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", frameon=False, title="События и 95%-е интервалы")
    figure.savefig(path, dpi=160)


def print_summary(title, event_labels, summary):
    print(f"{title} ({summary['histories']} историй)")
    for event, result in summary["estimates"].items():
        label = event_labels.get(event, "Жива без нового рецидива")
        lower, upper = result["ci95"]
        print(f"  {label}: {result['probability']:.2%} (95% ДИ от {lower:.2%} до {upper:.2%})")


def distant_paths(outcomes):
    paths = estimate_curves(outcomes, PATH_EVENTS)
    pooled = outcomes.replace({"outcome": {
        "distant_after_local": "distant", "local_and_distant_same_day": "distant",
    }})
    total = estimate_curves(pooled, AFTER_LOCAL_EVENTS)
    np.testing.assert_array_equal(paths[0], total[0])
    np.testing.assert_allclose(paths[1][1:4].sum(axis=0), total[1][1], atol=1e-12, rtol=0)

    horizons = {}
    for year in (1, 3, 5):
        days = year * 365.25
        counts = outcomes.loc[outcomes.time_days <= days, "outcome"].value_counts()
        row = horizons[str(year)] = {
            "days": days,
            "at_risk": int((outcomes.time_days >= days).sum()),
            "events": {key: int(counts.get(key, 0)) for key in PATH_EVENTS},
            "early_censoring": int(counts.get("censored", 0)),
        }
        if not paths[0][0] <= days <= paths[0][-1]:
            row["status"] = "insufficient_followup"
            continue
        estimates = summarize(outcomes, PATH_EVENTS, paths, days)["estimates"]
        estimates["any_distant"] = summarize(pooled, AFTER_LOCAL_EVENTS, total, days)["estimates"]["distant"]
        row["estimates"] = estimates
    return horizons, paths


def main():
    db_path = DATA / "derived" / "rueda" / "rueda.sqlite3"
    report_dir = ROOT / "report/results" / "rueda"
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as connection:
        source_sha256 = connection.execute("SELECT sha256 FROM source").fetchone()[0]
        first = pd.read_sql_query("SELECT time_days, outcome FROM first_outcomes", connection)
        paths = pd.read_sql_query("SELECT time_days, outcome FROM distant_paths", connection)
        after_local = pd.read_sql_query("SELECT time_days, outcome FROM outcomes_after_local", connection)

    report = {
        "source_sha256": source_sha256,
        "horizon_days": HORIZON_DAYS,
        "method": "Aalen-Johansen",
        "confidence_level": 0.95,
        "analyses": {},
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, title, time_origin, outcomes, event_labels in (
        ("first_outcomes", "Первое событие от начала наблюдения",
         "от начала наблюдения", first, FIRST_EVENTS),
        ("outcomes_after_local", "Исходы после локорегионарного рецидива",
         "после локорегионарного рецидива", after_local, AFTER_LOCAL_EVENTS),
    ):
        curves = estimate_curves(outcomes, event_labels)
        summary = summarize(outcomes, event_labels, curves)
        report["analyses"][name] = summary
        save_plot(report_dir / f"{name}.png", title, time_origin, event_labels, summary, curves)
        print_summary(title, event_labels, summary)

    horizons, curves = distant_paths(paths)
    result = {key: value for key, value in report.items() if key != "analyses"}
    result.update(histories=len(paths), horizons_years=horizons)
    (report_dir / "distant_paths.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if "estimates" in horizons["3"]:
        summary = summarize(paths, PATH_EVENTS, curves)
        save_plot(report_dir / "distant_paths.png", "Пути к отдалённому рецидиву",
                  "от начала наблюдения", PATH_EVENTS, summary, curves)
        risk = horizons["3"]["estimates"]["any_distant"]
        low, high = risk["ci95"]
        print(f"Любой отдалённый рецидив за три года: {risk['probability']:.2%} "
              f"(95% ДИ от {low:.2%} до {high:.2%})")

    (report_dir / "risk_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
