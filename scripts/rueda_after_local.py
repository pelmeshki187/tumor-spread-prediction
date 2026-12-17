"""Cause-specific risk after local recurrence, with shared mortality hazard."""
from contextlib import closing
import sqlite3

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from estimate_rueda_risk import AFTER_LOCAL_EVENTS, estimate_curves
from prepare_duke_baseline import SEED
from project_data import DATA, ROOT, save_json
from run_duke_risk import H, weights
from validation import evaluate, folds

OUT = ROOT / "reports/rueda"
CLINIC = ["age_at_diagnosis", "tumor_size_mm", "positive_nodes", "grade", "er"]
FULL = CLINIC + ["log_local_day"]


def combine(recurrence, death):
    """Piecewise exponential integration using both hazard increments per interval."""
    total = recurrence + death
    before = np.exp(-(total.cumsum(axis=1) - total))
    share = np.divide(recurrence, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    return (before * -np.expm1(-total) * share).sum(axis=1)


def model(train, cols, alpha):
    transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = transform.fit_transform(train[cols])
    y = Surv.from_arrays(train.event_type == 1, train.time_days)
    return transform, CoxPHSurvivalAnalysis(alpha=alpha, ties="breslow").fit(x, y)


def predict(train, test, cols, alpha):
    transform, cox = model(train, cols, alpha)
    times = cox.unique_times_[cox.unique_times_ <= H]
    jumps = np.diff(cox.cum_baseline_hazard_.y[:len(times)], prepend=0.)
    risk = np.exp(cox.predict(transform.transform(test[cols])))
    deaths = train.loc[train.event_type == 2, "time_days"].value_counts()
    at_risk = len(train) - np.searchsorted(np.sort(train.time_days), times)
    mortality = deaths.reindex(times, fill_value=0).to_numpy() / at_risk
    return combine(risk[:, None] * jumps, mortality)


def strata(frame):
    return np.where(frame.time_days <= H, frame.event_type, 3)


def tune(frame, cols):
    inner = folds(strata(frame), SEED, 3)
    losses = {}
    for alpha in (1., 10., 100.):
        loss = 0.
        for k in range(3):
            train, test = frame[inner != k], frame[inner == k]
            y, w = weights(train, test)
            loss += np.sum(w * (predict(train, test, cols, alpha) - y)**2)
        losses[alpha] = loss
    return min(losses, key=losses.get)


def compare(frame, split):
    pred = {key: np.full(len(frame), np.nan) for key in ("R0", "R1", "R2")}
    penalties = []
    y, w = np.zeros(len(frame)), np.zeros(len(frame))
    for k in range(5):
        test = split == k
        train = frame[~test]
        y[test], w[test] = weights(train, frame[test])
        yt, wt = weights(train, train)
        pred["R0"][test] = np.mean(yt * wt)
        penalties.append({})
        for name, cols in (("R1", CLINIC), ("R2", FULL)):
            alpha = tune(train, cols)
            penalties[-1][name] = alpha
            pred[name][test] = predict(train, frame[test], cols, alpha)
    return {"n": len(frame), "penalties": penalties, "models": evaluate(y, w, pred, "R1", SEED)}


def ph_screen(frame):
    # Descriptive trend of unscaled Schoenfeld residuals, Breslow handling of ties.
    prep, cox = model(frame, FULL, 10.)
    x = prep.transform(frame[FULL])
    score = np.exp(cox.predict(x))
    events = np.flatnonzero(frame.event_type == 1)
    t = frame.time_days.to_numpy()
    residual = []
    for i in events:
        risk = t >= t[i]
        residual.append(x[i] - np.average(x[risk], axis=0, weights=score[risk]))
    return {col: float(spearmanr(t[events], r).statistic) for col, r in zip(FULL, np.array(residual).T)}


def er_curves(frame):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    groups = {}
    for status, group in frame.groupby("er_status"):
        times, prob, ci = estimate_curves(group, AFTER_LOCAL_EVENTS)
        end = times.searchsorted(5 * 365.25, side="right")
        years = np.r_[0, times[:end] / 365.25, 5]
        def extend(values):
            return np.r_[0, values[:end], values[end-1]]
        ax.step(years, extend(prob[1]), where="post", label=f"ER {status} (n={len(group)})")
        ax.fill_between(years, *map(extend, ci[1]), step="post", alpha=.15)
        groups[status] = {"n": len(group)}
        for year in (1, 3, 5):
            i = times.searchsorted(year*365.25, side="right") - 1
            groups[status][str(year)] = {"at_risk": int((group.time_days >= year*365.25).sum()),
                                         "risk": float(prob[1, i]), "ci95": ci[1, :, i].tolist()}
    ax.set(xlim=(0, 5), ylim=(0, 1), xlabel="Годы после локорегионарного рецидива",
           ylabel="Накопленная вероятность", title="Отдалённый рецидив по ER-статусу, 95% ДИ")
    ax.legend()
    fig.savefig(OUT / "after_local_er.png", dpi=150)
    return groups


def main():
    path = DATA / "derived/rueda/rueda.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        source = db.execute("SELECT sha256 FROM source").fetchone()[0]
        frame = pd.read_sql_query("""
            SELECT p.metabric_id, age_at_diagnosis, tumor_size_mm, positive_nodes, grade,
                   er_status, stage, local_day, outcome, time_days
            FROM patients p JOIN history_days USING(metabric_id)
            JOIN outcomes_after_local USING(metabric_id) ORDER BY p.metabric_id""", db)
    frame["er"] = frame.er_status.map({"pos": 1, "neg": 0})
    frame["event_type"] = frame.outcome.map({"censored": 0, "distant": 1, "death": 2})
    frame["log_local_day"] = np.log1p(frame.local_day)
    keep = frame.time_days.to_numpy() > 0
    split = folds(strata(frame), SEED)
    save_json(DATA / "splits/rueda_after_local.json", dict(zip(frame.metabric_id, split.tolist())))
    save_json(OUT / "after_local.json", {
        "source_sha256": source, "seed": SEED, "horizon_days": H,
        "zero_followup": int(sum(~keep)), "days_with_ties": int((frame.time_days.value_counts() > 1).sum()),
        "summary": frame[CLINIC + ["local_day", "stage"]].describe().to_dict(),
        "counts": pd.Series(strata(frame)).value_counts().rename(index=str).to_dict(),
        "er": er_curves(frame), "schoenfeld_time_rho": ph_screen(frame),
        "primary": compare(frame, split), "positive_followup": compare(frame[keep], split[keep]),
    })


if __name__ == "__main__":
    main()
