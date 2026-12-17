"""Exploratory three-year cumulative incidence from published Duke tables."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from project_data import DATA

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sksurv.nonparametric import kaplan_meier_estimator

from run_duke_baseline import HORIZON_DAYS as H, MODELS, load_prepared, sha256

SCHEMA = Path(__file__).with_name("duke_registry.sql")


def weights(train, sample):
    # Events precede censoring on tied days. Use G(t-) for an observed event.
    times, survival = kaplan_meier_estimator(
        train.event_type.to_numpy() != 0, train.time_days.to_numpy(), reverse=True)
    if times[-1] < H:
        raise ValueError("No training support at horizon")
    t = sample.time_days.to_numpy()
    event = sample.event_type.to_numpy()
    g = np.r_[1., survival][times.searchsorted(np.minimum(t, H), side="left")]
    if np.any(g <= 0):
        raise ValueError("Zero censoring survival")
    return ((event == 1) & (t <= H)).astype(int), ((event != 0) | (t >= H)) / g


def fit_predict(train, test, y, w):
    # With marginal reverse KM weights this is the training Aalen-Johansen CIF.
    base = float(np.mean(y * w))
    yield "group", np.full(len(test), base), {"constant": base}
    for name, columns in MODELS.items():
        median = train[columns].median()
        x = train[columns].fillna(median)
        mean, scale = x.mean(), x.std(ddof=0).replace(0, 1)
        model = LogisticRegression(C=1., max_iter=1000)
        model.fit((x - mean) / scale, y, sample_weight=w)
        z = (test[columns].fillna(median) - mean) / scale
        yield name, model.predict_proba(z)[:, 1], {
            "columns": columns, "median": median.tolist(), "mean": mean.tolist(),
            "scale": scale.tolist(), "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "C": model.C,
        }


def evaluate(db, x, outcomes, folds, experiment, source):
    ids = ["duke:index:" + patient + ":" + source for patient in x.index]
    for study, (patient, row), fold in zip(ids, x.iterrows(), folds, strict=True):
        db.execute("INSERT INTO studies VALUES(?,?,?) ON CONFLICT(study_id) DO NOTHING",
                   (study, patient, source))
        db.execute("INSERT INTO features VALUES(?,?,?,?,?) ON CONFLICT(feature_id) DO NOTHING",
                   (experiment + study, study, None, "Duke published", row.to_json(double_precision=15)))
        db.execute("INSERT OR REPLACE INTO splits VALUES(?,?,?)", (experiment, study, int(fold)))
    scores = {name: np.zeros(len(x)) for name in ["group", *MODELS]}
    y, w = np.zeros(len(x)), np.zeros(len(x))
    for fold in sorted(folds.unique()):
        test = folds == fold
        train = outcomes[~test]
        yt, wt = weights(train, train)
        y[test], w[test] = weights(train, outcomes[test])
        for name, risk, params in fit_predict(x[~test], x[test], yt, wt):
            scores[name][test] = risk
            db.execute("INSERT OR REPLACE INTO models VALUES(?,?,?,?)",
                       (experiment, name, int(fold), json.dumps(params, allow_nan=False)))
            db.executemany("INSERT OR REPLACE INTO predictions VALUES(?,?,?,?,?,?,?)", [
                (experiment, name, int(fold), ids[i], experiment + ids[i], H, float(p))
                for i, p in zip(np.flatnonzero(test), risk, strict=True)])
    return {
        "n": len(x), "events": int(y.sum()), "early_censored": int((w == 0).sum()),
        "competing_deaths": int(((outcomes.event_type == 2) & (outcomes.time_days <= H)).sum()),
        "max_weight": float(w.max()), "effective_n": float(w.sum()**2 / (w @ w)),
        "observed_ipcw": float(np.average(y, weights=w)),
        "models": {name: {
            "brier": float(np.mean(w * (risk - y)**2)),
            "auc": float(roc_auc_score(y, risk, sample_weight=w)),
            "mean_risk": float(np.average(risk, weights=w)),
        } for name, risk in scores.items()},
    }


def main():
    root = DATA / "derived/duke"
    x, outcomes, folds, manifest = load_prepared(root / "baseline")
    source = manifest["source_sha256"]["Imaging_Features.xlsx"]
    report = {"status": "exploratory", "horizon_days": H, "code_sha256": sha256(Path(__file__)),
              "inputs": manifest["prepared_sha256"], "sources": manifest["source_sha256"]}
    key = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    with closing(sqlite3.connect(root / "registry.sqlite3")) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA.read_text())
        for label, keep in [("primary", outcomes.time_days > 0),
                            ("exclude_death_gap", outcomes.death_gap == 0)]:
            experiment = key + ":" + label
            report[label] = evaluate(db, x[keep], outcomes[keep], folds[keep], experiment, source)
            report[label]["experiment"] = experiment
    Path("reports/duke/absolute_risk.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
