"""Exploratory three-year distant recurrence models on separate cohorts."""
import sqlite3
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_duke import BLOCKING_FLAGS
from prepare_duke_baseline import read_volumes
from project_data import DATA
from run_duke_risk import H, weights
from validation import folds


def compare(name, out, x, extra=None):
    results = []
    strata = np.where(out.time_days > H, 2, out.event_type)
    for seed in range(5):
        split = folds(strata, seed)
        y, w = np.zeros(len(x)), np.zeros(len(x))
        p = np.full((len(x), 3), np.nan)
        for k in range(5):
            test = split == k
            train = out[~test]
            y[test], w[test] = weights(train, out[test])
            train_x = x[~test]
            if extra is not None:
                train = pd.concat([train, extra])
                train_x = np.vstack([train_x, extra[["age", "volume"]].to_numpy()])
            yt, wt = weights(train, train)
            p[test, 0] = np.average(yt, weights=wt)
            prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            a = prep.fit_transform(train_x)
            b = prep.transform(x[test])
            models = [LogisticRegression(C=0.1), HistGradientBoostingClassifier(
                max_iter=60, max_leaf_nodes=4, min_samples_leaf=40, learning_rate=0.05,
                l2_regularization=5, random_state=seed)]
            for j, model in enumerate(models, 1):
                model.fit(a, yt, sample_weight=wt)
                p[test, j] = model.predict_proba(b)[:, 1]
        results.append([(roc_auc_score(y, pred, sample_weight=w),
                         np.mean(w * (y - pred)**2),
                         y[np.argsort(pred)[-len(x)//5:]].sum()) for pred in p.T])
    print(name, len(x), int(y.sum()), "early", (w == 0).sum())
    for label, rows in zip(["constant", "logistic", "boosting"], np.array(results).transpose(1, 0, 2)):
        print(label, "AUC Brier top20 events", rows.mean(axis=0).round(6),
              "AUC range", rows[:, 0].min().round(4), rows[:, 0].max().round(4))


def rueda():
    path = DATA / "derived/rueda/rueda.sqlite3"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        r = pd.read_sql_query("""SELECT time_days,
            CASE outcome WHEN 'death' THEN 2 WHEN 'censored' THEN 0 ELSE 1 END event_type,
            age_at_diagnosis, tumor_size_mm, positive_nodes, grade, er_status='pos' AS er
            FROM patients JOIN distant_paths USING(metabric_id) ORDER BY metabric_id""", db)
    r["positive_nodes"] = np.log1p(r.positive_nodes)
    r["tumor_size_mm"] = np.log1p(r.tumor_size_mm)
    compare("Rueda", r, r.iloc[:, 2:].to_numpy())


def duke():
    d = pd.read_csv(DATA / "derived/duke/patient_audit.csv")
    d = d.rename(columns={"time_from_mri_days": "time_days"})
    volumes = read_volumes(DATA / "raw/duke/Imaging_Features.xlsx")
    d["volume"] = np.log1p(d.patient_id.map(volumes))
    d["age"] = (d.mri - d.birth) / 365.25
    clean = ~d["flags"].fillna("").map(lambda s: bool(set(s.split(";")) & BLOCKING_FLAGS))
    for name, mask in [("M0", d.passes_outcome_qc), ("M0+Mx", d.extended_non_m1 & clean)]:
        frame = d[mask]
        compare(name, frame, frame[["age", "volume"]].to_numpy())
    strict = d[d.passes_outcome_qc]
    extra = d[d.extended_non_m1 & clean & ~d.passes_outcome_qc]
    compare("Mx in training only, M0 test", strict, strict[["age", "volume"]].to_numpy(), extra)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        parser = argparse.ArgumentParser()
        parser.add_argument("--duke-only", action="store_true")
        if not parser.parse_args().duke_only:
            rueda()
        duke()
