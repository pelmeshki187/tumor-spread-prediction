"""Evaluate the fixed clinical model on entire held-out Rueda cohorts."""
import numpy as np
import pandas as pd
import sqlite3
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from local import DATA
from run_duke_risk import weights
from validation import evaluate

db = DATA / "derived/rueda/rueda.sqlite3"
with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
    r = pd.read_sql_query("""SELECT metabric_id, time_days, outcome, age_at_diagnosis,
        tumor_size_mm, positive_nodes, grade, er_status='pos' AS er
        FROM patients JOIN distant_paths USING(metabric_id) ORDER BY metabric_id""", conn)
cohort = pd.read_csv(DATA / "raw/rueda/table5.txt", sep="\t", usecols=["METABRIC.ID", "Cohort"])
r["cohort"] = cohort.set_index("METABRIC.ID").loc[r.metabric_id, "Cohort"].to_numpy()
assert r.cohort.notna().all() and r.cohort.nunique() == 5
r["event_type"] = np.select([r.outcome == "death", r.outcome == "censored"], [2, 0], default=1)
x = np.c_[r.age_at_diagnosis, np.log1p(r.tumor_size_mm), np.log1p(r.positive_nodes), r.grade, r.er]
y, w, p, base = np.zeros((4, len(r)))
for group in sorted(r.cohort.unique()):
    t = r.cohort.eq(group).to_numpy()
    a = r[~t]
    yt, wt = weights(a, a)
    y[t], w[t] = weights(a, r[t])
    z = SimpleImputer(strategy="median").fit(x[~t]).transform(x)
    z = StandardScaler().fit(z[~t]).transform(z)
    p[t] = LogisticRegression(C=0.1).fit(z[~t], yt, sample_weight=wt).predict_proba(z[t])[:, 1]
    base[t] = np.average(yt, weights=wt)
    print(group, t.sum(), int(y[t].sum()), round(roc_auc_score(y[t], p[t], sample_weight=w[t]), 4),
          round(p[t].mean(), 4), round(np.average(y[t], weights=w[t]), 4))
assert y.sum() == 497
print(evaluate(y, w, {"constant": base, "clinical": p}, "constant", 42))
for idx in np.array_split(np.argsort(p), 5):
    print(len(idx), int(y[idx].sum()), round(p[idx].mean(), 4), round(np.average(y[idx], weights=w[idx]), 4))
