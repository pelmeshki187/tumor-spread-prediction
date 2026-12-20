"""Run from the repository root with the project's Python environment."""
from pathlib import Path
import sqlite3
import sys
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_duke import BLOCKING_FLAGS
from project_data import DATA
from core import check


def rueda():
    db = DATA / "derived/rueda/rueda.sqlite3"
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        r = pd.read_sql_query("""SELECT metabric_id, time_days, outcome, age_at_diagnosis,
            tumor_size_mm, positive_nodes, grade, er_status='pos' AS er, stage
            FROM patients JOIN distant_paths USING(metabric_id) ORDER BY metabric_id""", conn)
    assert len(r) == 3195
    e = np.select([r.outcome == "death", r.outcome == "censored"], [2, 0], default=1)
    x = np.c_[r.age_at_diagnosis, np.log1p(r.tumor_size_mm), np.log1p(r.positive_nodes),
              r.grade, r.er]
    # Predefined non-linear terms for age and ER effect by grade.
    flex = np.c_[x, (x[:, 0] - 55)**2, (x[:, 3] - 2) * x[:, 4]]
    for h in [1095, 1826, 3652]:
        check("Rueda", r.time_days, e, {"base": x, "flex": flex, "stage": np.c_[flex, r.stage]}, h)
    return r, x, flex, e


def duke():
    a = pd.read_csv(DATA / "derived/duke/patient_audit.csv", index_col="patient_id")
    f = pd.read_excel(DATA / "raw/duke/Imaging_Features.xlsx", index_col=0)
    assert f.index.is_unique and f.shape == (922, 529) and set(f.index) == set(a.index)
    f = f.loc[a.index].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    volume = np.log1p(f.pop("Volume_cu_mm_Tumor"))
    age = (a.mri - a.birth) / 365.25
    clean = ~a["flags"].fillna("").map(lambda s: bool(set(s.split(";")) & BLOCKING_FLAGS))
    for label, mask in [("M0", a.passes_outcome_qc), ("M0_Mx", a.extended_non_m1 & clean)]:
        x = np.c_[age[mask], volume[mask]]
        for h in [1095, 1826]:
            check(label, a.time_from_mri_days[mask], a.event_type[mask],
                  {"volume": x[:, 1:], "age_volume": x, "panel": np.c_[x, f[mask]]},
                  h, radiomics=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rueda()
        duke()
