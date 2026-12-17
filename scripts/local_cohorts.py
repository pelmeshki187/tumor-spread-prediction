"""Reconcile local tables, summarize coverage and run a separate early pCR pilot."""
import platform
import subprocess
from importlib.metadata import version

import numpy as np
import pandas as pd
import xlrd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_duke_baseline import SEED, sha256
from project_data import DATA, ROOT, save_json
from run_duke_baseline import load_prepared
from validation import evaluate, folds


def ispy():
    path = DATA / "raw/ispy1/level3.xlsx"
    clinical = pd.read_excel(path, sheet_name="Curated DS level3 PatClin")
    outcome = pd.read_excel(path, sheet_name="level3_Aim1_Outcome_20150715")
    if any(d.SUBJECTID.isna().any() for d in (clinical, outcome)):
        raise ValueError("Missing I-SPY subject ID")
    frame = clinical.merge(outcome, on="SUBJECTID", how="outer", validate="1:1", indicator=True)
    if not frame._merge.eq("both").all() or not frame.PCR.dropna().isin([0, 1]).all():
        raise ValueError("Unmatched IDs or unexpected PCR coding")
    first, early = "MRI LD Baseline", "MRI LD 1-3dAC"
    sub = frame.dropna(subset=[first, early, "PCR"]).sort_values("SUBJECTID")
    if (sub[first] <= 0).any() or (sub[early] < 0).any():
        raise ValueError("Invalid diameter")
    x = np.column_stack([sub[first], (sub[early] - sub[first]) / sub[first]])
    y = sub.PCR.to_numpy()
    split = folds(y, SEED)
    pred = {key: np.full(len(y), np.nan) for key in ("group", "baseline", "early_change")}
    for k in range(5):
        test = split == k
        pred["group"][test] = y[~test].mean()
        for name, n in (("baseline", 1), ("early_change", 2)):
            model = make_pipeline(StandardScaler(), LogisticRegression())
            model.fit(x[~test, :n], y[~test])
            pred[name][test] = model.predict_proba(x[test, :n])[:, 1]
    save_json(DATA / "splits/ispy_pcr.json", dict(zip(sub.SUBJECTID.astype(str), split.tolist())))
    return {"matched": len(frame), "rfs_events": int(frame.rfs_ind.eq(1).sum()),
            "missing": frame[[first, early, "PCR"]].isna().sum().to_dict(),
            "eligible": len(y), "pcr": int(y.sum()), "seed": SEED,
            "models": evaluate(y, np.ones_like(y), pred, "baseline", SEED)}


def duke():
    directory = DATA / "derived/duke"
    base, out, _, manifest = load_prepared(directory / "baseline")
    raw = pd.read_csv(directory / "patient_audit.csv", index_col="patient_id")
    if raw.index.has_duplicates or set(raw.index[raw.passes_outcome_qc]) != set(base.index):
        raise ValueError("Audit and baseline cohort disagree")
    for filename, digest in manifest["source_sha256"].items():
        if sha256(DATA / "raw/duke" / filename) != digest:
            raise ValueError("Stale Duke source")
    keep = pd.Series(True, index=raw.index)
    flow = []
    for label, rule in [
        ("all", keep), ("presentation_0", raw.presentation.eq(0)), ("M0", raw.stage_m.eq(0)),
        ("positive_followup", raw.strict_m0), ("outcome_qc", raw.passes_outcome_qc)
    ]:
        flow.append({"stage": label, "excluded": int((keep & ~rule).sum()), "remaining": int((keep & rule).sum())})
        keep = keep & rule
    result = {"flow": flow, "missing": base.isna().sum().to_dict(),
              "mri_before_diagnosis": int(out.mri_before_diagnosis.sum()), "years": {}}
    for year in (1, 3, 5):
        early = out.time_days <= year * 365.25
        counts = out.loc[early, "event_type"].value_counts()
        result["years"][year] = dict(zip(("censored", "distant", "death", "still_observed"),
                                          [int(counts.get(i, 0)) for i in range(3)] + [int((~early).sum())]))
    pd.DataFrame(flow).to_csv(ROOT / "reports/duke/cohort_flow.csv", index=False)
    return result


def main():
    files = [DATA / "raw" / p for p in ("rueda/table5.txt", "rueda/table7.txt", "rueda/table8.xls",
                                        "ispy1/level3.xlsx", "duke/Clinical_and_Other_Features.xlsx",
                                        "duke/Annotation_Boxes.xlsx", "duke/Imaging_Features.xlsx")]
    book = xlrd.open_workbook(str(files[2]))
    detailed = pd.read_csv(files[1], sep="\t", encoding="latin1")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    save_json(ROOT / "reports/local_cohorts.json", {
        "base_commit": commit.stdout.strip() or None, "python": platform.python_version(),
        "versions": {p: version(p) for p in ("scikit-learn", "scikit-survival", "numpy", "pandas")},
        "scripts": {p.name: sha256(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
        "files": {p.relative_to(DATA).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
        "rueda": {"table7_rows": len(detailed), "table7_ids": int(detailed["METABRIC.ID"].nunique()),
                  "dictionary": {s.name: s.nrows - 1 for s in book.sheets()}},
        "duke": duke(), "ispy_pcr": ispy(),
    })


if __name__ == "__main__":
    main()
