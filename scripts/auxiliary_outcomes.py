"""Audit NACT and I-SPY 1 against their source sheets and report separate risks."""

import numpy as np
import pandas as pd
from sksurv.nonparametric import cumulative_incidence_competing_risks, kaplan_meier_estimator

from project_data import DATA, save_json, sha256

HORIZON = 1095
COMPOSITE = "local_or_distant_progression_or_death"


def reconcile(registry, source, origin, size):
    """Align by participant and reject incomplete or contradictory extracts."""
    if len(registry) != size or not registry.index.is_unique or registry.index.hasnans:
        raise ValueError("Invalid registry size or duplicate/missing ID")
    if not source.index.is_unique or not registry.index.isin(source.index).all():
        raise ValueError("Missing or ambiguous source ID")
    if not registry.origin.eq(origin).fillna(False).all():
        raise ValueError("Unexpected time origin")
    rows = registry[["days", "endpoint"]].sort_index()
    expected = source.loc[rows.index, rows.columns]
    if rows.isna().any().any() or not rows.eq(expected).fillna(False).all().all():
        raise ValueError("Follow-up or endpoint differs from source")
    if not rows.days.between(1, np.inf, inclusive="left").all() or (rows.days % 1).any():
        raise ValueError("Invalid days")
    return rows


def nact_rows(csv, workbook):
    x = pd.read_excel(workbook, sheet_name="Clinical and DFS Data",
                      usecols=["Patient ID", "DFS time (weeks)", "censor", "recur type"])
    x = x.dropna(subset=["Patient ID"]).set_index("Patient ID")
    x.index = x.index.str.replace(r"^UCSF_BR_", "NACT_", regex=True)
    if not (x.censor.isin([0, 1]) & (x.censor.eq(1) == x["recur type"].isna())).all():
        raise ValueError("NACT censor conflicts with recurrence type")
    x["days"] = (7 * x["DFS time (weeks)"]).round()
    x["endpoint"] = x["recur type"].fillna("censored")
    if not x.endpoint.isin(["met", "local", "unknown", "censored"]).all():
        raise ValueError("Unknown NACT code")
    return reconcile(pd.read_csv(csv, index_col="mama_id"), x, "surgery", 64)


def ispy_rows(csv, workbook):
    x = pd.read_excel(workbook, sheet_name="TCIA Outcomes Subset",
                      usecols=["SUBJECTID", "RFS", "rfs_ind"]).set_index("SUBJECTID")
    x.index = "ISPY1_" + x.index.astype(int).astype(str)
    x["days"] = x.RFS
    x["endpoint"] = x.rfs_ind.map({0: "censored", 1: COMPOSITE})
    r = pd.read_csv(csv, index_col="mama_id")
    r["endpoint"] = r.rfs_event.map({0: "censored", 1: COMPOSITE})
    if not r.endpoint.eq(r.event_detail).fillna(False).all():
        raise ValueError("I-SPY 1 event indicator conflicts with event detail")
    return reconcile(r, x, "neoadjuvant_chemotherapy_start", 171)


def counts(rows):
    early = rows.days < HORIZON
    events = rows.endpoint.ne("censored") & (rows.days <= HORIZON)
    if rows.days.max() < HORIZON:
        raise ValueError("Insufficient follow-up")
    return {
        "n": len(rows),
        "at_risk_days_0_365_730_1095": [int((rows.days >= d).sum()) for d in range(0, 1096, 365)],
        "censored_before_horizon": int((early & rows.endpoint.eq("censored")).sum()),
        "events_through_horizon": rows.endpoint[events].value_counts().to_dict(),
        "all_followup": rows.endpoint.value_counts().to_dict(),
    }


def estimate(times, probabilities, intervals):
    i = times.searchsorted(HORIZON, side="right") - 1
    if i < 0 or HORIZON > times[-1]:
        raise ValueError("Horizon outside observed times")
    low, high = sorted(intervals[:, i])
    p = probabilities[i]
    if not 0 <= low <= p <= high <= 1:
        raise ValueError("Invalid confidence interval")
    return {"risk": float(p), "ci95": [float(low), float(high)]}


def first_event(rows, unknown_as_met=False):
    # Local recurrence ends follow-up. Unclassified events never become censored.
    codes = rows.endpoint.map({"censored": 0, "met": 1, "local": 2,
                               "unknown": 1 if unknown_as_met else 3})
    times, cif, ci = cumulative_incidence_competing_risks(
        codes.to_numpy(dtype=int), rows.days.to_numpy(), conf_type="log-log", var_type="Aalen"
    )
    return estimate(times, cif[1], ci[1])


def composite(rows):
    times, survival, ci = kaplan_meier_estimator(
        rows.endpoint.eq(COMPOSITE).to_numpy(), rows.days.to_numpy(), conf_type="log-log"
    )
    return estimate(times, 1 - survival, 1 - ci)


def main():
    raw = DATA / "raw"
    public = raw / "outcomes_public"
    files = [
        public / "NACT_RFS_64.csv", raw / "nact/SharedClinicalAndRFS.xls",
        public / "ISPY1_composite_RFS_171.csv",
        raw / "ispy1/I-SPY-1-All-Patient-Clinical-and-Outcome-Data.xlsx",
    ]
    nact = nact_rows(*files[:2])
    ispy = ispy_rows(*files[2:])
    report = {
        "horizon_days_inclusive": HORIZON,
        "input_sha256": {f.name: sha256(f) for f in files},
        "NACT": {
            "origin": "surgery", **counts(nact),
            "first_metastasis_before_other_events": first_event(nact),
            "sensitivity_unknown_as_met": first_event(nact, unknown_as_met=True),
        },
        "ISPY1": {
            "origin": "neoadjuvant_chemotherapy_start", **counts(ispy),
            COMPOSITE: composite(ispy),
        },
    }
    save_json(DATA / "runs/auxiliary_outcomes/summary.json", report)


if __name__ == "__main__":
    main()
