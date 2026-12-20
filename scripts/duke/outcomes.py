"""Duke eligibility and three-year outcome definitions."""
from collections import Counter
import math
from openpyxl import load_workbook

# Read headers from Data, not Column Explanations: their layouts differ.
FIELDS = {
    "patient_id": "Patient ID",
    "mri": "Days to MRI (From the Date of Diagnosis)",
    "birth": "Date of Birth (Days)",
    "presentation": "Metastatic at Presentation (Outside of Lymph Nodes)",
    "stage_m": "Staging(Metastasis)#(Mx -replaced by -1)[M]",
    "recurrence": "Recurrence event(s)",
    "local": "Days to local recurrence (from the date of diagnosis)",
    "distant": "Days to distant recurrence(from the date of diagnosis)",
    "death": "Days to death (from the date of diagnosis)",
    "last_dr_free": "Days to last distant recurrence free assemssment(from the date of diagnosis)",
    "surgery": "Days to Surgery (from the date of diagnosis)",
}


def numeric(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def read_clinical(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["Data"]
        rows = sheet.iter_rows(values_only=True)
        next(rows)  # Group labels.
        header = [str(v).strip() if v is not None else "" for v in next(rows)]
        indices = {key: header.index(label) for key, label in FIELDS.items()}
        next(rows)  # Codes and explanations, not a patient.
        records = []
        for row in rows:
            if not any(v is not None for v in row):
                continue
            record = {key: row[index] for key, index in indices.items()}
            if not str(record["patient_id"]).startswith("Breast_MRI_"):
                raise ValueError("Unexpected patient ID in Data sheet")
            records.append(record)
        check_unique([r["patient_id"] for r in records], path.name)
        return records, {s.title: {"rows": s.max_row, "columns": s.max_column}
                         for s in workbook}
    finally:
        workbook.close()


def check_unique(ids, name):
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate patient IDs: {name}; join would multiply rows")


def endpoint(record):
    """Return an audit endpoint and flags; missing follow-up is not a negative label.

    Death is coded as competing only when disease-free ascertainment reaches it.
    Otherwise censor at the last disease-specific assessment; flag the later death.
    Numeric recurrence dates with conflicting flags remain visible but quarantined.
    """
    flags = []
    mri, dr, death, last = (record[k] for k in ("mri", "distant", "death", "last_dr_free"))
    result = {"time_from_mri_days": None, "event_type": None, "flags": flags}
    if not numeric(mri):
        flags.append("missing_mri_time")
        return result
    if mri < 0:
        flags.append("mri_before_diagnosis")
    if numeric(record["surgery"]) and record["surgery"] < mri:
        flags.append("surgery_before_mri")
    if numeric(dr):
        if record["recurrence"] != 1:
            flags.append("distant_date_conflicts_with_recurrence_flag")
        if numeric(death) and death < dr:
            flags.append("death_before_distant_recurrence")
        end, event_type = dr, 1
    else:
        if record["recurrence"] == 1 and not numeric(record["local"]):
            flags.append("recurrence_without_local_or_distant_date")
        if record["distant"] != "NP":
            flags.append("unknown_distant_event_status")
        if not numeric(last):
            flags.append("missing_disease_specific_followup")
            return result
        end, event_type = last, 0
        if numeric(death):
            if death <= last:
                end, event_type = death, 2
            else:
                flags.append("death_after_last_dr_free_assessment")
    result.update(time_from_mri_days=end - mri, event_type=event_type)
    if end <= mri:
        flags.append("no_positive_followup_after_mri")
    return result


BLOCKING_FLAGS = {
    "missing_mri_time", "distant_date_conflicts_with_recurrence_flag",
    "death_before_distant_recurrence", "recurrence_without_local_or_distant_date",
    "unknown_distant_event_status", "missing_disease_specific_followup",
    "no_positive_followup_after_mri", "surgery_before_mri",
}


def horizon_counts(rows, years):
    counts = Counter({"distant_recurrence": 0, "competing_death": 0,
                      "observed_event_free": 0, "early_censored": 0})
    horizon = years * 365.25
    for row in rows:
        time, event = row["time_from_mri_days"], row["event_type"]
        if time <= horizon and event == 1:
            counts["distant_recurrence"] += 1
        elif time <= horizon and event == 2:
            counts["competing_death"] += 1
        elif time >= horizon:
            counts["observed_event_free"] += 1
        else:
            counts["early_censored"] += 1
    return dict(counts)


def audit_records(records):
    """Apply the same cohort rules in the audit and feature preparation."""
    audited = []
    for record in records:
        derived = endpoint(record)
        time = derived["time_from_mri_days"]
        positive = time is not None and time > 0
        non_m1 = record["presentation"] == 0 and record["stage_m"] in (0, -1)
        strict = non_m1 and record["stage_m"] == 0 and positive
        reviewed = not (set(derived["flags"]) & BLOCKING_FLAGS)
        audited.append(record | derived | {"strict_m0": strict,
            "extended_non_m1": non_m1 and positive,
            "passes_outcome_qc": strict and reviewed})
    return audited
