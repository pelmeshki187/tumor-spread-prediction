"""Paired Duke prognosis on published proxies or a locked private feature export."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored

from prepare_duke_baseline import SEED, sha256
from project_data import DATA, ROOT, save_json
from run_duke_risk import H, load_prepared, weights
from validation import evaluate, folds
from duke_d4 import FEATURES, FIELDS


def read_export(path, ids):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    n = len(header) - 2
    if n < 2 or header != ["patient_id", "volume_mm3"] + [f"v2_{i}" for i in range(n)]:
        raise ValueError("Only index MRI volume and frozen V2 columns are allowed")
    table = pd.read_csv(path, index_col="patient_id")
    if not table.index.is_unique or not table.index.isin(ids).all() or table.empty:
        raise ValueError("Unexpected or duplicate Duke IDs")
    if not np.isfinite(table.to_numpy(dtype=float)).all() or (table.volume_mm3 <= 0).any():
        raise ValueError("Only complete QC-passed rows with positive volumes are allowed")
    if np.linalg.matrix_rank(table.iloc[:, 1:].values - table.iloc[:, 1:].values.mean(axis=0)) < 2:
        raise ValueError("Collapsed embedding")
    return table.reindex(ids)


def locked_split(path, out, inputs):
    split = folds(strata(out), SEED)
    expected = {"seed": SEED, "inputs": inputs, "folds": dict(zip(out.index, split.tolist()))}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as stream:
            json.dump(expected, stream, indent=2)
    except FileExistsError:
        if json.loads(path.read_text()) != expected:
            raise ValueError("Existing Duke split or prepared inputs changed")
    return split


def paired_exports(reference, candidate, ids):
    """Only encoder weights may vary. Reject changes to ROI, cohort or coverage."""
    tables, metadata = [], []
    for path in (reference, candidate):
        table = read_export(path, ids)
        meta = json.loads(path.with_suffix(".provenance.json").read_text())
        for key in ("input_sha256", "cohort_sha256", "encoder_checkpoint"):
            if not re.fullmatch("[0-9a-f]{64}", str(meta.get(key))):
                raise ValueError("Missing or invalid export digest")
        if (meta["csv_sha256"] != sha256(path) or meta["dimensions"] != table.shape[1] - 1
                or meta["eligible"] != table.volume_mm3.count() or meta["cohort"] != len(ids)):
            raise ValueError("Export does not match provenance")
        tables.append(table)
        metadata.append(meta)
    a, b = metadata
    if any(a[key] != b[key] for key in ("input_sha256", "cohort_sha256", "dimensions", "spec", "split")):
        raise ValueError("Duke ROI, cohort or segmentation configuration changed")
    if a["encoder_checkpoint"] == b["encoder_checkpoint"] or tables[0].equals(tables[1]):
        raise ValueError("Duplicate encoder or identical features")
    if not tables[0].volume_mm3.equals(tables[1].volume_mm3):
        raise ValueError("Paired encoders require identical patients and volumes")
    return tables, {name: {key: meta[key] for key in
                          ("encoder_checkpoint", "csv_sha256", "input_sha256", "cohort_sha256")}
                    for name, meta in zip(("D5", "D5_transfer"), metadata)}


def pipeline(name, c):
    if name == "D5":
        projection = make_pipeline(StandardScaler(), PCA(n_components=2, svd_solver="full"))
        prep = ColumnTransformer([("clinical_volume", "passthrough", [0, 1]),
                                  ("embedding", projection, slice(2, None))])
    elif name == "D4":
        prep = "passthrough"
    else:
        prep = ColumnTransformer([("inputs", "passthrough", {"D1": [0], "D2": [1], "D3": [0, 1]}[name])])
    return make_pipeline(prep, StandardScaler(), LogisticRegression(C=c, max_iter=1000))


def strata(out):
    return np.where(out.time_days > H, 2, out.event_type)


def fit(x, out, name):
    inner = folds(strata(out), SEED, 3)
    losses = {}
    for c in (.01, .1, 1.):
        losses[c] = 0.
        for k in range(3):
            test = inner == k
            train = out[~test]
            y, w = weights(train, train)
            model = pipeline(name, c).fit(x[~test], y, logisticregression__sample_weight=w)
            yt, wt = weights(train, out[test])
            p = model.predict_proba(x[test])[:, 1]
            losses[c] += np.sum(wt * (yt - p)**2)
    c = min(losses, key=losses.get)
    y, w = weights(out, out)
    return pipeline(name, c).fit(x, y, logisticregression__sample_weight=w), c


def compare(x, out, split, transfer=None):
    names = ["D0", "D1", "D2", "D3"] + (["D5"] if x.shape[1] > 2 else [])
    if transfer is not None:
        names.append("D5_transfer")
    predictions = {name: np.full(len(out), np.nan) for name in names}
    penalties = []
    y, w = np.zeros(len(out)), np.zeros(len(out))
    for k in range(5):
        test = split == k
        train = out[~test]
        if min(np.sum(strata(part) == 1) for part in (train, out[test])) < 1 or sum(strata(train) == 1) < 3:
            raise ValueError("Insufficient events in shared folds")
        y[test], w[test] = weights(train, out[test])
        yt, wt = weights(train, train)
        predictions["D0"][test] = np.mean(yt * wt)
        penalties.append({})
        for name in names[1:]:
            variant = name == "D5_transfer"
            design = transfer if variant else x
            model, penalties[-1][name] = fit(design[~test], train, "D5" if variant else name)
            predictions[name][test] = model.predict_proba(design[test])[:, 1]
    result = evaluate(y, w, predictions, "D3", SEED)
    for name, p in predictions.items():
        result[name]["cause_specific_harrell_c_to_h"] = float(concordance_index_censored(
            y.astype(bool), np.minimum(out.time_days.to_numpy(), H), p)[0])
    report = {"models": result, "selected_C": penalties}
    report["D3_vs_D1"] = evaluate(y, w, {"D1": predictions["D1"], "D3": predictions["D3"]},
                                  "D1", SEED)["D3"]
    if transfer is not None:
        report["transfer_vs_D5"] = transfer_effect(y, w, predictions["D5"], predictions["D5_transfer"])
    return report, predictions


def transfer_effect(y, w, reference, candidate):
    effect = evaluate(y, w, {"D5": reference, "D5_transfer": candidate},
                      "D5", SEED)["D5_transfer"]
    low, high = effect["paired_fixed_oof_95"]
    effect["direction"] = "lower_brier" if high < 0 else "higher_brier" if low > 0 else "inconclusive"
    return effect


def clinical_fallback(base, out, split):
    p = np.full(len(out), np.nan)
    y, w = np.zeros(len(out)), np.zeros(len(out))
    x = base.iloc[:, :1].to_numpy()
    for k in range(5):
        test = split == k
        model, _ = fit(x[~test], out[~test], "D1")
        p[test] = model.predict_proba(x[test])[:, 1]
        y[test], w[test] = weights(out[~test], out[test])
    return p, y, w


def read_d4(path, v2, export):
    meta = json.loads(path.with_suffix(".provenance.json").read_text())
    encoder = json.loads(v2.with_suffix(".provenance.json").read_text())
    if (meta["csv_sha256"] != sha256(path) or encoder["csv_sha256"] != sha256(v2)
            or meta["input_sha256"] != encoder["input_sha256"]):
        raise ValueError("D4 and D5 must use the same verified ROI manifest")
    table = pd.read_csv(path, dtype={"patient_id": str, "mask_sha256": "string"})
    if (list(table) != FIELDS or table.patient_id.isna().any() or table.patient_id.duplicated().any()
            or not table.patient_id.isin(export.index).all()):
        raise ValueError("Invalid D4 index")
    table = table.set_index("patient_id").reindex(export.index)
    valid = table.error.isna() & table.study_uid.notna()
    if (table.volume_mm3[valid] <= 0).any():
        raise ValueError("Invalid D4 volume")
    if not table.loc[valid, "mask_sha256"].str.fullmatch("[0-9a-f]{64}", na=False).all():
        raise ValueError("Missing mask identity")
    if not np.isfinite(table.loc[valid, FEATURES + ["volume_mm3"]].to_numpy(float)).all():
        raise ValueError("Incomplete D4 features")
    shared = valid & export.volume_mm3.notna()
    if not np.allclose(table.volume_mm3[shared], export.volume_mm3[shared], rtol=1e-8):
        raise ValueError("D4 and D5 volumes disagree")
    table.loc[~valid, ["volume_mm3", *FEATURES]] = np.nan
    return table


def ensemble(x, out, split, d5):
    """Keep the original D5 training sets and score on common held-out rows."""
    d4 = np.full(len(out), np.nan)
    ready = np.isfinite(x).all(axis=1)
    shared = ready & np.isfinite(d5)
    y, w = np.zeros(len(out)), np.zeros(len(out))
    summary = {"eligible": int(shared.sum()), "total": len(out), "selected_C": {},
               "events": int(sum(strata(out[shared]) == 1)),
               "excluded_events": int(sum(strata(out[~shared]) == 1)),
               "available_D4": int(ready.sum()), "available_D5": int(np.isfinite(d5).sum())}
    supported = True
    for k in range(5):
        test = ready & (split == k)
        train = ready & (split != k)
        if not test.any():
            continue
        if (strata(out[train]) == 1).sum() < 3 or (strata(out[train]) != 1).sum() < 3:
            summary["status"] = "insufficient_training_events"
            return summary, np.full_like(d4, np.nan), np.full_like(d4, np.nan)
        model, c = fit(x[train], out[train], "D4")
        summary["selected_C"][str(k)] = c
        d4[test] = model.predict_proba(x[test])[:, 1]
        if (shared & test).any():
            reference = out[shared & (split != k)]
            if reference.empty or reference.time_days.max() < H:
                supported = False
            else:
                y[shared & test], w[shared & test] = weights(reference, out[shared & test])
    d10 = (d4 + d5) / 2
    if not supported or np.unique(y[shared & (w > 0)]).size != 2:
        summary["status"] = "insufficient_common_outcomes"
        return summary, d4, d10
    paired = {"D4": d4[shared], "D5": d5[shared], "D10": d10[shared]}
    summary["models"] = evaluate(y[shared], w[shared], paired, "D4", SEED)
    summary["D10_vs_D5"] = evaluate(y[shared], w[shared], paired, "D5", SEED)["D10"]
    summary["status"] = "ok"
    return summary, d4, d10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--d4", type=Path)
    options.add_argument("--transfer", type=Path, help="Paired alternative frozen V2 export")
    args = parser.parse_args()
    if (args.d4 or args.transfer) and not args.v2:
        parser.error("--d4 and --transfer require --v2")
    base, out, _, manifest = load_prepared(DATA / "derived/duke/baseline")
    split_path = DATA / "splits/prognosis.json"
    split = locked_split(split_path, out, manifest["prepared_sha256"])
    transfer = None
    if args.v2:
        if args.transfer:
            (export, alternative), provenance = paired_exports(args.v2, args.transfer, base.index)
            transfer = np.column_stack([base.iloc[:, 0], np.log1p(alternative.volume_mm3),
                                        alternative.iloc[:, 1:]])
        else:
            export = read_export(args.v2, base.index)
        x = np.column_stack([base.iloc[:, 0], np.log1p(export.volume_mm3), export.iloc[:, 1:]])
        mode = "server_ensemble" if args.d4 else "server_v2"
    else:
        x = base.to_numpy()
        mode = "published_proxy"
    if args.transfer:
        mode = "server_transfer"
    keep = np.isfinite(x).all(axis=1)
    report, predictions = compare(x[keep], out[keep], split[keep],
                                  None if transfer is None else transfer[keep])
    report.update(split_sha256=sha256(split_path), events=int(sum(strata(out) == 1)),
                  early_censored=int(sum((out.event_type == 0) & (out.time_days < H))),
                  competing_deaths=int(sum((out.event_type == 2) & (out.time_days <= H))))
    if args.transfer:
        report["encoders"] = provenance
    fallback, y, w = clinical_fallback(base, out, split)
    branches_full = {}
    for name in ("D3", "D5", "D5_transfer"):
        if name in predictions:
            risk = np.full(len(out), np.nan)
            risk[keep] = predictions[name]
            branches_full[name] = risk
    report.update(mode=mode, seed=SEED, horizon_days=H, total=len(out), eligible=int(keep.sum()),
                  excluded_events=int(np.sum(strata(out[~keep]) == 1)),
                  inputs=manifest["prepared_sha256"], export_sha256=sha256(args.v2) if args.v2 else None)
    private = DATA / "derived/duke" / mode
    private.mkdir(parents=True, exist_ok=True)
    if args.d4:
        table = read_d4(args.d4, args.v2, export)
        d5 = branches_full["D5"]
        features = np.column_stack([base.iloc[:, 0], np.log1p(table.volume_mm3), table[FEATURES]])
        summary, d4, d10 = ensemble(features, out, split, d5)
        branches_full.update(D4=d4, D10=d10)
        report["ensemble"] = summary
        report["d4_sha256"] = sha256(args.d4)
        version = report["d4_sha256"] + ":" + report["export_sha256"]
        branches = []
        for name, risk in (("D4", d4), ("D5", d5), ("D10", d10)):
            reason = table.error.fillna("missing_D4").to_numpy().copy()
            if summary["status"] == "insufficient_training_events":
                reason[:] = summary["status"]
            if name in ("D5", "D10"):
                reason[~keep] = "missing_D5"
            ok = np.isfinite(risk)
            branches.append(pd.DataFrame(dict(patient_id=base.index, fold=split, model=name,
                version=version, risk=risk, status=np.where(ok, "ok", "unavailable"),
                reason=np.where(ok, "", reason))))
        pd.concat(branches).to_csv(private / "branches.csv", index=False)
    coverage = pd.DataFrame({"fold": split, "D1": fallback, "fallback": ~keep}, index=out.index)
    policies = {"age": fallback}
    report["coverage"] = {}
    for name, risk in branches_full.items():
        missing = ~np.isfinite(risk)
        policy = name + "_or_age"
        policies[policy] = np.where(missing, fallback, risk)
        coverage[policy] = policies[policy]
        coverage[name + "_fallback"] = missing
        report["coverage"][name] = dict(predicted=int((~missing).sum()), fallback=int(missing.sum()),
                                        fallback_events=int(sum(strata(out[missing]) == 1)))
    report["full_cohort"] = evaluate(y, w, policies, "age", SEED)
    if args.transfer:
        report["full_transfer_vs_D5"] = transfer_effect(
            y, w, policies["D5_or_age"], policies["D5_transfer_or_age"])
    coverage.to_csv(private / "coverage.csv")
    pd.DataFrame({"fold": split[keep], **predictions}, index=out.index[keep]).to_csv(private / "oof.csv")
    save_json(ROOT / "reports/duke" / (mode + ".json"), report)


if __name__ == "__main__":
    main()
