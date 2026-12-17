"""Paired Duke prognosis on published proxies or a locked private feature export."""
import argparse
import csv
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


def pipeline(name, c):
    if name == "D5":
        projection = make_pipeline(StandardScaler(), PCA(n_components=2, svd_solver="full"))
        prep = ColumnTransformer([("clinical_volume", "passthrough", [0, 1]),
                                  ("embedding", projection, slice(2, None))])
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


def compare(x, out, split):
    names = ["D0", "D1", "D2", "D3"] + (["D5"] if x.shape[1] > 2 else [])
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
            model, penalties[-1][name] = fit(x[~test], train, name)
            predictions[name][test] = model.predict_proba(x[test])[:, 1]
    result = evaluate(y, w, predictions, "D3", SEED)
    for name, p in predictions.items():
        result[name]["cause_specific_harrell_c_to_h"] = float(concordance_index_censored(
            y.astype(bool), np.minimum(out.time_days.to_numpy(), H), p)[0])
    return {"models": result, "selected_C": penalties}, predictions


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", type=Path)
    args = parser.parse_args()
    base, out, _, manifest = load_prepared(DATA / "derived/duke/baseline")
    split = folds(strata(out), SEED)
    save_json(DATA / "splits/prognosis.json", {"seed": SEED, "inputs": manifest["prepared_sha256"],
                                              "folds": dict(zip(base.index, split.tolist()))})
    if args.v2:
        export = read_export(args.v2, base.index)
        x = np.column_stack([base.iloc[:, 0], np.log1p(export.volume_mm3), export.iloc[:, 1:]])
        mode = "server_v2"
    else:
        x = base.to_numpy()
        mode = "published_proxy"
    keep = np.isfinite(x).all(axis=1)
    report, predictions = compare(x[keep], out[keep], split[keep])
    fallback, y, w = clinical_fallback(base, out, split)
    mixed = fallback.copy()
    mixed[keep] = predictions["D3"]
    report["full_cohort"] = evaluate(y, w, {"age": fallback, "D3_or_age": mixed}, "age", SEED)
    report.update(mode=mode, seed=SEED, horizon_days=H, total=len(out), eligible=int(keep.sum()),
                  excluded_events=int(np.sum(strata(out[~keep]) == 1)),
                  inputs=manifest["prepared_sha256"], export_sha256=sha256(args.v2) if args.v2 else None)
    private = DATA / "derived/duke" / mode
    private.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold": split, "D1": fallback, "D3_or_age": mixed,
                  "fallback": ~keep}, index=out.index).to_csv(private / "coverage.csv")
    pd.DataFrame({"fold": split[keep], **predictions}, index=out.index[keep]).to_csv(private / "oof.csv")
    save_json(ROOT / "reports/duke" / (mode + ".json"), report)


if __name__ == "__main__":
    main()
