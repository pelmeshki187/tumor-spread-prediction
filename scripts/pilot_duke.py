"""Repeated patient-level learning curves for fixed three-year Duke models."""
import json
from pathlib import Path
import warnings

from project_data import DATA

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_duke_baseline import SEED
from run_duke_mri_features import read_panel
from run_duke_risk import H, load_prepared, weights


def partitions(outcomes, seed):
    # One competing death: combine with other known negatives for stratification.
    early = outcomes.time_days.to_numpy() <= H
    status = np.where(early, outcomes.event_type.to_numpy(), 2)
    rng = np.random.default_rng(seed)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(status, status):
        groups = [rng.permutation(train[status[train] == k]) for k in range(3)]
        for fraction in (.25, .5, 1.):
            subset = np.concatenate([g[:round(len(g)*fraction)] for g in groups])
            yield fraction, subset, test


def trial(x, outcomes, seed):
    rng = np.random.default_rng(seed + 1000)
    results = {}
    for fraction, train, test in partitions(outcomes, seed):
        rows = results.setdefault(fraction, {})
        yt, wt = weights(outcomes.iloc[train], outcomes.iloc[train])
        y, w = weights(outcomes.iloc[train], outcomes.iloc[test])
        baseline = np.mean(yt * wt)
        for name, cols in (("group", 0), ("age", [0]), ("volume", [1]),
                           ("combined", [0, 1]), ("panel", slice(None)), ("shuffled", [0, 1])):
            if name == "group":
                pt, p = np.full(len(train), baseline), np.full(len(test), baseline)
            else:
                indices = rng.permutation(train) if name == "shuffled" else train
                a, b = x[indices][:, cols], x[test][:, cols]
                model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      LogisticRegression(C=1., max_iter=1000))
                model.fit(a, yt, logisticregression__sample_weight=wt)
                pt, p = model.predict_proba(a)[:, 1], model.predict_proba(b)[:, 1]
            row = rows.setdefault(name, {"train": [], "auc": [], "loss": np.zeros(len(x))})
            row["train"].append(np.mean(wt * (yt - pt)**2))
            row["auc"].append(roc_auc_score(y, p, sample_weight=w))
            row["loss"][test] = w * (y - p)**2
    return results


def main():
    warnings.simplefilter("error", ConvergenceWarning)
    base, outcomes, _, manifest = load_prepared(DATA / "derived/duke/baseline")
    panel = read_panel(DATA / "raw/duke/Imaging_Features.xlsx", base, manifest)
    x = np.column_stack([base.age_mri_years, panel])
    seeds = list(range(SEED, SEED + 10))
    trials = [trial(x, outcomes, seed) for seed in seeds]
    samples = np.random.default_rng(SEED).integers(len(x), size=(2000, len(x)))
    report = {"seeds": seeds, "columns": ["age_mri_years", *panel.columns],
              "inputs": manifest["prepared_sha256"], "horizon_days": H, "curves": {}}
    for fraction in trials[0]:
        summary = report["curves"][str(fraction)] = {}
        for name in trials[0][fraction]:
            rows = [t[fraction][name] for t in trials]
            losses = np.array([r["loss"] for r in rows])
            delta = losses.mean(axis=0) - np.mean([t[fraction]["group"]["loss"] for t in trials], axis=0)
            summary[name] = {
                "train_brier": float(np.mean([r["train"] for r in rows])),
                "test_brier": float(losses.mean()),
                "mean_fold_auc": float(np.mean([r["auc"] for r in rows])),
                "delta_vs_group": float(delta.mean()),
                "conditional_95_fixed_oof": np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist(),
            }
    Path("reports/duke/pilot.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
