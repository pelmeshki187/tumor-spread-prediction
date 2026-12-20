"""Exploratory Duke comparisons. Run from the frozen Duke export directory."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from duke_nested import fit, strata
from run_duke_mri_features import read_panel
from run_duke_risk import weights
from validation import evaluate, folds


def designs(ids, root, clinical):
    base = pd.read_csv(root / "baseline/features.csv", index_col=0).loc[ids]
    export = pd.read_csv("v2.csv", index_col=0).loc[ids]
    age = base.age_mri_years.to_numpy()
    vol = np.log1p(export.volume_mm3.to_numpy())
    x = np.c_[age, vol]
    markers = pd.read_excel(clinical, header=1, usecols=[0, 23, 24, 25, 29, 34],
                            index_col=0).loc[ids].apply(pd.to_numeric, errors="coerce")
    assert list(markers.columns[:3]) == ["ER", "PR", "HER2"]
    assert "Nodes" in markers.columns[3] and "Nottingham" in markers.columns[4]
    receptors = markers.iloc[:, :3].where(markers.iloc[:, :3].isin([0, 1]))
    nodes = markers.iloc[:, 3].where(markers.iloc[:, 3].isin([0, 1, 2, 3]))
    grade = markers.iloc[:, 4].where(markers.iloc[:, 4].isin([1, 2, 3]))
    clinical_x = np.c_[receptors, nodes, grade]
    manifest = json.loads((root / "baseline/manifest.json").read_text())
    panel = read_panel(clinical.with_name("Imaging_Features.xlsx"), base, manifest).to_numpy()
    volumes = np.c_[vol, panel[:, 0]]
    triple_negative = (receptors == 0).all(axis=1).where(receptors.notna().all(axis=1))
    print("Missing ER PR HER2 N grade", np.isnan(clinical_x).sum(axis=0))
    return x, {
        "fixed_volume": vol[:, None],
        "two_volumes": volumes,
        "shape": np.c_[volumes, panel[:, 1:3]],
        "texture": np.c_[volumes, panel[:, 3:5]],
        "kinetics": np.c_[volumes, panel[:, 5:]],
        "full_panel": np.c_[vol, panel],
        "volume_TN": np.c_[vol, triple_negative.astype(float)],
        "volumes_TN": np.c_[volumes, triple_negative.astype(float)],
        "kinetics_receptors": np.c_[volumes, panel[:, 5:], receptors],
        "volumes_receptors": np.c_[volumes, receptors],
        "V2_ridge": np.c_[x, export.filter(regex="^v2_")],
        "receptors": np.c_[x, receptors],
        "clinical_only": np.c_[age, clinical_x],
        "clinical_volume": np.c_[x, clinical_x],
        "clinical_V2": np.c_[x, clinical_x, export.filter(regex="^v2_")],
    }


def predict(features, train, y, w):
    imputer = SimpleImputer(strategy="median").fit(features[train])
    data = imputer.transform(features)
    z = StandardScaler().fit(data[train]).transform(data)
    if features.shape[1] > 256:
        # Give the embedding block the total variance of one scalar feature.
        z[:, -256:] /= 16
    model = LogisticRegression(C=0.1).fit(z[train], y, sample_weight=w)
    return model.predict_proba(z[~train])[:, 1]


def run(clinical):
    root = Path("data/derived/duke")
    saved = pd.read_csv(root / "server_v2/oof.csv", index_col=0)
    assert saved.index.is_unique and len(saved) == 645
    out = pd.read_csv(root / "baseline/outcomes.csv", index_col=0).loc[saved.index]
    x, variants = designs(saved.index, root, clinical)
    history = []
    for seed in range(6):
        split = folds(strata(out), seed) if seed else saved.fold.to_numpy()
        y, w = np.zeros(len(out)), np.zeros(len(out))
        p = {name: np.full(len(out), np.nan) for name in ["D2", "D3", *variants]}
        for k in range(5):
            test = split == k
            train = out[~test]
            yt, wt = weights(train, train)
            y[test], w[test] = weights(train, out[test])
            for name in ("D2", "D3"):
                model, _ = fit(x[~test], train, name)
                p[name][test] = model.predict_proba(x[test])[:, 1]
            for name, features in variants.items():
                p[name][test] = predict(features, ~test, yt, wt)
        if seed == 0:
            for name in ("D2", "D3"):
                np.testing.assert_allclose(p[name], saved[name], atol=1e-6)
            metrics = evaluate(y, w, p, "D2", 42)
            print("Original: model AUC Brier paired_Brier_CI_vs_D2 top_fifth_events")
            for name, row in metrics.items():
                print(name, round(row["auc"], 4), round(row["brier"], 6),
                      np.round(row["paired_fixed_oof_95"], 6),
                      int(y[np.argsort(p[name])[-129:]].sum()))
        else:
            history.append({name: (roc_auc_score(y, pred, sample_weight=w),
                                   np.mean(w * (y - pred)**2)) for name, pred in p.items()})
    print("Repeats: model mean_AUC min_AUC max_AUC mean_Brier")
    for name in p:
        auc, loss = np.array([item[name] for item in history]).T
        print(name, *np.round([auc.mean(), auc.min(), auc.max(), loss.mean()], 6))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
