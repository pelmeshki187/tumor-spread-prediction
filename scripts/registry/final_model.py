"""Fit the frozen D5 specification for new baseline exams only. No OOF files are modified."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.duke.predict import fit, load_prepared, read_export, strata
from scripts.project_data import sha256


def predict(model, age, volume, vector):
    x = np.asarray(vector, dtype=float)
    if x.shape != (256,) or not np.isfinite(x).all() or not (volume > 0 and 18 <= age <= 100):
        raise ValueError("Invalid prediction inputs")
    z = (x - model["center"]) / model["scale"]
    pcs = np.asarray(model["axes"]) @ (z - model["pca_center"])
    features = (np.r_[age, np.log1p(volume), pcs] - model["mean"]) / model["std"]
    risk = expit(features @ model["coef"] + model["intercept"])
    if not np.isfinite(risk):
        raise ValueError("Invalid probability")
    return float(risk)


def train(run, destination):
    base, out, _, manifest = load_prepared(run / "data/derived/duke/baseline")
    meta = json.loads((run / "v2.provenance.json").read_text())
    report = json.loads((run / "reports/duke/server_v2.json").read_text())
    if (
        sha256(run / "v2.csv") != meta["csv_sha256"]
        or report["export_sha256"] != meta["csv_sha256"]
        or manifest["prepared_sha256"] != report["inputs"]
    ):
        raise ValueError("Training cohort or features changed")
    table = read_export(run / "v2.csv", out.index).dropna()
    cohort = out.loc[table.index]
    events = int(sum(strata(cohort) == 1))
    if (len(base), len(cohort), events, table.shape[1]) != (674, 645, 29, 257):
        raise ValueError("Unexpected coverage")
    age = base.loc[table.index, "age_mri_years"].to_numpy()
    vectors = table.iloc[:, 1:].to_numpy()
    x = np.column_stack([age, np.log1p(table.volume_mm3), vectors])
    pipe, c = fit(x, cohort, "D5")
    scale, pca = pipe[0].named_transformers_["embedding"]
    model = dict(
        name="D5",
        n=len(x),
        events=events,
        C=c,
        source=meta["csv_sha256"],
        encoder=meta["encoder_checkpoint"],
        spec=meta["spec"],
        split=meta["split"],
        center=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        axes=pca.components_.tolist(),
        pca_center=pca.mean_.tolist(),
        mean=pipe[1].mean_.tolist(),
        std=pipe[1].scale_.tolist(),
        coef=pipe[2].coef_[0].tolist(),
        intercept=float(pipe[2].intercept_[0]),
    )
    restored = json.loads(json.dumps(model, allow_nan=False))
    scores = [predict(restored, a, v, z) for a, v, z in zip(age, table.volume_mm3, vectors)]
    np.testing.assert_allclose(scores, pipe.predict_proba(x)[:, 1], atol=1e-10, rtol=0)
    with destination.open("x") as stream:
        json.dump(model, stream, allow_nan=False)
    print("D5 verified", len(scores), events, c, sha256(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    train(args.run, args.destination)
