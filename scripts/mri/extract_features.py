"""Export frozen 3D ResNet-18 features for the existing Duke nested evaluation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from scripts.mri.provenance import matches_encoder
from scripts.mri.encoder3d import Crops, ResNet18
from scripts.mri.mri_io import digest
from scripts.project_data import save_json


@torch.inference_mode()
def export(rois, checkpoint, cohort, output, device="cuda"):
    data = Crops(rois, "duke")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = state["config"]
    if cfg["spec"] != data.spec or cfg["split"] != data.split:
        raise ValueError("Changed segmenter, ROI configuration or segmentation split")
    if not matches_encoder(cfg["encoder"]):
        raise ValueError("Encoder version mismatch")
    with cohort.open(encoding="utf-8-sig", newline="") as stream:
        ids = [r["patient_id"] for r in csv.DictReader(stream)]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid baseline ID list")
    net = ResNet18(cfg["width"])
    net.load_state_dict(state["model"])
    encoder = net.encoder.to(device).eval()
    allowed = set(ids)
    vectors = {}
    for i, row in enumerate(data.rows):
        key = row["source_id"]
        if key not in allowed:
            continue
        if key in vectors:
            raise ValueError("Multiple index volumes for a Duke patient")
        z = encoder(data[i].unsqueeze(0).to(device))[0].cpu().numpy()
        if not np.isfinite(z).all() or not row["volume_mm3"] > 0:
            raise ValueError("Invalid embedding or volume")
        vectors[key] = (row["volume_mm3"], z)
    if len(vectors) < 3:
        raise ValueError("Need at least three eligible Duke patients")
    matrix = np.stack([z for _, z in vectors.values()])
    if np.linalg.matrix_rank(matrix-matrix.mean(0)) < 2:
        raise ValueError("Collapsed embeddings")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient_id", "volume_mm3", *[f"v2_{i}" for i in range(matrix.shape[1])]])
        for key in sorted(vectors):
            volume, z = vectors[key]
            writer.writerow([key, volume, *z.tolist()])
    save_json(output.with_suffix(".provenance.json"), {
        "encoder_checkpoint": digest(checkpoint), "epoch": state["epoch"], "spec": data.spec,
        "split": data.split, "eligible": len(vectors), "cohort": len(ids),
        "input_sha256": digest(rois / "rois.json"), "cohort_sha256": digest(cohort),
        "csv_sha256": digest(output), "dimensions": matrix.shape[1]})
    print(f"Exported {len(vectors)}/{len(ids)} cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rois", "checkpoint", "cohort", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    export(**vars(parser.parse_args()))
