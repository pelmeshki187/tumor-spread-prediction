"""Verify the frozen 501 run and emit aggregate test diagnostics without IDs."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from encoder3d import Crops, ResNet18
from project_data import DATA, sha256
from run_experiment import read


def require(ok, message):
    if not ok:
        raise ValueError(message)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    root = DATA / "derived/Dataset501_BreastDCE"
    run = DATA / "runs/s2_hard"
    job = DATA.parent / "b501"
    require((job / "internal501.exit").read_text().strip() == "0", "Incomplete run")
    frozen = read(job / "internal501.summary.json")["frozen"]
    audit = read(DATA / "manifests/audit.json")
    index = read(root / "internal_test/index.json")
    require(not audit["duplicate_phases"] and not audit["missing"]["internal_test"]
            and all(audit[k] == index["sources"][k] for k in ("split", "manifest", "crosswalk")),
            "Audit differs from the internal test")
    checkpoint = run / "v2/last.pt"
    require(sha256(checkpoint) == frozen["encoder"], "Encoder changed")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = state["config"]
    folder = root / "roi_internal_test"
    data = Crops(folder, "internal_test")
    require(data.spec == cfg["spec"] and data.split == cfg["split"] == frozen["split"]
            and data.spec["segmenter_sha256"] == frozen["segment"]
            and cfg["encoder"] == sha256(Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) / "encoder3d.py"),
            "Incompatible ROI, weights or encoder code")
    net = ResNet18(cfg["width"])
    net.load_state_dict(state["model"])
    net.eval()
    features = []
    for batch in torch.utils.data.DataLoader(data, batch_size=4):
        z = net.encoder(batch)
        require(torch.isfinite(z).all() and torch.equal(z, net.encoder(batch)), "Invalid features")
        features.append(z)
    z = torch.cat(features)
    z = z - z.mean(0)
    rank = int(torch.linalg.matrix_rank(z))
    require(rank >= 2, "Collapsed features")
    p = torch.linalg.svdvals(z).square()
    p /= p.sum()
    rows = read(folder / "rois.json")["cases"]
    q = read(folder / "quality.json")
    groups = {k.removeprefix("internal_test/"): v for k, v in q.items() if "/source/" not in k}
    require(sum(v["n"] for k, v in groups.items() if k.startswith("size/")) == len(rows),
            "Incomplete size breakdown")
    require(len(data) + groups["all"]["failed"] == len(rows) == 196, "Coverage mismatch")
    summary = dict(frozen=frozen, usable=len(data), dimensions=z.size(1), rank=rank,
                   effective_rank=float(torch.exp(-torch.special.xlogy(p, p).sum())),
                   median_dice=float(np.median([r["metrics"]["dice"] for r in rows])),
                   groups=groups)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
