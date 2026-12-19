"""Small weakly supervised representation trial. Never export these weights as V2."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn.functional import normalize

from encoder3d import ResNet18
from mri_io import digest, read_volume
from prepare_roi import crop
from project_data import DATA, save_json
from train_ssl import run


def crops(dataset, dest, margin_mm=12):
    index = json.loads((dataset / "index.json").read_text())
    rows = []
    for row in index["cases"]:
        key = row["patient_key"]
        mask, _ = read_volume(dataset / "labelsTr" / f"{key}.nii.gz")
        images = [read_volume(dataset / "imagesTr" / f"{key}_{i:04d}.nii.gz")[0] for i in range(2)]
        roi, _ = crop(images, mask, 64, margin_mm)
        target = dest / f"{key}.npy"
        np.save(target, roi, allow_pickle=False)
        rows.append({"patient_key": key, "role": row["role"], "sha256": digest(target)})
    save_json(dest / "rois.json", {"mode": "development", "cases": rows,
              "spec": {"size": 64, "margin_mm": margin_mm, "selection": "technical_reference_only"},
              "sources": {"split": "technical_only"}})
    return rows


@torch.inference_mode()
def diagnostics(net, array, rows, device):
    encoder = net.encoder.to(device).eval()
    def features(x):
        return torch.cat([encoder(part.to(device)).cpu() for part in x.split(2)])
    a = features(array)
    # Fixed independent probe. Same transform on both contrast phases.
    noisy = array.flip(-1)*1.03 + .025*torch.randn(array.shape, generator=torch.Generator().manual_seed(7))
    b = features(noisy)
    spectrum = torch.linalg.svdvals(a-a.mean(0)).square()
    p = spectrum/spectrum.sum().clamp_min(1e-12)
    similarity = normalize(a) @ normalize(b).T
    same = similarity.diagonal()
    other = (similarity.sum(1)-same)/(len(rows)-1)
    report = {"effective_rank": float(torch.exp(-torch.special.xlogy(p, p).sum())) if p.sum() else 0.,
              "std": float(a.std(0).mean()), "dimension": a.shape[1]}
    for role in ("train", "val"):
        keep = torch.tensor([r["role"] == role for r in rows])
        hits = similarity.argmax(1) == torch.arange(len(rows))
        report[role] = {"n": int(keep.sum()), "retrieved": int(hits[keep].sum()),
                        "similarity_margin": float((same-other)[keep].mean())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("ispy", "mama"), default="ispy")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, choices=[4, 8], default=4)
    parser.add_argument("--diversity", type=float, default=0.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    base = DATA / "runs" / (args.cohort + "_technical")
    dataset = base / "nnUNet_raw" / ("Dataset902_BreastDCE" if args.cohort == "ispy" else "Dataset903_BreastDCE")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root = Path(tmp)
        rows = crops(dataset, root)
        x = torch.from_numpy(np.stack([np.load(root / (r["patient_key"]+".npy")) for r in rows]))
        torch.manual_seed(42)
        net = ResNet18()
        before = diagnostics(net, x, rows, args.device)
        history = run(root, root / "training", epochs=args.epochs, batch=args.batch, device=args.device,
                      diversity=args.diversity)
        checkpoint = torch.load(root / "training/last.pt", weights_only=True, map_location="cpu")
        net.load_state_dict(checkpoint["model"])
        after = diagnostics(net, x, rows, args.device)
        report = {"note": "reference-mask ROI, technical retrieval only", "initial": before,
                  "trained": after, "epochs": args.epochs, "batch": args.batch, "history": history}
        report["diversity"] = args.diversity
        save_json(base / f"ssl_probe_b{args.batch}_e{args.epochs}_d{args.diversity:g}.json", report)
        print(before, after)


if __name__ == "__main__":
    main()
