"""Two-channel 3D ResNet-18 with GroupNorm for small batches."""
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from scripts.mri.mri_io import digest


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(),
            nn.Conv3d(cout, cout, 3, 1, 1, bias=False), nn.GroupNorm(8, cout))
        self.skip = nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv3d(cin, cout, 1, stride, bias=False), nn.GroupNorm(8, cout))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class ResNet18(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        layers = [nn.Conv3d(2, width, 5, 2, 2, bias=False), nn.GroupNorm(8, width), nn.ReLU()]
        channels = width
        for stage in range(4):
            out = width * 2**stage
            layers.extend([Block(channels, out, 2 if stage else 1), Block(out, out, 1)])
            channels = out
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.project = nn.Sequential(nn.Linear(out, out), nn.ReLU(), nn.Linear(out, 128))

    def forward(self, x):
        return self.project(self.encoder(x))


def augment(x):
    shape = (len(x), 1, 1, 1, 1)
    flip = torch.rand(shape, device=x.device) < .5
    scale = .95 + .1*torch.rand(shape, device=x.device)
    return torch.where(flip, x.flip(-1), x)*scale + .025*torch.randn_like(x)


def nt_xent(a, b, temperature=.2):
    if a.shape != b.shape or len(a) < 2 or temperature <= 0:
        raise ValueError("Need at least two distinct patients and positive temperature")
    z = F.normalize(torch.cat((a, b)).float(), dim=1)
    similarity = (z @ z.T) / temperature
    similarity.fill_diagonal_(-torch.inf)
    targets = (torch.arange(len(z), device=z.device) + len(a)) % len(z)
    return F.cross_entropy(similarity, targets)


class Crops(torch.utils.data.Dataset):
    def __init__(self, directory, role):
        self.directory = directory
        index = json.loads((directory / "rois.json").read_text())
        self.spec = index["spec"]
        self.split = index["sources"]["split"]
        allowed = {"development": {"train", "val"}, "duke": {"duke"}, "internal_test": {"internal_test"}}
        roles = allowed[index["mode"]]
        keys = [r["patient_key"] for r in index["cases"]]
        if len(set(keys)) != len(keys) or role not in roles or any(
                r["role"] not in roles for r in index["cases"]):
            raise ValueError("Duplicate patient or illegal split")
        self.rows = [r for r in index["cases"] if r["role"] == role and "error" not in r]
        if not self.rows:
            raise ValueError(f"No usable crops for {role}")
        for r in self.rows:
            path = self.path(r)
            if path.parent.resolve() != directory.resolve() or digest(path) != r["sha256"]:
                raise ValueError("Changed ROI")

    def path(self, row):
        return self.directory / (row["patient_key"] + ".npy")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = np.load(self.path(self.rows[i]), allow_pickle=False)
        if x.shape != (2,) + (self.spec["size"],)*3 or not np.isfinite(x).all():
            raise ValueError("Unexpected crop shape or values")
        return torch.from_numpy(x).float()
