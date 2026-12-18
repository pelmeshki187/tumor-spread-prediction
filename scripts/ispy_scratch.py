"""Run sample_ispy.py --scratch first. Restart interrupted training with --resume."""
import argparse
import os
import time
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

from analyze_dynamic import aggregate, measure
from check_ispy_holdout import TRIAL, Unseen, paired, read
from ispy_trial import evaluate, patch
from mri_io import digest
from pilot_depth import fit, restrict
from pilot_sampling import TverskyCE, backgrounds, hardest
from project_data import DATA, ROOT, save_json

OUT = TRIAL / "scratch"
SHAPE = np.array([128, 128, 64])
STEPS = 100_000  # Original PolyLR horizon, also stored in the optimizer checkpoint.
STOP_AT = 9_000
INTERVAL = 1000


def partition(groups):
    total = sum(map(len, groups.values()))
    if total != len(set().union(*groups.values())) or total != 160:
        raise ValueError("Missing or repeated patient")
    fresh = sorted(groups["scratch"])
    np.random.default_rng(42).shuffle(fresh)
    return dict(train=sorted(groups["sample"] + groups["expand"] + groups["holdout"]
                             + groups["confirm"] + fresh[36:]),
                validation=fresh[20:36], test=fresh[:20], audit=groups["audit"])


class Cases(Unseen):
    def __init__(self, trainer):
        super().__init__(trainer)
        self.folders = {}
        groups = {}
        hashes = set()
        for name, n in zip(("sample", "expand", "holdout", "confirm", "scratch", "audit"),
                           (10, 16, 8, 12, 102, 12), strict=True):
            folder = DATA / "raw" / ("breastdcedl_ispy_" + name)
            groups[name] = read(folder / "source.json")["cases"]
            if len(groups[name]) != n:
                raise ValueError("Unexpected group size")
            for key in groups[name]:
                self.folders[key] = folder
                for phase in ("acq0", "acq1"):
                    fingerprint = digest(folder / f"{key}_{phase}.nii.gz")
                    if fingerprint in hashes:
                        raise ValueError("Repeated phase")
                    hashes.add(fingerprint)
        self.split = partition(groups)
        if not self.folders.keys() <= set(read(DATA / "manifests/pilot_ids.json")):
            raise ValueError("Update pilot exclusions before training")
        self.cache = {}

    def load_case(self, key, folder=None):
        if key in self.cache:
            return self.cache[key]
        return super().load_case(key, self.folders[key])

    def prepare(self):
        cases = []
        for i, key in enumerate(self.split["train"] + self.split["validation"]):
            image, mask = self.load_case(key)
            mask = mask.astype(bool)
            if key in self.split["train"]:
                cases.append((image.astype(np.float16), mask, np.argwhere(mask[0])))
            else:
                self.cache[key] = image, mask
            if (i+1) % 16 == 0:
                print("Prepared", i+1)
        return cases


def corner_background(cases, index):
    # Search all training patients, checking masks before copying image patches.
    for offset in range(len(cases)):
        case = cases[(index + offset) % len(cases)]
        image, mask, _ = case
        for center in product(*[(0, n-1) for n in mask.shape[1:]]):
            start = np.maximum(0, np.minimum(np.array(center)-SHAPE//2, mask.shape[1:]-SHAPE))
            region = tuple(slice(a, a+b) for a, b in zip(start, SHAPE))
            if mask[(0,) + region].any():
                continue
            neg = patch(image, mask, SHAPE, np.array(center))
            if not neg[1].any() and neg[0].std(dtype=np.float32) > .01:
                return case, neg
    raise ValueError("No clean background in training set corners")


def sample(cases, index, rng, trainer, step):
    image, mask, points = cases[index]
    center = points[rng.integers(len(points))] + rng.integers(-SHAPE//4, SHAPE//4)
    pos = patch(image, mask, SHAPE, center)
    # Large lesions may leave no full background patch in this patient.
    case = cases[index]
    for attempt in range(96):
        if attempt and attempt % 8 == 0:
            case = cases[rng.integers(len(cases))]
        x, y, _ = case
        neg = patch(x, y, SHAPE, rng.integers(y.shape[1:]))
        if not neg[1].any() and neg[0].std(dtype=np.float32) > .01:
            break
    else:
        case, neg = corner_background(cases, index)
    if step >= 500 and step % 5:
        neg = hardest(trainer, backgrounds(case, SHAPE, rng, neg))
    x, y = [torch.as_tensor(np.stack(a), device="cuda", dtype=torch.float32)
            for a in zip(pos, neg)]
    axes = [i for i in range(2, 5) if rng.random() < .5]
    x, y = x.flip(axes), y.flip(axes)
    if rng.random() < .8:
        angle = rng.uniform(-.25, .25)
        c, s = np.cos(angle), np.sin(angle)
        theta = x.new_tensor([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0]])
        theta[1:] *= float(rng.uniform(.85, 1.15))
        grid = F.affine_grid(theta.expand(2, -1, -1), x.shape, align_corners=False)
        target = F.grid_sample(y, grid, mode="nearest", align_corners=False)
        if target[0].any():
            x, y = F.grid_sample(x, grid, align_corners=False), target
    x = x * float(rng.uniform(.9, 1.1)) + torch.randn_like(x) * float(rng.uniform(0, .04))
    return x, y


def save(obj, name):
    path = OUT / "tmp.pt"
    torch.save(obj, path)
    path.replace(OUT / name)


def schedule(step, history):
    # Keep reductions across restarts, including when a later validation improves.
    peak = -1
    stale = reductions = 0
    for row in history:
        # Compare with the last meaningful gain so small gains can accumulate.
        if row["dice"] >= peak + .003:
            peak, stale = row["dice"], 0
        else:
            stale += 1
            if stale == 3:
                reductions = min(3, reductions + 1)
    factor = min(1., (step+1)/500) * (1-step/STEPS)**.9 * .5**reductions
    return factor, stale >= 6


def train(trainer, data, resume):
    rng = np.random.default_rng(42)
    history, order, start = [], [], 0
    path = OUT / "latest.pt"
    config = dict(split=data.split, shape=SHAPE.tolist(), steps=STEPS)
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Run configuration changed")
        trainer.network.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.grad_scaler.load_state_dict(state["scaler"])
        history, order = state["history"], state["order"]
        start = history[-1]["step"]
        if history[-1] == max(history, key=lambda row: row["dice"]):
            save(state["model"], "best.pt")
        rng.bit_generator.state = state["rng"]
        torch.cuda.set_rng_state(state["cuda"])
        del state
    elif path.exists():
        raise FileExistsError("Use --resume")
    cases = data.prepare()
    scales = trainer._get_deep_supervision_scales()
    losses = []
    clock = time.monotonic()
    for i in range(start, STOP_AT):
        factor, stop = schedule(i, history)
        if stop:
            print("Early stop at", i, "after six validations without a 0.003 Dice gain")
            break
        if i == max(start, 5000) and i >= 5000:
            trainer.loss.loss = TverskyCE()
        offset = i % len(cases)
        if offset == 0:
            order = rng.permutation(len(cases)).tolist()
        lr = trainer.initial_lr * factor
        for group in trainer.optimizer.param_groups:
            group["lr"] = lr
        x, y = sample(cases, order[offset], rng, trainer, i)
        labels = [F.interpolate(y, scale_factor=tuple(s)).long() for s in scales]
        loss = trainer.train_step({"data": x, "target": labels})["loss"].item()
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        losses.append(loss)
        step = i+1
        if step % 50 == 0 or step == start+1:
            print(step, "loss", round(float(np.mean(losses[-50:])), 5), "lr", round(lr, 7),
                  "seconds", round(time.monotonic()-clock, 1), "peak MiB",
                  round(torch.cuda.max_memory_allocated()/2**20))
        if step % INTERVAL:
            continue
        scores = evaluate(trainer, data.split["validation"], SHAPE, dataset=data)
        trainer.set_deep_supervision_enabled(True)
        trainer.network.train()
        row = dict(step=step, loss=float(np.mean(losses)), **aggregate(scores))
        losses.clear()
        print("Validation", row)
        best = row["dice"] > max((h["dice"] for h in history), default=-1)
        history.append(row)
        save(dict(config=config, model=trainer.network.state_dict(),
                  optimizer=trainer.optimizer.state_dict(), scaler=trainer.grad_scaler.state_dict(),
                  rng=rng.bit_generator.state, cuda=torch.cuda.get_rng_state(),
                  order=order, history=history), "latest.pt")
        if best:
            save(trainer.network.state_dict(), "best.pt")
        save_json(OUT / "validation.json", history)
    return history


def compare(trainer, data, history):
    limit, _ = fit("ispy")
    report = dict(train=112, validation=16, best=max(history, key=lambda r: r["dice"]),
                  history=history,
                  steps=history[-1]["step"], threshold=.5, depth_limit=limit,
                  scope="Same-source pilot. Physical units unverified. Audit previously reviewed.")
    for name in ("test", "audit"):
        keys = data.split[name]
        rows = {}
        for model in ("refine", "scratch"):
            if model == "refine":
                state = torch.load(TRIAL / "v3/refine_64_2000/latest.pt", map_location="cpu",
                                   weights_only=True)
                if set(state["split"]) & set(keys) or len(state["losses"]) != 2000:
                    raise ValueError("Invalid baseline")
                trainer.network.load_state_dict(state["model"])
                del state
            else:
                trainer.network.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu",
                                                           weights_only=True))
            rows[model], rows[model+"_depth"] = [], []

            def score(i, prob, ref):
                rows[model].append(measure(prob > .5, ref, np.ones(3)))
                rows[model+"_depth"].append(restrict(prob, ref, limit, "ispy", np.ones(3)))

            evaluate(trainer, keys, SHAPE if model == "scratch" else np.full(3, 64),
                     dataset=data, on_case=score)
        report[name] = dict(n=len(keys), scores={k: aggregate(v) for k, v in rows.items()},
                            raw=paired(rows["scratch"], rows["refine"]),
                            depth=paired(rows["scratch_depth"], rows["refine_depth"]))
        print(name, report[name])
    save_json(ROOT / "reports/mri/ispy_scratch.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true",
                      help="Compare the saved validation winner without training")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(TRIAL / key)
    os.environ["nnUNet_compile"] = "false"
    from nnunetv2.run.run_training import get_trainer_from_args
    torch.manual_seed(42)
    torch.set_num_threads(4)
    trainer = get_trainer_from_args("Dataset902_BreastDCE", "3d_fullres", 0,
                                    plans_identifier="nnUNetResEncUNetMPlans")
    trainer.initialize()
    data = Cases(trainer)
    data.verify(trainer.do_split()[0])
    if args.evaluate_only:
        history = read(OUT / "validation.json")
        state = torch.load(OUT / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
        if state["config"]["split"] != data.split or state["history"] != history:
            raise ValueError("Saved history or split mismatch")
        del state
    else:
        history = train(trainer, data, args.resume)
    compare(trainer, data, history)
