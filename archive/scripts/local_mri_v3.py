"""Paired local continuations of the private seed-42 checkpoint."""
import argparse
import shutil

import numpy as np
import torch

from analyze_dynamic import aggregate, measure
from ispy_trial import evaluate
from local_mri_v2 import run
from pilot_depth import fit, restrict
from project_data import DATA, save_json


def reserve():
    paths = list((DATA / "runs").glob("*_technical/v3/**/*"))
    for suffix in ("holdout", "expand", "confirm", "audit"):
        paths.extend((DATA / "raw" / ("breastdcedl_ispy_" + suffix)).glob("*"))
    used = sum(p.stat().st_size for p in paths if p.is_file())
    if used + 1_500_000_000 > 10_000_000_000 or shutil.disk_usage(DATA).free < 3_000_000_000:
        raise OSError("Local pilot disk budget exhausted")


class Pilot:
    def __init__(self, args):
        self.args = args
        self.size = args.size
        trial = DATA / "runs" / (args.cohort + "_technical")
        self.out = trial / "v3" / f"{args.mode}_{args.size}_{args.steps}"
        self.source = self.out / "latest.pt" if args.resume else trial / "dynamic64/latest.pt"
        self.continuation = args.mode in ("longer", "refine")
        self.expanded = self.continuation or args.mode == "expand"
        if self.continuation and not args.resume:
            self.source = trial / "v3/expand_64_1500/latest.pt"
        name = "Dataset903_BreastDCE" if args.cohort == "mama" else "Dataset902_BreastDCE"
        verified = trial / "nnUNet_preprocessed" / name / "verified_inputs.json"
        if not verified.is_file() or not self.source.is_file() or not (trial / "nnUNet_raw" / name).is_dir():
            raise FileNotFoundError("Requires cached V2 data and checkpoint")
        if not args.resume and (self.out / "latest.pt").exists():
            raise FileExistsError(self.out)
        self.extra = np.random.default_rng(2026)
        self.history = []
        reserve()

    def extend(self, trainer, cases):
        from check_ispy_holdout import Unseen, expansion
        folder, keys = expansion()
        dataset = Unseen(trainer)
        for i, key in enumerate(keys):
            image, ref = dataset.load_case(key, folder)
            reserve()
            path = self.out / f"image_{i}.npy"
            if self.continuation:
                path = self.out.parent / "expand_64_1500" / path.name
                if not np.array_equal(image, np.load(path, mmap_mode="r")):
                    raise ValueError("Expanded data cache changed")
            else:
                np.save(path, image)
            mask = ref.astype(np.uint8)
            cases.append((np.load(path, mmap_mode="r"), mask, np.argwhere(mask[0] == 1)))
        return keys

    def restore(self, state, trainer):
        if self.args.resume:
            self.history = state["history"]
            self.extra.bit_generator.state = state["extra"]
        elif self.continuation:
            if len(state["losses"]) != 1500:
                raise ValueError("Expected 1500 expanded steps")
            self.extra.bit_generator.state = state["extra"]
        elif len(state["losses"]) != 1000:
            raise ValueError("Expected 1000 V2 steps")
        self.lr = trainer.initial_lr
        if self.args.mode in ("tversky", "smoke", "refine"):
            from pilot_sampling import TverskyCE
            trainer.loss.loss = TverskyCE()

    def select(self, trainer, case, pairs, shape, step):
        if self.args.mode == "control":
            return pairs
        from pilot_sampling import select
        return select(self, trainer, case, pairs, shape, step)

    def transform(self, x, y):
        if self.expanded or self.args.mode in ("aug", "full", "smoke"):
            from pilot_sampling import augment
            return augment(x, y, self.extra)
        return x, y

    def probe(self, trainer, val, shape):
        rows = []
        if self.args.probe == "depth":
            limit, _ = fit(self.args.cohort)
            spacing = np.array(trainer.configuration_manager.spacing)
            evaluate(trainer, val, shape, on_case=lambda i, p, r: rows.append(
                restrict(p, r, limit, self.args.cohort, spacing)))
        else:
            evaluate(trainer, val, shape, plane_size=256,
                     on_case=lambda i, p, r: rows.append(measure(p > .5, r, np.ones(3))))
        print(aggregate(rows))
        save_json(self.out / (self.args.probe + ".json"), dict(mean=aggregate(rows), cases=rows))

    def validate(self, trainer, val, shape, losses, rng, order, train):
        if self.args.mode == "smoke":
            stats = dict(updates=len(losses)-1000, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                         shape=shape.tolist(), finite=bool(np.isfinite(losses[-10:]).all()))
            print(stats)
            save_json(self.out / "smoke.json", stats)
            return
        reserve()
        rows = []
        restricted = []
        limit, _ = fit(self.args.cohort)
        spacing = np.array(trainer.configuration_manager.spacing)

        def score(index, prob, ref):
            rows.append(measure(prob > .5, ref, spacing))
            restricted.append(restrict(prob, ref, limit, self.args.cohort, spacing))

        try:
            evaluate(trainer, val, shape, on_case=score)
        finally:
            trainer.set_deep_supervision_enabled(True)
            trainer.network.train()
        mean = aggregate(rows)
        best = mean["dice"] > max((h["mean"]["dice"] for h in self.history), default=-1)
        self.history.append(dict(step=len(losses), mean=mean, cases=rows,
                                 peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print(mean)
        tmp = self.out / "tmp.pt"
        if best and self.args.steps > 1500 and not self.continuation:
            torch.save(trainer.network.state_dict(), tmp)
            tmp.replace(self.out / "best.pt")
        torch.save(dict(model=trainer.network.state_dict(), optimizer=trainer.optimizer.state_dict(),
                        scaler=trainer.grad_scaler.state_dict(), rng=rng.bit_generator.state,
                        losses=losses, order=order, split=list(train)+list(val),
                        history=self.history, extra=self.extra.bit_generator.state), tmp)
        tmp.replace(self.out / "latest.pt")
        save_json(self.out / "metrics.json", self.history)
        save_json(self.out / "depth.json", dict(mean=aggregate(restricted), cases=restricted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["mama", "ispy"])
    parser.add_argument("mode", choices=["control", "hard", "aug", "full", "tversky", "smoke",
                                         "expand", "longer", "refine"])
    parser.add_argument("--size", type=int, choices=[64, 96], default=64)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--probe", nargs="?", const="plane256", choices=["plane256", "depth"])
    args = parser.parse_args()
    if args.mode in ("longer", "refine"):
        args.steps, args.size = 2000, 64
    if args.mode in ("expand", "longer", "refine") and args.cohort != "ispy":
        parser.error("Expansion is I-SPY only")
    if args.mode == "smoke":
        args.steps, args.size = 1010, 96
        if args.resume:
            parser.error("Smoke test does not save weights")
    if args.probe and not args.resume:
        parser.error("Probes require --resume")
    if args.probe == "plane256" and args.cohort != "ispy":
        parser.error("Plane probe requires ispy")
    if args.steps <= 1000:
        parser.error("Total steps must exceed 1000")
    run(args, Pilot(args))
