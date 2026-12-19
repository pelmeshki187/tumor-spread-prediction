"""Frozen same-source check. No fitting, threshold search or checkpoint selection."""
import argparse
import json
import os

import numpy as np
import torch

from analyze_dynamic import aggregate, measure
from ispy_trial import evaluate
from mri_io import digest, read_volume, same_grid
from pilot_depth import fit, restrict
from project_data import DATA, ROOT, save_json

TRIAL = DATA / "runs/ispy_technical"
NEW = DATA / "raw/breastdcedl_ispy_holdout"
OLD = DATA / "raw/breastdcedl_ispy_sample"
CONFIRM = DATA / "raw/breastdcedl_ispy_confirm"
MODES = ("v2", "control", "hard", "aug")


def read(path):
    return json.loads(path.read_text())


def expansion():
    folder = DATA / "raw/breastdcedl_ispy_expand"
    keys = read(folder / "source.json")["cases"]
    sources = (OLD, NEW, folder)
    paths = [(d, k) for d in sources for k in read(d / "source.json")["cases"]]
    if (len(keys) != 16 or len({k for d, k in paths}) != 34 or
            not set(keys).issubset(read(DATA / "manifests/pilot_ids.json"))):
        raise ValueError("Invalid training expansion")
    for phase in ("acq0", "acq1"):
        if len({digest(d / f"{k}_{phase}.nii.gz") for d, k in paths}) != len(paths):
            raise ValueError("Duplicate input")
    return folder, keys


class Unseen:
    def __init__(self, trainer, source=NEW):
        self.trainer = trainer
        self.source = source
        self.processor = trainer.configuration_manager.preprocessor_class(verbose=False)
        self.reader = trainer.plans_manager.image_reader_writer_class()

    def load_case(self, key, folder=None):
        folder = folder or self.source
        files = [str(folder / f"{key}_{p}.nii.gz") for p in ("acq0", "acq1", "mask")]
        first = read_volume(folder / f"{key}_acq0.nii.gz")[0]
        for phase in ("acq1", "mask"):
            same_grid(first, read_volume(folder / f"{key}_{phase}.nii.gz")[0])
        t = self.trainer
        x, _, props = self.processor.run_case(files[:2], None, t.plans_manager,
                                               t.configuration_manager, t.dataset_json)
        ref, _ = self.reader.read_seg(files[2])
        # Match nnU-Net's nonzero crop from images alone. Reject lost labels.
        original_count = np.count_nonzero(ref)
        bbox = tuple(slice(a, b) for a, b in props["bbox_used_for_cropping"])
        ref = ref[(slice(None),) + bbox]
        if np.count_nonzero(ref) != original_count:
            raise ValueError("Nonzero crop would lose foreground")
        if (x.shape[1:] != ref.shape[1:] or not np.isin(ref, [0, 1]).all() or
                not ref.any() or not np.isfinite(x).all() or not np.allclose(props["spacing"], 1)
                or list(t.plans_manager.transpose_forward) != [0, 1, 2]):
            raise ValueError("Unexpected holdout geometry or labels")
        return x, ref

    def verify(self, train):
        # Replay one old training case from the untouched ZIP files to verify orientation.
        t = self.trainer
        x, y, *_ = t.dataset_class(t.preprocessed_dataset_folder, train).load_case(train[0])
        a, b = self.load_case(train[0], OLD)
        # nnU-Net marks outside-of-image background with -1.
        np.testing.assert_array_equal(y[:] == 1, b == 1)
        np.testing.assert_allclose(x[:], a, atol=1e-5)


def paired(rows, base):
    changes = np.array([a["dice"]-b["dice"] for a, b in zip(rows, base, strict=True)])
    boot = np.random.default_rng(42).choice(changes, (10000, len(rows))).mean(1)
    return dict(wins=int((changes > 0).sum()), delta=float(changes.mean()),
                bootstrap95=np.quantile(boot, [.025, .975]).tolist())


def summarize(rows, base):
    return dict(mean=aggregate(rows), median_dice=float(np.median([r["dice"] for r in rows])),
                vs_v2=paired(rows, base), below_05=sum(r["dice"] < .5 for r in rows),
                clipped=sum(r.get("retained", 1) < 1 for r in rows))


def main(check, expanded, confirm, audit):
    source = CONFIRM if confirm else NEW
    tag = "confirm" if confirm else "holdout"
    n = 12 if confirm else 8
    keys = read(source / "source.json")["cases"]
    originals = read(OLD / "source.json")["cases"]
    prior = [(OLD, originals)]
    if expanded:
        extra_folder, extra = expansion()
        prior.append((extra_folder, extra))
    if confirm:
        prior.append((NEW, read(NEW / "source.json")["cases"]))
    if audit:
        prior.append((CONFIRM, read(CONFIRM / "source.json")["cases"]))
        tag = "audit"
        source = DATA / "raw/breastdcedl_ispy_audit"
        keys = read(source / "source.json")["cases"]
    if (len(set(keys)) != n or len(keys) != n or set(keys) & {k for _, ids in prior for k in ids} or
            not set(keys).issubset(read(DATA / "manifests/pilot_ids.json"))):
        raise ValueError("Invalid pilot split")
    for phase in ("acq0", "acq1"):
        hashes = [digest(folder / f"{k}_{phase}.nii.gz")
                  for folder, ids in [(source, keys)] + prior for k in ids]
        if len(set(hashes)) != len(hashes):
            raise ValueError("Duplicate input")
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(TRIAL / key)
    os.environ["nnUNet_compile"] = "false"
    from nnunetv2.run.run_training import get_trainer_from_args
    trainer = get_trainer_from_args("Dataset902_BreastDCE", "3d_fullres", 0,
                                    plans_identifier="nnUNetResEncUNetMPlans",
                                    device=torch.device("cpu" if check else "cuda"))
    if check:
        from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
        trainer.dataset_class = infer_dataset_class(trainer.preprocessed_dataset_folder)
    else:
        trainer.initialize()
    train, val = trainer.do_split()
    dataset = Unseen(trainer, source)
    dataset.verify(train)
    if check:
        for key in keys:
            dataset.load_case(key)
        if expanded:
            for key in extra:
                dataset.load_case(key, extra_folder)
            print("Verified 16 additional training studies")
        print(f"Verified {n} unseen studies and preprocessing parity")
        return
    limit, _ = fit("ispy")
    rows = {}
    shape = np.full(3, 64)
    modes = MODES + ("expand",) if expanded else MODES
    if audit:
        modes = ("v2", "hard", "expand", "longer", "refine")
    hard_maps = {}
    for mode in modes:
        steps = {"v2": 1000, "longer": 2000, "refine": 2000}.get(mode, 1500)
        folder = TRIAL / ("dynamic64" if mode == "v2" else f"v3/{mode}_64_{steps}")
        state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        expected = list(train) + (extra if mode in ("expand", "longer", "refine") else []) + list(val)
        if state["split"] != expected or len(state["losses"]) != steps:
            raise ValueError("Checkpoint mismatch")
        trainer.network.load_state_dict(state["model"])
        del state
        raw, limited = [], []

        def score(i, prob, ref):
            raw.append(measure(prob > .5, ref, np.ones(3)))
            limited.append(restrict(prob, ref, limit, "ispy", np.ones(3)))
            if audit and mode == "hard":
                hard_maps[i] = prob.copy()
            if audit and mode == "refine":
                blend = (hard_maps.pop(i) + prob) / 2
                rows.setdefault("blend", []).append(measure(blend > .5, ref, np.ones(3)))
                rows.setdefault("blend_depth", []).append(restrict(blend, ref, limit, "ispy", np.ones(3)))

        evaluate(trainer, keys, shape, on_case=score, dataset=dataset)
        rows[mode], rows[mode + "_depth"] = raw, limited
        save_json(TRIAL / f"v3/{tag}.json", rows)
        print(mode, aggregate(raw)["dice"], aggregate(limited)["dice"])
        if not confirm and mode in ("control", "hard") and not (folder / "depth.json").exists():
            original = []
            evaluate(trainer, val, shape, on_case=lambda i, p, r: original.append(
                restrict(p, r, limit, "ispy", np.ones(3))))
            save_json(folder / "depth.json", dict(mean=aggregate(original), cases=original))
    results = {k: summarize(v, rows["v2"]) for k, v in rows.items()}
    pairs = [("hard", "control"), ("aug", "hard")]
    if expanded:
        pairs.append(("expand", "aug"))
    if audit:
        pairs = [("refine", "longer"), ("refine", "expand"), ("refine", "hard"), ("longer", "expand")]
        pairs.extend([("blend", "hard"), ("blend", "refine")])
    comparisons = {f"{a}{s}_vs_{b}{s}": paired(rows[a+s], rows[b+s])
                   for a, b in pairs for s in ("", "_depth")}
    save_json(ROOT / f"reports/mri/ispy_{tag}.json", dict(n=len(keys), threshold=.5, scores=results,
              comparisons=comparisons,
              physical_units_verified=False, scope="Same-source pilot. Exclude from final testing."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.check, args.expanded or args.confirm or args.audit, args.confirm or args.audit, args.audit)
