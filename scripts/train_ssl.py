"""Train V2 using automatic ROIs, with local-only logs and epoch recovery."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from encoder3d import Crops, ResNet18, augment, nt_xent
from mri_io import digest
from project_data import save_json


def persist(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(net, batches, device):
    net.eval()
    features = torch.cat([net.encoder(x.to(device)).cpu() for x in batches])
    centered = features - features.mean(0)
    spectrum = torch.linalg.svdvals(centered).square()
    p = spectrum / spectrum.sum().clamp_min(1e-12)
    return {"val_std": features.std(0).mean().item(),
            "effective_rank": torch.exp(-torch.special.xlogy(p, p).sum()).item() if p.sum() else 0.}


def concentration(features):
    """Sum of squared variance fractions using the smaller patient Gram matrix."""
    a, b = features.float().chunk(2)
    centers = (a+b)/2
    centered = centers-centers.mean(0)
    gram = centered @ centered.T
    return gram.square().sum() / gram.trace().square().clamp_min(1e-12)


def run(rois, out, *, epochs=100, batch=4, width=32, seed=42, workers=0, diversity=0.,
        device="cuda", resume=False, mlflow_log=False, stop_after=None):
    if epochs < 1 or batch < 2 or width < 8 or width % 8 or not 0 <= diversity <= 10:
        raise ValueError("Invalid training configuration")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu only for smoke tests")
    train, val = Crops(rois, "train"), Crops(rois, "val")
    if len(train) < batch or len(val) < 2:
        raise ValueError("Need one full training batch and two validation patients")
    torch.manual_seed(seed)
    train_loader = DataLoader(train, batch, shuffle=True, drop_last=True, num_workers=workers)
    val_loader = DataLoader(val, batch, num_workers=workers)
    config = {"epochs": epochs, "batch": batch, "width": width, "seed": seed, "diversity": diversity,
              "torch": str(torch.__version__), "device": device, "workers": workers,
              "rois": digest(rois / "rois.json"), "split": train.split, "spec": train.spec,
              "code": digest(Path(__file__)), "encoder": digest(Path(__file__).with_name("encoder3d.py"))}
    net = ResNet18(width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    fp16 = device == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    out.mkdir(parents=True, exist_ok=resume)
    checkpoint = out / "last.pt"
    history, run_id = [], None
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint, input data or configuration mismatch")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, run_id = state["history"], state["run_id"]
        del state
    save_json(out / "config.json", config)
    tracker = nullcontext()
    if mlflow_log:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + (out.resolve() / "mlflow.db").as_posix())
        if not mlflow.get_experiment_by_name("V2"):
            mlflow.create_experiment("V2", artifact_location=(out.resolve() / "artifacts").as_uri())
        mlflow.set_experiment("V2")
        tracker = mlflow.start_run(run_id=run_id)
    with tracker as active:
        if active:
            run_id = active.info.run_id
            mlflow.log_params({k: v for k, v in config.items() if k != "spec"})
        for epoch in range(len(history)+1, epochs+1):
            start = time.perf_counter()
            net.train()
            losses = []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for batch_x in train_loader:
                x = batch_x.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.float16 if fp16 else torch.bfloat16,
                                    enabled=device == "cuda"):
                    features = net.encoder(torch.cat([augment(x), augment(x)]))
                    pair = net.project(features)
                loss = nt_xent(*pair.chunk(2))
                if diversity:
                    loss = loss + diversity * concentration(features)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite NT-Xent")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                losses.append(loss.item())
            metrics = {"loss": sum(losses)/len(losses), "lr": schedule.get_last_lr()[0],
                       **validate(net, val_loader, device), "seconds": time.perf_counter()-start}
            if device == "cuda":
                metrics["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
            schedule.step()
            history.append(metrics)
            persist(checkpoint, {"model": net.state_dict(), "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
                    "config": config, "epoch": epoch, "history": history, "run_id": run_id,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None})
            save_json(out / "metrics.json", history)
            if active:
                mlflow.log_metrics(metrics, step=epoch)
            print(epoch, json.dumps(metrics), flush=True)
            if stop_after == epoch:
                break
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rois", type=Path)
    parser.add_argument("out", type=Path)
    for name, value in (("epochs", 100), ("batch", 4), ("width", 32), ("seed", 42), ("workers", 0)):
        parser.add_argument("--"+name, type=int, default=value)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diversity", type=float, default=0., help="Experimental concentration penalty")
    parser.add_argument("--stop-after", type=int, help="Stop cleanly after this epoch for a resume test")
    parser.add_argument("--mlflow-log", action="store_true")
    run(**vars(parser.parse_args()))
