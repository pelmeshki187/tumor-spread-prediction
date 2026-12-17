"""Check the training host without opening any patient data."""
import argparse
from importlib.metadata import version
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from project_data import DATA, ROOT, save_json

GIB = 1024**3


def inventory(root):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryFile(dir=root) as f:
        f.write(b"probe")
        f.flush()
    info = {"system": platform.platform(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count(), "free_gib": round(shutil.disk_usage(root).free/GIB, 2)}
    if sys.platform == "linux":
        info["os"] = platform.freedesktop_os_release().get("PRETTY_NAME")
        info["ram_gib"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB, 2)
        info["available_cpus"] = len(os.sched_getaffinity(0))
    if shutil.which("git"):
        info["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         capture_output=True).stdout.strip() or None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        info["gpu_index_name_driver_total_free_mib"] = result.stdout.splitlines()
    return info


def gpu_trial(report):
    import torch

    report.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the driver, GPU visibility and PyTorch build.")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    report.update(gpu=props.name, gpu_free_gib=round(free/GIB, 2), gpu_total_gib=round(total/GIB, 2))
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Conv3d(2, 8, 3, padding=1), torch.nn.ReLU(),
                                torch.nn.Conv3d(8, 1, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    x = torch.randn(2, 2, 64, 64, 64, device=device)
    target = (x[:, :1] > 0).float()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    initial = model[0].weight.detach().clone()
    torch.cuda.reset_peak_memory_stats(device)
    losses = []
    for step in range(6):
        if step == 1:
            torch.cuda.synchronize()
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    report.update(step_ms=round((time.perf_counter()-start)*1000/(len(losses)-1), 2), precision=str(dtype),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 1))
    if not torch.isfinite(torch.stack(losses)).all() or torch.equal(initial, model[0].weight):
        raise RuntimeError("Non-finite loss or unchanged parameters")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite parameters")
    report.update(losses=[float(v) for v in losses], nnunetv2=version("nnunetv2"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    report = inventory(DATA)
    mode = "inventory" if args.inventory_only else "cuda"
    try:
        if not args.inventory_only:
            gpu_trial(report)
        report["status"] = "inventory_only" if args.inventory_only else "cuda_trial_passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
    path = DATA / "runs" / f"server_{mode}.json"
    save_json(path, report)
    print(json.dumps(report, indent=2))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
