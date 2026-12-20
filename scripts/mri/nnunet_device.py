"""Run the pinned nnU-Net entry points within the shared A5000 memory budget."""
import random
import sys

import numpy as np
import torch


def main():
    command = sys.argv.pop(1)
    if command == "train":
        from nnunetv2.run.run_training import run_training_entry as entry
    elif command == "predict":
        from nnunetv2.inference.predict_from_raw_data import predict_entry_point as entry
    else:
        raise ValueError(command)
    free, total = torch.cuda.mem_get_info()
    if free < 6 * 2**30:
        raise RuntimeError("Shared GPU has less than 6 GiB free")
    torch.cuda.set_per_process_memory_fraction(4.5 * 2**30 / total)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    print(f"GPU free {free / 2**30:.2f} GiB, allocator limit 4.5 GiB", flush=True)
    try:
        return entry()
    finally:
        print(f"GPU peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
