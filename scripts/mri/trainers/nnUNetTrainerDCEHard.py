"""ResEnc Dice + TopK with online background mining in the same training case."""
import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerTopkLoss import (
    nnUNetTrainerDiceTopK10Loss,
)

from scripts.mri.background_sampling import backgrounds, hardest


def mine_background(trainer, batch, dataset, rng):
    """Replace one strictly negative patch without changing any target or patient."""
    data = batch["data"]
    targets = batch["target"]
    if not isinstance(targets, (list, tuple)):
        targets = [targets]
    eligible = torch.stack([t.flatten(1).eq(0).all(1) for t in targets]).all(0)
    indices = eligible.nonzero().flatten()
    if not len(indices):
        return batch
    index = indices[0].item()
    key = batch["keys"][index]
    image, mask, *_ = dataset.load_case(key)
    shape = np.array(data.shape[2:])
    current = (data[index].detach().cpu().numpy(), targets[0][index].cpu().numpy())
    pool = backgrounds((image, mask, None), shape, rng, current)
    if len(pool) == 1:
        return batch
    chosen = hardest(trainer, pool)
    if chosen is current:
        return batch
    result = data.clone()
    result[index].copy_(torch.from_numpy(chosen[0]))
    return {**batch, "data": result}


class nnUNetTrainerDCEHard(nnUNetTrainerDiceTopK10Loss):
    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if not hasattr(self, "mining_dataset"):
            self.mining_dataset, _ = self.get_tr_and_val_datasets()
        # Epoch-local sampling permits checkpoint resume without a persistent patch cache.
        self.mining_rng = np.random.default_rng(20261023 + self.current_epoch)
        self.mining_step = 0

    def train_step(self, batch):
        if self.mining_step % 5:
            batch = mine_background(self, batch, self.mining_dataset, self.mining_rng)
        self.mining_step += 1
        return super().train_step(batch)
