import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from local_mri_v3 import reserve
from check_ispy_holdout import paired
from ispy_scratch import corner_background, partition, schedule
from pilot_depth import anterior_first, depth, restrict
from pilot_sampling import TverskyCE, augment, backgrounds, hardest, select
from sample_ispy import selection
from project_data import save_json


class TinyNet(torch.nn.Module):
    def forward(self, x):
        return [x]


class PilotTests(unittest.TestCase):
    def test_mining_preserves_patient_and_all_supervision_scales(self):
        from trainers.nnUNetTrainerDCEHard import mine_background
        trainer = SimpleNamespace(network=TinyNet(), device=torch.device("cpu"))
        data = torch.zeros(2, 2, 4, 4, 4)
        data[0, 1] = .25
        target = torch.zeros(2, 1, 4, 4, 4)
        target[1] = 1
        batch = {"data": data, "target": [target, target[:, :, ::2, ::2, ::2].clone()],
                 "keys": ["negative", "positive"]}
        image = np.zeros((2, 8, 8, 8), dtype=np.float32)
        image[1] = 4
        def load_case(key):
            self.assertEqual(key, "negative")
            return image, np.zeros_like(image[:1])
        dataset = SimpleNamespace(load_case=load_case)
        rng = np.random.default_rng(42)
        selected = mine_background(trainer, batch, dataset, rng)
        self.assertTrue((selected["data"][0, 1] == 4).all())
        self.assertTrue((data[0, 1] == .25).all())
        self.assertTrue(torch.equal(selected["data"][1], data[1]))
        self.assertIs(selected["target"], batch["target"])
        batch["target"][1][0] = -1
        self.assertIs(mine_background(trainer, batch, dataset, rng), batch)

    @patch("ispy_scratch.SHAPE", np.array([4, 4, 4]))
    def test_corner_background(self):
        x = np.arange(2*8**3).reshape(2, 8, 8, 8)
        mask = np.ones_like(x[:1], dtype=bool)
        blocked = (x, mask, None)
        available = (x, mask.copy(), None)
        available[1][:, 4:, 4:, 4:] = False
        case, (image, target) = corner_background([blocked, available], 0)
        self.assertIs(case, available)
        self.assertFalse(target.any())
        np.testing.assert_array_equal(image, x[:, 4:, 4:, 4:])
        with self.assertRaises(ValueError):
            corner_background([blocked], 0)

    def test_scratch_partition(self):
        groups = {}
        start = 0
        for name, count in (("sample", 10), ("expand", 16), ("holdout", 8),
                            ("confirm", 12), ("audit", 12), ("scratch", 102)):
            groups[name] = list(range(start, start+count))
            start += count
        split = partition(groups)
        self.assertEqual(list(map(len, split.values())), [112, 16, 20, 12])
        self.assertEqual(len(set().union(*split.values())), 160)
        self.assertEqual(split["audit"], groups["audit"])
        self.assertTrue(set(split["test"] + split["validation"]) <= set(groups["scratch"]))
        groups["scratch"][0] = groups["audit"][0]
        with self.assertRaises(ValueError):
            partition(groups)

    def test_scratch_schedule(self):
        rows = [{"dice": .5}] + [{"dice": .502}] * 6
        self.assertLess(schedule(4000, rows[:4])[0], schedule(4000, rows[:3])[0])
        self.assertFalse(schedule(6000, rows[:6])[1])
        self.assertTrue(schedule(7000, rows)[1])
        self.assertFalse(schedule(7000, rows[:6] + [{"dice": .503}])[1])

    def test_refine_schedule(self):
        pilot = SimpleNamespace(args=SimpleNamespace(mode="refine", steps=2000), lr=.01)
        group = {"lr": .01}
        trainer = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[group]))
        for step in (1500, 1750, 1995):
            select(pilot, trainer, None, (), None, step)
            self.assertAlmostEqual(group["lr"], .01*((2000-step)/500)**.9)

    def test_pilot_partitions(self):
        with tempfile.TemporaryDirectory() as folder, patch("sample_ispy.DATA", Path(folder)):
            for name, n, before in (("sample", 10, 0), ("holdout", 8, 10),
                                    ("expand", 16, 18), ("confirm", 12, 34), ("audit", 12, 46)):
                dest, actual, excluded = selection(name)
                self.assertEqual(actual, n)
                self.assertEqual(len(excluded), before)
                save_json(dest / "source.json", {"cases": list(range(before, before+n))})
            save_json(selection("expand")[0] / "source.json", {"cases": list(range(16))})
            with self.assertRaises(ValueError):
                selection("confirm")

    def test_paired_resampling(self):
        baseline = [{"dice": .25}, {"dice": .50}]
        improved = [{"dice": .50}, {"dice": .75}]
        self.assertEqual(paired(improved, baseline),
                         dict(wins=2, delta=.25, bootstrap95=[.25, .25]))
        with self.assertRaises(ValueError):
            paired(improved, baseline[:1])

    def test_select_known_background(self):
        net = TinyNet()
        trainer = SimpleNamespace(network=net, device=torch.device("cpu"))
        image = np.zeros((2, 8, 8, 8), dtype=np.float32)
        mask = np.zeros_like(image[:1])
        strong = image.copy()
        strong[1] = 4
        pool = [(image, mask), (strong, mask)]
        self.assertIs(hardest(trainer, pool), pool[1])
        self.assertTrue(net.training)
        with self.assertRaises(ValueError):
            hardest(trainer, [(image, mask + 1)])

    def test_sampling_no_false_negatives(self):
        rng = np.random.default_rng(42)
        image = rng.normal(size=(2, 32, 32, 32))
        mask = np.zeros_like(image[:1])
        mask[:, :16] = 1
        first = (image[:, -8:, :8, :8], mask[:, -8:, :8, :8])
        pool = backgrounds((image, mask, None), np.full(3, 8), rng, first)
        self.assertEqual(len(pool), 4)
        self.assertFalse(any(y.any() for x, y in pool))

    def test_paired_augmentation(self):
        y = torch.zeros(2, 1, 16, 16, 16)
        y[0, :, 3:9, 6:10, 4:8] = 1
        x, target = augment(y.repeat(1, 2, 1, 1, 1), y, np.random.default_rng(1))
        self.assertTrue(target[0].any())
        self.assertFalse(target[1].any())
        self.assertTrue((x[0, :, target[0, 0].bool()].mean(1) > .5).all())

    def test_depth_keeps_reference_untouched(self):
        for cohort in ("ispy", "mama"):
            ref = np.zeros((10, 10, 10), dtype=bool)
            view = anterior_first(ref, cohort)
            view[2, 3, 4] = True
            self.assertEqual(depth(view), .3)
            prob = ref.astype(float)
            anterior_first(prob, cohort)[9, 3, 4] = 1
            self.assertEqual(restrict(prob, ref, .5, cohort, np.ones(3))["dice"], 1.)
            self.assertEqual(restrict(prob, ref, .1, cohort, np.ones(3))["retained"], 0.)
            self.assertEqual(prob.sum(), 2)
            self.assertEqual(ref.sum(), 1)

    def test_budget(self):
        with tempfile.TemporaryDirectory() as folder, patch("local_mri_v3.DATA", Path(folder)):
            with patch("local_mri_v3.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaises(OSError):
                    reserve()

    def test_loss(self):
        logits = torch.zeros(2, 2, 8, 8, 8, requires_grad=True)
        target = torch.zeros(2, 1, 8, 8, 8)
        target[0] = 1
        loss = TverskyCE()(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad[0, 1].mean(), 0)
        self.assertGreater(logits.grad[1, 1].mean(), 0)
