"""Regression checks using synthetic inputs only."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo import example_data
from physiobridge.data import prepare, raw_observed
from physiobridge.duration import complete_lengths, duration, estimate
from physiobridge.losses import overlap_loss, sdm_targets
from physiobridge.model import PhysioBridgeNet, fill_missing, load_student
from physiobridge.predict import predict, record
from physiobridge.train import balanced_order, fit, save_student


def setUpModule():
    torch.set_num_threads(2)


class DataTests(unittest.TestCase):
    def test_ignore_gaps_and_fill_edges(self):
        x = torch.full((2, 1, 64), float("nan"))
        x[0, 0, 1] = -1.0
        x[0, 0, 3] = 1.0
        clean, mask = fill_missing(x)
        self.assertEqual(mask.sum().item(), 2)
        self.assertEqual(clean[0, 0, :5].tolist(), [-1.0, -1.0, 0.0, 1.0, 1.0])
        self.assertTrue((clean[1] == 0.0).all())

    def test_raw_mask_removes_short_islands(self):
        raw = np.r_[np.full(40, 140), 0, np.full(12, 140), 0, np.full(40, 180), 0, np.full(40, 140)]
        ok = raw_observed(raw)
        self.assertTrue(ok[:40].all() and ok[-40:].all())
        self.assertFalse(ok[40:-40].any())

    def test_no_cross_record_or_cross_split_pairs(self):
        for field, value in [
            ("u_record", [0, 0]),
            ("u_record", [1, 2]),
            ("u_pairs", [[1, 0]]),
            ("u_start", [0, 4800]),
            ("u_source", [0, 1]),
        ]:
            with self.subTest(field=field, value=value):
                data = example_data()
                data[field] = np.asarray(value)
                with self.assertRaises(ValueError):
                    prepare(data)

    def test_reject_misaligned_observations(self):
        data = example_data()
        data["u_bpm"][1, 50] += 1
        with self.assertRaisesRegex(ValueError, "Misaligned FHR"):
            prepare(data)
        data["u_mask"] = np.ones_like(data["u_bpm"], dtype=bool)
        data["u_mask"][1, 50] = False
        self.assertEqual(prepare(data).pairs.tolist(), [[0, 1, 1200]])

    def test_source_rotation(self):
        sources = [0, 0, 1, 1, 2, 2, 3, 3]
        ids = balanced_order(sources, 2, 4, seed=5)
        self.assertEqual(len(ids.unique()), 8)
        for row in ids:
            self.assertEqual({sources[i] for i in row}, {0, 1, 2, 3})

    def test_sdm_excludes_margins_of_missing_spans(self):
        labels = np.r_[np.ones(100), -1, np.full(100, 2)]
        sdm, keep = sdm_targets(labels, labels >= 0)
        self.assertTrue(keep[0, :36].all() and keep[0, -36:].all())
        self.assertFalse(keep[0, 36:-36].any())
        self.assertEqual(sdm[:, 0].tolist(), [1.0, -1.0])
        self.assertEqual(sdm[:, -1].tolist(), [-1.0, 1.0])


class LossTests(unittest.TestCase):
    def test_censor_incomplete_events_and_count_overlaps_once(self):
        y = np.zeros(400, dtype=int)
        y[:20], y[70:160], y[200:280], y[300:350] = 2, 1, 2, 1
        m = np.ones_like(y, dtype=bool)
        m[320] = False
        self.assertEqual(
            complete_lengths([(0, y[:300], m[:300]), (50, y[50:], m[50:])]), ([90], [80])
        )
        self.assertEqual(estimate([])["width"], 20)
        self.assertEqual(estimate([69] * 30)["width"], 23)
        self.assertEqual(estimate([300] * 30)["width"], 40)

    def test_duration_penalty_and_gradients(self):
        observed = torch.ones(1, 1, 200, dtype=torch.bool)
        logits = torch.zeros(1, 3, 200)
        logits[:, 1, 90:95] = 8.0
        logits.requires_grad_()
        loss = duration(logits, observed, (20, 25))
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)
        observed[:, :, 90:95] = False
        self.assertEqual(duration(logits, observed, (20, 25)).item(), 0.0)

    def test_overlap_is_aligned_in_record_time(self):
        t = torch.arange(100, dtype=torch.float32)
        base = torch.stack([t[:80], t[20:]])[:, None]
        sdm = base.repeat(1, 2, 1)
        mask = torch.ones_like(base, dtype=torch.bool)
        self.assertEqual(overlap_loss(base, sdm, mask, torch.tensor([20])).item(), 0.0)
        self.assertGreater(overlap_loss(base, sdm, mask, torch.tensor([10])).item(), 0.0)


class ModelTests(unittest.TestCase):
    def test_full_model_and_missing_window(self):
        net = PhysioBridgeNet().eval()
        self.assertEqual(net.parameter_counts()["total"], 104861)
        x = torch.full((1, 4800), float("nan"))
        out = predict(net, x)
        self.assertTrue((out["event_labels"] == -1).all())
        self.assertTrue(torch.isfinite(out["baseline_bpm"]).all())
        torch.testing.assert_close(out["event_probabilities"].sum(1), torch.ones_like(x))

    def test_probability_averaging(self):
        p = np.zeros((2, 3, 4800))
        p[0, 1] = 1.0
        p[1, 2] = 0.8
        p[1, 0] = 0.2
        mask = np.ones(6000, dtype=bool)
        mask[20] = False
        out = record(p, [0, 1200], 6000, mask)
        self.assertEqual(out["record_raw"][[20, 40, 1250, 5900]].tolist(), [-1, 1, 1, 2])
        np.testing.assert_allclose(out["record_probabilities"][:, 1250], [0.1, 0.5, 0.4])
        self.assertEqual(out["overlap_count"][1250], 2)

    def test_train_and_restore_student(self):
        data = prepare(example_data())
        self.assertEqual(data.pairs.tolist(), [[0, 1, 1200]])
        self.assertEqual(set(data.unlabeled), {"x", "m", "concept"})
        net = fit(data, warm_steps=1, semi_steps=1, batch_size=2, pair_batch=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "student.pt"
            save_student(net, path, widths=data.widths)
            restored = load_student(path)
            x = torch.full((1, 4800), 140.0)
            torch.testing.assert_close(predict(net, x), predict(restored, x), rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                save_student(net, path)


if __name__ == "__main__":
    unittest.main()
