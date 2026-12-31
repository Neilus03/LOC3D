import unittest
from types import SimpleNamespace

import numpy as np
import torch
from loc3d.pretraining.mask_objective import mask_loss, pure_targets


class MaskObjectiveTests(unittest.TestCase):
    def test_mixed_and_uncovered_voxels_are_ignored(self):
        frame = SimpleNamespace(
            physical_frame_id="view",
            proposal_offsets=np.array([0, 3, 6]),
            proposal_point_indices=np.array([0, 1, 2, 3, 4, 5]),
        )
        scene = SimpleNamespace(scene_id="synthetic", frames=lambda source, split: [frame])
        group = SimpleNamespace(frame_id="view", selected_proposal_indices=[0, 1])
        target, valid, identity = pure_targets(scene, [group], torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]))
        self.assertEqual(target.tolist(), [[True, False, False, False], [False, False, True, False]])
        self.assertEqual(valid.tolist(), [[True, False, True, False], [True, False, True, False]])
        self.assertEqual(identity, [("view", 0), ("view", 1)])

    def test_unknown_logits_and_labels_never_change_loss_or_gradients(self):
        x = torch.zeros(1, 4, requires_grad=True)
        obj = torch.zeros(1, 2, requires_grad=True)
        target = torch.tensor([[True, False, True, False]])
        valid = torch.tensor([[True, True, False, False]])
        loss, _ = mask_loss(x, obj, target, valid)
        loss.backward()
        self.assertGreater(float(x.grad[:, :2].abs().sum()), 0)
        self.assertEqual(float(x.grad[:, 2:].abs().sum()), 0)
        alternative = x.detach().clone()
        alternative[:, 2:] = torch.tensor([100.0, -100.0])
        target[:, 2:] = ~target[:, 2:]
        changed, _ = mask_loss(alternative, obj.detach(), target, valid)
        torch.testing.assert_close(loss, changed)

    def test_overlapping_masks_and_permuted_queries(self):
        target = torch.tensor([[True, True, False, False], [False, True, True, False]])
        x = ((target.flip(0).float() * 2 - 1) * 20).requires_grad_()
        loss, _ = mask_loss(
            x, torch.tensor([[20.0, -20.0], [20.0, -20.0]]), target, torch.ones_like(target)
        )
        self.assertLess(float(loss), 1e-5)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_target_overflow_fails(self):
        with self.assertRaises(ValueError):
            target = torch.tensor([[True, False], [False, True]])
            mask_loss(torch.zeros(1, 2), torch.zeros(1, 2), target, torch.ones_like(target))

    def test_unmatched_queries_receive_no_object_loss(self):
        target = torch.tensor([[True, False]])
        x = torch.tensor([[20.0, -20.0], [0.0, 0.0]])
        good, _ = mask_loss(
            x, torch.tensor([[20.0, -20.0], [-20.0, 20.0]]), target, torch.ones_like(target)
        )
        bad, _ = mask_loss(
            x, torch.tensor([[20.0, -20.0], [20.0, -20.0]]), target, torch.ones_like(target)
        )
        self.assertGreater(float(bad), float(good) + 1)


if __name__ == "__main__":
    unittest.main()
