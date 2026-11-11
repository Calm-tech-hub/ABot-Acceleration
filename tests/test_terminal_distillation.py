"""CPU checks for KD gradients, token balancing, and layout correctness."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from abot_accel.training.distillation import feature_loss

class TerminalKDTest(unittest.TestCase):
    def test_balanced_tokens_and_teacher_detached(self):
        t = torch.ones(2, 105, 8, requires_grad=True)
        s = t.detach().clone(); s[:, :5] += 2; s.requires_grad_()
        loss = feature_loss(s, t, 5)
        self.assertAlmostEqual(loss.item(), 2.)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertGreater(s.grad[:, :5].abs().sum(), 0)
        self.assertEqual(s.grad[:, 5:].abs().sum(), 0)
        self.assertEqual(feature_loss(t, t, 5).item(), 0)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError): feature_loss(torch.ones(1,6,2), torch.ones(1,7,2), 5)

if __name__ == '__main__': unittest.main()
