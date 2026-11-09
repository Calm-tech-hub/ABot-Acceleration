"""Small CPU regressions for frame layout, gradients and released parameters."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from abot_accel.compression.network import CompressedABot
from abot_recon.modeling.streaming.core.flex_attention import make_streaming_mask_mod


class TrainingCompressionTest(unittest.TestCase):
    def test_framewise_boundary_and_gradients(self):
        model = CompressedABot.__new__(CompressedABot)
        torch.nn.Module.__init__(model)
        model.decoder = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(36)])
        model.patch_start_idx = 1
        model.configure_compression([(3, 6)], {6: (2*torch.eye(3), 3*torch.eye(3))})
        model.prepare_for_training()
        self.assertFalse(any(n.startswith(('decoder.3.', 'decoder.4.', 'decoder.5.', 'decoder.6.'))
                             for n, _ in model.named_parameters()))
        x = torch.arange(72.).reshape(2, 12, 3).requires_grad_() # B=2,N=3,T=4
        y = model._decoder_override(6, x, 6, 4)
        reference = x.reshape(6, 4, 3) * torch.tensor([2., 3., 3., 3.])[None, :, None]
        torch.testing.assert_close(y, reference)
        y.square().mean().backward()
        for parameter in model.compensation.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNone(model._decoder_override(7, x, 6, 4))
        self.assertEqual(tuple(model._decoder_override(3, x, 6, 4).shape), (6, 4, 3))

    def test_frame_causality_and_twelve_frame_window(self):
        mask = make_streaming_mask_mod(0, 16, 5, 0, 12, 0)
        q = torch.arange(80)[:, None]
        k = torch.arange(80)[None, :]
        actual = mask(torch.tensor(0), torch.tensor(0), q, k)
        expected = (k//5 <= q//5) & (k//5 >= q//5-11)
        self.assertTrue(torch.equal(actual, expected))
        # Same-frame spatial attention is bidirectional; future FRAMES forbidden.
        self.assertTrue(actual[0, 4])
        self.assertFalse(actual[0, 5])
        self.assertFalse(actual[60, 0])


if __name__ == '__main__':
    unittest.main()
