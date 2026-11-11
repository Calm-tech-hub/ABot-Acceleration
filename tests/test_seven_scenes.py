"""CPU checks for unchanged native evaluation and cluster result aggregation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from abot_accel.evaluation.seven_scenes import (
    SCENES, NATIVE_ROOT, PROJECT_ROOT, aggregate, check_data, enable_native_evaluation,
)
enable_native_evaluation()
import numpy as np
from PIL import Image
import torch
from torch import nn
from mv_recon.lingbot_protocol import evaluate_reconstruction


class FakeNetwork(nn.Module):
    """Analytic point maps, to exercise the real evaluator without GPU weights."""
    def __init__(self):
        super().__init__()
        self.register_buffer('dummy', torch.zeros(1))
        self.causal_global_attn = True
        y, x = torch.meshgrid(torch.linspace(62, 417, 280), torch.linspace(0, 639, 504), indexing='ij')
        self.local = torch.stack(((x - 320) / 525 * 2, (y - 240) / 525 * 2,
                                  torch.full_like(x, 2)), dim=-1)[None, None]

    def _ensure_paged_manager(self, **kwargs):
        self._paged_manager = object()

    def _forward_frame_paged(self, frame, *, frame_idx, ref_hidden, camera_state):
        if frame_idx:
            assert camera_state == frame_idx - 1
        else:
            assert camera_state is None and ref_hidden is None
        pose = torch.eye(4)[None, None]
        pose[..., 0, 3] = frame_idx * .01
        points = self.local.clone()
        points[..., 0] += frame_idx * .01
        return dict(points=points, local_points=self.local, camera_poses=pose,
                    ref_hidden=self.dummy, camera_state=frame_idx)


class TestSevenScenes(unittest.TestCase):
    def test_vendor_unmodified(self):
        manifest = json.loads((NATIVE_ROOT / 'source_manifest.json').read_text())
        for name, digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((NATIVE_ROOT / name).read_bytes()).hexdigest(), digest, name)

    def test_sim3_and_threshold_units(self):
        rng = np.random.default_rng(42)
        truth = rng.normal(size=(400, 3)).astype(np.float32)
        predicted = truth * 2.5 + [1, -3, 4]
        result = evaluate_reconstruction(predicted, truth, np.ones(400, bool),
                                          voxel_size=0, eval_threshold=.25,
                                          eval_thresholds=[.05, .25])
        self.assertLess(result['chamfer'], 1e-6)
        self.assertEqual(result['f1_0.25'], 100.)
        self.assertEqual(result['f1_0.05'], 100.)

    def test_aggregate_waits_for_seven(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for i, name in enumerate(SCENES):
                folder = output / 'scenes' / name
                folder.mkdir(parents=True)
                (folder / 'metrics.json').write_text(json.dumps(dict(scene=name, frames=2, chamfer=i, f1=100-i)))
                aggregate(output)
                self.assertEqual((output / 'summary.json').exists(), i == 6)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['macro']['chamfer'], 3.)
            self.assertEqual(summary['total_frames'], 14)

    def test_native_pipeline(self):
        """Invoke the actual CLI and native evaluator with analytic predictions."""
        import mv_recon.eval as native
        import abot_accel.evaluation.native_model as adapter
        spec = importlib.util.spec_from_file_location('evaluate_7scenes_cli', PROJECT_ROOT / 'evaluate_7scenes.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        native_impl = native.main.__wrapped__
        def cpu_native(cfg):
            cfg.device = 'cpu'
            cfg.model.abot_recon.cfg.device = 'cpu'
            return native_impl(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            for name in SCENES:
                seq = root / name / 'seq-01'
                seq.mkdir(parents=True)
                for i in range(2):
                    stem = seq / f'frame-{i:06d}'
                    Image.fromarray(np.full((480,640,3),100,np.uint8)).save(str(stem)+'.color.png')
                    Image.fromarray(np.full((480,640),2000,np.uint16)).save(str(stem)+'.depth.proj.png')
                    pose=np.eye(4); pose[0,3]=i*.01
                    np.savetxt(str(stem)+'.pose.txt',pose)
            self.assertEqual(len(check_data(root)),7)
            missing = root/'heads/seq-01/frame-000000.depth.proj.png'
            content=missing.read_bytes(); missing.unlink()
            with self.assertRaises(ValueError): check_data(root)
            missing.write_bytes(content)
            ckpt=Path(tmp)/'checkpoint'; ckpt.mkdir()
            (ckpt/'abot_recon_ema.safetensors').write_bytes(b'analytic test; no real weights')
            (ckpt/'compression.json').write_text(json.dumps(dict(removed=16,cuts=[[5,6],[8,21]],local_window_frames=12,max_frames=22000)))
            output=Path(tmp)/'out'
            argv=['evaluate_7scenes.py','--root',str(root),'--checkpoint',str(ckpt),'--output',str(output),'--scene-index','0']
            with patch('abot_accel.compression.plan.CompressionPlan.load') as mock_plan, patch.object(sys,'argv',argv), patch.object(adapter,'load_finetuned_model',return_value=FakeNetwork()), patch.object(native.main,'__wrapped__',cpu_native):
                mock_plan.return_value.cuts = ((5,6),(8,21))
                mock_plan.return_value.compensation_weights = ckpt/'abot_recon_ema.safetensors'
                cli.main()
            row=json.loads((output/'scenes/chess/metrics.json').read_text())
            self.assertEqual(row['frames'],2)
            self.assertLess(row['chamfer'],.02)
            self.assertGreater(row['f1_0.05'],99.)
            self.assertFalse((output/'summary.json').exists())
            self.assertTrue((output/'scenes/chess/native/abot_recon/7scenes-hs-paper/runtime_manifest.csv').exists())
            # The original uncompressed model uses the same evaluator and protocol.
            base_output=Path(tmp)/'base_out'
            base_argv=['evaluate_7scenes.py','--root',str(root),'--base-weights',
                       str(ckpt/'abot_recon_ema.safetensors'),'--output',str(base_output),'--scene-index','0']
            with patch.object(sys,'argv',base_argv), patch.object(native.main,'__wrapped__',cpu_native), \
                 patch.object(adapter,'build_released_network',return_value=FakeNetwork()), \
                 patch.object(adapter,'load_model_checkpoint'), patch.object(adapter,'checkpoint_has_prefix',return_value=False):
                cli.main()
            base_row=json.loads((base_output/'scenes/chess/metrics.json').read_text())
            self.assertEqual(row,base_row)



if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
