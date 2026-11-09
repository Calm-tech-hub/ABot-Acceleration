"""CPU artifact checks: frozen plans, exported matrices, independent modules."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from abot_accel.compression.plan import CompressionPlan


class WeightLayoutTest(unittest.TestCase):
    def test_all_plans_and_exported_matrices(self):
        import torch
        manifest = json.loads((ROOT / 'weights/manifest.json').read_text())
        for budget in (4, 8, 12, 16, 18):
            with self.subTest(removed=budget):
                plan = CompressionPlan.load(budget)
                self.assertEqual(list(map(list, plan.cuts)), manifest['budgets'][str(budget)]['cuts'])
                self.assertTrue(plan.base_weights.is_file())
                loaded = plan.matrices()
                removed = {i for a, b in plan.cuts for i in range(a, b + 1)}
                self.assertFalse(removed & {0, 1, 34, 35})
                for a, b in plan.cuts:
                    original = torch.load(ROOT / f'weights/intervals/{a:02d}_{b:02d}.pt',
                                          map_location='cpu', weights_only=True)['typed']
                    for exported, reference in zip(loaded[b], original):
                        self.assertEqual(exported.shape, (1024, 1024))
                        self.assertEqual(exported.dtype, torch.float32)
                        self.assertTrue(torch.isfinite(exported).all())
                        self.assertTrue(torch.equal(exported, reference))
        self.assertFalse(any(n.startswith('abot_accel.engineering') for n in sys.modules))


if __name__ == '__main__':
    unittest.main()
