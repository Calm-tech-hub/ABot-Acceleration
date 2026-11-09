"""A compression plan describes model changes only, never runtime optimizations."""
from dataclasses import dataclass
import json
from pathlib import Path
from abot_accel import PROJECT_ROOT


@dataclass(frozen=True)
class CompressionPlan:
    removed: int
    cuts: tuple[tuple[int, int], ...]
    base_weights: Path
    compensation_weights: Path
    variant: str

    @classmethod
    def load(cls, removed: int, weights_dir: Path | None = None):
        config = json.loads((PROJECT_ROOT / 'configs' / f'pruned_{removed:02d}.json').read_text())
        root = Path(weights_dir) if weights_dir is not None else PROJECT_ROOT / 'weights'
        cuts = tuple(tuple(interval) for interval in config['cuts'])
        indices = [i for a, b in cuts for i in range(a, b + 1)]
        if len(indices) != removed or len(set(indices)) != removed:
            raise ValueError('Compression plan has overlapping intervals or an incorrect budget')
        return cls(removed, cuts, root / config['base_weights'],
                   root / config['compensation_weights'], config['variant'])

    def matrices(self):
        from safetensors.torch import load_file
        tensors = load_file(str(self.compensation_weights), device='cpu')
        return {b: [tensors[f'{a:02d}_{b:02d}.special'], tensors[f'{a:02d}_{b:02d}.patch']]
                for a, b in self.cuts}
