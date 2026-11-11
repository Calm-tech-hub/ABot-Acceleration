"""Connect compressed checkpoints to the unchanged ABot 7Scenes evaluator."""
import csv
import fcntl
import json
from pathlib import Path
import sys

from abot_accel import PROJECT_ROOT

SCENES = ('chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs')
NATIVE_ROOT = PROJECT_ROOT / 'third_party' / 'abot_eval'


def enable_native_evaluation():
    sys.path.insert(0, str(NATIVE_ROOT))


def check_data(root):
    """Check exact frame IDs before requesting GPUs; no model is imported."""
    records = []
    for name in SCENES:
        folder = Path(root) / name / 'seq-01'
        images = sorted(folder.glob('*.color.png'))
        if not images:
            raise FileNotFoundError(f'No RGB frames: {folder}')
        expected = [f'frame-{i:06d}' for i in range(len(images))]
        for suffix in ('color.png', 'depth.proj.png', 'pose.txt'):
            actual = sorted(p.name.removesuffix('.' + suffix) for p in folder.glob('*.' + suffix))
            if actual != expected:
                raise ValueError(f'{folder}: missing/noncontinuous {suffix}; '
                                 'run prepare_7scenes.py for missing projected depths')
        records.append(dict(scene=name, frames=len(images)))
    return records


def aggregate(output):
    """Publish the macro average only when all seven independent jobs succeed."""
    output = Path(output)
    with (output / '.aggregate.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = [output / 'scenes' / s / 'metrics.json' for s in SCENES]
        count = sum(p.exists() for p in files)
        if count != len(SCENES):
            print(f'Completed scenes: {count}/7', flush=True)
            return
        rows = [json.loads(p.read_text()) for p in files]
        if [r['scene'] for r in rows] != list(SCENES):
            raise ValueError('Unexpected scene results')
        with (output / 'per_scene.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        keys = [k for k in rows[0] if k in ('accuracy', 'completeness', 'chamfer', 'f1')
                or k.startswith('f1_')]
        summary = dict(dataset='7scenes-seq01', scenes=7,
                       total_frames=sum(r['frames'] for r in rows),
                       units='distance: metres; precision/recall/F1: percent',
                       macro={k: sum(r[k] for r in rows) / 7 for k in keys})
        tmp = output / 'summary.json.tmp'
        tmp.write_text(json.dumps(summary, indent=2) + '\n')
        tmp.replace(output / 'summary.json')
        print(json.dumps(summary, indent=2), flush=True)
