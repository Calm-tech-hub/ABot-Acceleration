"""Check finite full-head outputs and history reset on a short GPU sequence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def tensors(value, prefix=''):
    import torch
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for name in sorted(value):
            yield from tensors(value[name], prefix + '/' + name)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensors(item, prefix + '/' + str(index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--removed', type=int, choices=(4, 8, 12, 16, 18), default=16)
    parser.add_argument('--backend', choices=('native', 'optimized'), default='native')
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 25:
        parser.error('Use at least 25 frames to cross the 12-frame KV ring twice')
    def key(path):
        return [int(v) if v.isdigit() else v for v in re.split(r'(\d+)', path.name)]
    paths = sorted((p for p in args.frames.iterdir() if p.is_file()
                    and p.suffix.lower() in ('.png', '.jpg', '.jpeg')), key=key)[:args.limit]
    if len(paths) != args.limit:
        parser.error('Not enough input frames')
    import torch
    from abot_accel.model import load_model
    from abot_accel.inference import load_images, iter_predictions
    model, plan, _ = load_model(args.removed, args.backend)
    images = load_images(paths)
    runs = []
    for repeat in range(2):
        digests = {}
        for _, prediction in iter_predictions(model, images, label=f'Reset check {repeat + 1}/2'):
            for name, value in tensors(prediction):
                value = value.detach().cpu()
                if not torch.isfinite(value).all():
                    raise RuntimeError(f'Nonfinite tensor: {name}')
                # A one-element dimension may have a non-unit stride even after
                # contiguous(); copy into a flat tensor before reinterpreting bytes.
                flat = torch.empty(value.numel(), dtype=value.dtype)
                flat.copy_(value.reshape(-1))
                digests.setdefault(name, hashlib.sha256()).update(flat.view(torch.uint8).numpy().tobytes())
        runs.append({name: digest.hexdigest() for name, digest in digests.items()})
    if runs[0] != runs[1]:
        raise RuntimeError('Replaying after history reset changed predictions')
    report = {'backend': args.backend, 'variant': plan.variant, 'frames': list(map(str, paths)),
              'finite': True, 'reset_exact': True, 'hashes': runs[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS', args.output)


if __name__ == '__main__':
    main()
