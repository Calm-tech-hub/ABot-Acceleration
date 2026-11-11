#!/usr/bin/env python3
"""Run native ABot depth registration on only the downloaded seq-01 subset."""
import argparse
import os
from pathlib import Path
import runpy
import sys
import tempfile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from abot_accel.evaluation.seven_scenes import SCENES, NATIVE_ROOT, check_data


def valid_projection(path):
    """Reject interrupted PNG writes before reusing existing registrations."""
    try:
        with Image.open(path) as image:
            if image.format != 'PNG' or image.size != (640, 480):
                return False
            image.verify()
        with Image.open(path) as image:
            image.load()
            return image.mode in ('I', 'I;16', 'I;16L', 'I;16B')
    except (OSError, ValueError, SyntaxError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--resume', action='store_true',
                        help='Reuse readable projected depths; process only missing/corrupt frames')
    args = parser.parse_args()
    root = args.root.resolve()
    for scene in SCENES:
        sequence = root / scene / 'seq-01'
        rgb = sorted(p.name.removesuffix('.color.png') for p in sequence.glob('*.color.png'))
        depth = sorted(p.name.removesuffix('.depth.png') for p in sequence.glob('*.depth.png'))
        if not rgb or rgb != depth:
            raise ValueError(f'{sequence}: raw RGB/depth frame IDs do not match')
    # Native preparation reads TrainSplit.txt and TestSplit.txt. Supply a private
    # temporary traversal list; never rewrite the dataset's official split files.
    previous = Path.cwd()
    remaining = 0
    with tempfile.TemporaryDirectory(prefix='abot-7scenes-') as temporary:
        stage = Path(temporary)
        for scene in SCENES:
            folder = stage / 'data/7scenes' / scene
            folder.mkdir(parents=True)
            sequence = root / scene / 'seq-01'
            if args.resume:
                # Native preparation enumerates raw depths in this staging folder.
                # Expose only unfinished frames, with output symlinks into real data.
                staged_sequence = folder / 'seq-01'
                staged_sequence.mkdir()
                depths = sorted(sequence.glob('*.depth.png'))
                pending = 0
                for depth in depths:
                    projected = depth.with_name(depth.name.replace('.depth.png', '.depth.proj.png'))
                    if valid_projection(projected):
                        continue
                    (staged_sequence / depth.name).symlink_to(depth)
                    (staged_sequence / projected.name).symlink_to(projected)
                    pending += 1
                remaining += pending
                print(f'{scene}: {len(depths) - pending}/{len(depths)} ready; '
                      f'{pending} remaining', flush=True)
            else:
                (folder / 'seq-01').symlink_to(sequence, target_is_directory=True)
            (folder / 'TrainSplit.txt').write_text('sequence1\n')
            (folder / 'TestSplit.txt').write_text('')
        print('Native depth registration: 7 seq-01 sequences, 7 CPU workers; no GPU.', flush=True)
        try:
            os.chdir(stage)
            if not args.resume or remaining:
                runpy.run_path(str(NATIVE_ROOT / 'datasets/preprocess/prepare_7scenes.py'),
                               run_name='__main__')
        finally:
            os.chdir(previous)
    if args.resume:
        for scene in SCENES:
            for depth in (root / scene / 'seq-01').glob('*.depth.png'):
                projected = depth.with_name(depth.name.replace('.depth.png', '.depth.proj.png'))
                if not valid_projection(projected):
                    raise RuntimeError(f'Projected depth is missing or unreadable: {projected}')
    for record in check_data(root):
        print(record, flush=True)
    print('All projected depths are ready.', flush=True)


if __name__ == '__main__':
    main()
