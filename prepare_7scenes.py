#!/usr/bin/env python3
"""Run native ABot depth registration on only the downloaded seq-01 subset."""
import argparse
import os
from pathlib import Path
import runpy
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from abot_accel.evaluation.seven_scenes import SCENES, NATIVE_ROOT, check_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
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
    with tempfile.TemporaryDirectory(prefix='abot-7scenes-') as temporary:
        stage = Path(temporary)
        for scene in SCENES:
            folder = stage / 'data/7scenes' / scene
            folder.mkdir(parents=True)
            (folder / 'seq-01').symlink_to(root / scene / 'seq-01', target_is_directory=True)
            (folder / 'TrainSplit.txt').write_text('sequence1\n')
            (folder / 'TestSplit.txt').write_text('')
        print('Native depth registration: 7 seq-01 sequences, 7 CPU workers; no GPU.', flush=True)
        try:
            os.chdir(stage)
            runpy.run_path(str(NATIVE_ROOT / 'datasets/preprocess/prepare_7scenes.py'),
                           run_name='__main__')
        finally:
            os.chdir(previous)
    for record in check_data(root):
        print(record, flush=True)
    print('All projected depths are ready.', flush=True)


if __name__ == '__main__':
    main()
