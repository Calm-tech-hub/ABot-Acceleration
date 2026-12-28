"""Metric RGB-D reader ported from Calm-tech-hub/Acc-Recon3R tmp (3ebd33d).

Only the reader is shared: augmentation, GT and optimization use native ABot.
"""
import json
from bisect import bisect_right

import numpy as np
from PIL import Image

from .base import MultiViewDataset
from .foldback import foldback_from_start_long


class PreparedDataset(MultiViewDataset):
    """Read exported RGB-D through ABot's shared augmentation and geometry path."""

    def __init__(self, root, name, num_views, resolution, z_far=0, *, min_interval=1, max_interval=1,
                 sampling="fixed", **kwargs):
        frames = num_views
        self.name, self.frames = name, frames
        if frames < 1:
            raise ValueError('frames must be positive')
        self.dataset_name = f'prepared_{name}'
        self.sampling = sampling
        self.min_interval = min_interval
        self.max_interval = max_interval
        kwargs.setdefault('allow_repeat', False)
        if self.sampling not in ('fixed', 'foldback') or not 1 <= self.min_interval <= self.max_interval:
            raise ValueError('Invalid frame sampling policy or interval bounds')
        if self.sampling == 'fixed' and kwargs['allow_repeat']:
            raise ValueError('Fixed forward sampling requires allow_repeat=False')
        super().__init__(root=root, num_views=frames, resolution=resolution, z_far=z_far, **kwargs)
        root = self.root
        if self.sampling == 'fixed':
            self.minimum_views = 1 + (frames - 1) * self.min_interval
        else:
            self.minimum_views = max(frames // 3, 3) if self.allow_repeat else frames
        self.sequences, self.ends = [], []
        self.part_ranges = {}
        parts = {'': root}
        if name == 'matrixcity' and not (root / 'manifest.json').is_file():
            parts = {part: root / part for part in ('aerial', 'street')}
        for part, export in parts.items():
            start = len(self)
            self._add_export(export, part)
            self.part_ranges[part] = range(start, len(self))

    def _add_export(self, root, part):
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['units'] != 'metres':
            raise ValueError(f'{root}: prepared data must use metres')
        count = len(self)
        for summary in manifest['sequences']:
            if summary['num_frames'] < self.minimum_views:
                continue
            folder = root / 'sequences' / summary['name']
            record = json.loads((folder / 'sequence.json').read_text(encoding='utf-8'))
            if record['depth_type'] != 'camera_z' or record['pose'] != 'C2W_OpenCV':
                raise ValueError(f'{folder}: expected camera-z depth and OpenCV C2W poses')
            stems = [row['basename'] for row in record['frames']]
            if len(stems) != summary['num_frames']:
                raise ValueError(f'{folder}: manifest and sequence frame counts differ')
            if record['sampling'] not in ('collection', 'forward'):
                raise ValueError(f'{folder}: unsupported sampling mode {record["sampling"]!r}')
            count += len(stems) if self.sampling == 'foldback' else len(stems) - self.minimum_views + 1
            label = f'{part}/{folder.name}' if part else folder.name
            self.sequences.append((folder, label, stems))
            self.ends.append(count)

    @staticmethod
    def _camera(folder, stem):
        path = folder / 'cameras' / f'{stem}.npz'
        with np.load(path, allow_pickle=False) as camera:
            k = camera['camera_intrinsics'].astype(np.float32)
            pose = camera['camera_pose'].astype(np.float32)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or pose.shape != (4, 4) or not np.isfinite(pose).all()):
            raise ValueError(f'{path}: invalid camera')
        return k, pose

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _get_views(self, index, resolution, rng, num_views, preserve_fov, sequence_aug):
        if not 0 <= index < len(self):
            raise IndexError(index)
        sequence = bisect_right(self.ends, index)
        start = index - (self.ends[sequence - 1] if sequence else 0)
        folder, label, stems = self.sequences[sequence]
        ids = list(range(len(stems)))
        if self.sampling == 'fixed':
            required = 1 + (num_views - 1) * self.min_interval
            if len(stems) - start < required:
                raise ValueError('Insufficient headroom for the configured fixed stride')
        indices, _ = foldback_from_start_long(
            num_views, start, ids, rng, min_interval=self.min_interval, max_interval=self.max_interval,
            forward_only=self.sampling == 'fixed', fix_interval_prob=1.0,
        )

        views = []
        for i in indices:
            stem = stems[i]
            with Image.open(folder / 'images' / f'{stem}.jpg') as rgb:
                image = rgb.convert('RGB')
            depth = np.load(folder / 'depths' / f'{stem}.npy', allow_pickle=False)
            invalid = np.load(folder / 'masks' / f'{stem}.npy', allow_pickle=False)
            shape = (image.height, image.width)
            if depth.shape != shape or invalid.shape != shape or invalid.dtype != bool:
                raise ValueError(f'{folder}/{stem}: mismatched RGB, depth or boolean invalid mask')
            k, pose = self._camera(folder, stem)
            valid = ~invalid & np.isfinite(depth) & (depth > 0)
            depth = np.where(valid, depth, 0).astype(np.float32)
            image, depth, k = self._crop_resize_if_necessary(
                image, depth, k, resolution, rng, preserve_fov=preserve_fov,
                sequence_aug=sequence_aug, info=f'{folder}/{stem}',
            )
            views.append(dict(img=image, depthmap=depth, camera_pose=pose,
                              camera_intrinsics=k, dataset=self.dataset_name,
                              label=f'{label}/{stem}', camera_only=False))
        return views
