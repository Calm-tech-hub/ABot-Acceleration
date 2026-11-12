from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation

VBR_SCENES = ('campus_train0', 'campus_train1', 'ciampino_train1',
              'colosseo_train0', 'diag_train0', 'pincio_train0', 'spagna_train0')
SEVEN_SCENES = ('chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs')


def seven_scenes_pose(root, split_mode='auto'):
    """Read RGB/c2w pairs from official test splits or available sequence folders."""
    if split_mode not in ('auto', 'test', 'all'):
        raise ValueError(f'Unknown 7Scenes split mode: {split_mode}')
    if split_mode == 'auto':
        present = [(root / scene / 'TestSplit.txt').is_file() for scene in SEVEN_SCENES]
        if any(present) and not all(present):
            raise ValueError('Only some scenes have TestSplit.txt; choose seven_scenes_split=all '
                             'to evaluate available sequences, or restore all official splits')
        split_mode = 'test' if all(present) else 'all'
    records = []
    for scene in SEVEN_SCENES:
        split = root / scene / 'TestSplit.txt'
        sequences = []
        if split_mode == 'test':
            for line in split.read_text().splitlines():
                line = line.split('#', 1)[0].strip()
                if not line:
                    continue
                match = re.fullmatch(r'sequence(\d+)', line)
                if match is None:
                    raise ValueError(f'{split}: invalid split entry {line!r}')
                sequences.append(f'seq-{int(match[1]):02d}')
            if not sequences or len(set(sequences)) != len(sequences):
                raise ValueError(f'{split}: expected nonempty, unique test sequences')
        else:
            scene_root = root / scene
            sequences = [path.name for path in scene_root.iterdir()
                         if path.is_dir() and re.fullmatch(r'seq-\d+', path.name)]
            if not sequences:
                raise ValueError(f'{scene_root}: no extracted seq-* directories')
        for sequence in sorted(sequences):
            folder = root / scene / sequence
            images = sorted(folder.glob('frame-*.color.png'))
            if len(images) < 2:
                raise ValueError(f'{folder}: expected at least two extracted RGB frames')
            indices = [int(path.name.split('.')[0].removeprefix('frame-')) for path in images]
            if indices != list(range(len(images))):
                raise ValueError(f'{folder}: expected contiguous RGB frames starting at frame-000000')
            gt_files = [path.with_name(path.name.replace('.color.png', '.pose.txt'))
                        for path in images]
            poses = []
            for path in gt_files:
                pose = np.loadtxt(path)
                if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                        or not np.allclose(pose[3], [0, 0, 0, 1])):
                    raise ValueError(f'{path}: invalid c2w pose; no frames are silently dropped')
                poses.append(pose)
            records.append(dict(name=f'{scene}_{sequence}', images=images,
                                gt=np.stack(poses), gt_file=folder, split_mode=split_mode,
                                split_file=split if split_mode == 'test' else None))
    return records


def scenes(dataset, root, *, seven_scenes_split='auto'):
    root = Path(root)
    if dataset == '7scenes':
        return seven_scenes_pose(root, seven_scenes_split)
    if seven_scenes_split != 'auto':
        raise ValueError('seven_scenes_split applies only to 7scenes')
    if dataset not in ('kitti', 'vbr'):
        raise ValueError(f'Unknown pose dataset: {dataset}')
    names = [f'{i:02d}' for i in range(11)] if dataset == 'kitti' else [s + '_processed_aligned' for s in VBR_SCENES]
    records = []
    for name in names:
        if dataset == 'kitti':
            folder = root / 'sequences' / name / 'image_2'
            gt_file = root / 'poses' / f'{name}.txt'
            raw = np.loadtxt(gt_file).reshape(-1, 3, 4)
            gt = np.tile(np.eye(4), (len(raw), 1, 1))
            gt[:, :3] = raw
        else:
            folder = root / name / 'rgb'
            gt_file = root / name / 'camera_pose.txt'
            raw = np.loadtxt(gt_file, ndmin=2)
            gt = np.tile(np.eye(4), (len(raw), 1, 1))
            gt[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix()
            gt[:, :3, 3] = raw[:, 1:4]
        images = sorted(folder.glob('*.png'))
        if len(images) != len(gt) or len(images) < 2:
            raise ValueError(f'{name}: {len(images)} images vs {len(gt)} GT poses; expected aligned full sequence')
        if not np.isfinite(gt).all():
            raise ValueError(f'{name}: nonfinite GT')
        records.append(dict(name=name, images=images, gt=gt, gt_file=gt_file))
    return records


def pose_metrics(prediction, truth):
    # Identical to the established multidata-pruning runtime.pose_metrics.
    from evo.core.trajectory import PoseTrajectory3D
    from evo.core import metrics
    p = np.array(prediction, dtype=np.float64, copy=True)
    g = np.array(truth, dtype=np.float64, copy=True)
    if p.shape != g.shape or not np.isfinite(p).all():
        raise ValueError('Invalid predicted trajectory')
    for v in (p, g):
        v[:, :3, :3] = Rotation.from_quat(Rotation.from_matrix(v[:, :3, :3]).as_quat()).as_matrix()
    a = PoseTrajectory3D(poses_se3=p, timestamps=np.arange(len(p), dtype=float))
    b = PoseTrajectory3D(poses_se3=g, timestamps=np.arange(len(g), dtype=float))
    a.align(b, correct_scale=True)
    result = {}
    for name, metric in [
        ('ate_m', metrics.APE(metrics.PoseRelation.translation_part)),
        ('rpe_translation_m', metrics.RPE(metrics.PoseRelation.translation_part, delta=1, delta_unit=metrics.Unit.frames, all_pairs=True)),
        ('rpe_rotation_deg', metrics.RPE(metrics.PoseRelation.rotation_angle_deg, delta=1, delta_unit=metrics.Unit.frames, all_pairs=True)),
    ]:
        metric.process_data((b, a))
        result[name] = float(metric.get_statistic(metrics.StatisticsType.rmse))
    return result
