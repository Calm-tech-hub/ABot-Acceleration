from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

VBR_SCENES = ('campus_train0', 'campus_train1', 'ciampino_train1',
              'colosseo_train0', 'diag_train0', 'pincio_train0', 'spagna_train0')


def scenes(dataset, root, *, scene=None):
    root = Path(root)
    names = [f'{i:02d}' for i in range(11)] if dataset == 'kitti' else [s + '_processed_aligned' for s in VBR_SCENES]
    if scene is not None:
        if scene not in names:
            raise ValueError(f"Unknown {dataset} scene {scene!r}. Expected one of {names}")
        names = [scene]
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
