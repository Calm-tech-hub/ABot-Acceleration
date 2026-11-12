"""CPU checks for split-based and directory-based 7Scenes pose evaluation."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from abot_accel.evaluation.data import SEVEN_SCENES, pose_metrics, scenes


@pytest.fixture
def dataset(tmp_path):
    for name in SEVEN_SCENES:
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'TestSplit.txt').write_text('# official split\nsequence2\nsequence1\n')
        (folder / 'TrainSplit.txt').write_text('sequence3\n')
        for seq in ('seq-01', 'seq-02'):
            sequence = folder / seq
            sequence.mkdir()
            for i in range(4):
                # Data checks enumerate filenames; inference is stubbed below.
                (sequence / f'frame-{i:06d}.color.png').touch()
                pose = np.eye(4)
                pose[:3, 3] = [i * .1, (i % 2) * .2, (i % 3) * .1]
                np.savetxt(sequence / f'frame-{i:06d}.pose.txt', pose)
    return tmp_path


def test_official_splits_rgb_pose_only(dataset):
    records = scenes('7scenes', dataset)
    assert len(records) == 14
    assert records[0]['name'] == 'chess_seq-01'
    assert records[-1]['name'] == 'stairs_seq-02'
    np.testing.assert_allclose(records[0]['gt'][:, 0, 3], [0, .1, .2, .3])
    assert not list(dataset.rglob('*.depth*.png'))


def remove_splits(dataset):
    for path in dataset.glob('*/TestSplit.txt'):
        path.unlink()


def test_no_split_files_auto_discovers_rgb_pose_sequences(dataset):
    remove_splits(dataset)
    records = scenes('7scenes', dataset)
    assert len(records) == 14
    assert all(r['split_mode'] == 'all' and r['split_file'] is None for r in records)
    with pytest.raises(FileNotFoundError):
        scenes('7scenes', dataset, seven_scenes_split='test')


def test_only_seq01_without_splits(dataset):
    remove_splits(dataset)
    for folder in dataset.glob('*/seq-02'):
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
    records = scenes('7scenes', dataset)
    assert len(records) == 7
    assert all(r['name'].endswith('_seq-01') for r in records)


def test_all_mode_includes_sequences_outside_test_split(dataset):
    shutil.copytree(dataset / 'chess/seq-01', dataset / 'chess/seq-03')
    assert len(scenes('7scenes', dataset)) == 14
    records = scenes('7scenes', dataset, seven_scenes_split='all')
    assert len(records) == 15
    assert 'chess_seq-03' in [r['name'] for r in records]


def test_partial_split_files_require_explicit_selection(dataset):
    (dataset / 'chess/TestSplit.txt').unlink()
    with pytest.raises(ValueError, match='Only some scenes'):
        scenes('7scenes', dataset)
    assert len(scenes('7scenes', dataset, seven_scenes_split='all')) == 14


def test_all_mode_rejects_missing_sequence_directories(dataset):
    (dataset / 'chess').rename(dataset / 'missing-chess')
    (dataset / 'chess').mkdir()
    with pytest.raises(ValueError, match='no extracted seq-'):
        scenes('7scenes', dataset, seven_scenes_split='all')


@pytest.mark.parametrize('fault', ['missing_pose', 'nonfinite_pose', 'shape', 'gap', 'duplicate_split'])
def test_bad_data_fails_without_frame_filtering(dataset, fault):
    pose_file = dataset / 'chess/seq-01/frame-000001.pose.txt'
    if fault == 'missing_pose':
        pose_file.unlink()
    elif fault == 'nonfinite_pose':
        np.savetxt(pose_file, np.full((4, 4), np.inf))
    elif fault == 'shape':
        np.savetxt(pose_file, np.eye(3))
    elif fault == 'gap':
        (dataset / 'chess/seq-01/frame-000001.color.png').unlink()
    else:
        (dataset / 'chess/TestSplit.txt').write_text('sequence1\nsequence1\n')
    with pytest.raises((ValueError, FileNotFoundError)):
        scenes('7scenes', dataset)


def test_shared_metrics_remove_one_global_similarity(dataset):
    truth = scenes('7scenes', dataset)[0]['gt']
    rot = Rotation.from_euler('xyz', [12, -6, 25], degrees=True).as_matrix()
    pred = truth.copy()
    pred[:, :3, :3] = rot @ truth[:, :3, :3]
    pred[:, :3, 3] = 2.5 * (truth[:, :3, 3] @ rot.T) + [2, -3, 1]
    result = pose_metrics(pred, truth)
    assert set(result) == {'ate_m', 'rpe_translation_m', 'rpe_rotation_deg'}
    assert max(result.values()) < 1e-5
    pred[-1, :3, 3] += [.1, -.2, .1]
    assert pose_metrics(pred, truth)['rpe_translation_m'] > .01


@pytest.mark.parametrize('split_mode', ['test', 'all'])
def test_cli_all_sequences_and_summary(dataset, tmp_path, monkeypatch, split_mode):
    if split_mode == 'all':
        remove_splits(dataset)
    spec = importlib.util.spec_from_file_location('pose_cli', ROOT / 'evaluate.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'abot_recon_ema.safetensors').write_bytes(b'cpu-test')
    training = ModuleType('abot_accel.training.model')
    training.read_checkpoint_metadata = lambda _: {'removed': 18}
    training.load_finetuned_model = lambda *a, **kw: object()
    monkeypatch.setitem(sys.modules, 'abot_accel.training.model', training)
    records = {r['name']: r for r in scenes('7scenes', dataset)}
    calls = []

    def predict(model, paths, name):
        calls.append(name)
        return records[name]['gt'].copy()

    monkeypatch.setattr(cli, 'predict', predict)
    output = tmp_path / 'results'
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--dataset', '7scenes',
                        '--root', str(dataset), '--checkpoint', str(checkpoint),
                        '--output', str(output)])
    cli.main()
    summary = json.loads((output / 'summary.json').read_text())
    assert len(calls) == summary['scenes'] == 14
    assert summary['total_frames'] == 56
    assert max(summary['macro'].values()) < 1e-5
    protocol = json.loads((output / 'protocol.json').read_text())
    assert protocol['aggregate'] == 'unweighted sequence mean'
    assert protocol['seven_scenes_split'] == split_mode
    if split_mode == 'test':
        assert protocol['scenes'][0]['split_file'].endswith('TestSplit.txt')
    else:
        assert protocol['scenes'][0]['split_file'] is None
        assert 'not official TestSplit' in protocol['split']
    with pytest.raises(ValueError, match='empty output'):
        cli.main()


@pytest.mark.parametrize('dataset_name,mode,has_splits,count', [
    ('7scenes', 'test', True, 14), ('7scenes', 'all', False, 14),
    ('7scenes', 'auto', False, 14), ('kitti', 'auto', True, 11), ('vbr', 'auto', True, 7),
])
def test_slurm_dry_run_uses_actual_sequence_count(dataset, tmp_path, dataset_name, mode, has_splits, count):
    import yaml
    if not has_splits:
        remove_splits(dataset)
    bash = (Path(shutil.which('git')).resolve().parents[1] / 'bin/bash.exe'
            if os.name == 'nt' else Path(shutil.which('bash')))

    def shell_path(path):
        path = path.resolve()
        return f'/{path.drive[0].lower()}{path.as_posix()[2:]}' if os.name == 'nt' else str(path)

    config = dict(checkpoint=shell_path(tmp_path / 'checkpoint'), dataset=dataset_name,
                  seven_scenes_split=mode,
                  root=shell_path(dataset), output=shell_path(tmp_path / 'new-output'),
                  cluster=dict(python=Path(sys.executable).as_posix(), max_parallel=2))
    path = tmp_path / 'eval.yaml'
    path.write_text(yaml.safe_dump(config))
    env = os.environ.copy()
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env['PATH']
    result = subprocess.run([str(bash), 'cluster/submit_eval.sh', '--config-file',
                             str(path), '--dry-run'], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f'--array=0-{count - 1}%2' in result.stdout
    assert f'SCENE_COUNT={count}' in result.stdout
    assert '--gres=gpu:1' in result.stdout
    if dataset_name == '7scenes':
        assert f'--seven-scenes-split {mode}' in result.stdout
    assert not (tmp_path / 'new-output').exists()
