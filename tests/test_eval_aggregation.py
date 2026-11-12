"""Saved evaluation results remain recoverable on filesystems without flock."""
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from abot_accel.evaluation.results import publish_summary
from abot_accel.evaluation.seven_scenes import SCENES, aggregate as aggregate_points


@pytest.fixture
def cli():
    spec = importlib.util.spec_from_file_location('aggregation_cli', ROOT / 'evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def results(tmp_path):
    for i, name in enumerate(SCENES):
        name += '_seq-01'
        folder = tmp_path / 'scenes' / name
        folder.mkdir(parents=True)
        row = dict(scene=name, frames=1000, ate_m=i, rpe_translation_m=i / 10,
                   rpe_rotation_deg=i / 2)
        (folder / 'metrics.json').write_text(json.dumps(row))
    protocol = dict(dataset='7scenes', scenes=[dict(name=s + '_seq-01') for s in SCENES])
    (tmp_path / 'protocol.json').write_text(json.dumps(protocol))
    return tmp_path


def test_complete_summary_never_requests_advisory_locks(cli, results, monkeypatch):
    flock = Mock(side_effect=OSError(errno.ENOLCK, 'No locks available'))
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=flock, LOCK_EX=2))
    assert cli.aggregate_parallel(results, '7scenes', 7)
    flock.assert_not_called()
    summary = json.loads((results / 'summary.json').read_text())
    assert summary['scenes'] == 7 and summary['total_frames'] == 7000
    assert summary['macro'] == dict(ate_m=3., rpe_translation_m=.3, rpe_rotation_deg=1.5)


def test_concurrent_summaries_are_complete_and_leave_no_temporary_files(cli, results):
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda _: cli.aggregate_parallel(results, '7scenes', 7), range(24)))
    assert json.loads((results / 'summary.json').read_text())['scenes'] == 7
    with (results / 'per_scene.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['scene'] for r in rows] == sorted(s + '_seq-01' for s in SCENES)
    assert not list(results.glob('.*.tmp'))


def test_recover_existing_results_without_data_or_model(cli, results, monkeypatch):
    monkeypatch.setattr(cli, 'scenes', Mock(side_effect=AssertionError('Dataset was read')))
    monkeypatch.setattr(cli, 'predict', Mock(side_effect=AssertionError('Inference was rerun')))
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--aggregate-only', '--dataset', '7scenes',
                                   '--output', str(results)])
    cli.main()
    assert (results / 'summary.json').is_file()


def test_partial_results_do_not_publish_summary(cli, results):
    (results / 'scenes/chess_seq-01/metrics.json').unlink()
    assert not cli.aggregate_parallel(results, '7scenes', 7)
    assert not (results / 'summary.json').exists()
    assert not (results / 'per_scene.csv').exists()


@pytest.mark.parametrize('fault', ['dataset', 'names', 'duplicates', 'extra'])
def test_mixed_results_are_rejected(cli, results, fault):
    path = results / 'protocol.json'
    protocol = json.loads(path.read_text())
    if fault == 'dataset':
        protocol['dataset'] = 'vbr'
    elif fault == 'names':
        protocol['scenes'][0]['name'] = 'unexpected_sequence'
    elif fault == 'duplicates':
        metric = results / 'scenes/chess_seq-01/metrics.json'
        row = json.loads(metric.read_text())
        row['scene'] = 'fire_seq-01'
        metric.write_text(json.dumps(row))
    else:
        folder = results / 'scenes/extra'
        folder.mkdir()
        (folder / 'metrics.json').write_text('{}')
    path.write_text(json.dumps(protocol))
    with pytest.raises(RuntimeError):
        cli.aggregate_parallel(results, '7scenes', 7)
    assert not (results / 'summary.json').exists()


def test_failed_replace_preserves_previous_summary_and_cleans_temp(tmp_path, monkeypatch):
    target = tmp_path / 'summary.json'
    target.write_text('{"previous": true}')
    replace = Path.replace

    def fail_summary(source, destination):
        if Path(destination).name == 'summary.json':
            raise PermissionError('simulated storage failure')
        return replace(source, destination)

    monkeypatch.setattr(Path, 'replace', fail_summary)
    with pytest.raises(PermissionError):
        publish_summary(tmp_path, [dict(scene='chess', frames=1)], dict(scenes=1))
    assert json.loads(target.read_text()) == dict(previous=True)
    assert not list(tmp_path.glob('.*.tmp'))


def test_pointcloud_aggregation_also_avoids_flock(tmp_path, monkeypatch):
    flock = Mock(side_effect=OSError(errno.ENOLCK, 'No locks available'))
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=flock, LOCK_EX=2))
    for i, scene in enumerate(SCENES):
        folder = tmp_path / 'scenes' / scene
        folder.mkdir(parents=True)
        (folder / 'metrics.json').write_text(json.dumps(dict(scene=scene, frames=2, chamfer=i)))
    aggregate_points(tmp_path)
    flock.assert_not_called()
    assert json.loads((tmp_path / 'summary.json').read_text())['macro']['chamfer'] == 3.
