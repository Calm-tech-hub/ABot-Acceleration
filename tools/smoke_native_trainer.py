"""Exercise the public CLI, native checkpoint/EMA and auto-resume; no lasting weights."""
from pathlib import Path
import tempfile, subprocess, sys, json, os
import yaml

root = Path(__file__).resolve().parents[1]
os.chdir(root)
report_dir = root/'verification/training'
with tempfile.TemporaryDirectory(prefix='native-loop-', dir=report_dir) as tmp:
    cfg = yaml.safe_load((root/'configs/train/waymo.yaml').read_text())
    cfg.update(epochs=1, steps_per_epoch=2, output_dir=str(Path(tmp)/'output'))
    cfg['data'].update(num_frames=3)
    cfg['data']['waymo']['num_workers'] = 0
    path = Path(tmp)/'smoke.yaml'
    path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, ABOT_RECON_NO_TQDM='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = [sys.executable, '-u', 'train.py', '--config', str(path), '--removed', '18']
    with (report_dir/'native_loop.log').open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Re-run unchanged: auto-resume a completed plan, no overwrite/new updates.
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint = Path(cfg['output_dir'])/'checkpoint-0001'
    metadata = json.loads((checkpoint/'training_metadata.json').read_text())
    assert metadata['optimizer_step'] == 2, metadata
    assert metadata['scheduler_step'] == 2, metadata
    assert (checkpoint/'abot_recon_ema.safetensors').is_file()
    compression = json.loads((checkpoint/'compression.json').read_text())
    assert compression['removed'] == 18
    report = {'native_updates': 2, 'scheduler_steps': 2, 'ema_export': True,
              'auto_resume_completed_plan': True, 'compression_metadata': compression}
    (report_dir/'native_loop.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
