"""Opt-in GPU integration check. Uses train data; deletes temporary checkpoints."""
from pathlib import Path
import sys, tempfile, json, gc
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
import torch
from abot_recon.training.config import load_config
from abot_recon.training.data import build_train_loaders
from abot_recon.training.trainer import build_criterion, configure_trainable_scope, build_optimizer
from abot_recon.training.validation import stream_validation_forward
from abot_accel.compression.plan import CompressionPlan
from abot_accel.training.model import build_training_model, compression_metadata, load_finetuned_model
from safetensors.torch import save_file


def main():
    torch.set_num_threads(4)
    torch.manual_seed(1111)
    cfg = load_config('configs/train/waymo.yaml')
    cfg.data.num_frames = 3
    cfg.data.height, cfg.data.width = 280, 504
    cfg.data.waymo.batch_size, cfg.data.waymo.num_workers = 1, 0
    loaders, _ = build_train_loaders(cfg.data, seed=cfg.data_seed)
    batch = next(iter(loaders['waymo']))
    batch = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in view.items()} for view in batch]
    images = torch.stack([v['img'] for v in batch], dim=1)
    plan = CompressionPlan.load(18)
    model = build_training_model(cfg, plan).cuda().train()
    configure_trainable_scope(model, cfg.trainable_scope)
    criterion = build_criterion(cfg).cuda()
    initial = model.compensation['6'].patch.detach().clone()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prediction = model(images, long_sequence_parallel=True)
        loss, details = criterion(prediction, batch)
    assert torch.isfinite(loss) and loss.item() < cfg.max_loss, details
    loss.backward()
    gradients = {n: float(p.grad.double().norm()) for n,p in model.named_parameters()
                 if n.startswith('compensation.') and p.grad is not None}
    assert len(gradients) == 4 and all(v > 0 for v in gradients.values()), gradients
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer = build_optimizer(model, cfg)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(initial, model.compensation['6'].patch)
    del optimizer, prediction, loss
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        before = stream_validation_forward(model, images[:1])['camera_poses'].clone()
    with tempfile.TemporaryDirectory(prefix='training-smoke-', dir='verification/training') as folder:
        folder = Path(folder)
        weights = folder/'abot_recon.safetensors'
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}, str(weights))
        (folder/'compression.json').write_text(json.dumps(compression_metadata(cfg, plan)))
        del model
        gc.collect(); torch.cuda.empty_cache()
        reloaded = load_finetuned_model(weights, plan)
        # Use identical streaming validation backend for strict serialization test.
        reloaded.use_paged_kv = False
        with torch.autocast('cuda', dtype=torch.bfloat16):
            after = stream_validation_forward(reloaded, images[:1])['camera_poses']
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    report = {'real_waymo_batch': list(images.shape), 'removed': 18, 'compensation_gradient_norms': gradients,
              'encoder_frozen': True, 'native_loss': {k:float(v) for k,v in details.items()},
              'checkpoint_reload_bit_exact': True}
    Path('verification/training/gpu_smoke.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()
