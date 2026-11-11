"""Run inside a two-GPU allocation before a full ABot run.

python -m torch.distributed.run --standalone --nproc_per_node=2 \
    tests/fsdp_checkpoint_smoke.py --output /shared/path/new-smoke-directory
"""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from abot_recon.training.config import TrainConfig
from abot_recon.training.trainer import _training_accelerator
from abot_recon.training.checkpoint import save_checkpoint, is_complete_checkpoint
from abot_accel.training.sharding import ShardEMA


class SmokeModel(torch.nn.Sequential):
    def __init__(self):
        super().__init__(torch.nn.Linear(1024,1024), torch.nn.GELU(), torch.nn.Linear(1024,4))

    def forward(self, x):
        hidden = self[1](self[0](x))
        # Mirror the native ABot head boundary, not just a generic AMP network.
        with torch.autocast(x.device.type, enabled=False):
            return self[2](hidden.float())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = TrainConfig(distributed_backend='fsdp', validation_enabled=False,
                      mixed_precision='bf16', epochs=2, steps_per_epoch=2)
    accelerator = _training_accelerator(cfg)
    torch.manual_seed(7)
    model = SmokeModel()
    model[0].bias.requires_grad_(False)  # exercise mixed frozen/trainable parameters
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=1e-4,total_steps=4)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    ema = ShardEMA(model, decay=.9)
    x = torch.randn(2,1024,device=accelerator.device)
    def update():
        accelerator.backward(model(x).float().square().mean())
        accelerator.clip_grad_norm_(model.parameters(),1.)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(); ema.update(model)
    update(); update()
    online = {n:p.detach().clone() for n,p in model.named_parameters()}
    saved = save_checkpoint(accelerator,model,ema,args.output,1,2,scheduler,cfg)
    assert is_complete_checkpoint(saved)
    for n,p in model.named_parameters(): torch.testing.assert_close(p,online[n])
    update()
    accelerator.load_state(str(saved/'trainer_state'))
    ema.load_state_dict(torch.load(saved/f'ema_rank{accelerator.process_index}.pt',map_location='cpu',weights_only=False))
    assert ema.num_updates == 2 and scheduler.state_dict()['last_epoch'] == 2
    for n,p in model.named_parameters(): torch.testing.assert_close(p,online[n])
    if accelerator.is_main_process:
        from safetensors.torch import load_file
        raw=load_file(str(saved/'abot_recon.safetensors'))
        avg=load_file(str(saved/'abot_recon_ema.safetensors'))
        assert set(raw)==set(avg)=={'0.weight','0.bias','2.weight','2.bias'}
        assert any(not torch.equal(raw[k],avg[k]) for k in raw)
        torch.nn.Sequential(torch.nn.Linear(1024,1024),torch.nn.GELU(),torch.nn.Linear(1024,4)).load_state_dict(avg,strict=True)
    accelerator.wait_for_everyone()
    accelerator.print('PASS: sharding, mixed freezing, EMA export, online restoration, checkpoint resume')

if __name__=='__main__': main()
