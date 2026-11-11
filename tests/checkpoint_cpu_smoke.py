"""Single-process regression of native atomic exports and optimizer/EMA resume."""
from pathlib import Path
import sys
import os
import tempfile
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import abot_accel
from abot_recon.training.trainer import _training_accelerator
from safetensors.torch import load_file
from abot_recon.training.config import TrainConfig
from abot_recon.training.ema import ModelEMA
from abot_recon.training.checkpoint import save_checkpoint, is_complete_checkpoint


def main():
    os.environ['ACCELERATE_USE_FSDP']='true'  # Simulate inherited shell state.
    cfg=TrainConfig(mixed_precision='no',epochs=2,steps_per_epoch=2)
    accelerator=_training_accelerator(cfg)
    assert os.environ['ACCELERATE_USE_FSDP']=='false'
    model=torch.nn.Linear(3,2)
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.01,total_steps=4)
    model,opt,sched=accelerator.prepare(model,opt,sched)
    ema=ModelEMA(model,decay=.9)
    def update():
        opt.zero_grad(); accelerator.backward(model(torch.ones(2,3)).square().mean())
        opt.step();sched.step();ema.update(model)
    update();update()
    before={n:p.clone() for n,p in model.named_parameters()}
    with tempfile.TemporaryDirectory() as tmp:
        folder=save_checkpoint(accelerator,model,ema,tmp,1,2,sched,cfg)
        assert is_complete_checkpoint(folder)
        avg=load_file(str(folder/'abot_recon_ema.safetensors'))
        for n,p in model.named_parameters():
            torch.testing.assert_close(p,before[n]);torch.testing.assert_close(avg[n],ema.shadow[n])
        update()
        accelerator.load_state(str(folder/'trainer_state'))
        ema.load_state_dict(torch.load(folder/'ema.pt',weights_only=False))
        assert ema.num_updates==2 and sched.state_dict()['last_epoch']==2
        for n,p in model.named_parameters():torch.testing.assert_close(p,before[n])
    print('PASS: atomic DDP-compatible exports, EMA export/restore and optimizer resume')

if __name__=='__main__':main()
