"""Synthetic CPU test of the native trainer: GT+KD, EMA export and resume.

python tests/ddp_feature_kd_smoke.py --processes 2
No dataset, checkpoint download or GPU required. Temporary outputs are removed.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from unittest.mock import patch
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from accelerate import Accelerator
from safetensors.torch import load_file
from abot_recon.training.config import TrainConfig
from abot_recon.training.data import MixedDataLoader
from abot_recon.training.trainer import run_training
from abot_recon.training.checkpoint import is_complete_checkpoint


class Clips(torch.utils.data.Dataset):
    def __len__(self): return 8
    def __getitem__(self,index):
        return [{'img':torch.full((3,2,2), .1*(index+1))} for _ in range(2)]


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder=torch.nn.Linear(3,3)
        self.camera_decoder=torch.nn.Linear(3,3)
        self.camera_head=torch.nn.Module()
        self.camera_head.rot_correction=torch.nn.Linear(3,3)
    def forward(self,images,return_features=False,return_camera_features=False,**kwargs):
        x=images.permute(0,1,3,4,2).reshape(-1,4,3)
        h=self.decoder(x)
        camera=self.camera_decoder(h)
        result={'prediction':h.mean(1)+self.camera_head.rot_correction(camera).mean(1)}
        if return_features: result['backbone_features']=h
        if return_camera_features: result['camera_features']=camera
        return result


class Teacher(Student):
    patch_start_idx=1
    def forward(self,images,**kwargs):
        assert not self.training and not torch.is_grad_enabled()
        return super().forward(images,return_features=True,
                               return_camera_features=kwargs.get('return_camera_features',False))


class GT(torch.nn.Module):
    def forward(self,pred,batch):
        loss=pred['prediction'].square().mean()
        return loss,{'loss':loss.detach()}


def loaders():
    loader=torch.utils.data.DataLoader(Clips(),batch_size=1)
    return {'toy':loader},MixedDataLoader({'toy':loader},{'toy':1},seed=666)


def worker(rank,world,port,output):
    torch.set_num_threads(1)
    if os.name=='nt': os.environ.setdefault('USE_LIBUV','0')
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE=str(world),
                      MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),
                      ACCELERATE_USE_FSDP='false',ACCELERATE_USE_DEEPSPEED='false',OMP_NUM_THREADS='1')
    accelerator=Accelerator(cpu=True,step_scheduler_with_optimizer=False)
    torch.manual_seed(8)
    model=Student()
    teacher=Teacher().requires_grad_(False).eval()
    original=model.decoder.weight.detach().clone()
    frozen={key:value.clone() for key,value in model.camera_head.rot_correction.state_dict().items()}
    cfg=TrainConfig(output_dir=output,epochs=2,steps_per_epoch=4,gradient_accumulation_steps=2,
                    mixed_precision='no',validation_enabled=False,feature_kd_weight=.1,
                    feature_kd_teacher='synthetic-frozen-teacher',learning_rate=.01,
                    gate_learning_rate=.01,corr_learning_rate=.01,
                    camera_feature_kd_weight=.02,freeze_rotation_refiner=True)
    with patch('abot_accel.training.distillation.build_teacher',return_value=teacher):
        train,mixed=loaders()
        run_training(cfg,model,train,mixed,accelerator=accelerator,criterion=GT())
        assert all(p.grad is None for p in teacher.parameters())
        assert not torch.equal(original,model.decoder.weight)
        folder=Path(output)/'checkpoint-0002'
        assert is_complete_checkpoint(folder)
        online=load_file(str(folder/'abot_recon.safetensors'))
        avg=load_file(str(folder/'abot_recon_ema.safetensors'))
        assert online.keys()==avg.keys()==model.state_dict().keys()
        for key,value in frozen.items():
            torch.testing.assert_close(online['camera_head.rot_correction.'+key],value,rtol=0,atol=0)
            torch.testing.assert_close(avg['camera_head.rot_correction.'+key],value,rtol=0,atol=0)
        assert not torch.equal(online['decoder.weight'],avg['decoder.weight'])
        cfg.resume=str(folder);cfg.resume_schedule='restart';cfg.epochs=3
        train,mixed=loaders()
        run_training(cfg,Student(),train,mixed,accelerator=Accelerator(cpu=True,step_scheduler_with_optimizer=False),criterion=GT())
        final=Path(output)/'checkpoint-0003'
        assert is_complete_checkpoint(final)
        metadata=json.loads((final/'training_metadata.json').read_text())
        assert metadata['optimizer_step']==6 and metadata['completed_epoch']==3
        state=torch.load(final/'ema.pt',map_location='cpu',weights_only=False)
        assert state['num_updates']==6
        assert not any('.rot_correction.' in name for name in state['model'])
    accelerator.wait_for_everyone()
    if rank==0:
        logs=[json.loads(line) for line in (Path(output)/'metrics.jsonl').read_text().splitlines()]
        assert any('train/kd' in row and 'train/kd_camera' in row and 'train/gt' in row for row in logs)
        print('PASS: native GT+dual KD, accumulation, teacher/refiner frozen, online/EMA exports, epoch-3 resume',flush=True)
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--processes',type=int,default=1)
    args=parser.parse_args();torch.set_num_threads(1)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(worker,args=(args.processes,port,tmp),
            nprocs=args.processes,start_method='spawn' if os.name=='nt' else 'fork',join=True)
