"""Two-process CPU regression for custom forward boundaries and FP32 islands.

Run explicitly: python tests/fsdp_cpu_regression.py (no GPU or datasets).
This does not replace CUDA/NCCL/FlexAttention integration validation.
"""
import copy
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import sys
import tempfile
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from abot_accel.compression.network import BoundaryMap
from abot_accel.training.sharding import ShardEMA, native_mixed_precision
from torch.utils.checkpoint import checkpoint


class TinyStream(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(8, 8)
        self.projection.bias.requires_grad_(False)
        self.map = BoundaryMap(torch.eye(8), 2 * torch.eye(8), 1)
        for name in ('special', 'patch'):
            self.map.register_parameter(name, torch.nn.Parameter(self.map._buffers.pop(name)))
        self.head = torch.nn.Linear(8, 3)

    def forward(self, x):
        h = checkpoint(self.projection, x, use_reentrant=False)
        h = self.map(h)
        with torch.autocast('cpu', enabled=False):
            return self.head(h.float())


def worker(rank, path):
    dist.init_process_group('gloo', init_method='file://' + path, rank=rank, world_size=2)
    torch.manual_seed(5)
    plain = TinyStream()
    reference = copy.deepcopy(plain)
    wrapped = FSDP(plain, device_id=torch.device('cpu'), use_orig_params=True,
                   mixed_precision=native_mixed_precision(),
                   auto_wrap_policy=partial(lambda_auto_wrap_policy,
                                            lambda_fn=lambda m: isinstance(m, torch.nn.Linear)))
    ema = ShardEMA(wrapped, decay=.9)
    opt = torch.optim.AdamW(wrapped.parameters(), lr=1e-3)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    x = torch.randn(2, 4, 8)
    for step in range(2):
        opt.zero_grad(); ref_opt.zero_grad()
        for micro in range(2):
            with wrapped.no_sync() if micro == 0 else nullcontext():
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    pred = wrapped(x)
                    ref = reference(x)
                torch.testing.assert_close(pred, ref, msg=f"step={step} micro={micro} rank={rank}")
                (pred.square().mean()/2).backward()
                (ref.square().mean()/2).backward()
        opt.step(); ref_opt.step(); ema.update(wrapped)
        with FSDP.summon_full_params(wrapped):
            for a,b in zip(wrapped.parameters(),reference.parameters()):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        before={n:p.detach().clone() for n,p in wrapped.named_parameters()}
        with ema.apply(wrapped):
            # Production uses EMA only for collective weight export, never forward.
            with FSDP.summon_full_params(wrapped, writeback=False):
                assert all(torch.isfinite(p).all() for p in wrapped.parameters())
        for n,p in wrapped.named_parameters(): torch.testing.assert_close(p,before[n])
    assert ema.num_updates == 2
    print(f'PASS rank={rank}: BF16 autocast, FP32 heads, checkpointing, accumulation, EMA',flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(worker,args=(tmp+'/pg',),nprocs=2,
                                              start_method='fork',join=True)
