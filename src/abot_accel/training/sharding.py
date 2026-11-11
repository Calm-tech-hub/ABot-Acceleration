"""FSDP1 with original-parameter shards and shard-local EMA.

ABot calls global attention via stream_chunk_forward, bypassing block.forward.
Wrap the actually invoked MLP and large Linear modules instead of whole blocks.
"""
from contextlib import contextmanager
import os
import torch
from accelerate import FullyShardedDataParallelPlugin
from abot_recon.training.ema import ModelEMA


def execution_wrap_policy(module, recurse, nonwrapped_numel):
    if recurse:
        return True
    return (module.__class__.__name__ in {"Mlp", "SwiGLUFFN", "SwiGLUFFNFused"}
            or isinstance(module, torch.nn.Linear) and nonwrapped_numel >= 1_000_000)


def native_mixed_precision():
    """Preserve ABot's FP32 islands; autocast controls the BF16 compute regions."""
    from torch.distributed.fsdp import MixedPrecision
    return MixedPrecision(param_dtype=torch.float32, reduce_dtype=torch.float32,
                          buffer_dtype=torch.float32)


def make_fsdp_plugin():
    from torch.distributed.fsdp import FullStateDictConfig, FullOptimStateDictConfig
    os.environ["ACCELERATE_USE_FSDP"] = "true"
    return FullyShardedDataParallelPlugin(
        sharding_strategy="FULL_SHARD", use_orig_params=True,
        # Native heads explicitly disable autocast and consume FP32 features.
        # Keep parameter materialization FP32; Accelerator still autocasts compute.
        mixed_precision_policy=native_mixed_precision(),
        auto_wrap_policy=execution_wrap_policy, sync_module_states=True,
        limit_all_gathers=True, forward_prefetch=False,
        state_dict_type="FULL_STATE_DICT",
        state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
    )


class ShardEMA(ModelEMA):
    """Update original-parameter shards outside forward/backward.

Copy into flat-parameter views; swapping .data would detach FSDP's storage.
Temporary online copies live on CPU, not as another full GPU model.
    This context is for collective state export only, not model.forward: a
    no-grad forward can leave cached full parameters containing EMA values.
    FSDP online validation is deliberately disabled in the training config.
"""
    @contextmanager
    @torch.no_grad()
    def apply(self, model):
        parameters = self._parameters(model)
        backup = {name: parameters[name].detach().cpu().clone() for name in self.param_names}
        try:
            for name in self.param_names:
                parameters[name].copy_(self.shadow[name])
            yield
        finally:
            for name in self.param_names:
                parameters[name].copy_(backup[name])
