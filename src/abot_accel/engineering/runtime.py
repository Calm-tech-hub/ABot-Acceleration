"""Opt-in validated b16 execution: storage, scheduling and fused layout only."""
from functools import partial
from pathlib import Path
import gc
import json
import torch
from .kv_cache import CompactPagedKVCache
from .parallel_heads import ParallelHeads
from .graph import FullFrameGraph
from .rope_layout import fused
from .curope import install as install_stream_safe_rope


class RemovedBlock(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError('A removed decoder block must never execute')


@torch.inference_mode()
def enable(model, plan):
    dtype_plan = json.loads((Path(__file__).parent / 'dtype_b16.json').read_text())
    if [list(c) for c in plan.cuts] != dtype_plan['cuts']:
        raise ValueError('This execution profile belongs to the validated b16 configuration')
    if model.training or model._paged_manager is not None:
        raise ValueError('Install the inference backend before creating a KV cache')
    for i in sorted(model.removed_blocks):
        model.decoder[i] = RemovedBlock()
    active = frozenset(i // 2 for i in range(36) if i % 2 and i not in model.removed_blocks)
    model.paged_manager_factory = partial(CompactPagedKVCache, active_layers=active)
    for name in dtype_plan['bf16_only_modules']:
        for parameter in model.get_submodule(name).parameters(recurse=False):
            parameter.data = parameter.detach().to(torch.bfloat16)
    model.cuda()
    # Match the GPU-native construction of the nonpersistent float64 frequencies.
    rope = model.rope3d_embed
    with torch.device('cuda'):
        rope.freqs = type(rope)(attention_head_dim=rope.attention_head_dim,
            patch_size=(1, model.patch_size, model.patch_size), max_seq_len=rope.max_seq_len,
            theta=10000.0, fhw_dim=rope.fhw_dim).freqs
    rope.clear_forward_freqs_cache()
    install_stream_safe_rope(model)
    from abot_recon.modeling.streaming.attention import StreamingFlashAttention
    for module in model.modules():
        if isinstance(module, StreamingFlashAttention):
            module.rotary_impl = fused
    model._ensure_paged_manager(H=280, W=504, dtype=torch.bfloat16, device=torch.device('cuda:0'))
    model._decode_prediction_features = ParallelHeads(model)
    graph = FullFrameGraph(model)
    model._optimized_graph = graph
    gc.collect()
    torch.cuda.empty_cache()
    return {'backend': 'optimized', 'active_global_layers': sorted(active), 'pages_per_layer': 12,
            'parameter_bytes': sum(p.numel()*p.element_size() for p in model.parameters()),
            'kv_bytes': sum(t.numel()*t.element_size() for t in model._paged_manager.kv_caches if t is not None),
            'workspace_policy': 'native fixed allocation', 'dtype_profile': 'dtype_b16.json'}
