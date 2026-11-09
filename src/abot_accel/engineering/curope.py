"""The existing CUDA RoPE2D arithmetic, launched on the current CUDA stream."""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
from abot_recon.modeling.pi3.models.curope import cuRoPE2D


class StreamSafeRoPE2D(cuRoPE2D):
    def __init__(self, original, kernels):
        super().__init__(freq=original.base, F0=original.F0)
        self.kernels = kernels

    def forward(self, tokens, positions):
        x = tokens.transpose(1, 2).contiguous()
        self.kernels.rope_2d(x, positions, self.base, self.F0)
        return x.transpose(1, 2).contiguous()


def install(model):
    source = Path(__file__).parent / 'csrc'
    kernels = load('abot_accel_curope', sources=[str(source/'curope.cpp'), str(source/'kernels.cu')],
                   extra_cuda_cflags=['-O3'], extra_cflags=['-O3'])
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, cuRoPE2D):
                setattr(parent, name, StreamSafeRoPE2D(child, kernels))
