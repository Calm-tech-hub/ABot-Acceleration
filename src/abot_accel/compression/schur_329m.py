"""Sframe_rot80 (329M) initialization and trained EMA checkpoint loader."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from .schur_278m import build_schur_278m


def build_schur_329m(
    ckpt_or_arch: str | Path | dict,
    *,
    weights_path: str | Path | None = None,
    device: str = "cpu",
    **options,
):
    """Build the 39 active blocks from a standalone .pt or arch + trained weights."""
    state = None
    if isinstance(ckpt_or_arch, dict):
        arch = ckpt_or_arch
    elif Path(ckpt_or_arch).suffix == ".json":
        arch = json.loads(Path(ckpt_or_arch).read_text())
    else:
        obj = torch.load(ckpt_or_arch, map_location="cpu", weights_only=True)
        arch, state = obj["arch"], obj["state_dict"]

    widths = arch.get("encoder_widths", [])
    if len(widths) != 12 or arch.get("bb_cuts") != [[5, 6], [8, 21]]:
        raise ValueError("Expected the 329M 12-layer encoder and cuts 5–6 and 8–21")
    if weights_path is not None:
        if Path(weights_path).suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights_path), device="cpu")
        else:
            payload = torch.load(weights_path, map_location="cpu", weights_only=True)
            state = payload.get("state_dict", payload)

    # Reuse the common ViT-B bridge, boundary maps, head widths and paged KV setup.
    # Rebuild the compressed encoder FFNs before strictly loading any tensors.
    model = build_schur_278m(arch, device="cpu", **options)
    for block, width in zip(model.encoder.blocks, widths, strict=True):
        mlp = block.mlp
        mlp.fc1 = nn.Linear(mlp.fc1.in_features, width)
        mlp.fc2 = nn.Linear(width, mlp.fc2.out_features)

    if state is not None:
        if not options.get("enable_confidence", True):
            state = {k: v for k, v in state.items() if not k.startswith(("conf_decoder.", "conf_head."))}
        model.load_state_dict(state, strict=True)
    return model.to(device)
