"""Self-contained builder & loader for ABot-Recon vitb_37blk_278M (37/75 blocks, 277.8M).

Architecture:
  - Encoder (12L, 87.4M): Official DINOv2-ViT-B/14-reg4 (86.6M) + Linear(768 -> 1024) bridge (0.8M)
  - Backbone (18L, 138.1M + 4.2M BoundaryMap): r18 cuts + Dual-Metric Schur width (Global 16 heads)
  - Prediction Decoders (7L, 40.7M): 2L folded Point + 4L Camera (drop blk 1) + 1L folded Conf
  - Final Heads (7.4M): untouched

Zero dependency on Schur calibration tables, covariance caches, or local experiments.
Supports both native streaming PagedKV inference and multi-GPU DDP training.
"""
from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from abot_recon.model import build_released_network
from abot_recon.modeling.streaming.paged_kv import PagedKVCacheManager
from abot_accel.compression.network import CompressedABot


class DropBlock(nn.Module):
    """Zero-op skip block that accepts arbitrary extra kwargs (e.g. xpos=pos)."""

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return x


class BridgedViTBEncoder(nn.Module):
    """12-layer DINOv2-ViT-B/14-reg4 (86.6M) + Linear(768 -> 1024) bridge (0.79M) = 87.4M."""

    def __init__(self, use_registers: bool = True, out_dim: int = 1024):
        super().__init__()
        from abot_recon.modeling.pi3.models.dinov2.hub.backbones import (
            dinov2_vitb14,
            dinov2_vitb14_reg,
        )

        self.use_registers = bool(use_registers)
        self.backbone = (
            dinov2_vitb14_reg(pretrained=False)
            if self.use_registers
            else dinov2_vitb14(pretrained=False)
        )
        if hasattr(self.backbone, "mask_token"):
            del self.backbone.mask_token
        self.proj = nn.Linear(768, out_dim, bias=True)

    @property
    def blocks(self):
        return self.backbone.blocks

    def forward(self, x: torch.Tensor, is_training: bool = True):
        out = self.backbone(x, is_training=True)
        pt = out["x_norm_patchtokens"] if isinstance(out, dict) else out
        return {"x_norm_patchtokens": self.proj(pt)}


def _make_flash_rope_forward(head_dim: int):
    from abot_recon.modeling.pi3.models.layers.attention import _sdpa_flash_ctx, _sdpa_math_ctx

    def forward(
        self,
        x: torch.Tensor,
        attn_bias=None,
        xpos=None,
        attn_mask=None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        B, N, _ = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(B, N, 3, H, head_dim).transpose(1, 3)
        q, k, v = [qkv[:, :, i] for i in range(3)]
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        if self.rope is not None:
            q = self.rope(q, xpos)
            k = self.rope(k, xpos)
        mask = attn_mask if attn_mask is not None else attn_bias
        if q.dtype == torch.bfloat16 and mask is None:
            with _sdpa_flash_ctx():
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        else:
            with _sdpa_math_ctx():
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(B, N, H * head_dim)
        if getattr(self, "use_gate", False):
            out = self._apply_output_gate(x, out)
        out = self.proj(out)
        out = self.proj_drop(out)
        if use_cache:
            return out, past_key_values
        return out

    return forward


def _resize_linear(mod: nn.Linear, out_features: int, in_features: int) -> nn.Linear:
    return nn.Linear(
        in_features,
        out_features,
        bias=(mod.bias is not None),
        device=mod.weight.device,
        dtype=mod.weight.dtype,
    )


def _resize_block(blk: nn.Module, mlp_width: Optional[int], attn_heads: Optional[int]) -> None:
    if mlp_width is not None:
        cur_w = int(blk.mlp.fc1.out_features)
        if cur_w != int(mlp_width):
            blk.mlp.fc1 = _resize_linear(blk.mlp.fc1, int(mlp_width), blk.mlp.fc1.in_features)
            blk.mlp.fc2 = _resize_linear(blk.mlp.fc2, blk.mlp.fc2.out_features, int(mlp_width))

    if attn_heads is not None:
        attn = blk.attn
        cur_h = int(attn.num_heads)
        head_dim = int(attn.head_dim) if hasattr(attn, "head_dim") else int(attn.qkv.in_features // cur_h)
        if cur_h != int(attn_heads):
            new_dim = int(attn_heads) * head_dim
            attn.num_heads = int(attn_heads)
            attn.head_dim = head_dim
            attn.qkv = _resize_linear(attn.qkv, 3 * new_dim, attn.qkv.in_features)
            attn.proj = _resize_linear(attn.proj, attn.proj.out_features, new_dim)
            if hasattr(attn, "gate_proj") and attn.gate_proj is not None:
                attn.gate_proj = _resize_linear(attn.gate_proj, new_dim, attn.gate_proj.in_features)
            attn.forward = types.MethodType(_make_flash_rope_forward(head_dim), attn)


def _is_dropped(blk: nn.Module) -> bool:
    return isinstance(blk, (nn.Identity, DropBlock)) or blk.__class__.__name__ == "DropBlock" or not hasattr(blk, "mlp")


def _iter_downstream_blocks(model: nn.Module):
    for i, blk in enumerate(model.decoder):
        if not _is_dropped(blk):
            yield f"backbone.{i:02d}", blk
    for gname, attr in (("point_dec", "point_decoder"), ("camera_dec", "camera_decoder"), ("conf_dec", "conf_decoder")):
        if not hasattr(model, attr):
            continue
        for i, blk in enumerate(getattr(model, attr).blocks):
            if not _is_dropped(blk):
                yield f"{gname}.{i:02d}", blk


def _patch_paged_manager_head_dim(model: nn.Module) -> None:
    global_heads = None
    global_hdim = 64
    for i, blk in enumerate(model.decoder):
        if _is_dropped(blk):
            continue
        if i % 2 == 1 and hasattr(blk, "attn"):
            global_heads = int(blk.attn.num_heads)
            global_hdim = int(getattr(blk.attn, "head_dim", 64))
            break
    if global_heads is None:
        return

    def _ensure_paged_manager_custom(self, H: int, W: int, dtype: torch.dtype, device: torch.device):
        if not self.use_paged_kv:
            return None
        ps = int(self.patch_size)
        tpf = int(self.patch_start_idx) + (H // ps) * (W // ps)
        sig = (tpf, dtype, device, global_heads, global_hdim, self.local_window_frames)
        if self._paged_manager is not None and self._paged_manager_sig == sig:
            return self._paged_manager
        self._paged_manager = getattr(self, "paged_manager_factory", PagedKVCacheManager)(
            num_layers=int(self.num_global_decoder_blocks),
            tpf=tpf,
            num_heads=global_heads,
            head_dim=global_hdim,
            num_reference_frames=0,
            local_window_frames=int(self.local_window_frames),
            num_summary_tokens=0,
            memory_mode="window",
            max_total_frames=int(self.paged_max_total_frames),
            max_summary_frames=0,
            dtype=dtype,
            device=device,
            force_fp32=bool(self.paged_force_fp32),
            fa3=bool(getattr(self, "paged_fa3", False)),
        )
        self._paged_manager_sig = sig
        return self._paged_manager

    model._ensure_paged_manager = types.MethodType(_ensure_paged_manager_custom, model)


def extract_arch_spec_278m(model: nn.Module, bb_cuts: List[Tuple[int, int]]) -> Dict[str, Any]:
    removed_decoders: Dict[str, List[int]] = {}
    for gname, attr in (("point_dec", "point_decoder"), ("camera_dec", "camera_decoder"), ("conf_dec", "conf_decoder")):
        removed_decoders[gname] = [
            i for i, blk in enumerate(getattr(model, attr).blocks) if _is_dropped(blk)
        ]
    mlp_widths: Dict[str, int] = {}
    attn_heads: Dict[str, int] = {}
    for name, blk in _iter_downstream_blocks(model):
        mlp_widths[name] = int(blk.mlp.fc1.out_features)
        attn_heads[name] = int(blk.attn.num_heads)
    return {
        "format_version": 1,
        "name": "vitb_37blk_278M",
        "encoder_type": "dinov2_vitb14_reg_bridged",
        "encoder_use_registers": bool(getattr(model.encoder, "use_registers", True)),
        "bb_cuts": [list(c) for c in bb_cuts],
        "patch_start": 5,
        "removed_decoders": removed_decoders,
        "mlp_widths": mlp_widths,
        "attn_heads": attn_heads,
    }


def build_schur_278m(
    ckpt_or_arch: str | Path | Dict[str, Any],
    *,
    weights_path: Optional[str | Path] = None,
    local_window_frames: int = 12,
    max_frames: int = 22_000,
    enable_confidence: bool = True,
    use_paged_kv: bool = False,
    infer_mode: str = "full",
    use_chunk_flex_attention: bool = False,
    use_chunk_flex_compile: bool = False,
    activation_checkpointing: bool = False,
    trainable_compensation: bool = True,
    device: str = "cpu",
) -> CompressedABot:
    """Build vitb_37blk_278M directly from a standalone checkpoint or arch JSON."""
    state_dict = None
    if isinstance(ckpt_or_arch, dict):
        arch = ckpt_or_arch
    else:
        p = Path(ckpt_or_arch)
        if p.suffix == ".json":
            arch = json.loads(p.read_text())
        else:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            arch = payload["arch"]
            state_dict = payload["state_dict"]

    if weights_path is not None:
        wp = Path(weights_path)
        if wp.suffix == ".safetensors":
            from safetensors.torch import load_file
            state_dict = load_file(str(wp), device="cpu")
        else:
            payload = torch.load(wp, map_location="cpu", weights_only=False)
            state_dict = payload.get("state_dict", payload)

    model = build_released_network(
        network_class=CompressedABot,
        local_window_frames=int(local_window_frames),
        max_frames=int(max_frames),
        enable_confidence=bool(enable_confidence),
        use_paged_kv=bool(use_paged_kv),
        infer_mode=str(infer_mode),
        use_chunk_flex_attention=bool(use_chunk_flex_attention),
        use_chunk_flex_compile=bool(use_chunk_flex_compile),
    )

    # 1. Swap Encoder to 12L Bridged DINOv2-ViT-B/14-reg4 (87.4M)
    model.encoder = BridgedViTBEncoder(
        use_registers=bool(arch.get("encoder_use_registers", True)),
        out_dim=1024,
    )

    # 2. Backbone cuts & placeholder BoundaryMap
    cuts = [tuple(c) for c in arch["bb_cuts"]]
    dim = int(model.decoder[0].mlp.fc1.in_features)
    eye = torch.eye(dim, dtype=torch.float32)
    mats = {b: [eye.clone(), eye.clone()] for _, b in cuts}
    model.configure_compression(cuts, mats)
    if trainable_compensation:
        model.prepare_for_training()
    else:
        for idx in model.removed_blocks:
            model.decoder[idx] = nn.Identity()

    # 3. Prediction Decoder block drops
    for gname, attr in (("point_dec", "point_decoder"), ("camera_dec", "camera_decoder"), ("conf_dec", "conf_decoder")):
        if not hasattr(model, attr):
            continue
        dec = getattr(model, attr)
        for idx in arch.get("removed_decoders", {}).get(gname, []):
            dec.blocks[idx] = DropBlock()

    # 4. Heterogeneous downstream MLP widths & Attention head counts
    mlp_widths = arch["mlp_widths"]
    attn_heads = arch["attn_heads"]
    for name, blk in _iter_downstream_blocks(model):
        _resize_block(blk, mlp_widths.get(name), attn_heads.get(name))

    # 5. Patch PagedKV manager for streaming inference
    _patch_paged_manager_head_dim(model)

    # 6. Load weights
    if state_dict is not None:
        if not enable_confidence:
            state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith(("conf_decoder.", "conf_head."))
            }
        clean_sd = {k: v.detach().clone() for k, v in state_dict.items()}
        model.load_state_dict(clean_sd, strict=True)

    if activation_checkpointing:
        model.num_dec_blk_not_to_checkpoint = 0

    return model.to(device)
