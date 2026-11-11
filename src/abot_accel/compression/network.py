"""Block removal and boundary compensation, independent of execution optimization."""
from typing import List, Tuple
import torch
from abot_recon.modeling.streaming.network import ABotReconNetwork
from abot_recon.modeling.streaming.attention import StreamingFlashAttention


class BoundaryMap(torch.nn.Module):
    def __init__(self, special, patch, patch_start):
        super().__init__()
        self.register_buffer("special", special.float())
        self.register_buffer("patch", patch.float())
        self.patch_start = patch_start

    def forward(self, hidden):
        # FSDP may materialize parameters in BF16; both operands must be FP32.
        # Casts stay in autograd and do not change parameter/shard storage.
        with torch.autocast("cuda", enabled=False):
            return torch.cat((
                hidden[:, :self.patch_start].float() @ self.special.float(),
                hidden[:, self.patch_start:].float() @ self.patch.float(),
            ), dim=1).to(hidden.dtype)


class CompressedABot(ABotReconNetwork):
    def set_local_window_frames(self, w: int) -> None:
        """Update retained temporal attention blocks; removed blocks are Identity."""
        self.local_window_frames = max(int(w), 1)
        for block in self.decoder[1::2]:
            if isinstance(block, torch.nn.Identity):
                continue
            if isinstance(block.attn, StreamingFlashAttention):
                block.attn.local_window_frames = self.local_window_frames

    def configure_compression(self, cuts, matrices):
        self.removed_blocks = frozenset(i for a, b in cuts for i in range(a, b + 1))
        if self.removed_blocks & {0, 1, 34, 35}:
            raise ValueError("Keep the first global planner and final two head inputs")
        device = next(self.parameters()).device
        self.compensation = torch.nn.ModuleDict({
            str(b): BoundaryMap(matrices[b][0], matrices[b][1], self.patch_start_idx).to(device)
            for a, b in cuts
        })
        self._paged_manager = None
        self._paged_manager_sig = None

    def prepare_for_training(self):
        """Release removed parameters and optimize the existing boundary maps."""
        for index in self.removed_blocks:
            self.decoder[index] = torch.nn.Identity()
        for mapping in self.compensation.values():
            for name in ("special", "patch"):
                value = mapping._buffers.pop(name)
                mapping.register_parameter(name, torch.nn.Parameter(value))

    def _decoder_override(self, index, hidden, batch_frames, tokens_per_frame):
        if index not in self.removed_blocks:
            return None
        # Apply each token map per FRAME, including after a global-layout block.
        hidden = hidden.reshape(batch_frames, tokens_per_frame, -1)
        if str(index) in self.compensation:
            hidden = self.compensation[str(index)](hidden)
        return hidden

    def decode(self, *args, **kwargs):
        if not kwargs.get("long_sequence_parallel", False):
            raise ValueError("Compressed decode requires long_sequence_parallel=True")
        return super().decode(*args, **kwargs)

    def _decode_paged(
        self,
        hidden: torch.Tensor,
        *,
        H: int,
        W: int,
        frame_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-frame decode (N=1, B=1) using paged KV for global layers.

        Mirrors the ``long_sequence_parallel=True, streaming_inference=True``
        slice of ``decode()`` for B=N=1, replacing the global ``stream_chunk_forward``
        with ``StreamingFlashAttention.paged_stream_forward``.

        Returns:
            (fused_hidden, pos): ``fused`` is the cat of the last two decoder
            layers' outputs along the channel dim (matches ``decode()``).
        """
        manager = self._paged_manager
        if manager is None:
            raise RuntimeError("paged manager not initialised; call _ensure_paged_manager first")

        B = 1
        BN, hw_enc, _ = hidden.shape
        if BN != B:
            raise ValueError(f"_decode_paged requires B=N=1; got hidden batch={BN}")

        # Prepend register tokens → hidden shape (1, tpf, C)
        register_token = self.register_token.repeat(B, 1, 1, 1).reshape(
            B, *self.register_token.shape[-2:]
        )
        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]

        # Position grid (same layout as decode()): (1, tpf, 2) for pi3_2d
        if self.pos_type.startswith("rope"):
            pos = self.position_getter(B, H // self.patch_size, W // self.patch_size, hidden.device)
        else:
            pos = None
        if pos is not None and self.patch_start_idx > 0:
            pos = pos + 1
            pos_special = torch.zeros(
                B, self.patch_start_idx, 2, device=hidden.device, dtype=pos.dtype
            )
            pos = torch.cat([pos_special, pos], dim=1)
        # pos shape: (1, tpf, 2)

        final_output: List[torch.Tensor] = []
        global_blk_idx = 0
        n_layers = len(self.decoder)

        for i in range(n_layers):
            if i in self.removed_blocks:
                if i % 2:
                    global_blk_idx += 1
                if str(i) in self.compensation:
                    hidden = self.compensation[str(i)](hidden)
                continue
            blk = self.decoder[i]
            if i % 2 == 0:
                # Local attention: standard block call, hidden in (B*N, hw, C) = (1, tpf, C)
                hidden = blk(
                    hidden,
                    xpos=pos,
                    attn_mask=None,
                    past_key_values=None,
                    use_cache=False,
                )
            else:
                # Global attention via paged KV manager.
                if not isinstance(blk.attn, StreamingFlashAttention):
                    raise TypeError(
                        f"Expected StreamingFlashAttention at decoder[{i}], "
                        f"got {type(blk.attn).__name__}"
                    )
                x_norm = blk.norm1(hidden)
                attn_out = blk.attn.paged_stream_forward(
                    x_norm,
                    pos_q=pos,
                    manager=manager,
                    layer_idx=global_blk_idx,
                    frame_idx=int(frame_idx),
                    image_hw=(H, W),
                    patch_start_idx=int(self.patch_start_idx),
                )
                hidden = hidden + blk.ls1(attn_out)
                hidden = hidden + blk.ls2(blk.mlp(blk.norm2(hidden)))
                global_blk_idx += 1

            if i + 1 in (n_layers - 1, n_layers):
                final_output.append(hidden.reshape(B, hw, -1))

        fused = torch.cat([final_output[0], final_output[1]], dim=-1)
        return fused, pos

