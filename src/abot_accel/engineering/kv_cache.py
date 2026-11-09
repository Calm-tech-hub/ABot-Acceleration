"""Active-layer allocation; inherited cache operations remain unchanged."""
import collections
import math
from typing import List
import torch
from torch import Tensor
from abot_recon.modeling.streaming.paged_kv import PagedKVCacheManager, flashinfer, _FLASHINFER_AVAILABLE


class CompactPagedKVCache(PagedKVCacheManager):
    def __init__(
        self,
        *,
        active_layers: frozenset[int],
        num_layers: int,
        tpf: int,
        num_heads: int,
        head_dim: int,
        num_reference_frames: int,
        local_window_frames: int,
        num_summary_tokens: int,
        memory_mode: str,
        max_total_frames: int,
        max_summary_frames: int = 0,
        dtype: torch.dtype,
        device: torch.device,
        force_fp32: bool = False,
        fa3: bool = False,
    ):
        if memory_mode not in ("streaming", "window"):
            raise ValueError(f"memory_mode must be 'streaming' or 'window', got {memory_mode!r}")
        if local_window_frames < 1:
            raise ValueError(f"local_window_frames must be >= 1, got {local_window_frames}")
        if num_reference_frames < 0:
            raise ValueError(f"num_reference_frames must be >= 0, got {num_reference_frames}")
        if num_summary_tokens < 0 or num_summary_tokens > tpf:
            raise ValueError(
                f"num_summary_tokens must be in [0, tpf={tpf}], got {num_summary_tokens}"
            )

        if not force_fp32 and not _FLASHINFER_AVAILABLE:
            raise RuntimeError(
                "flashinfer is not installed. Install with `pip install flashinfer-python` "
                "or pass force_fp32=True for the debug gather+SDPA path."
            )

        self.num_layers = int(num_layers)
        self.tpf = int(tpf)
        self.page_size = int(tpf)  # one full frame per page
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.ka = int(num_reference_frames)
        self.W = int(local_window_frames)  # physical window capacity (includes current)
        self.n_summary = int(num_summary_tokens) if memory_mode == "streaming" else 0
        self.memory_mode = memory_mode
        self.max_summary_frames = max(0, int(max_summary_frames))
        self.device = device
        self.force_fp32 = bool(force_fp32)
        self.storage_dtype = torch.float32 if self.force_fp32 else dtype

        # ── Page pool sizing ────────────────────────────────────────────────
        # reference: ka pages, IDs [0, ka)
        # window recyclable patch pool: exactly W pages, IDs [ka, ka + W).
        # Native append_frame evicts the oldest page before requesting a new one.
        # summary: packs n_summary rows per page; sized for FIFO cap or full clip
        self._n_reference_pages = self.ka
        self._n_recyclable_pages = self.W
        if self.n_summary > 0:
            if self.max_summary_frames > 0:
                pool_summary_frames = self.max_summary_frames
            else:
                pool_summary_frames = max(0, int(max_total_frames) - self.ka - self.W + 1)
            self._n_summary_pages = math.ceil(
                pool_summary_frames * self.n_summary / self.page_size
            ) + 16
        else:
            self._n_summary_pages = 0
        self.max_num_pages = (
            self._n_reference_pages + self._n_recyclable_pages + self._n_summary_pages
        )

        self._reference_id_lo = 0
        self._reference_id_hi = self.ka  # exclusive
        self._recyc_id_lo = self.ka
        self._recyc_id_hi = self.ka + self._n_recyclable_pages
        self._summary_id_lo = self._recyc_id_hi
        self._summary_id_hi = self.max_num_pages

        # ── Physical paged KV cache: one tensor per layer ───────────────────
        # Shape [max_num_pages, 2, page_size, H, D] (NHD layout, K=0, V=1)
        self.kv_caches: List[Tensor | None] = [
            torch.zeros(
                self.max_num_pages, 2, self.page_size, num_heads, head_dim,
                dtype=self.storage_dtype, device=device,
            )
            if layer in active_layers else None
            for layer in range(self.num_layers)
        ]

        # ── Per-layer state (identical across layers, evolved in lockstep) ──
        # Reference: ordered by frame index (0..ka-1)
        self.reference_pages: List[List[int]] = [[] for _ in range(self.num_layers)]
        # Window: ring buffer, leftmost = oldest, rightmost = newest = current
        self.window_pages: List[collections.deque] = [
            collections.deque() for _ in range(self.num_layers)
        ]
        self.free_recyclable: List[List[int]] = [
            list(range(self._recyc_id_lo, self._recyc_id_hi))
            for _ in range(self.num_layers)
        ]
        # Summary: append-only list of page IDs in chronological order
        self.summary_pages: List[List[int]] = [[] for _ in range(self.num_layers)]
        self.free_summary: List[List[int]] = [
            list(range(self._summary_id_lo, self._summary_id_hi))
            for _ in range(self.num_layers)
        ]
        self.summary_token_count: List[int] = [0] * self.num_layers
        self.summary_frame_base: List[int] = [0] * self.num_layers
        self.frame_count: List[int] = [0] * self.num_layers

        # ── FlashInfer wrapper (one, plan reused across layers per step) ───
        if not self.force_fp32:
            self.workspace_buffer = torch.zeros(
                128 * 1024 * 1024, dtype=torch.uint8, device=device
            )
            self.prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace_buffer,
                kv_layout="NHD",
                backend="fa3" if fa3 else "fa2",
            )
        else:
            self.prefill_wrapper = None  # debug path uses gather + SDPA

        self._qo_indptr = torch.tensor(
            [0, self.page_size], dtype=torch.int32, device=device
        )

        # Per-step plan state (set by compute_attention when block_idx == 0)
        self._plan_step_id: int = -1
