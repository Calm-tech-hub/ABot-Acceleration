"""Follow-camera incremental 3D point-cloud showcase video pipeline for ABot-Recon 278M.

Features:
  - One-command presets for KITTI Odometry and 7Scenes, plus arbitrary frame folders.
  - Native streaming PagedKV inference on CUDA with vitb_37blk_278M (277.8M params),
    and automatic CPU fallback (full-mode FP32) for short smoke tests / preview frames.
  - Depth-discontinuity edge filtering, confidence filtering, and vectorized online
    3D voxel deduplication for crisp incremental point clouds.
  - Pure NumPy + OpenCV headless Z-buffer renderer (no Open3D / PyRender / EGL needed)
    with smooth chase / orbit-follow virtual camera, 3D frustum wireframe, trajectory
    ribbon, faint ground grid, corner RGB Picture-in-Picture, and minimal HUD.
  - Two-stage .npz cache support (--save-cache / --from-cache) so GPU inference runs
    once and camera angles / themes / resolutions can be re-rendered on CPU in seconds.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCH_JSON = REPO_ROOT / "configs" / "schur_278m_arch.json"


# ---------------------------------------------------------------------------
# Sequence & weight discovery
# ---------------------------------------------------------------------------

def _natural_key(path: Path) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def list_image_frames(folder: Path) -> List[Path]:
    """List RGB frames in a directory, preferring *.color.png (7Scenes) when present."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {folder}")
    files = [p for p in folder.iterdir() if p.is_file()]
    color_pngs = [p for p in files if p.name.lower().endswith(".color.png")]
    if color_pngs:
        return sorted((p.resolve() for p in color_pngs), key=_natural_key)
    rgb_files = [
        p for p in files
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        and ".depth." not in p.name.lower()
    ]
    return sorted((p.resolve() for p in rgb_files), key=_natural_key)


def _search_existing_dir(candidates: Sequence[Path]) -> Optional[Path]:
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def resolve_sequence_frames(
    *,
    frames: Optional[Path] = None,
    preset: Optional[str] = None,
    seq: str = "07",
    scene: str = "chess",
    data_root: Optional[Path] = None,
    start: int = 0,
    stride: int = 1,
    limit: int = 0,
) -> Tuple[List[Path], str, str]:
    """Resolve input frame paths and return (paths, sequence_label, default_view_mode)."""
    if start < 0:
        raise ValueError("--start must be >= 0")
    if stride < 1:
        raise ValueError("--stride must be >= 1")
    if limit < 0:
        raise ValueError("--limit must be >= 0")

    if frames is not None:
        folder = Path(frames).expanduser().resolve()
        all_paths = list_image_frames(folder)
        label = folder.parent.name if folder.name in ("image_2", "seq-01", "rgb", "images") else folder.name
        default_view = "chase" if folder.name == "image_2" else "orbit_follow"
    elif preset == "kitti":
        seq_str = str(seq).zfill(2) if str(seq).isdigit() else str(seq)
        roots: List[Path] = []
        if data_root is not None:
            dr = Path(data_root).expanduser()
            roots.extend([
                dr / "dataset" / "sequences" / seq_str / "image_2",
                dr / "sequences" / seq_str / "image_2",
                dr / seq_str / "image_2",
                dr / "image_2",
                dr,
            ])
        for base in (REPO_ROOT.parent / "datasets", REPO_ROOT / "datasets", Path.cwd() / "datasets"):
            roots.extend([
                base / "kitti_odometry" / "dataset" / "sequences" / seq_str / "image_2",
                base / "kitti" / "dataset" / "sequences" / seq_str / "image_2",
                base / "kitti_odometry" / "sequences" / seq_str / "image_2",
            ])
        folder = _search_existing_dir(roots)
        if folder is None:
            raise FileNotFoundError(
                f"Could not find KITTI sequence '{seq_str}'. "
                f"Pass --data-root /path/to/kitti_odometry or --frames /path/to/image_2"
            )
        all_paths = list_image_frames(folder)
        label = f"KITTI {seq_str}"
        default_view = "chase"
    elif preset == "7scenes":
        scene_parts = [p for p in str(scene).strip("/").split("/") if p]
        scene_name = scene_parts[0]
        seq_name = scene_parts[1] if len(scene_parts) > 1 else (seq if str(seq).startswith("seq-") else "seq-01")
        roots = []
        if data_root is not None:
            dr = Path(data_root).expanduser()
            roots.extend([
                dr / scene_name / seq_name,
                dr / seq_name,
                dr,
            ])
        for base in (REPO_ROOT.parent / "datasets", REPO_ROOT / "datasets", Path.cwd() / "datasets"):
            roots.extend([
                base / "7scenes" / scene_name / seq_name,
                base / "7Scenes" / scene_name / seq_name,
            ])
        folder = _search_existing_dir(roots)
        if folder is None:
            raise FileNotFoundError(
                f"Could not find 7Scenes '{scene_name}/{seq_name}'. "
                f"Pass --data-root /path/to/7scenes or --frames /path/to/seq-01"
            )
        all_paths = list_image_frames(folder)
        label = f"7Scenes {scene_name} ({seq_name})"
        default_view = "orbit_follow"
    else:
        raise ValueError("Provide either --preset {kitti,7scenes} or --frames /path/to/images")

    sliced = all_paths[start::stride]
    if limit > 0:
        sliced = sliced[:limit]
    if not sliced:
        raise ValueError(f"No RGB frames found after slicing (total={len(all_paths)}, start={start}, stride={stride})")
    return sliced, label, default_view


def resolve_278m_checkpoint(
    ckpt: Optional[Path] = None,
    arch: Optional[Path] = None,
    weights: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Resolve (ckpt_or_arch, weights_path) for build_schur_278m."""
    if weights is not None:
        arch_path = Path(arch).expanduser().resolve() if arch is not None else DEFAULT_ARCH_JSON
        w_path = Path(weights).expanduser().resolve()
        if not arch_path.is_file():
            raise FileNotFoundError(f"Arch JSON not found: {arch_path}")
        if not w_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {w_path}")
        return arch_path, w_path

    if ckpt is not None:
        c_path = Path(ckpt).expanduser().resolve()
        if not c_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {c_path}")
        return c_path, None

    candidates = [
        REPO_ROOT / "weights" / "schur_278m" / "vitb_37blk_278m.pt",
        REPO_ROOT.parent / "ABot-Schur-Ceiling" / "export_278m" / "vitb_37blk_278m.pt",
        REPO_ROOT.parent / "weights" / "schur_278m" / "vitb_37blk_278m.pt",
        Path.cwd() / "weights" / "schur_278m" / "vitb_37blk_278m.pt",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve(), None
    raise FileNotFoundError(
        "Could not auto-locate vitb_37blk_278m.pt. Searched:\n  - "
        + "\n  - ".join(str(c) for c in candidates)
        + "\nPass --ckpt /path/to/vitb_37blk_278m.pt or --arch configs/schur_278m_arch.json --weights /path/to/model_ema.safetensors"
    )


# ---------------------------------------------------------------------------
# Online voxel deduplication & point extraction
# ---------------------------------------------------------------------------

def _depth_edge_mask(depth: np.ndarray, rel_thresh: float) -> np.ndarray:
    """Reject pixels adjacent to sharp depth discontinuities (removes flying streaks)."""
    if rel_thresh <= 0.0:
        return np.ones_like(depth, dtype=bool)
    z = np.maximum(depth, 1e-4)
    dh = np.abs(z[:, 1:] - z[:, :-1]) / np.maximum(np.minimum(z[:, 1:], z[:, :-1]), 1e-4)
    dv = np.abs(z[1:, :] - z[:-1, :]) / np.maximum(np.minimum(z[1:, :], z[:-1, :]), 1e-4)
    good = np.ones_like(depth, dtype=bool)
    bad_h = dh > rel_thresh
    bad_v = dv > rel_thresh
    good[:, :-1] &= ~bad_h
    good[:, 1:] &= ~bad_h
    good[:-1, :] &= ~bad_v
    good[1:, :] &= ~bad_v
    return good


def _pack_voxel_keys(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Vectorized int64 spatial hash for 3D voxel coordinates."""
    q = np.floor(pts / float(voxel_size)).astype(np.int64)
    offset = np.int64(1 << 20)
    mask = np.int64((1 << 21) - 1)
    qx = np.clip(q[:, 0] + offset, 0, mask)
    qy = np.clip(q[:, 1] + offset, 0, mask)
    qz = np.clip(q[:, 2] + offset, 0, mask)
    return (qx << np.int64(42)) | (qy << np.int64(21)) | qz


class IncrementalPointMap:
    """Stores incrementally accumulated world points with online voxel deduplication."""

    def __init__(
        self,
        voxel_size: Optional[float] = None,
        voxel_scale_ratio: float = 0.016,
        max_points: int = 1_500_000,
    ):
        self.voxel_size = voxel_size
        self.voxel_scale_ratio = float(voxel_scale_ratio)
        self.max_points = int(max_points)
        self.seen_voxels: set[int] = set()
        self.xyz_chunks: List[np.ndarray] = []
        self.rgb_chunks: List[np.ndarray] = []
        self.frame_ends: List[int] = []
        self.total_points: int = 0
        self.depth_scale: Optional[float] = None

    def ensure_scale(self, valid_depths: np.ndarray) -> float:
        if self.depth_scale is None:
            if valid_depths.size > 0:
                med = float(np.median(valid_depths))
                self.depth_scale = max(med, 1e-3)
            else:
                self.depth_scale = 1.0
        if self.voxel_size is None:
            self.voxel_size = max(self.depth_scale * self.voxel_scale_ratio, 1e-4)
        return self.depth_scale

    def add_frame(
        self,
        world_pts: np.ndarray,
        local_pts: np.ndarray,
        rgb_u8: np.ndarray,
        conf: Optional[np.ndarray] = None,
        *,
        pixel_step: int = 2,
        min_depth: Optional[float] = None,
        max_depth: Optional[float] = None,
        max_depth_mult: float = 4.0,
        conf_percentile: float = 20.0,
        conf_min: float = 0.05,
        edge_rel_thresh: float = 0.08,
        max_points_per_frame: int = 24000,
    ) -> int:
        """Filter, deduplicate, and append one frame's 3D points."""
        H, W = world_pts.shape[:2]
        depth_full = local_pts[..., 2].astype(np.float32, copy=False)
        finite_full = np.isfinite(depth_full) & (depth_full > 1e-4) & np.all(np.isfinite(world_pts), axis=-1)

        scale = self.ensure_scale(depth_full[finite_full])
        d_min = float(min_depth) if min_depth is not None else 0.06 * scale
        d_max = float(max_depth) if max_depth is not None else float(max_depth_mult) * scale

        edge_ok = _depth_edge_mask(np.where(finite_full, depth_full, 0.0), edge_rel_thresh)
        valid = finite_full & edge_ok & (depth_full >= d_min) & (depth_full <= d_max)

        # Confidence filter (raw logits -> sigmoid probability)
        if conf is not None:
            c = conf.squeeze(-1) if conf.ndim == 3 else conf
            c = np.asarray(c, dtype=np.float32)
            # Clip before exp to avoid overflow
            c_prob = 1.0 / (1.0 + np.exp(-np.clip(c, -20.0, 20.0)))
            valid_c = c_prob[valid]
            if valid_c.size > 0:
                p_thr = float(np.percentile(valid_c, conf_percentile)) if conf_percentile > 0 else 0.0
                thr = max(float(conf_min), p_thr)
                valid &= (c_prob >= thr)

        step = max(int(pixel_step), 1)
        if step > 1:
            valid = valid[::step, ::step]
            pts = world_pts[::step, ::step][valid].astype(np.float32, copy=False)
            cols = rgb_u8[::step, ::step][valid].astype(np.uint8, copy=False)
        else:
            pts = world_pts[valid].astype(np.float32, copy=False)
            cols = rgb_u8[valid].astype(np.uint8, copy=False)

        if pts.shape[0] > max_points_per_frame > 0:
            idx = np.linspace(0, pts.shape[0] - 1, max_points_per_frame, dtype=np.int64)
            pts = pts[idx]
            cols = cols[idx]

        # Voxel deduplication against previously added frames
        if pts.shape[0] > 0 and self.voxel_size and self.voxel_size > 0:
            keys = _pack_voxel_keys(pts, self.voxel_size)
            uniq_keys, first_idx = np.unique(keys, return_index=True)
            pts = pts[first_idx]
            cols = cols[first_idx]
            seen = self.seen_voxels
            keep_mask = np.fromiter((int(k) not in seen for k in uniq_keys), dtype=bool, count=len(uniq_keys))
            if keep_mask.any():
                new_keys = uniq_keys[keep_mask]
                seen.update(int(k) for k in new_keys)
                pts = pts[keep_mask]
                cols = cols[keep_mask]
            else:
                pts = pts[:0]
                cols = cols[:0]

        # Respect global point budget
        remaining = max(0, self.max_points - self.total_points)
        if pts.shape[0] > remaining:
            if remaining == 0:
                pts = pts[:0]
                cols = cols[:0]
            else:
                idx = np.linspace(0, pts.shape[0] - 1, remaining, dtype=np.int64)
                pts = pts[idx]
                cols = cols[idx]

        added = int(pts.shape[0])
        if added > 0:
            self.xyz_chunks.append(pts)
            self.rgb_chunks.append(cols)
            self.total_points += added
        self.frame_ends.append(self.total_points)
        return added

    def finalize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.xyz_chunks:
            xyz = np.concatenate(self.xyz_chunks, axis=0).astype(np.float32, copy=False)
            rgb = np.concatenate(self.rgb_chunks, axis=0).astype(np.uint8, copy=False)
        else:
            xyz = np.zeros((0, 3), dtype=np.float32)
            rgb = np.zeros((0, 3), dtype=np.uint8)
        frame_ends = np.asarray(self.frame_ends, dtype=np.int64)
        return xyz, rgb, frame_ends


# ---------------------------------------------------------------------------
# Reconstruction data container + cache I/O
# ---------------------------------------------------------------------------

@dataclass
class ReconstructionSequence:
    poses: np.ndarray          # [T, 4, 4] float32 C2W
    xyz: np.ndarray            # [M, 3] float32 world points
    rgb: np.ndarray            # [M, 3] uint8 RGB colors
    frame_ends: np.ndarray     # [T] int64 cumulative point count after frame t
    thumbs: np.ndarray         # [T, th, tw, 3] uint8 RGB thumbnails for PiP
    meta: Dict[str, Any]


def save_reconstruction_cache(seq: ReconstructionSequence, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        poses=seq.poses.astype(np.float32),
        xyz=seq.xyz.astype(np.float32),
        rgb=seq.rgb.astype(np.uint8),
        frame_ends=seq.frame_ends.astype(np.int64),
        thumbs=seq.thumbs.astype(np.uint8),
        meta_json=np.array(json.dumps(seq.meta)),
    )
    print(f"[cache] Saved reconstruction cache -> {path} ({seq.poses.shape[0]} frames, {seq.xyz.shape[0]:,} pts)", flush=True)


def load_reconstruction_cache(path: Path) -> ReconstructionSequence:
    data = np.load(path, allow_pickle=False)
    meta_raw = data["meta_json"]
    meta = json.loads(str(meta_raw.item() if hasattr(meta_raw, "item") else meta_raw))
    return ReconstructionSequence(
        poses=data["poses"].astype(np.float32),
        xyz=data["xyz"].astype(np.float32),
        rgb=data["rgb"].astype(np.uint8),
        frame_ends=data["frame_ends"].astype(np.int64),
        thumbs=data["thumbs"].astype(np.uint8),
        meta=meta,
    )


def load_from_run_dir(
    run_dir: Path,
    *,
    pixel_step: int = 2,
    voxel_size: Optional[float] = None,
    voxel_scale_ratio: float = 0.016,
    max_points: int = 1_500_000,
    max_depth_mult: float = 4.0,
    conf_percentile: float = 20.0,
    conf_min: float = 0.05,
    edge_rel_thresh: float = 0.08,
    thumb_width: int = 280,
) -> ReconstructionSequence:
    """Build a ReconstructionSequence from an existing ABot-Acceleration/run.py output folder."""
    run_dir = Path(run_dir).expanduser().resolve()
    poses = np.load(run_dir / "camera_poses.npy").astype(np.float32)
    run_json = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    frame_strs = run_json.get("frames", [])
    geom_dir = run_dir / "geometry"
    if not geom_dir.is_dir():
        raise FileNotFoundError(f"No geometry/ folder in {run_dir}. Re-run run.py with --save-dense-every 1")

    from abot_recon.preprocessing import preprocess_image

    pmap = IncrementalPointMap(
        voxel_size=voxel_size,
        voxel_scale_ratio=voxel_scale_ratio,
        max_points=max_points,
    )
    thumbs: List[np.ndarray] = []
    kept_poses: List[np.ndarray] = []

    geom_files = sorted(geom_dir.glob("*.npz"), key=_natural_key)
    for gpath in tqdm(geom_files, desc="Loading saved geometry", unit="frame"):
        idx = int(gpath.stem)
        if idx >= len(poses):
            continue
        g = np.load(gpath)
        world_pts = g["points"]
        local_pts = g["local_points"]
        conf = g["conf"] if "conf" in g else None
        H, W = world_pts.shape[:2]

        if idx < len(frame_strs) and Path(frame_strs[idx]).is_file():
            with Image.open(frame_strs[idx]) as im:
                tensor, _ = preprocess_image(im, height=H, width=W)
            rgb_u8 = (tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb_u8 = np.full((H, W, 3), 200, dtype=np.uint8)

        pmap.add_frame(
            world_pts,
            local_pts,
            rgb_u8,
            conf,
            pixel_step=pixel_step,
            max_depth_mult=max_depth_mult,
            conf_percentile=conf_percentile,
            conf_min=conf_min,
            edge_rel_thresh=edge_rel_thresh,
        )
        kept_poses.append(poses[idx])
        th = max(1, int(round(thumb_width * H / W)))
        thumbs.append(cv2.resize(rgb_u8, (thumb_width, th), interpolation=cv2.INTER_AREA))

    xyz, rgb, frame_ends = pmap.finalize()
    return ReconstructionSequence(
        poses=np.stack(kept_poses, axis=0).astype(np.float32),
        xyz=xyz,
        rgb=rgb,
        frame_ends=frame_ends,
        thumbs=np.stack(thumbs, axis=0).astype(np.uint8),
        meta={
            "label": run_dir.name,
            "model": run_json.get("variant", "ABot-Recon"),
            "depth_scale": pmap.depth_scale,
            "voxel_size": pmap.voxel_size,
            "num_frames": len(kept_poses),
        },
    )


# ---------------------------------------------------------------------------
# 278M Model Inference (CUDA streaming PagedKV + CPU full-mode fallback)
# ---------------------------------------------------------------------------

def run_278m_inference(
    paths: Sequence[Path],
    *,
    ckpt: Optional[Path] = None,
    arch: Optional[Path] = None,
    weights: Optional[Path] = None,
    device: str = "auto",
    label: str = "Sequence",
    local_window_frames: int = 12,
    height: int = 280,
    width: int = 504,
    pixel_step: int = 2,
    voxel_size: Optional[float] = None,
    voxel_scale_ratio: float = 0.016,
    max_points: int = 1_500_000,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    max_depth_mult: float = 4.0,
    conf_percentile: float = 20.0,
    conf_min: float = 0.05,
    edge_rel_thresh: float = 0.08,
    max_points_per_frame: int = 24000,
    thumb_width: int = 280,
    progress: bool = True,
) -> ReconstructionSequence:
    """Run vitb_37blk_278M inference and build an incremental world point cloud."""
    import torch

    if device == "auto":
        use_cuda = torch.cuda.is_available()
        resolved_device = "cuda" if use_cuda else "cpu"
    else:
        resolved_device = device
        use_cuda = resolved_device.startswith("cuda")
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")

    if not use_cuda:
        os.environ["ABOT_RECON_ROPE2D_BACKEND"] = "torch"
        if len(paths) > 12:
            print(
                f"[warn] Running 278M on CPU with {len(paths)} frames will be very slow. "
                "Use a GPU server for full sequences, or pass --limit 4 for a CPU smoke test.",
                flush=True,
            )

    from abot_recon.preprocessing import iter_preprocessed
    from abot_accel.compression.schur_278m import build_schur_278m

    ckpt_or_arch, weights_path = resolve_278m_checkpoint(ckpt=ckpt, arch=arch, weights=weights)
    print(
        f"[model] Loading vitb_37blk_278M on {resolved_device} "
        f"(ckpt={ckpt_or_arch.name}" + (f", weights={weights_path.name}" if weights_path else "") + ")",
        flush=True,
    )

    t0 = time.perf_counter()
    model = build_schur_278m(
        ckpt_or_arch,
        weights_path=weights_path,
        local_window_frames=int(local_window_frames),
        max_frames=max(22_000, len(paths) + 8),
        enable_confidence=True,
        use_paged_kv=bool(use_cuda),
        infer_mode="stream" if use_cuda else "full",
        trainable_compensation=False,
        device=resolved_device,
    ).eval()
    load_sec = time.perf_counter() - t0
    print(f"[model] Ready in {load_sec:.2f}s (mode={'stream/paged_kv' if use_cuda else 'cpu/full'})", flush=True)

    pmap = IncrementalPointMap(
        voxel_size=voxel_size,
        voxel_scale_ratio=voxel_scale_ratio,
        max_points=max_points,
    )
    poses_list: List[np.ndarray] = []
    thumbs_list: List[np.ndarray] = []
    th = max(1, int(round(thumb_width * height / width)))

    t_inf_start = time.perf_counter()

    if use_cuda:
        model._paged_manager = None
        model._paged_manager_sig = None
        model._ensure_paged_manager(H=height, W=width, dtype=torch.bfloat16, device=torch.device(resolved_device))
        reference = None
        state = None
        stream_iter = tqdm(
            iter_preprocessed(paths, height=height, width=width),
            total=len(paths),
            desc=f"278M stream [{label}]",
            unit="frame",
            dynamic_ncols=True,
            disable=not progress,
        )
        with torch.inference_mode():
            for i, (tensor, _transform) in enumerate(stream_iter):
                rgb_u8 = (tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                frame_gpu = tensor.to(device=resolved_device, dtype=torch.bfloat16, non_blocking=True)[None, None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model._forward_frame_paged(
                        frame_gpu,
                        frame_idx=i,
                        ref_hidden=reference,
                        camera_state=state,
                    )
                reference = pred.get("ref_hidden", reference)
                state = pred.get("camera_state", state)

                pose = pred["camera_poses"][0, 0].float().cpu().numpy()
                world_pts = pred["points"][0, 0].float().cpu().numpy()
                local_pts = pred["local_points"][0, 0].float().cpu().numpy()
                conf = pred["conf"][0, 0].float().cpu().numpy() if pred.get("conf") is not None else None

                poses_list.append(pose)
                thumbs_list.append(cv2.resize(rgb_u8, (thumb_width, th), interpolation=cv2.INTER_AREA))
                pmap.add_frame(
                    world_pts,
                    local_pts,
                    rgb_u8,
                    conf,
                    pixel_step=pixel_step,
                    min_depth=min_depth,
                    max_depth=max_depth,
                    max_depth_mult=max_depth_mult,
                    conf_percentile=conf_percentile,
                    conf_min=conf_min,
                    edge_rel_thresh=edge_rel_thresh,
                    max_points_per_frame=max_points_per_frame,
                )
        torch.cuda.synchronize()
    else:
        # CPU fallback: run full causal forward in FP32 on the (short) sequence
        tensors = []
        rgbs = []
        for tensor, _transform in tqdm(
            iter_preprocessed(paths, height=height, width=width),
            total=len(paths),
            desc="Loading RGB frames (CPU)",
            unit="frame",
            disable=not progress,
        ):
            tensors.append(tensor)
            rgbs.append((tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8))

        batch = torch.stack(tensors, dim=0).unsqueeze(0).to(device=resolved_device, dtype=torch.float32)
        print(f"[cpu] Running causal forward pass on {len(paths)} frames (shape={tuple(batch.shape)})...", flush=True)
        with torch.inference_mode():
            pred = model(
                batch,
                causal_global_attn=True,
                long_sequence_parallel=True,
                streaming_inference=False,
            )

        all_poses = pred["camera_poses"][0].float().cpu().numpy()
        all_world = pred["points"][0].float().cpu().numpy()
        all_local = pred["local_points"][0].float().cpu().numpy()
        all_conf = pred["conf"][0].float().cpu().numpy() if pred.get("conf") is not None else None

        for i in range(len(paths)):
            poses_list.append(all_poses[i])
            thumbs_list.append(cv2.resize(rgbs[i], (thumb_width, th), interpolation=cv2.INTER_AREA))
            pmap.add_frame(
                all_world[i],
                all_local[i],
                rgbs[i],
                all_conf[i] if all_conf is not None else None,
                pixel_step=pixel_step,
                min_depth=min_depth,
                max_depth=max_depth,
                max_depth_mult=max_depth_mult,
                conf_percentile=conf_percentile,
                conf_min=conf_min,
                edge_rel_thresh=edge_rel_thresh,
                max_points_per_frame=max_points_per_frame,
            )

    inf_sec = time.perf_counter() - t_inf_start
    fps_inf = len(paths) / max(inf_sec, 1e-6)
    xyz, rgb, frame_ends = pmap.finalize()
    poses = np.stack(poses_list, axis=0).astype(np.float32)
    thumbs = np.stack(thumbs_list, axis=0).astype(np.uint8)
    print(
        f"[model] Inference done: {len(paths)} frames in {inf_sec:.2f}s ({fps_inf:.2f} FPS), "
        f"accumulated {xyz.shape[0]:,} unique 3D points (voxel={pmap.voxel_size:.4f})",
        flush=True,
    )

    return ReconstructionSequence(
        poses=poses,
        xyz=xyz,
        rgb=rgb,
        frame_ends=frame_ends,
        thumbs=thumbs,
        meta={
            "label": label,
            "model": "vitb_37blk_278M",
            "device": resolved_device,
            "num_frames": len(paths),
            "inference_fps": round(fps_inf, 2),
            "depth_scale": float(pmap.depth_scale or 1.0),
            "voxel_size": float(pmap.voxel_size or 0.02),
            "image_size": [height, width],
        },
    )


# ---------------------------------------------------------------------------
# Virtual Follow-Camera Trajectory & Projection Geometry
# ---------------------------------------------------------------------------

def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6 or not np.isfinite(n):
        return fallback.copy()
    return v / n


def _estimate_world_up(poses: np.ndarray, mode: str) -> np.ndarray:
    """Estimate upright vector in OpenCV world coordinates (+Y is down, so up ~ [0, -1, 0])."""
    default_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if mode == "chase" or len(poses) < 2:
        return default_up
    # Average camera-up (-R[:, 1]) across trajectory, gently regularized toward [0, -1, 0]
    cam_ups = -poses[:, :3, 1].astype(np.float64)
    mean_up = cam_ups.mean(axis=0)
    if np.dot(mean_up, default_up) < 0.2:
        return default_up
    return _normalize(0.7 * mean_up + 0.3 * default_up, default_up)


def _look_at_view_matrix(eye: np.ndarray, target: np.ndarray, world_up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R_w2c, t_w2c) in OpenCV camera convention (+X right, +Y down, +Z forward)."""
    fwd = _normalize(target - eye, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-5:
        alt_up = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(world_up[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, alt_up)
    right = _normalize(right, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    down = _normalize(np.cross(fwd, right), np.array([0.0, 1.0, 0.0], dtype=np.float64))
    # Row vectors of R_w2c are [right; down; fwd]
    R_w2c = np.stack([right, down, fwd], axis=0).astype(np.float32)
    t_w2c = (-R_w2c @ eye.astype(np.float32)).astype(np.float32)
    return R_w2c, t_w2c


def _plan_follow_camera(
    poses: np.ndarray,
    xyz: np.ndarray,
    frame_ends: np.ndarray,
    *,
    view_mode: str = "chase",
    depth_scale: float = 1.0,
    cam_dist: Optional[float] = None,
    cam_height: Optional[float] = None,
    cam_side: Optional[float] = None,
    look_ahead: Optional[float] = None,
    smooth: float = 0.12,
    orbit_deg_per_frame: float = 0.35,
    end_orbit_frames: int = 0,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], np.ndarray, float]:
    """Generate smooth (eye, target, src_frame_idx) virtual camera path.

    Returns:
      - plan: list of (eye[3], target[3], src_frame_idx)
      - world_up: [3] unit vector pointing up
      - scene_unit: reference spatial scale for frustum/grid sizing
    """
    T = len(poses)
    world_up = _estimate_world_up(poses, view_mode)
    centers = poses[:, :3, 3].astype(np.float64)

    # Compute characteristic spatial scale from trajectory span + depth scale
    span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))) if T > 1 else 0.0
    step_dists = np.linalg.norm(np.diff(centers, axis=0), axis=1) if T > 1 else np.array([0.0])
    med_step = float(np.median(step_dists)) if len(step_dists) else 0.0

    if view_mode == "chase":
        scene_unit = max(depth_scale, med_step * 8.0, 0.5)
        dist = float(cam_dist) if cam_dist is not None else 1.25 * scene_unit
        height = float(cam_height) if cam_height is not None else 0.58 * scene_unit
        side = float(cam_side) if cam_side is not None else 0.14 * scene_unit
        ahead = float(look_ahead) if look_ahead is not None else 1.35 * scene_unit
    else:
        scene_unit = max(depth_scale, span * 0.50, 0.5)
        dist = float(cam_dist) if cam_dist is not None else 1.22 * scene_unit
        height = float(cam_height) if cam_height is not None else 0.68 * scene_unit
        side = float(cam_side) if cam_side is not None else 0.0
        ahead = float(look_ahead) if look_ahead is not None else 0.65 * scene_unit

    # Reference horizontal basis from frame 0 forward direction
    f0 = poses[0, :3, 2].astype(np.float64)
    f0_h = f0 - np.dot(f0, world_up) * world_up
    f0_h = _normalize(f0_h, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    r0_h = _normalize(np.cross(f0_h, world_up), np.array([1.0, 0.0, 0.0], dtype=np.float64))

    plan: List[Tuple[np.ndarray, np.ndarray, int]] = []
    sm_eye: Optional[np.ndarray] = None
    sm_tgt: Optional[np.ndarray] = None
    sm_fwd: np.ndarray = f0_h.copy()
    alpha = float(np.clip(smooth, 0.01, 1.0))

    for t in range(T):
        c_pos = centers[t]
        cam_fwd = poses[t, :3, 2].astype(np.float64)
        cam_fwd_h = cam_fwd - np.dot(cam_fwd, world_up) * world_up
        cam_fwd_h = _normalize(cam_fwd_h, sm_fwd)

        # Blend camera optical forward with smoothed motion direction when moving steadily
        if view_mode == "chase" and t > 0:
            vel = centers[t] - centers[max(0, t - 5)]
            vel_h = vel - np.dot(vel, world_up) * world_up
            if np.linalg.norm(vel_h) > max(med_step * 1.5, 1e-3):
                vel_dir = vel_h / np.linalg.norm(vel_h)
                if np.dot(vel_dir, cam_fwd_h) > 0.25:
                    cam_fwd_h = _normalize(0.55 * cam_fwd_h + 0.45 * vel_dir, cam_fwd_h)

        sm_fwd = _normalize((1.0 - alpha) * sm_fwd + alpha * cam_fwd_h, sm_fwd)
        sm_right = _normalize(np.cross(sm_fwd, world_up), r0_h)

        if view_mode == "chase":
            raw_eye = c_pos - dist * sm_fwd + height * world_up + side * sm_right
            raw_tgt = c_pos + ahead * sm_fwd - 0.08 * height * world_up
        else:
            # Smooth elevated 3/4 orbit-follow around live camera + recent scene focus
            end_n = int(frame_ends[t])
            if end_n > 0:
                recent_start = max(0, end_n - 8000)
                recent_pts = xyz[recent_start:end_n]
                focus_pt = np.median(recent_pts[:: max(1, len(recent_pts) // 512)], axis=0).astype(np.float64)
                raw_tgt = 0.45 * (c_pos + ahead * cam_fwd) + 0.55 * focus_pt
            else:
                raw_tgt = c_pos + ahead * cam_fwd

            theta = math.radians(orbit_deg_per_frame * t)
            # Orbit azimuth anchored gently behind the initial camera direction
            orbit_dir = (
                -math.cos(theta) * (0.65 * sm_fwd + 0.35 * f0_h)
                + math.sin(theta) * (0.65 * sm_right + 0.35 * r0_h)
            )
            orbit_dir = orbit_dir - np.dot(orbit_dir, world_up) * world_up
            orbit_dir = _normalize(orbit_dir, -f0_h)
            raw_eye = raw_tgt + dist * orbit_dir + height * world_up

        if sm_eye is None:
            sm_eye = raw_eye.copy()
            sm_tgt = raw_tgt.copy()
        else:
            sm_eye = (1.0 - alpha) * sm_eye + alpha * raw_eye
            sm_tgt = (1.0 - alpha) * sm_tgt + alpha * raw_tgt

        plan.append((sm_eye.copy(), sm_tgt.copy(), t))

    # Optional ending showcase orbit around the completed reconstruction
    if end_orbit_frames > 0 and T > 0 and sm_eye is not None and sm_tgt is not None:
        if xyz.shape[0] > 0:
            sub = xyz[:: max(1, xyz.shape[0] // 4096)]
            final_center = np.median(sub, axis=0).astype(np.float64)
            final_radius = float(np.percentile(np.linalg.norm(sub - final_center, axis=1), 75))
            orbit_r = max(dist, final_radius * 1.65)
            orbit_h = max(height, final_radius * 0.85)
        else:
            final_center = sm_tgt.copy()
            orbit_r = dist
            orbit_h = height

        rel0 = sm_eye - final_center
        rel0_h = rel0 - np.dot(rel0, world_up) * world_up
        base_r = max(float(np.linalg.norm(rel0_h)), orbit_r * 0.5)
        u0 = _normalize(rel0_h, -f0_h)
        v0 = _normalize(np.cross(world_up, u0), r0_h)
        base_h = float(np.dot(rel0, world_up))

        for k in range(1, end_orbit_frames + 1):
            frac = k / float(end_orbit_frames)
            ang = 2.0 * math.pi * 0.55 * frac  # smooth ~200 deg orbit
            cur_r = base_r * (1.0 - min(frac * 2.0, 1.0)) + orbit_r * min(frac * 2.0, 1.0)
            cur_h = base_h * (1.0 - min(frac * 2.0, 1.0)) + orbit_h * min(frac * 2.0, 1.0)
            tgt = sm_tgt * (1.0 - min(frac * 2.5, 1.0)) + final_center * min(frac * 2.5, 1.0)
            eye = tgt + cur_r * (math.cos(ang) * u0 + math.sin(ang) * v0) + cur_h * world_up
            plan.append((eye, tgt, T - 1))

    return plan, world_up, scene_unit


# ---------------------------------------------------------------------------
# Headless Pure-NumPy + OpenCV 3D Renderer
# ---------------------------------------------------------------------------

def _clip_segment_near(
    p0: np.ndarray, p1: np.ndarray, near: float = 0.05
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Clip a 3D line segment in view coordinates against the z = near plane."""
    z0, z1 = float(p0[2]), float(p1[2])
    if z0 < near and z1 < near:
        return None
    if z0 >= near and z1 >= near:
        return p0, p1
    t = (near - z0) / (z1 - z0)
    pm = p0 + t * (p1 - p0)
    return (pm, p1) if z0 < near else (p0, pm)


def _project_cam_pt(p: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[int, int]:
    u = int(round(fx * (p[0] / p[2]) + cx))
    v = int(round(fy * (p[1] / p[2]) + cy))
    return u, v


def _draw_3d_line(
    canvas: np.ndarray,
    a_world: np.ndarray,
    b_world: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    color_bgr: Tuple[int, int, int],
    thickness: int = 2,
    near: float = 0.05,
) -> None:
    pa = R_w2c @ a_world.astype(np.float32) + t_w2c
    pb = R_w2c @ b_world.astype(np.float32) + t_w2c
    clipped = _clip_segment_near(pa, pb, near=near)
    if clipped is None:
        return
    u0, v0 = _project_cam_pt(clipped[0], fx, fy, cx, cy)
    u1, v1 = _project_cam_pt(clipped[1], fx, fy, cx, cy)
    H, W = canvas.shape[:2]
    # Guard against extreme integer overflow when grazing near plane
    lim = max(H, W) * 4
    if max(abs(u0), abs(v0), abs(u1), abs(v1)) > lim:
        return
    cv2.line(canvas, (u0, v0), (u1, v1), color_bgr, thickness, lineType=cv2.LINE_AA)


def _draw_ground_grid(
    canvas: np.ndarray,
    origin: np.ndarray,
    world_up: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    spacing: float,
    half_cells: int,
    color_bgr: Tuple[int, int, int],
) -> None:
    """Draw a subtle world-aligned ground reference grid centered near the live camera."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(np.dot(ref, world_up)) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ax_u = _normalize(ref - np.dot(ref, world_up) * world_up, np.array([1.0, 0.0, 0.0]))
    ax_v = _normalize(np.cross(world_up, ax_u), np.array([0.0, 0.0, 1.0]))

    # Snap grid center to integer multiples of spacing so the grid stays stationary in world space!
    u_c = round(float(np.dot(origin, ax_u)) / spacing) * spacing
    v_c = round(float(np.dot(origin, ax_v)) / spacing) * spacing
    h_c = float(np.dot(origin, world_up))
    base = u_c * ax_u + v_c * ax_v + h_c * world_up

    extent = half_cells * spacing
    for k in range(-half_cells, half_cells + 1):
        off = k * spacing
        p0 = base + off * ax_u - extent * ax_v
        p1 = base + off * ax_u + extent * ax_v
        _draw_3d_line(canvas, p0, p1, R_w2c, t_w2c, fx, fy, cx, cy, color_bgr, thickness=1)

        q0 = base - extent * ax_u + off * ax_v
        q1 = base + extent * ax_u + off * ax_v
        _draw_3d_line(canvas, q0, q1, R_w2c, t_w2c, fx, fy, cx, cy, color_bgr, thickness=1)


def _draw_camera_frustum(
    canvas: np.ndarray,
    pose_c2w: np.ndarray,
    scale: float,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    color_bgr: Tuple[int, int, int],
    accent_bgr: Tuple[int, int, int],
) -> None:
    """Draw a 3D wireframe camera frustum at pose_c2w (OpenCV C2W)."""
    R = pose_c2w[:3, :3].astype(np.float64)
    o = pose_c2w[:3, 3].astype(np.float64)
    z = scale
    w = scale * 0.72
    h = scale * 0.42
    # Local corners: TL, TR, BR, BL (+X right, +Y down, +Z forward)
    corners_local = np.array([
        [-w, -h, z],
        [+w, -h, z],
        [+w, +h, z],
        [-w, +h, z],
    ], dtype=np.float64)
    corners_w = o[None, :] + (corners_local @ R.T)
    up_tip_w = o + (np.array([0.0, -h * 1.45, z], dtype=np.float64) @ R.T)

    # Rays from optical center to 4 image corners
    for c in corners_w:
        _draw_3d_line(canvas, o, c, R_w2c, t_w2c, fx, fy, cx, cy, color_bgr, thickness=2)
    # Image plane rectangle
    for i in range(4):
        _draw_3d_line(canvas, corners_w[i], corners_w[(i + 1) % 4], R_w2c, t_w2c, fx, fy, cx, cy, color_bgr, thickness=2)
    # Top "up" triangle indicator
    _draw_3d_line(canvas, corners_w[0], up_tip_w, R_w2c, t_w2c, fx, fy, cx, cy, accent_bgr, thickness=2)
    _draw_3d_line(canvas, corners_w[1], up_tip_w, R_w2c, t_w2c, fx, fy, cx, cy, accent_bgr, thickness=2)


def _draw_trajectory(
    canvas: np.ndarray,
    centers: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dark_theme: bool,
) -> None:
    """Draw anti-aliased camera trajectory ribbon with smooth start->live color gradient."""
    n = len(centers)
    if n < 2:
        return
    # Subsample slightly if trajectory is huge (> 1000 segments) while always keeping the live tail
    if n > 800:
        idx = np.unique(np.concatenate([np.linspace(0, n - 1, 600, dtype=np.int64), np.arange(max(0, n - 60), n)]))
        pts = centers[idx]
    else:
        pts = centers
    m = len(pts)
    for i in range(m - 1):
        frac = i / max(1, m - 2)
        if dark_theme:
            # Deep electric blue -> bright cyan -> warm amber at live head
            b = int(round(235 * (1.0 - 0.72 * frac)))
            g = int(round(135 + 95 * math.sin(math.pi * frac * 0.85)))
            r = int(round(45 + 210 * (frac ** 1.6)))
        else:
            b = int(round(200 * (1.0 - 0.8 * frac)))
            g = int(round(90 + 60 * (1.0 - frac)))
            r = int(round(35 + 205 * (frac ** 1.2)))
        thick = 3 if frac > 0.85 else 2
        _draw_3d_line(canvas, pts[i], pts[i + 1], R_w2c, t_w2c, fx, fy, cx, cy, (b, g, r), thickness=thick)


def _splat_points_zbuffer(
    canvas: np.ndarray,
    xyz: np.ndarray,
    bgr: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    point_size: int = 2,
    near: float = 0.05,
    far: float = 1e5,
    wavefront_start: Optional[int] = None,
    dark_theme: bool = True,
) -> None:
    """Vectorized painter's-order Z-buffer point splatting onto BGR canvas."""
    if xyz.shape[0] == 0:
        return
    H, W = canvas.shape[:2]

    # Transform to virtual camera coordinates
    pts_cam = xyz @ R_w2c.T + t_w2c[None, :]
    z = pts_cam[:, 2]
    in_z_idx = np.nonzero((z > near) & (z < far) & np.isfinite(z))[0]
    if in_z_idx.size == 0:
        return

    pts_z = pts_cam[in_z_idx]
    z_in = pts_z[:, 2]
    inv_z = 1.0 / z_in
    u_f = fx * pts_z[:, 0] * inv_z + cx
    v_f = fy * pts_z[:, 1] * inv_z + cy

    pad = max(1, int(point_size))
    in_img = (
        np.isfinite(u_f)
        & np.isfinite(v_f)
        & (u_f >= pad)
        & (u_f < W - pad)
        & (v_f >= pad)
        & (v_f < H - pad)
    )
    if not np.any(in_img):
        return

    vis_idx = in_z_idx[in_img]
    z_vis = z_in[in_img]
    u_vis = np.round(u_f[in_img]).astype(np.int32)
    v_vis = np.round(v_f[in_img]).astype(np.int32)

    # Sort far-to-near (painter's order)
    order = np.argsort(z_vis)[::-1]
    sel = vis_idx[order]

    u_s = u_vis[order]
    v_s = v_vis[order]
    c_s = bgr[sel]

    # Subtle live-scan wavefront highlight on points added in the current frame
    if wavefront_start is not None and wavefront_start < xyz.shape[0]:
        is_new = sel >= wavefront_start
        if np.any(is_new):
            c_s = c_s.copy()
            tint = np.array([245, 230, 95], dtype=np.float32) if dark_theme else np.array([220, 140, 20], dtype=np.float32)
            c_s[is_new] = np.clip(0.74 * c_s[is_new].astype(np.float32) + 0.26 * tint, 0, 255).astype(np.uint8)

    ps = int(point_size)
    if ps <= 1:
        canvas[v_s, u_s] = c_s
    elif ps == 2:
        canvas[v_s, u_s] = c_s
        canvas[v_s, u_s + 1] = c_s
        canvas[v_s + 1, u_s] = c_s
        canvas[v_s + 1, u_s + 1] = c_s
    else:
        # 3x3 rounded cross + core splat (fast and crisp)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)):
            canvas[v_s + dy, u_s + dx] = c_s


def _draw_hud_and_pip(
    canvas: np.ndarray,
    *,
    thumb_rgb: Optional[np.ndarray],
    title: str,
    subtitle: str,
    frame_idx: int,
    total_frames: int,
    num_points: int,
    dark_theme: bool,
    show_pip: bool = True,
    show_hud: bool = True,
) -> None:
    H, W = canvas.shape[:2]

    # 1. Corner RGB Picture-in-Picture (top-right)
    if show_pip and thumb_rgb is not None:
        pip_w = max(180, int(round(W * 0.23)))
        th_in, tw_in = thumb_rgb.shape[:2]
        pip_h = max(100, int(round(pip_w * th_in / max(tw_in, 1))))
        pip_bgr = cv2.cvtColor(cv2.resize(thumb_rgb, (pip_w, pip_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        margin = 18
        x0 = W - margin - pip_w
        y0 = margin
        # Subtle shadow / border frame
        border_col = (70, 78, 92) if dark_theme else (180, 185, 195)
        cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + pip_w + 1, y0 + pip_h + 1), border_col, 2)
        canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip_bgr

        # Tiny translucent badge on top-left of PiP
        badge_h = 22
        overlay = canvas[y0 : y0 + badge_h, x0 : x0 + 96].copy()
        cv2.rectangle(canvas, (x0, y0), (x0 + 96, y0 + badge_h), (18, 22, 30), -1)
        cv2.addWeighted(canvas[y0 : y0 + badge_h, x0 : x0 + 96], 0.65, overlay, 0.35, 0, canvas[y0 : y0 + badge_h, x0 : x0 + 96])
        cv2.putText(canvas, "Input RGB", (x0 + 8, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 248), 1, cv2.LINE_AA)

    # 2. Translucent minimal HUD pill (top-left, auto-sized to text)
    if show_hud:
        margin = 18
        pts_str = f"{num_points / 1000.0:.1f}k pts" if num_points >= 1000 else f"{num_points} pts"
        stat_line = f"Frame {frame_idx + 1}/{total_frames}  |  {pts_str}  |  {subtitle}"
        (tw1, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        (tw2, _), _ = cv2.getTextSize(stat_line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        max_pill_w = W - margin * 3 - (max(180, int(round(W * 0.23))) if (show_pip and thumb_rgb is not None) else 0)
        pill_w = min(max(tw1, tw2) + 32, max(280, max_pill_w))
        pill_h = 64
        x0, y0 = margin, margin
        bg_pill = (34, 26, 20) if dark_theme else (250, 247, 245)
        border_col = (88, 72, 62) if dark_theme else (216, 206, 200)
        txt_main = (252, 246, 242) if dark_theme else (36, 28, 24)
        txt_sub = (202, 184, 172) if dark_theme else (108, 92, 82)

        roi = canvas[y0 : y0 + pill_h, x0 : x0 + pill_w].copy()
        cv2.rectangle(canvas, (x0, y0), (x0 + pill_w, y0 + pill_h), bg_pill, -1)
        cv2.addWeighted(canvas[y0 : y0 + pill_h, x0 : x0 + pill_w], 0.78, roi, 0.22, 0, canvas[y0 : y0 + pill_h, x0 : x0 + pill_w])
        cv2.rectangle(canvas, (x0, y0), (x0 + pill_w, y0 + pill_h), border_col, 1)

        cv2.putText(canvas, title, (x0 + 14, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, txt_main, 2, cv2.LINE_AA)
        cv2.putText(canvas, stat_line, (x0 + 14, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_sub, 1, cv2.LINE_AA)

        # Thin progress bar at bottom edge
        prog = (frame_idx + 1) / max(1, total_frames)
        bar_h = 4
        bar_bg = (54, 42, 36) if dark_theme else (232, 224, 218)
        bar_fg = (230, 195, 60) if dark_theme else (210, 110, 30)
        canvas[H - bar_h : H, :] = bar_bg
        canvas[H - bar_h : H, : int(round(W * prog))] = bar_fg


def _try_transcode_h264(mp4_path: Path) -> None:
    """If ffmpeg with libx264 is available on the machine, optimize MP4 for universal browser playback."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    tmp_path = mp4_path.with_suffix(".h264.tmp.mp4")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
        tmp_path.replace(mp4_path)
        print(f"[video] Transcoded to H.264 (yuv420p, faststart) via ffmpeg -> {mp4_path}", flush=True)
    elif tmp_path.exists():
        tmp_path.unlink(missing_ok=True)


def render_follow_video(
    seq: ReconstructionSequence,
    output_mp4: Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: float = 20.0,
    fov_deg: float = 62.0,
    view_mode: str = "chase",
    bg: str = "dark",
    point_size: int = 2,
    cam_dist: Optional[float] = None,
    cam_height: Optional[float] = None,
    cam_side: Optional[float] = None,
    look_ahead: Optional[float] = None,
    smooth: float = 0.12,
    orbit_deg_per_frame: float = 0.35,
    end_orbit_frames: int = 0,
    show_grid: bool = True,
    show_pip: bool = True,
    show_hud: bool = True,
    wavefront: bool = True,
    save_previews_dir: Optional[Path] = None,
    transcode_h264: bool = True,
    progress: bool = True,
) -> Dict[str, Any]:
    """Render an incremental follow-camera 3D point-cloud video to MP4 (+ optional preview PNGs)."""
    output_mp4 = Path(output_mp4).expanduser().resolve()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if save_previews_dir is not None:
        save_previews_dir = Path(save_previews_dir).expanduser().resolve()
        save_previews_dir.mkdir(parents=True, exist_ok=True)

    T = len(seq.poses)
    if T == 0:
        raise ValueError("Cannot render an empty sequence (0 frames)")

    dark_theme = (bg == "dark")
    bg_bgr = np.array([23, 17, 14], dtype=np.uint8) if dark_theme else np.array([248, 246, 244], dtype=np.uint8)
    grid_bgr = (42, 38, 34) if dark_theme else (224, 224, 226)
    frustum_bgr = (240, 215, 75) if dark_theme else (195, 115, 20)
    frustum_up_bgr = (90, 165, 255) if dark_theme else (40, 80, 230)

    depth_scale = float(seq.meta.get("depth_scale", 1.0))
    plan, world_up, scene_unit = _plan_follow_camera(
        seq.poses,
        seq.xyz,
        seq.frame_ends,
        view_mode=view_mode,
        depth_scale=depth_scale,
        cam_dist=cam_dist,
        cam_height=cam_height,
        cam_side=cam_side,
        look_ahead=look_ahead,
        smooth=smooth,
        orbit_deg_per_frame=orbit_deg_per_frame,
        end_orbit_frames=end_orbit_frames,
    )

    # Pre-convert RGB -> BGR once for fast rendering
    bgr_all = seq.rgb[:, ::-1].copy() if seq.rgb.shape[0] > 0 else np.zeros((0, 3), dtype=np.uint8)
    centers_all = seq.poses[:, :3, 3].astype(np.float64)

    # Estimate ground plane height along world_up
    if seq.xyz.shape[0] > 0:
        proj_up = seq.xyz[:: max(1, seq.xyz.shape[0] // 8192)] @ world_up.astype(np.float32)
        ground_h = float(np.percentile(proj_up, 4))
    else:
        ground_h = float(np.min(centers_all @ world_up)) - 0.35 * scene_unit

    grid_spacing = max(scene_unit * 0.45, 0.1)
    frustum_scale = max(scene_unit * (0.20 if view_mode == "chase" else 0.16), 0.05)

    # Virtual camera intrinsics
    fy = 0.5 * height / math.tan(math.radians(fov_deg) * 0.5)
    fx = fy
    cx = width * 0.5
    cy = height * 0.5

    writer = cv2.VideoWriter(str(output_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {output_mp4}")

    title = f"{seq.meta.get('model', 'ABot-Recon 278M')}  |  {seq.meta.get('label', 'Sequence')}"
    subtitle = "Follow-Cam (Chase)" if view_mode == "chase" else "Follow-Cam (Orbit)"

    # Pick representative preview frames to save as PNGs if requested
    total_out = len(plan)
    preview_indices = set()
    if save_previews_dir is not None:
        preview_indices.add(0)
        preview_indices.add(total_out // 2)
        preview_indices.add(total_out - 1)
    saved_previews: List[str] = []

    t_render_start = time.perf_counter()
    canvas = np.empty((height, width, 3), dtype=np.uint8)

    try:
        for out_idx, (eye, target, src_t) in enumerate(
            tqdm(plan, desc="Rendering follow-cam video", unit="frame", dynamic_ncols=True, disable=not progress)
        ):
            canvas[:] = bg_bgr
            R_w2c, t_w2c = _look_at_view_matrix(eye, target, world_up)

            # 1. Faint world ground grid (drawn behind points)
            if show_grid:
                cam_pos = centers_all[src_t]
                grid_origin = cam_pos + (ground_h - float(np.dot(cam_pos, world_up))) * world_up
                _draw_ground_grid(
                    canvas, grid_origin, world_up, R_w2c, t_w2c, fx, fy, cx, cy,
                    spacing=grid_spacing, half_cells=10, color_bgr=grid_bgr,
                )

            # 2. Incremental 3D point cloud up to frame src_t
            end_n = int(seq.frame_ends[src_t])
            prev_n = int(seq.frame_ends[src_t - 1]) if src_t > 0 else 0
            wf_start = prev_n if (wavefront and out_idx < T) else None
            _splat_points_zbuffer(
                canvas,
                seq.xyz[:end_n],
                bgr_all[:end_n],
                R_w2c,
                t_w2c,
                fx,
                fy,
                cx,
                cy,
                point_size=point_size,
                near=max(scene_unit * 0.02, 0.02),
                far=scene_unit * 80.0,
                wavefront_start=wf_start,
                dark_theme=dark_theme,
            )

            # 3. Camera trajectory ribbon up to src_t
            _draw_trajectory(canvas, centers_all[: src_t + 1], R_w2c, t_w2c, fx, fy, cx, cy, dark_theme=dark_theme)

            # 4. Live 3D camera frustum wireframe
            _draw_camera_frustum(
                canvas, seq.poses[src_t], frustum_scale, R_w2c, t_w2c, fx, fy, cx, cy,
                color_bgr=frustum_bgr, accent_bgr=frustum_up_bgr,
            )

            # 5. Corner PiP + HUD
            thumb = seq.thumbs[src_t] if seq.thumbs is not None and src_t < len(seq.thumbs) else None
            _draw_hud_and_pip(
                canvas,
                thumb_rgb=thumb,
                title=title,
                subtitle=subtitle,
                frame_idx=src_t,
                total_frames=T,
                num_points=end_n,
                dark_theme=dark_theme,
                show_pip=show_pip,
                show_hud=show_hud,
            )

            writer.write(canvas)

            if out_idx in preview_indices and save_previews_dir is not None:
                tag = "first" if out_idx == 0 else ("last" if out_idx == total_out - 1 else "mid")
                p_out = save_previews_dir / f"preview_{tag}_f{src_t:04d}.png"
                cv2.imwrite(str(p_out), canvas)
                saved_previews.append(str(p_out))
    finally:
        writer.release()

    if transcode_h264:
        _try_transcode_h264(output_mp4)

    render_sec = time.perf_counter() - t_render_start
    render_fps = total_out / max(render_sec, 1e-6)
    print(
        f"[video] Rendered {total_out} frames ({width}x{height} @ {fps:.1f}fps) in {render_sec:.2f}s "
        f"({render_fps:.1f} render FPS) -> {output_mp4}",
        flush=True,
    )
    return {
        "output_mp4": str(output_mp4),
        "frames_rendered": total_out,
        "source_frames": T,
        "total_points": int(seq.xyz.shape[0]),
        "render_seconds": round(render_sec, 2),
        "render_fps": round(render_fps, 2),
        "previews": saved_previews,
    }
