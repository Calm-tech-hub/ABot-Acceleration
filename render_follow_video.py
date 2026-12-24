#!/usr/bin/env python3
"""Render a follow-camera incremental 3D point-cloud video using ABot-Recon 278M.

Quick examples:
  # KITTI sequence 07 (auto-discovers dataset & vitb_37blk_278m.pt)
  python render_follow_video.py --preset kitti --seq 07 --output outputs/kitti07_278m.mp4

  # 7Scenes chess (seq-01)
  python render_follow_video.py --preset 7scenes --scene chess --output outputs/7scenes_chess_278m.mp4

  # Save inference cache once on GPU, then re-render different camera views on CPU
  python render_follow_video.py --preset kitti --seq 07 --save-cache outputs/kitti07.npz --output outputs/kitti07_dark.mp4
  python render_follow_video.py --from-cache outputs/kitti07.npz --bg white --view chase --output outputs/kitti07_white.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from abot_accel.follow_video import (
    load_from_run_dir,
    load_reconstruction_cache,
    render_follow_video,
    resolve_sequence_frames,
    run_278m_inference,
    save_reconstruction_cache,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Follow-camera incremental 3D point-cloud video generator for ABot-Recon vitb_37blk_278M",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input source
    src = p.add_argument_group("Input source")
    src.add_argument("--preset", choices=("kitti", "7scenes"), default=None, help="Built-in dataset preset")
    src.add_argument("--seq", type=str, default="07", help="KITTI sequence ID (e.g. 00, 07) or 7Scenes seq (e.g. seq-01)")
    src.add_argument("--scene", type=str, default="chess", help="7Scenes scene name (chess, fire, heads, office, pumpkin, redkitchen, stairs)")
    src.add_argument("--frames", type=Path, default=None, help="Custom folder of RGB images (overrides --preset)")
    src.add_argument("--data-root", type=Path, default=None, help="Optional dataset root override for --preset")
    src.add_argument("--start", type=int, default=0, help="Start frame index")
    src.add_argument("--stride", type=int, default=1, help="Frame sampling stride")
    src.add_argument("--limit", type=int, default=0, help="Max frames to process (0 = full sequence)")
    src.add_argument("--from-cache", type=Path, default=None, help="Skip inference and render directly from a saved .npz cache")
    src.add_argument("--from-run-dir", type=Path, default=None, help="Build video from an existing run.py --save-dense-every output directory")

    # Model checkpoint
    mdl = p.add_argument_group("278M Model")
    mdl.add_argument("--ckpt", type=Path, default=None, help="Standalone vitb_37blk_278m.pt (auto-discovered if omitted)")
    mdl.add_argument("--arch", type=Path, default=None, help="Arch JSON (defaults to configs/schur_278m_arch.json when --weights is set)")
    mdl.add_argument("--weights", type=Path, default=None, help="Optional fine-tuned model_ema.safetensors or .pt state_dict")
    mdl.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"), help="Inference device")
    mdl.add_argument("--local-window-frames", type=int, default=12, help="Streaming PagedKV local window size")

    # Point-cloud accumulation & filtering
    pc = p.add_argument_group("Point-cloud filtering")
    pc.add_argument("--pixel-step", type=int, default=2, help="Spatial subsampling stride on 280x504 predictions")
    pc.add_argument("--voxel-size", type=float, default=None, help="Fixed 3D voxel dedup size (None = auto from depth scale)")
    pc.add_argument("--voxel-scale-ratio", type=float, default=None, help="Auto voxel_size = ratio * median_depth (default: 0.014 kitti, 0.008 7scenes)")
    pc.add_argument("--max-points", type=int, default=1_500_000, help="Global accumulated point budget")
    pc.add_argument("--max-points-per-frame", type=int, default=24000, help="Per-frame candidate point cap before dedup")
    pc.add_argument("--min-depth", type=float, default=None, help="Min camera depth (None = auto)")
    pc.add_argument("--max-depth", type=float, default=None, help="Max camera depth (None = auto)")
    pc.add_argument("--max-depth-mult", type=float, default=None, help="Auto max_depth = mult * median_depth (default: 4.5 kitti, 3.2 7scenes)")
    pc.add_argument("--conf-percentile", type=float, default=None, help="Drop lowest p%% confidence points (default: 20 kitti, 15 7scenes)")
    pc.add_argument("--conf-min", type=float, default=0.05, help="Minimum sigmoid confidence threshold")
    pc.add_argument("--edge-rel-thresh", type=float, default=0.08, help="Depth-jump relative edge filter (0 disables)")

    # Video & virtual camera settings
    vid = p.add_argument_group("Video & follow-camera")
    vid.add_argument("--output", type=Path, required=True, help="Output MP4 video path")
    vid.add_argument("--save-cache", type=Path, default=None, help="Optionally save .npz reconstruction cache for instant re-rendering")
    vid.add_argument("--save-previews", type=Path, default=None, help="Optional folder to save first/mid/last preview PNG frames")
    vid.add_argument("--view", choices=("auto", "chase", "orbit_follow"), default="auto", help="Follow-camera trajectory style")
    vid.add_argument("--bg", choices=("dark", "white"), default="dark", help="Canvas background theme")
    vid.add_argument("--width", type=int, default=1280, help="Video width")
    vid.add_argument("--height", type=int, default=720, help="Video height")
    vid.add_argument("--fps", type=float, default=20.0, help="Output video FPS")
    vid.add_argument("--fov", type=float, default=62.0, help="Virtual follow-camera vertical FOV (degrees)")
    vid.add_argument("--point-size", type=int, default=2, choices=(1, 2, 3), help="Point splat radius in pixels")
    vid.add_argument("--cam-dist", type=float, default=None, help="Follow-camera trailing distance (None = auto)")
    vid.add_argument("--cam-height", type=float, default=None, help="Follow-camera elevation above camera (None = auto)")
    vid.add_argument("--cam-side", type=float, default=None, help="Follow-camera lateral offset (None = auto)")
    vid.add_argument("--look-ahead", type=float, default=None, help="Look-ahead distance along view direction (None = auto)")
    vid.add_argument("--smooth", type=float, default=0.12, help="EMA smoothing factor for virtual camera (smaller = smoother)")
    vid.add_argument("--orbit-deg-per-frame", type=float, default=0.35, help="Gentle azimuth drift in orbit_follow mode")
    vid.add_argument("--end-orbit-frames", type=int, default=40, help="Extra showcase orbit frames after final frame (0 disables)")
    vid.add_argument("--no-grid", action="store_true", help="Disable world ground grid")
    vid.add_argument("--no-pip", action="store_true", help="Disable corner live RGB Picture-in-Picture")
    vid.add_argument("--no-hud", action="store_true", help="Disable top-left HUD & bottom progress bar")
    vid.add_argument("--no-wavefront", action="store_true", help="Disable live-frame scan wavefront highlight")
    vid.add_argument("--no-h264", action="store_true", help="Skip optional ffmpeg H.264 post-transcode")
    vid.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    default_view = "chase"
    if args.from_cache is not None:
        seq = load_reconstruction_cache(args.from_cache)
        label_lower = str(seq.meta.get("label", "")).lower()
        default_view = "chase" if "kitti" in label_lower else "orbit_follow"
    elif args.from_run_dir is not None:
        seq = load_from_run_dir(
            args.from_run_dir,
            pixel_step=args.pixel_step,
            voxel_size=args.voxel_size,
            voxel_scale_ratio=args.voxel_scale_ratio if args.voxel_scale_ratio is not None else 0.018,
            max_points=args.max_points,
            max_depth_mult=args.max_depth_mult if args.max_depth_mult is not None else 4.0,
            conf_percentile=args.conf_percentile if args.conf_percentile is not None else 20.0,
            conf_min=args.conf_min,
            edge_rel_thresh=args.edge_rel_thresh,
        )
        default_view = "chase"
    else:
        paths, label, default_view = resolve_sequence_frames(
            frames=args.frames,
            preset=args.preset,
            seq=args.seq,
            scene=args.scene,
            data_root=args.data_root,
            start=args.start,
            stride=args.stride,
            limit=args.limit,
        )
        is_kitti = (args.preset == "kitti") or (default_view == "chase")
        voxel_ratio = args.voxel_scale_ratio if args.voxel_scale_ratio is not None else (0.014 if is_kitti else 0.008)
        depth_mult = args.max_depth_mult if args.max_depth_mult is not None else (4.5 if is_kitti else 3.2)
        conf_pct = args.conf_percentile if args.conf_percentile is not None else (20.0 if is_kitti else 15.0)

        print(f"[input] {label}: {len(paths)} frames (first={paths[0].name}, last={paths[-1].name})", flush=True)
        seq = run_278m_inference(
            paths,
            ckpt=args.ckpt,
            arch=args.arch,
            weights=args.weights,
            device=args.device,
            label=label,
            local_window_frames=args.local_window_frames,
            pixel_step=args.pixel_step,
            voxel_size=args.voxel_size,
            voxel_scale_ratio=voxel_ratio,
            max_points=args.max_points,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            max_depth_mult=depth_mult,
            conf_percentile=conf_pct,
            conf_min=args.conf_min,
            edge_rel_thresh=args.edge_rel_thresh,
            max_points_per_frame=args.max_points_per_frame,
            progress=not args.quiet,
        )
        if args.save_cache is not None:
            save_reconstruction_cache(seq, args.save_cache)

    view_mode = default_view if args.view == "auto" else args.view
    summary = render_follow_video(
        seq,
        args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fov_deg=args.fov,
        view_mode=view_mode,
        bg=args.bg,
        point_size=args.point_size,
        cam_dist=args.cam_dist,
        cam_height=args.cam_height,
        cam_side=args.cam_side,
        look_ahead=args.look_ahead,
        smooth=args.smooth,
        orbit_deg_per_frame=args.orbit_deg_per_frame,
        end_orbit_frames=args.end_orbit_frames,
        show_grid=not args.no_grid,
        show_pip=not args.no_pip,
        show_hud=not args.no_hud,
        wavefront=not args.no_wavefront,
        save_previews_dir=args.save_previews,
        transcode_h264=not args.no_h264,
        progress=not args.quiet,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
