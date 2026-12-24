# Follow-Camera Incremental 3D Point-Cloud Video (`vitb_37blk_278M`)

Generates third-person **smooth follow-camera** showcase videos with **frame-by-frame incremental 3D RGB point-cloud accumulation**, live 3D camera frustum wireframe, trajectory ribbon, faint ground grid, corner input-RGB Picture-in-Picture (PiP), and minimal HUD — **pure NumPy + OpenCV headless rendering** (zero Open3D / PyRender / EGL / X11 dependencies).

## 1. Prerequisites (Weights)

`render_follow_video.py` automatically searches for `vitb_37blk_278m.pt` in:
1. `weights/schur_278m/vitb_37blk_278m.pt`
2. `../ABot-Schur-Ceiling/export_278m/vitb_37blk_278m.pt`

If running on a fresh GPU server, download the weights from the GitHub Release first:
```bash
mkdir -p weights/schur_278m
gh release download schur-vitb-278m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D weights/schur_278m
cd weights/schur_278m && cat vitb_37blk_278m.pt.part* > vitb_37blk_278m.pt && sha256sum -c SHA256SUMS.txt && rm -f vitb_37blk_278m.pt.part*
```

Or load any fine-tuned checkpoint with `--arch configs/schur_278m_arch.json --weights <path/to/model_ema.safetensors>`.

## 2. One-Command GPU Runs (KITTI & 7Scenes)

### KITTI Odometry (default `chase` follow-cam)
```bash
# Recommended showcase sequence: KITTI 07 (1101 frames, closed loop, 7.42m warmup ATE)
bash scripts/run_follow_video_278m.sh \
  --preset kitti --seq 07 \
  --save-cache outputs/video_cache/kitti_07_278m.npz \
  --output outputs/videos/kitti_07_278m_follow.mp4

# Long sequence (e.g. KITTI 00 with stride 2 for a punchy ~2 min video)
bash scripts/run_follow_video_278m.sh \
  --preset kitti --seq 00 --stride 2 \
  --save-cache outputs/video_cache/kitti_00_s2_278m.npz \
  --output outputs/videos/kitti_00_278m_follow.mp4
```

### 7Scenes (default `orbit_follow` elevated 3/4 follow-cam)
```bash
# Chess / Office / Redkitchen / Fire / Heads / Pumpkin / Stairs
bash scripts/run_follow_video_278m.sh \
  --preset 7scenes --scene chess --stride 2 \
  --save-cache outputs/video_cache/7scenes_chess_278m.npz \
  --output outputs/videos/7scenes_chess_278m_follow.mp4

bash scripts/run_follow_video_278m.sh \
  --preset 7scenes --scene office --stride 2 \
  --save-cache outputs/video_cache/7scenes_office_278m.npz \
  --output outputs/videos/7scenes_office_278m_follow.mp4
```

### Custom Image Folder or Fine-Tuned Weights
```bash
bash scripts/run_follow_video_278m.sh \
  --frames /path/to/rgb_frames \
  --arch configs/schur_278m_arch.json \
  --weights outputs/finetune_278m_stage2/epoch_012/model_ema.safetensors \
  --view chase \
  --output outputs/videos/custom_278m_follow.mp4
```

## 3. Instant CPU Re-Rendering from Saved Cache

Once `--save-cache` has written the `.npz` reconstruction file on GPU, you can tweak background theme (`--bg white`), camera distance/height (`--cam-dist`, `--cam-height`), viewpoint (`--view chase` / `orbit_follow`), point size (`--point-size 3`), or resolution on CPU in seconds without re-running the model:

```bash
bash scripts/run_follow_video_278m.sh \
  --from-cache outputs/video_cache/kitti_07_278m.npz \
  --bg white --point-size 2 --end-orbit-frames 60 \
  --output outputs/videos/kitti_07_278m_white.mp4
```

## 4. Useful Tuning Flags

| Flag | Default | Description |
|---|---|---|
| `--view` | `auto` | `chase` (KITTI default: behind-and-above chase cam) or `orbit_follow` (7Scenes default: elevated 3/4 follow with gentle orbit) |
| `--bg` | `dark` | `dark` (showcase slate `#0E1117`) or `white` (paper/slide style) |
| `--point-size` | `2` | Point splat radius (`1`, `2`, or `3` pixels) |
| `--voxel-size` | `auto` | Fixed 3D voxel dedup size in model units (`auto` scales from median depth) |
| `--conf-percentile` | `auto` | Drops bottom `p%` lowest-confidence points (`20` KITTI, `15` 7Scenes) |
| `--edge-rel-thresh` | `0.08` | Depth-discontinuity edge filter to eliminate flying silhouette streaks |
| `--end-orbit-frames` | `40` | Smooth showcase orbit around the completed 3D map at the end (`0` disables) |
| `--save-previews` | `None` | Directory to dump `first` / `mid` / `last` PNG stills alongside the MP4 |
| `--no-wavefront` | off | Turn off the subtle bright highlight on each newly scanned frame's points |
