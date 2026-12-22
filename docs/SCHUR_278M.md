# DINOv2-ViT-B + Dual-Metric Schur Compressed ABot-Recon (`vitb_37blk_278M`)

Pure model-level compression of ABot-Recon (**zero quantization, zero CUDA Graph / runtime engineering hacks**):
- **Architecture**: **37 / 75 blocks (-50.7%)**, **277.8M params (-72.2% vs 1000.9M)**
  - `encoder` (`304.4M -> 87.4M`): Official **12L `DINOv2-ViT-B/14-reg4`** (`86.6M`) + `Linear(768 -> 1024)` bridge (`0.8M`), initialized via FP64 Ridge + 2D multi-domain distillation (`NMSE=0.0265`) and manifold-anchored 3D co-adaptation
  - `decoder` (`491.3M -> 138.1M + 4.2M BoundaryMap`): **18/36 layers** (`r18` Schur cuts) + heterogeneous Dual-Metric Schur width compression (Global layers kept at full 16 heads)
  - `point_decoder` (`66.1M -> 10.5M`): **5L -> 2L**, trailing layers algebraically folded into `linear_out` (`0` extra ops/params) + Schur width (`MLP >= 768`)
  - `camera_decoder` (`65.6M -> 25.2M`): **5L -> 4L** (drop `block 1` only) + Schur width (`MLP >= 768`)
  - `conf_decoder` (`66.1M -> 5.0M`): **5L -> 1L**, trailing layers algebraically folded into `linear_out` + Schur width (`MLP=384, 4 heads`)
  - `point_head / camera_head / conf_head` (`7.4M`): untouched

## Pre-Finetune Reference Results (Local Non-Benchmark Warmup + Stage B2 Booster)

| Metric | `orig_1001M` (75L) | `ultra_51blk_416M` (51L) | `vitb_37blk_278M` (37L) |
|---|---:|---:|---:|
| Params (incl. compensation) | 1000.9M | 416.0M (-58.4%) | **277.8M (-72.2%)** |
| Active Transformer Blocks | 75 | 51 | **37 (-50.7%)** |
| Pure Native Streaming FPS (KITTI 00–10) | 27.78 (1.00×) | 46.23 (1.66×) | **48.83 (1.76×)** |
| 32-Scene Dev Macro ATE / RPE-r / Depth | 0.0519 / 0.443 / 0.0374 | 0.0639 / 0.494 / 0.0576 | **0.0788 / 0.537 / 0.0701** |
| KITTI 00–10 Mean ATE (23,201 frames) | 18.34 m | 26.90 m *(→ 19m after 11-ds FT)* | **32.09 m** *(warmup only, before 11-ds FT!)* |
| KITTI 00–10 Mean RPE-t / RPE-r | — | — | **0.2008 m / 0.1361°** |

Per-sequence KITTI 00–10 warmup ATE (`vitb_37blk_278M`, 0 KITTI training):
`00=53.28m, 01=89.49m, 02=89.31m, 03=3.04m, 04=2.89m, 05=11.42m, 06=13.90m, 07=7.42m, 08=36.73m, 09=36.97m, 10=8.57m`.

## Verified 24 GB RTX 3090 Training Footprint
- Bit-exact stream parity check: `max_pose_diff = 0.000e+00`, `max_pts_diff = 0.000e+00`
- Zero unused trainable gradients (`unused_grad = 0`, 100% DDP safe)
- Peak VRAM (Student + Frozen 1.0B `BoundaryTeacher` + 3-way KD + `base_rotation_loss` + `AdamW` + Activation Checkpointing):
  - **Stage 1 (`T=32`, ViT-B backbone frozen, 186.0M trainable)**: `17.79 GiB` / 24 GiB
  - **Stage 2 (`T=24`, ALL 12L ViT-B unfrozen, 272.6M trainable)**: `15.01 GiB` / 24 GiB
  - **Stage 2 (`T=32`, ALL 12L ViT-B unfrozen, 272.6M trainable)**: `18.70 GiB` / 24 GiB

## Download Initial Weights from GitHub Release
```bash
mkdir -p weights/schur_278m
gh release download schur-vitb-278m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D weights/schur_278m
cd weights/schur_278m && cat vitb_37blk_278m.pt.part* > vitb_37blk_278m.pt && sha256sum -c SHA256SUMS.txt && rm -f vitb_37blk_278m.pt.part*
```

## Multi-GPU Fine-Tuning (4 / 6 / 8 × RTX 3090 24GB)

### 0. Dry-Run Data Check (0 GPU)
```bash
CHECK_DATA=1 bash cluster/launch_train_278m.sh
```

### 1. [Optional, ~2–3h] Stage 0: Fast 2D `ViT-B -> ViT-L` Alignment on Your 11 Datasets
Pre-aligns the 87.4M `DINOv2-ViT-B + bridge` to the frozen 1.0B `ViT-L` on your full 11-dataset image distribution before 3D training:
```bash
STAGE=0 GPU_IDS=0,1,2,3 TEACHER=weights/base/abot_recon.safetensors \
  bash cluster/launch_train_278m.sh --stage0-steps 4000
```
*(Outputs `outputs/finetune_278m_stage1/stage0_vitb_aligned.pt`; pass it as `STUDENT_CKPT=...` into Stage 1, or skip Stage 0 and start Stage 1 directly from `weights/schur_278m/vitb_37blk_278m.pt`.)*

### 2. Stage 1 (ViT-B Backbone Frozen, Bridge + 18L Backbone + 3 Heads Trainable, `T=32`, `17.79 GiB`)
```bash
# 4 GPUs (auto grad_accum=6 -> EFF_BS=24)
GPU_IDS=0,1,2,3 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh

# 6 GPUs (auto grad_accum=4 -> EFF_BS=24)
GPU_IDS=0,1,2,3,4,5 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh

# 8 GPUs (auto grad_accum=4 -> EFF_BS=32)
GPU_IDS=0,1,2,3,4,5,6,7 EFF_BS=32 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh
```

### 3. Stage 2 (Unfreeze ALL 12L `DINOv2-ViT-B` @ `5e-6`, `T=32`, `18.70 GiB`, Annealed KD)
```bash
STAGE=2 GPU_IDS=0,1,2,3,4,5 EFF_BS=24 \
  STUDENT_CKPT=outputs/finetune_278m_stage1/epoch_020/model_ema.safetensors \
  ARCH_JSON=configs/schur_278m_arch.json \
  TEACHER=weights/base/abot_recon.safetensors \
  bash cluster/launch_train_278m.sh
```
*(Add `NUM_FRAMES=24` for `15.01 GiB` peak VRAM if extra headroom is needed.)*

### 4. [Optional] Stage 3 (`point_decoder + point_head` Only Polish, 0% ATE Impact)
```bash
STAGE=3 GPU_IDS=0,1,2,3 EFF_BS=24 \
  STUDENT_CKPT=outputs/finetune_278m_stage2/epoch_012/model_ema.safetensors \
  ARCH_JSON=configs/schur_278m_arch.json \
  TEACHER=weights/base/abot_recon.safetensors \
  bash cluster/launch_train_278m.sh --epochs 3 --lr 1.0e-6
```

## Loading Trained Checkpoints for Native Streaming Inference
```python
from abot_accel.compression.schur_278m import build_schur_278m

model = build_schur_278m(
    "configs/schur_278m_arch.json",
    weights_path="outputs/finetune_278m_stage2/epoch_012/model_ema.safetensors",
    local_window_frames=12,
    max_frames=22000,
    enable_confidence=True,
    use_paged_kv=True,
    infer_mode="stream",
    device="cuda",
).eval()
```
