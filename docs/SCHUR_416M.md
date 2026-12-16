# Dual-Metric Schur Compressed ABot-Recon (`ultra_51blk_416M`)

Pure model-level compression of ABot-Recon (**zero quantization, zero CUDA Graph / runtime engineering hacks**):
- **Architecture**: **51 / 75 blocks**, **416.0M params (-58.4% vs 1000.9M)**
  - `encoder` (`304.4M -> 184.2M`): **24/24 layers retained** + Dual-Metric Schur width compression (`MLP >= 1024`, `Heads >= 8`)
  - `decoder` (`491.3M -> 172.6M + 4.2M BoundaryMap`): **20/36 layers** (`cuts=[[5,6],[8,21]]`) + heterogeneous Schur width compression (Global layers kept at full 16 heads)
  - `point_decoder` (`66.1M -> 12.1M`): **5L -> 2L**, trailing layers algebraically folded into `linear_out` (`0` extra ops/params) + Schur width (`MLP >= 768`)
  - `camera_decoder` (`65.6M -> 30.5M`): **5L -> 4L** (drop `block 1` only) + Schur width (`MLP >= 768`)
  - `conf_decoder` (`66.1M -> 5.0M`): **5L -> 1L**, trailing layers algebraically folded into `linear_out` + Schur width (`MLP=384, 4 heads`)
  - `point_head / camera_head / conf_head` (`7.4M`): untouched

## Pre-Finetune Reference Results (After 28-Min Local 35k-Frame Warmup)

| Metric | `orig_1001M` (75L) | `pruned16_787M` (59L) | `ultra_51blk_416M` (51L) |
|---|---:|---:|---:|
| Params (incl. compensation) | 1000.9M | 786.8M (-21.4%) | **416.0M (-58.4%)** |
| Pure Native Streaming FPS (KITTI 00–10) | 27.78 (1.00×) | ~40.2 (1.45×) | **46.23 (1.66×)** |
| 32-Scene Dev Macro ATE / RPE-r / Depth | 1.000× / 1.000× / 1.000× | 1.113× / 1.148× / 1.357× | 1.232× / **1.115×** / 1.541× |
| KITTI 00–10 Mean ATE (23,201 frames) | 18.34 m | 20.21 m | 26.90 m *(warmup only; target `<=19–20m` after full fine-tuning)* |

## Verified 24 GB RTX 3090 Training Footprint
- Bit-exact stream parity check: `max_pose_diff = 0.000e+00`, `max_pts_diff = 0.000e+00`
- Peak VRAM (Student + Frozen 1.0B `BoundaryTeacher` + 3-way KD + `base_rotation_loss` + `AdamW` + Activation Checkpointing):
  - **Stage 1 (`T=24`, Encoder frozen)**: `15.90 GiB` / 24 GiB
  - **Stage 1 (`T=32`, Encoder frozen)**: `19.54 GiB` / 24 GiB
  - **Stage 2 (`T=24`, Full 416M unfrozen)**: `17.83 GiB` / 24 GiB

## Download Initial Weights from GitHub Release
```bash
mkdir -p weights/schur_416m
gh release download schur-416m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D weights/schur_416m
```
Or download `ultra_51blk_416m.pt` directly from the `schur-416m-weights-v1` release page into `weights/schur_416m/ultra_51blk_416m.pt`.

## Multi-GPU Fine-Tuning (4 / 6 / 8 × RTX 3090 24GB)

### 1. Dry-Run Data Check (0 GPU)
```bash
CHECK_DATA=1 bash cluster/launch_train_416m.sh
```

### 2. Stage 1 (Encoder Frozen, `T=32`, Auto `grad_accum` for Any GPU Count)
```bash
# 4 GPUs (auto grad_accum=6 -> EFF_BS=24)
GPU_IDS=0,1,2,3 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_416m.sh

# 6 GPUs (auto grad_accum=4 -> EFF_BS=24)
GPU_IDS=0,1,2,3,4,5 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_416m.sh

# 8 GPUs (auto grad_accum=4 -> EFF_BS=32)
GPU_IDS=0,1,2,3,4,5,6,7 EFF_BS=32 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_416m.sh
```
*(Add `NUM_FRAMES=24` if any GPU needs extra VRAM margin.)*

### 3. Stage 2 (Unfreeze 184M Encoder @ `1e-6`, `T=24`, Annealed KD)
```bash
STAGE=2 GPU_IDS=0,1,2,3,4,5 EFF_BS=24 \
  STUDENT_CKPT=outputs/finetune_416m_stage1/epoch_020/model_ema.safetensors \
  ARCH_JSON=configs/schur_416m_arch.json \
  TEACHER=weights/base/abot_recon.safetensors \
  bash cluster/launch_train_416m.sh
```

### 4. Optional Stage 3 (`point_decoder + point_head` Only Polish, 0% ATE Impact)
```bash
STAGE=3 GPU_IDS=0,1,2,3 EFF_BS=24 \
  STUDENT_CKPT=outputs/finetune_416m_stage2/epoch_008/model_ema.safetensors \
  ARCH_JSON=configs/schur_416m_arch.json \
  bash cluster/launch_train_416m.sh --epochs 3 --lr 1.0e-6
```

## Loading Trained Checkpoints for Native Streaming Inference
```python
from abot_accel.compression.schur_416m import build_schur_416m

model = build_schur_416m(
    "configs/schur_416m_arch.json",
    weights_path="outputs/finetune_416m_stage2/epoch_008/model_ema.safetensors",
    local_window_frames=12,
    max_frames=22000,
    enable_confidence=True,
    use_paged_kv=True,
    infer_mode="stream",
    device="cuda",
).eval()
```
