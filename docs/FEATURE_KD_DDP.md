# Terminal-feature distillation: single GPU / DDP

The original ABot teacher is frozen, in eval mode, and runs without gradients.
It receives exactly the student's augmented clip (same frames, resolution,
positions, causal attention and 12-frame window). Only its encoder and full
backbone execute; prediction decoders/heads are removed after loading.

KD matches the concatenated final two backbone outputs, before the student's
point/camera decoders. Special and patch tokens are averaged separately and
weighted equally; each MSE is divided by the corresponding teacher mean-square
feature energy (minimum 1e-6). Loss arithmetic is FP32 and teacher targets are
detached. The objective is native ABot GT loss + `feature_kd_weight * KD`.
The console displays total `loss`, unweighted `gt`, and unweighted `kd`.

## Start from original weights + remove18 compensation

Required files under the project root:

```
weights/base/abot_recon.safetensors
weights/pruned_18/compensation.safetensors
```

Edit `configs/train/finetune_18_feature_kd_ddp.yaml`, then launch:

```bash
conda activate pi3Train_dhyao
cd /starmap/nas/workspace/xwx1555005/ABot-Acceleration-main
bash cluster/submit_finetune_18_feature_kd_ddp.sh
```

The launcher asks for nodes, GPUs per node and time limit. One GPU is supported;
multiple GPUs use torchrun + native Accelerate DDP. No FSDP switch is needed.
Do not run the removed `*_fsdp.sh` launcher or use the old `*_fsdp.yaml`.
Remove `distributed_backend` from a manually copied config; that field is gone.

Default settings:

- `student_init: null`, `resume: null`, `auto_resume: false`: no prior fine-tune.
- Seven dataset weights: Waymo 1.0, ScanNet 0.8, TartanAir 0.7, VirtualKITTI2 0.3,
  ScanNet++ 0.5, DL3DV 0.7, ARKitScenes 0.5. ARKitScenes remains camera-only GT.
- 32 frames, 280 x 504, batch size 1 per GPU, accumulation 1.
- 20 epochs x 800 steps; configured peak LR 1e-6; native scheduler unchanged.
- BF16 autocast; native activation checkpointing for all retained backbone layers.
- `feature_kd_weight: 0.1` is a trial starting weight, not a measured optimum.
- Output: `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_mix7_feature_kd_ddp`.
  Use a fresh output directory for a fresh experiment.

Each GPU holds its own student, frozen teacher, gradients, optimizer state and
native EMA. This saves FSDP communication but can use more memory. More GPUs do
not reduce per-GPU model storage. Measure steady-state time after initial compile
and peak memory at the intended frame count; no speed or memory fit is guaranteed.

## Remove16 with the same feature-KD settings

Use `configs/train/finetune_16_feature_kd_ddp.yaml` and:

```bash
bash cluster/submit_finetune_16_feature_kd_ddp.sh
```

This uses **six datasets**: Waymo, ScanNet, TartanAir, VirtualKITTI2, ScanNet++
and DL3DV. ARKitScenes is disabled (`data.arkit.weight: 0`). The remaining
sampling weights and training settings match remove18 feature KD.
The launcher explicitly sets `TRAIN_REMOVED=16`. Required initialization files:

```text
weights/base/abot_recon.safetensors
weights/pruned_16/compensation.safetensors
```

It starts from original weights plus remove16 compensation, with no checkpoint
resume. Output is `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove16_mix6_feature_kd_ddp`;
logs are `logs/finetune16-JOB_ID.out`. All retained backbone layers use activation
checkpointing. This config does not add CPU EMA or change the feature-loss implementation.

## Checkpoints and compatibility

Native DDP checkpoint/EMA save and resume are restored. Exports remain
`checkpoint-XXXX/abot_recon.safetensors` and `abot_recon_ema.safetensors` with
`compression.json`. Teacher weights are not saved in student checkpoints.

Set KD weight to zero to disable the teacher entirely. Single-GPU inference and
existing GT-only configs are unchanged. FSDP optimizer/EMA shards are NOT resumable
in this version. Exported compressed weights may instead be supplied through
`student_init` (with sibling `compression.json`), starting a new optimizer/schedule.

## Verification

CPU unit tests cover token-balanced KD, teacher detachment, gradient routing and
BF16 compensation operands. `tests/ddp_feature_kd_smoke.py` is a synthetic native
trainer test for GT+KD, checkpoint export and resume, with no datasets/weights.
The two-process CPU run passed, including accumulation, frozen-teacher checks,
EMA export and continuation from epoch 2 to epoch 3.
Real ABot CUDA/FlexAttention performance and memory still need cluster validation.
