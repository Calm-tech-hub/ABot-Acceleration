# Remove16: native supervised fine-tuning

Initialization is the calibrated `b16_c05_typed` model, not a previously trained
student. Original decoder indices 5–6 and 8–21 (zero based) are removed; 20 of
36 blocks remain. Two pairs of special/patch linear maps replace those intervals.

## Weights

The compressed initialization is stored as **shared original ABot weights +
remove16 compensation**, not a duplicate full model:

```
weights/base/abot_recon.safetensors
weights/pruned_16/compensation.safetensors
```

Reuse the same base weights already used for remove18. If missing, download and
merge the base shards from [remove18-weights-v1](https://github.com/Calm-tech-hub/ABot-Acceleration/releases/tag/remove18-weights-v1).
The base is original ABot, not an 18-layer model.

Download `remove16-compensation.safetensors` and `SHA256SUMS` from
[remove16-weights-v1](https://github.com/Calm-tech-hub/ABot-Acceleration/releases/tag/remove16-weights-v1).
Verify with `sha256sum -c SHA256SUMS` in the download directory, then place/rename
the weight as `weights/pruned_16/compensation.safetensors`.
This asset is about 16 MiB; no splitting or merging is needed. Do not use the
remove18 compensation file for this model.

## Training

```bash
conda activate pi3Train_dhyao
cd /starmap/nas/workspace/xwx1555005/ABot-Acceleration-main
bash cluster/submit_finetune_16.sh
```

The wrapper sets `TRAIN_REMOVED=16` and `configs/train/finetune_16.yaml`.
The shared launcher now propagates this budget; existing launchers default to 18.
Update `cluster/submit_finetune.sh` and `cluster/launch_node.sh` too when copying
files manually, not only the new YAML/wrapper.

- Waymo / ScanNet / TartanAir / VirtualKITTI2 / ScanNet++ / DL3DV weights:
  1.0 / 1.0 / 0.5 / 0.3 / 0.5 / 0.7.
- Native ABot GT loss only. KD is zero and no teacher is built.
- 32 frames, 280×504, batch size 1 per GPU, accumulation 1.
- 20 epochs × 800 steps; configured peak LR 1e-6; native scheduler and EMA.
- Update retained backbone, compensation and geometry predictors; encoder and
  confidence branch remain frozen. Existing native activation checkpoint policy.
- `student_init: null`, `resume: null`, `auto_resume: false`.
- New output: `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove16_mix6`.
- Logs: `logs/finetune16-<jobid>.out`.

The teacher-free 20-block student is larger than the 18-block student alone;
per-GPU memory and speed need measurement. This change does not modify KD losses.
