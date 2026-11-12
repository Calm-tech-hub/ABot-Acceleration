# KITTI / VBR / 7Scenes checkpoint pose evaluation

## Cluster launch

Activate the working ABot inference environment, then install the metric dependency once:

```bash
python -m pip install -r requirements-eval.txt
bash cluster/submit_eval.sh
```

The script requests one GPU via Slurm (`riemann`, `gpu_A6000_1`). Enter:

- Checkpoint directory: a completed `checkpoint-XXXX` from native fine-tuning.
- Dataset: `kitti`, `vbr`, or `7scenes`.
- Data root: the relocated KITTI `dataset/` folder or VBR parent folder.
- Output: a new absolute directory, separate from training outputs.
- Weights: `ema` (default) or `raw`.

This script uses native paged inference, requiring the same FlashInfer and CUDA
dependencies as the original ABot evaluation. A working training environment alone
does not establish paged-inference compatibility. It does not silently switch backends.
The fine-tuned export contains the trained compensation matrices. Evaluation builds
the compressed topology directly from these matrices, then strictly loads the complete
state dictionary. Only the selected EMA/raw export and its `compression.json` are needed;
neither the original compensation file nor the full base weights are loaded.
Missing checkpoint matrices are an error; the loader does not replace them with
untrained initialization values. Training initialization still uses its original files.

## Expected data

```text
KITTI_ROOT/
  sequences/00/image_2/*.png    # all sequences 00..10
  poses/00.txt                 # all GT files 00..10
VBR_ROOT/
  campus_train0_processed_aligned/rgb/*.png
  campus_train0_processed_aligned/camera_pose.txt
  ...
```

VBR uses all seven aligned sequences: campus_train0, campus_train1,
ciampino_train1, colosseo_train0, diag_train0, pincio_train0, spagna_train0.
Use the existing processed/aligned data unchanged. No additional timestamp matching
or frame filtering is performed; image and GT counts must agree.

## Direct invocation

```bash
python -u evaluate.py \
  --checkpoint /shared/outputs/remove18_mix4/checkpoint-0020 \
  --dataset kitti \
  --root /shared/evaluation_data/kitti/dataset \
  --output /shared/eval/remove18_epoch20_kitti_ema
```

Add `--raw` to use `abot_recon.safetensors`; otherwise it uses
`abot_recon_ema.safetensors`. `compression.json` must accompany the weights.
Add `--check-data` for a CPU-only path/count check; this does not read every image.

## Fixed quality protocol

- All frames, stride 1, in filename order; 11 KITTI / 7 VBR scenes.
- Existing ABot preprocessing: width 504, center crop/mean pad to height 280.
- Native BF16 paged streaming, all heads; fresh KV and camera state per scene.
- One Sim(3) alignment per complete trajectory; ATE translation RMSE in meters.
- Adjacent-frame RPE translation RMSE (meters), rotation RMSE (degrees),
  computed after the same alignment using evo; rotation matrices use the original
  SciPy quaternion round-trip before evaluation.
- Macro average: arithmetic mean over scenes, not frame-weighted.
- No loop closure, GT correction, calibration, or test-time fitting of model weights.
- Framewise image loading limits input memory. No FPS claim is made.

The frame lists and all three metrics were checked against the existing remove18
results for all 11 KITTI and 7 VBR scenes. Cluster GPU inference still needs an
actual run; a CPU metric regression is not an end-to-end GPU validation.

## Outputs

- `protocol.json`: checkpoint SHA256, topology, input roots, scene counts and protocol.
- `<scene>.poses.npy`: raw predicted c2w poses, before evaluation alignment.
- `<scene>.json`, `per_scene.csv`: per-scene metrics (written after each scene).
- `summary.json`: generated only after every scene completes successfully.

Existing nonempty output directories are rejected to avoid mixing runs. This first
version does not automatically resume partial evaluations: use a new output directory
to rerun. Preserve partial outputs for inspection if a job fails. Training can run on
other allocated GPUs; do not use this quality runner as a concurrent speed benchmark.

If all per-sequence `metrics.json` files already exist, recover the summary without
rerunning inference: `python evaluate.py --aggregate-only --dataset 7scenes --output /path/to/existing_results`
(use the corresponding dataset name for KITTI/VBR). The expected scene list is read
from `protocol.json`; without it, supply `--expected-scenes N`. Summaries use unique
temporary files and atomic replacement, without requiring shared-filesystem `flock`.

## 7Scenes indoor reconstruction

For **ATE / RPE pose-only** evaluation, select `7scenes`
in the shared launcher, or submit `configs/eval/7scenes_pose.yaml` with
`bash cluster/submit_eval.sh --config-file /absolute/path/7scenes_pose.yaml`.
Only RGB and pose files are required. The YAML template selects all available `seq-*`
folders without needing `TestSplit.txt`; set `seven_scenes_split: test` for official
test splits. See [EVALUATION_7SCENES_POSE.md](EVALUATION_7SCENES_POSE.md).

For native CD/F1 evaluation (not ATE/RPE), use `bash cluster/submit_eval_7scenes.sh`.
See [EVALUATION_7SCENES.md](EVALUATION_7SCENES.md) for data registration, dependencies, checkpoint selection and result paths.
