# Terminal-feature distillation with FSDP

This is an opt-in training path. Existing YAMLs remain DDP with no KD.

## Objective

The frozen **original ABot** consumes exactly the student's augmented image clip,
with the same frame order, RoPE indices, causal mask and 12-frame window. Its
encoder and full 36-layer backbone produce the concatenated final two layer
outputs, before camera/point decoders. Teacher heads are not executed or kept on GPU.
The teacher uses `eval()` and `no_grad()`; it is not attached to the student,
optimizer, EMA or saved checkpoint. No teacher KV is injected into the student.

The native GT loss remains unchanged. KD is the equal-weight mean of special-token
and patch-token MSE, each divided by its teacher feature mean-square energy
(clamped at 1e-6). Features/loss arithmetic are FP32; teacher targets are detached.
Console reports total `loss`, unweighted `gt` and unweighted `kd`.

## Configuration

`configs/train/finetune_18_feature_kd_fsdp.yaml` uses the seven-dataset mix, 32-frame
clips, a separate output directory, and the original training update scope.
Sampling weights: Waymo 1.0, ScanNet 0.8, TartanAir 0.7, VirtualKITTI2 0.3,
ScanNet++ 0.5, DL3DV 0.7, ARKitScenes 0.5. ARKitScenes explicitly uses
`camera_only: true`; its depth is not used as dense GT. The output directory is
`/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_mix7_feature_kd_fsdp`.

`feature_kd_weight: 0.1` is an initial trial, **not a validated optimum**.
Use the same initialization, data settings and schedule for a GT-only control.

Set these paths **before submission**:

- `feature_kd_teacher`: original, uncompressed ABot safetensors.
- `pretrained`: base ABot safetensors used to build the compressed student.
- `student_init`: exported compressed student safetensors, with its sibling
  `compression.json`, when starting from an already fine-tuned checkpoint.
  Default `null` starts from base ABot + remove18 compensation, NOT a prior run.
- `output_dir`: new shared NAS directory. Do not reuse an old DDP run directory.

Launch from the project root in the working training environment:

```bash
bash cluster/submit_finetune_18_feature_kd_fsdp.sh
```

The existing Slurm/torchrun launcher asks for nodes, GPUs per node and time limit.
Use at least two allocated GPUs. Existing environment requirements include
`accelerate==1.2.1`; do not upgrade the shared environment indiscriminately.

## Sharding and persistence

- Student weight materialization, buffers and gradient reduction remain FP32.
  Native BF16 autocast still accelerates supported operations. ABot's point/pose
  heads explicitly disable autocast and must consume FP32 weights. This uses more
  all-gather bandwidth than BF16 parameter sharding, but preserves native semantics.
- Student: FSDP1 FULL_SHARD with `use_orig_params=True`, including mixed frozen
  and trainable parameters. No CPU parameter offload.
- ABot global layers call `stream_chunk_forward` rather than `block.forward`.
  Therefore actual MLP and large Linear forward boundaries are wrapped; wrapping
  the whole global block would bypass required FSDP hooks. This finer granularity
  may increase communication and needs GPU measurement.
- Native non-reentrant activation checkpointing is enabled for every retained
  backbone layer. Teacher forward is not checkpointed and remains replicated.
- EMA stores local parameter shards only. Applying EMA copies into FSDP views,
  never swaps `.data` away from flat-parameter storage.
- Full online and EMA safetensors are exported on rank 0, with **all ranks** taking
  part in weight gathering. The existing evaluation loader can load these exports.
- Trainer state uses Accelerate's full-state checkpoint format. EMA resume files
  are `ema_rank<N>.pt`. Exact resume requires the same GPU count and wrapping policy.
- Switching DDP/FSDP or GPU count: initialize from exported `student_init` and start
  a new optimizer/schedule. Do not use `resume` for this conversion.
- In-training streaming validation is disabled for FSDP because the native stream
  evaluator bypasses the root forward. Evaluate exported weights separately.

## Verification and rollout

CPU tests pass for KD token balance, teacher detachment, student gradients, shape
checks, EMA storage preservation/restore, existing compression and causal masks.
A two-process CPU FSDP test also passed shard EMA update/apply/restore.
A spawn-based CPU test was killed with SIGKILL; a fork-based run completed.
No CUDA device is visible in the implementation environment: real ABot FSDP,
BF16/Flex kernels, distributed checkpoint round-trip and multi-node training are
**not yet GPU-validated**. Do not start a long run before the following checks.

Inside a two-GPU allocation, run the small checkpoint test on a new shared path:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/fsdp_checkpoint_smoke.py --output /shared/NAS/new-feature-kd-smoke
```

It checks mixed freezing, sharding, gradient update, EMA export, online weight
restoration, strict loading of exports and resume. Next use a copy of the real
YAML for a short ABot run (e.g. 2 epochs × 4 steps, 4 frames, separate output);
confirm finite KD/GT/gradients, checkpoint export, resume and evaluation before
restoring the intended clip length and training duration. GPU memory and speed
must be measured; adding a teacher can still increase peak memory despite FSDP.

### Additional compatibility audit

- Fixed FP32 compensation operands when FSDP materializes BF16 parameters.
- Preserved FP32 parameter materialization for native point/pose heads, rather
  than forcing these numerically sensitive heads into BF16.
- YAML `distributed_backend: ddp` overrides inherited `ACCELERATE_USE_FSDP`.
- `python tests/fsdp_cpu_regression.py`: two CPU ranks, BF16 autocast/FP32 head,
  activation checkpointing, accumulation, online updates vs unsharded reference,
  and EMA state export followed by further updates.
- `python tests/checkpoint_cpu_smoke.py`: atomic online/EMA exports, online weight
  restoration, scheduler/optimizer/EMA resume and the DDP environment override.
- These CPU regressions passed locally. CUDA/NCCL/FlexAttention and real ABot
  multi-GPU checkpoint validation still require the cluster smoke test above.
