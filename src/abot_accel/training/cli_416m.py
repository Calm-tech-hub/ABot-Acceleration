"""Multi-GPU DDP training entrypoint for ABot-Recon ultra_51blk_416M.

Works with ANY GPU count (e.g. 4, 6, 8 x RTX 3090 24GB) via torchrun / accelerate,
directly reusing ABot-Recon's native data loaders, Pi3Loss, EMA, and BoundaryTeacher KD.

Stages:
  --stage 1 : Freeze 184M Encoder; train 20L Backbone + BoundaryMap + 3 Decoders/Heads
              with native GT loss + 1.0B teacher KD + base_rotation_loss.
  --stage 2 : Unfreeze 184M Encoder with tiny LR (--encoder-lr 1e-6); anneal KD weights
              so multi-domain GT closes the final gap to 1.0B.
  --stage 3 : Freeze Encoder + Backbone + Camera; polish point_decoder + point_head only
              (0.000% impact on ATE).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from accelerate.utils import set_seed

import abot_recon.training.trainer as native_trainer
from abot_recon.training.checkpoint import is_complete_checkpoint, latest_complete_checkpoint
from abot_recon.training.config import load_config
from abot_recon.training.data import build_train_loaders, build_validation_loaders
from abot_recon.training.trainer import _training_accelerator, run_training

from ..compression.schur_416m import build_schur_416m


def _install_stage_hooks(
    *,
    stage: int,
    encoder_lr: float,
    comp_lr: float,
    enable_encoder_ckpt: bool,
) -> None:
    """Patch trainer scope & optimizer in-memory (leaves upstream abot_recon untouched)."""

    def _custom_scope(model: torch.nn.Module, scope: str, *, train_confidence: bool = False):
        trained = []
        for name, p in model.named_parameters():
            is_enc = name.startswith("encoder.") or ".encoder." in name
            is_conf = name.startswith(("conf_decoder.", "conf_head.")) or any(
                t in name for t in (".conf_decoder.", ".conf_head.")
            )
            is_point = name.startswith(("point_decoder.", "point_head.")) or any(
                t in name for t in (".point_decoder.", ".point_head.")
            )
            if stage == 1:
                enabled = (not is_enc) and (bool(train_confidence) if is_conf else True)
            elif stage == 2:
                # Never unfreeze unused DINOv2 mask_token (would trigger DDP unused-param error)
                is_unused_enc = is_enc and ("mask_token" in name)
                enabled = (not is_unused_enc) and (bool(train_confidence) if is_conf else True)
            elif stage == 3:
                enabled = is_point
            else:
                raise ValueError(f"Unsupported stage={stage}")
            p.requires_grad_(enabled)
            if enabled:
                trained.append(name)

        if stage == 2 and enable_encoder_ckpt and hasattr(model, "encoder"):
            # Enable gradient checkpointing on encoder blocks in Stage 2 to fit 24GB 3090
            enc = model.encoder
            if hasattr(enc, "set_grad_checkpointing"):
                enc.set_grad_checkpointing(True)
            else:
                import torch.utils.checkpoint as cp

                for i, blk in enumerate(enc.blocks):
                    if isinstance(blk, torch.nn.Identity) or blk.__class__.__name__ == "DropBlock":
                        continue
                    orig_fwd = blk.forward

                    def _make_ckpt(fn):
                        def _wrapped(*args, **kwargs):
                            if torch.is_grad_enabled():
                                return cp.checkpoint(fn, *args, use_reentrant=False, **kwargs)
                            return fn(*args, **kwargs)
                        return _wrapped

                    blk.forward = _make_ckpt(orig_fwd)
        if not trained:
            raise RuntimeError(f"Stage {stage} selected 0 trainable parameters")
        return trained

    def _custom_optimizer(model: torch.nn.Module, cfg) -> AdamW:
        groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
        lr_by_group = {
            "encoder": float(encoder_lr),
            "compensation": float(comp_lr),
            "gate": float(cfg.gate_learning_rate),
            "corr": float(cfg.corr_learning_rate),
            "confidence": float(cfg.confidence_learning_rate),
            "other": float(cfg.learning_rate),
        }
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("encoder.") or ".encoder." in name:
                kind = "encoder"
            elif name.startswith("compensation.") or ".compensation." in name:
                kind = "compensation"
            elif "rot_correction" in name:
                kind = "corr"
            elif name.startswith(("conf_decoder.", "conf_head.")) or any(
                t in name for t in (".conf_decoder.", ".conf_head.")
            ):
                kind = "confidence"
            elif "gate" in name:
                kind = "gate"
            else:
                kind = "other"
            # Never apply weight decay to BoundaryMap (identity-residual transport) or 1D/bias params
            decay = (kind != "compensation") and (p.ndim > 1) and (not name.endswith("bias"))
            groups.setdefault((kind, decay), []).append(p)

        param_groups = [
            {
                "params": params,
                "lr": lr_by_group[kind],
                "weight_decay": float(cfg.weight_decay) if decay else 0.0,
                "group_name": kind,
            }
            for (kind, decay), params in groups.items()
        ]
        return AdamW(param_groups, betas=(cfg.adam_beta1, cfg.adam_beta2))

    native_trainer.configure_trainable_scope = _custom_scope
    native_trainer.build_optimizer = _custom_optimizer


def _auto_grad_accum(eff_bs: int, world_size: int, batch_size: int = 1) -> int:
    denom = max(1, world_size * batch_size)
    if eff_bs % denom != 0:
        # Round up cleanly and warn
        ga = max(1, (eff_bs + denom - 1) // denom)
        return ga
    return max(1, eff_bs // denom)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML training config")
    parser.add_argument("--student-ckpt", required=True, help="Path to ultra_51blk_416m.pt (or previous stage safetensors + --arch)")
    parser.add_argument("--arch", default=None, help="Optional ultra_51blk_416m_arch.json if --student-ckpt is raw .safetensors")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output-dir", default=None, help="Override config output_dir")
    parser.add_argument("--teacher", default=None, help="Override config feature_kd_teacher path")
    parser.add_argument("--eff-bs", type=int, default=None, help="Target effective global batch size (auto-sets grad_accum for any GPU count)")
    parser.add_argument("--grad-accum", type=int, default=None, help="Explicit gradient_accumulation_steps override")
    parser.add_argument("--num-frames", type=int, default=None, help="Override data.num_frames (e.g. 24 or 32)")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Override steps_per_epoch")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override main learning_rate")
    parser.add_argument("--encoder-lr", type=float, default=1.0e-6, help="Stage 2 encoder learning rate")
    parser.add_argument("--comp-lr", type=float, default=None, help="BoundaryMap learning rate (default: 5x main lr)")
    parser.add_argument("--resume", default=None, help="Explicit checkpoint dir to resume trainer state")
    parser.add_argument("--flex", action="store_true", help="Enable chunk flex attention (default off for RTX 3090 SM86 stability)")
    parser.add_argument("--check-data", action="store_true", help="Verify one batch per active dataset without GPU")
    args = parser.parse_args()

    started = time.monotonic()
    prev = started

    def progress(msg: str) -> None:
        nonlocal prev
        now = time.monotonic()
        print(f"[rank={os.environ.get('RANK', '0')} t={now-started:.1f}s +{now-prev:.1f}s] {msg}", flush=True)
        prev = now

    progress("Loading config")
    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.teacher:
        cfg.feature_kd_teacher = args.teacher
    if args.num_frames is not None:
        cfg.data.num_frames = int(args.num_frames)
    if args.epochs is not None:
        cfg.epochs = int(args.epochs)
    if args.lr is not None:
        cfg.learning_rate = float(args.lr)
        cfg.gate_learning_rate = float(args.lr)
        cfg.corr_learning_rate = float(args.lr)
    if args.resume:
        cfg.resume = args.resume

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = int(args.grad_accum)
    elif args.eff_bs is not None:
        cfg.gradient_accumulation_steps = _auto_grad_accum(args.eff_bs, world_size, batch_size=1)

    if args.steps_per_epoch is not None:
        cfg.steps_per_epoch = int(args.steps_per_epoch)
    # Ensure steps_per_epoch is strictly divisible by gradient_accumulation_steps
    ga = cfg.gradient_accumulation_steps
    if cfg.steps_per_epoch % ga != 0:
        old_spe = cfg.steps_per_epoch
        cfg.steps_per_epoch = ((old_spe + ga - 1) // ga) * ga
        progress(f"Adjusted steps_per_epoch {old_spe} -> {cfg.steps_per_epoch} to be divisible by grad_accum={ga}")

    if args.stage == 3:
        # PointDec-only polish: disable KD & camera pose losses overhead
        cfg.feature_kd_weight = 0.0
        cfg.local_feature_kd_weight = 0.0
        cfg.camera_feature_kd_weight = 0.0
        cfg.base_rotation_weight = 0.0

    train_loaders, mixed = build_train_loaders(cfg.data, seed=cfg.data_seed, progress=progress)
    validation = build_validation_loaders(cfg.data, seed=cfg.data_seed + 10_000) if cfg.validation_enabled else None

    if args.check_data:
        for name, loader in train_loaders.items():
            batch = next(iter(loader))
            print(
                json.dumps(
                    {
                        "dataset": name,
                        "samples": len(loader.dataset),
                        "frames": len(batch),
                        "image_shape": list(batch[0]["img"].shape),
                        "fields": sorted(batch[0]),
                    }
                ),
                flush=True,
            )
        return

    progress("Initializing distributed accelerator")
    accelerator = _training_accelerator(cfg)
    set_seed(cfg.seed, device_specific=True)
    progress(
        f"DDP ready: world_size={accelerator.num_processes}, grad_accum={cfg.gradient_accumulation_steps}, "
        f"eff_bs={accelerator.num_processes * cfg.gradient_accumulation_steps}, T={cfg.data.num_frames}, stage={args.stage}"
    )

    if cfg.auto_resume and cfg.resume is None:
        latest = latest_complete_checkpoint(cfg.output_dir)
        if latest is not None:
            cfg.resume = str(latest)
    if cfg.resume and not is_complete_checkpoint(cfg.resume):
        raise ValueError(f"Incomplete checkpoint: {cfg.resume}")

    # Load arch spec to save beside output checkpoints
    ckpt_path = Path(args.student_ckpt)
    if args.arch is not None:
        arch = json.loads(Path(args.arch).read_text())
    else:
        arch = torch.load(ckpt_path, map_location="cpu", weights_only=False)["arch"]

    output = Path(cfg.output_dir)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / "arch_416m.json").write_text(json.dumps(arch, indent=2) + "\n")

    def _save_arch_hook(models, weights, out_dir):
        if accelerator.is_main_process:
            (Path(out_dir).parent / "arch_416m.json").write_text(json.dumps(arch, indent=2) + "\n")

    accelerator.register_save_state_pre_hook(_save_arch_hook)

    progress(f"Building ultra_51blk_416M from {ckpt_path}")
    model = build_schur_416m(
        arch if args.arch is not None else ckpt_path,
        weights_path=ckpt_path if args.arch is not None else None,
        local_window_frames=cfg.local_window_frames,
        max_frames=cfg.max_frames,
        enable_confidence=True,
        use_paged_kv=False,
        infer_mode="full",
        use_chunk_flex_attention=bool(args.flex),
        use_chunk_flex_compile=bool(args.flex),
        activation_checkpointing=bool(cfg.activation_checkpointing),
        trainable_compensation=True,
        device="cpu",
    )

    comp_lr = float(args.comp_lr) if args.comp_lr is not None else float(cfg.learning_rate) * 5.0
    _install_stage_hooks(
        stage=args.stage,
        encoder_lr=float(args.encoder_lr),
        comp_lr=comp_lr,
        enable_encoder_ckpt=bool(cfg.activation_checkpointing),
    )

    accelerator.print(
        f"[ultra_51blk_416M] Stage {args.stage} | lr={cfg.learning_rate:.2e} | comp_lr={comp_lr:.2e} | "
        f"enc_lr={args.encoder_lr if args.stage == 2 else 0.0:.2e} | "
        f"KD=(bb:{cfg.feature_kd_weight}, loc:{cfg.local_feature_kd_weight}, cam:{cfg.camera_feature_kd_weight}, rot:{cfg.base_rotation_weight})"
    )
    return run_training(cfg, model, train_loaders, mixed, validation_loader=validation, accelerator=accelerator)


if __name__ == "__main__":
    main()
