"""Multi-GPU DDP training entrypoint for ABot-Recon vitb_37blk_278M (37/75 blk, 277.8M).

Works with ANY GPU count (4 / 6 / 8 x RTX 3090 24GB) via torchrun / accelerate,
directly reusing ABot-Recon's native 11-dataset loaders, Pi3Loss, EMA, and BoundaryTeacher KD.

Stages:
  --stage 0 : Optional fast 2D Encoder-only distillation (2-3 hours on 4-8x3090) directly on your
              11 datasets! Aligns 12L DINOv2-ViT-B + 768->1024 bridge to frozen 1.0B ViT-L on
              millions of real frames (eliminates small-pool overfitting), saving a standalone
              checkpoint ready for Stage 1.
  --stage 1 : Freeze 86.6M ViT-B backbone; train 0.8M encoder.proj bridge + 18L Backbone +
              BoundaryMap + 3 Decoders/Heads with native GT + 1.0B teacher 3-way KD + base_rot.
  --stage 2 : Unfreeze ALL 12L DINOv2-ViT-B (@ --encoder-lr 5e-6 with grad checkpointing);
              anneal KD so 11-dataset GT closes the remaining gap to 1.0B end-to-end!
  --stage 3 : Freeze Encoder + Backbone + Camera; polish point_decoder + point_head only (0% ATE impact).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from accelerate.utils import set_seed

import abot_recon.training.trainer as native_trainer
from abot_recon.checkpoint import load_model_checkpoint
from abot_recon.model import build_released_network
from abot_recon.training.checkpoint import is_complete_checkpoint, latest_complete_checkpoint
from abot_recon.training.config import load_config
from abot_recon.training.data import build_train_loaders, build_validation_loaders
from abot_recon.training.trainer import _training_accelerator, run_training

from abot_accel.compression.schur_278m import build_schur_278m


def _enable_vitb_grad_checkpointing(model: torch.nn.Module) -> None:
    import torch.utils.checkpoint as cp

    enc = getattr(model, "encoder", None)
    if enc is None:
        return
    blocks = getattr(enc, "blocks", None)
    if blocks is None:
        return
    for blk in blocks:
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
            is_enc_bb = name.startswith("encoder.backbone.") or ".encoder.backbone." in name
            is_enc_proj = name.startswith("encoder.proj.") or ".encoder.proj." in name
            is_conf = name.startswith(("conf_decoder.", "conf_head.")) or any(
                t in name for t in (".conf_decoder.", ".conf_head.")
            )
            is_point = name.startswith(("point_decoder.", "point_head.")) or any(
                t in name for t in (".point_decoder.", ".point_head.")
            )
            if stage == 1:
                # Freeze 86.6M ViT-B backbone, keep 0.8M encoder.proj bridge trainable!
                enabled = (not is_enc_bb) and (bool(train_confidence) if is_conf else True)
            elif stage == 2:
                # Unfreeze ALL 12L ViT-B + bridge + downstream
                is_unused = "mask_token" in name
                enabled = (not is_unused) and (bool(train_confidence) if is_conf else True)
            elif stage == 3:
                enabled = is_point
            else:
                raise ValueError(f"Unsupported 3D stage={stage}")
            p.requires_grad_(enabled)
            if enabled:
                trained.append(name)

        if stage == 2 and enable_encoder_ckpt:
            _enable_vitb_grad_checkpointing(model)
        if not trained:
            raise RuntimeError(f"Stage {stage} selected 0 trainable parameters")
        return trained

    def _custom_optimizer(model: torch.nn.Module, cfg) -> AdamW:
        groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
        lr_by_group = {
            "encoder": float(encoder_lr),
            "bridge": float(comp_lr),
            "compensation": float(comp_lr),
            "gate": float(cfg.gate_learning_rate),
            "corr": float(cfg.corr_learning_rate),
            "confidence": float(cfg.confidence_learning_rate),
            "other": float(cfg.learning_rate),
        }
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("encoder.proj.") or ".encoder.proj." in name:
                kind = "bridge"
            elif name.startswith("encoder.") or ".encoder." in name:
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
            decay = (kind not in ("compensation", "bridge")) and (p.ndim > 1) and (not name.endswith("bias"))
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


def _run_stage0_encoder_align(
    cfg,
    model,
    arch,
    train_loaders,
    mixed,
    accelerator,
    *,
    stage0_steps: int,
    stage0_lr: float,
    variant: str = "278m",
) -> None:
    """Fast multi-GPU 2D Encoder-only distillation on your 11 datasets (~2-3 hours on 4-8x3090)."""
    accelerator.print(f"[Stage 0] Loading frozen 1.0B ViT-L teacher encoder from {cfg.feature_kd_teacher}")
    teacher = build_released_network(
        local_window_frames=cfg.local_window_frames,
        max_frames=cfg.max_frames,
        enable_confidence=False,
        use_paged_kv=False,
        infer_mode="full",
    )
    load_model_checkpoint(teacher, cfg.feature_kd_teacher)
    teacher_enc = teacher.encoder.requires_grad_(False).eval().to(accelerator.device)
    del teacher
    torch.cuda.empty_cache()

    enc = model.encoder.train().requires_grad_(True)
    proj_ids = {id(p) for p in enc.proj.parameters()}
    bb_params = [p for p in enc.parameters() if id(p) not in proj_ids]
    opt = AdamW(
        [
            {"params": bb_params, "lr": float(stage0_lr), "weight_decay": 1e-4},
            {"params": list(enc.proj.parameters()), "lr": float(stage0_lr) * 3.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.99),
    )
    warmup = max(50, stage0_steps // 15)

    def lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, stage0_steps - warmup)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    enc, opt, sched = accelerator.prepare(enc, opt, sched)
    mixed.loaders = {k: accelerator.prepare(v) for k, v in train_loaders.items()}

    raw_enc = accelerator.unwrap_model(enc)
    ema = {n: p.detach().clone().float().cpu() for n, p in raw_enc.named_parameters()}

    t0 = time.monotonic()
    step = 0
    epoch = 0
    while step < stage0_steps:
        mixed.set_epoch(epoch)
        epoch += 1
        for batch in mixed:
            if step >= stage0_steps:
                break
            imgs = torch.stack([v["img"] for v in batch], dim=1)  # [B, T, 3, H, W]
            B, T, C, H, W = imgs.shape
            x = imgs.reshape(B * T, C, H, W)
            with torch.no_grad(), accelerator.autocast():
                yt = teacher_enc(x, is_training=True)["x_norm_patchtokens"].float()
            with accelerator.autocast():
                ys = enc(x, is_training=True)["x_norm_patchtokens"].float()
            l_nmse = (ys - yt).square().mean() / yt.square().mean().clamp_min(1e-6)
            l_cos = 1.0 - F.cosine_similarity(ys, yt, dim=-1).mean()
            loss = l_nmse + 1.5 * l_cos

            opt.zero_grad(set_to_none=True)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1

            with torch.no_grad():
                for n, p in raw_enc.named_parameters():
                    ema[n].mul_(0.996).add_(p.detach().float().cpu(), alpha=0.004)

            if step == 1 or step % 100 == 0 or step == stage0_steps:
                accelerator.print(
                    f"[Stage 0 Enc2D] step {step:5d}/{stage0_steps} ({(time.monotonic()-t0)/60:5.1f}m) | "
                    f"nmse={l_nmse.item():.5f} cos={1.0 - l_cos.item():.5f} lr={sched.get_last_lr()[0]:.2e}"
                )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        with torch.no_grad():
            for n, p in raw_enc.named_parameters():
                p.data.copy_(ema[n].to(device=p.device, dtype=p.dtype))
        model.encoder = raw_enc.cpu()
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_ckpt = out_dir / f"stage0_vitb_{variant}.pt"
        torch.save(
            {
                "arch": arch,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "meta": {"stage0_steps": stage0_steps, "stage0_lr": stage0_lr},
            },
            out_ckpt,
        )
        (out_dir / f"arch_{variant}.json").write_text(json.dumps(arch, indent=2) + "\n")
        accelerator.print(f"[Stage 0 DONE] Saved aligned {variant} checkpoint -> {out_ckpt}")


def _auto_grad_accum(eff_bs: int, world_size: int, batch_size: int = 1) -> int:
    denom = max(1, world_size * batch_size)
    if eff_bs % denom != 0:
        return max(1, (eff_bs + denom - 1) // denom)
    return max(1, eff_bs // denom)


def main(*, variant: str = "278m") -> None:
    if variant == "329m":
        from abot_accel.compression.schur_329m import build_schur_329m
        builder, label = build_schur_329m, "vitb_39blk_329M"
    elif variant == "278m":
        builder, label = build_schur_278m, "vitb_37blk_278M"
    else:
        raise ValueError(f"Unknown student {variant}")
    parser = argparse.ArgumentParser(description=f"Staged ViT-B fine-tuning of {label}")
    parser.add_argument("--config", required=True, help="YAML training config")
    parser.add_argument("--student-ckpt", required=True, help=f"Path to {label.lower()}.pt or stage .safetensors")
    parser.add_argument("--arch", default=None, help=f"Use schur_{variant}_arch.json with .safetensors")
    parser.add_argument("--stage", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--eff-bs", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--encoder-lr", type=float, default=5.0e-6, help="Stage 2 ViT-B encoder LR")
    parser.add_argument("--comp-lr", type=float, default=None, help="BoundaryMap & bridge LR (default 5x main lr)")
    parser.add_argument("--stage0-steps", type=int, default=3000, help="Stage 0 2D Encoder distill steps/GPU")
    parser.add_argument("--stage0-lr", type=float, default=6.0e-5, help="Stage 0 ViT-B learning rate")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--flex", action="store_true")
    parser.add_argument("--check-data", action="store_true")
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
    if variant == "329m" and os.environ.get("MIX11_YAML"):
        from omegaconf import OmegaConf
        from abot_recon.training.config import DATASET_NAMES
        source = OmegaConf.load(os.environ["MIX11_YAML"])
        for name in DATASET_NAMES:
            dataset = getattr(cfg.data, name)
            if dataset.weight > 0:
                root = OmegaConf.select(source, f"data.{name}.root")
                if not root:
                    raise ValueError(f"MIX11_YAML is missing data.{name}.root")
                dataset.root = str(root)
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
    ga = cfg.gradient_accumulation_steps
    if cfg.steps_per_epoch % ga != 0:
        old_spe = cfg.steps_per_epoch
        cfg.steps_per_epoch = ((old_spe + ga - 1) // ga) * ga
        progress(f"Adjusted steps_per_epoch {old_spe} -> {cfg.steps_per_epoch} for grad_accum={ga}")

    if args.stage == 3:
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

    ckpt_path = Path(args.student_ckpt)
    if args.arch is not None:
        arch = json.loads(Path(args.arch).read_text())
    else:
        arch = torch.load(ckpt_path, map_location="cpu", weights_only=True)["arch"]

    progress(f"Building {label} from {ckpt_path}")
    model = builder(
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

    if args.stage == 0:
        return _run_stage0_encoder_align(
            cfg,
            model,
            arch,
            train_loaders,
            mixed,
            accelerator,
            stage0_steps=int(args.stage0_steps),
            stage0_lr=float(args.stage0_lr),
            variant=variant,
        )

    if cfg.auto_resume and cfg.resume is None:
        latest = latest_complete_checkpoint(cfg.output_dir)
        if latest is not None:
            cfg.resume = str(latest)
    if cfg.resume and not is_complete_checkpoint(cfg.resume):
        raise ValueError(f"Incomplete checkpoint: {cfg.resume}")

    output = Path(cfg.output_dir)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"arch_{variant}.json").write_text(json.dumps(arch, indent=2) + "\n")

    def _save_arch_hook(models, weights, out_dir):
        if accelerator.is_main_process:
            (Path(out_dir).parent / f"arch_{variant}.json").write_text(json.dumps(arch, indent=2) + "\n")

    accelerator.register_save_state_pre_hook(_save_arch_hook)

    comp_lr = float(args.comp_lr) if args.comp_lr is not None else float(cfg.learning_rate) * 5.0
    _install_stage_hooks(
        stage=args.stage,
        encoder_lr=float(args.encoder_lr),
        comp_lr=comp_lr,
        enable_encoder_ckpt=bool(cfg.activation_checkpointing),
    )

    accelerator.print(
        f"[{label}] Stage {args.stage} | world_size={accelerator.num_processes} | "
        f"ga={cfg.gradient_accumulation_steps} (eff_bs={accelerator.num_processes * cfg.gradient_accumulation_steps}) | "
        f"T={cfg.data.num_frames} | lr={cfg.learning_rate:.2e} | comp/bridge_lr={comp_lr:.2e} | "
        f"enc_lr={args.encoder_lr if args.stage == 2 else 0.0:.2e}"
    )
    return run_training(cfg, model, train_loaders, mixed, validation_loader=validation, accelerator=accelerator)


if __name__ == "__main__":
    main()
