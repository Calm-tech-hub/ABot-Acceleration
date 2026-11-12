"""Use ABot's native supervision to fine-tune a structurally pruned network."""
import argparse
import json
import os
import time
from pathlib import Path

# The released training path uses SDPA/FlexAttention. Optional xformers imports
# can probe CUDA before Accelerate binds this torchrun worker to its local GPU.
os.environ["XFORMERS_DISABLED"] = "1"

from abot_recon.training.config import load_config
from abot_recon.training.data import build_train_loaders, build_validation_loaders


def _bind_cuda_device(progress):
    import socket
    import torch

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    context = (f"host={socket.gethostname()} rank={os.environ.get('RANK', '0')} "
               f"local_rank={local_rank} local_world_size={local_world} "
               f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r} "
               f"torch={torch.__version__} cuda_build={torch.version.cuda}")
    try:
        devices = torch.cuda.device_count()
    except Exception as error:
        raise RuntimeError(f"Cannot enumerate CUDA GPUs: {context}") from error
    context += f" visible_gpus={devices}"
    progress(f"CUDA startup: {context}; XFORMERS_DISABLED=1")
    if local_world < 1 or not 0 <= local_rank < local_world or local_world > devices:
        raise RuntimeError(
            f"Invalid CUDA worker mapping: {context}. Each node must expose at least "
            "gpus_per_node GPUs; LOCAL_RANK indexes the visible GPUs, not physical GPU IDs."
        )
    try:
        torch.cuda.set_device(local_rank)
        name = torch.cuda.get_device_name(local_rank)
    except Exception as error:
        raise RuntimeError(f"CUDA initialization failed before dataset indexing: {context}") from error
    progress(f"CUDA bound: cuda:{local_rank} ({name})")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", "--config", dest="config", required=True)
    parser.add_argument("--removed", type=int, choices=(4, 8, 12, 16, 18), default=None,
                        help="Override YAML removed")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--check-data", action="store_true", default=None,
                        help="Read one native batch per source, no GPU or weights")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.monotonic()
    previous = started
    def progress(message):
        nonlocal previous
        now = time.monotonic()
        print(f"[init rank={os.environ.get('RANK', '0')} "
              f"total={now-started:.1f}s step={now-previous:.1f}s] {message}", flush=True)
        previous = now
    progress("Loading config")
    cfg = load_config(args.config)
    for name in ("removed", "weights_dir", "check_data"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, str(value) if name == "weights_dir" else value)
    if not cfg.check_data:
        _bind_cuda_device(progress)
    train_loaders, mixed = build_train_loaders(cfg.data, seed=cfg.data_seed, progress=progress)
    weights = {name: getattr(cfg.data, name).weight for name in train_loaders}
    total = sum(weights.values())
    progress("Source probabilities: " + json.dumps({name: weight / total for name, weight in weights.items()}))
    if cfg.check_data:
        for name, loader in train_loaders.items():
            batch = next(iter(loader))
            print(json.dumps({"dataset": name, "samples": len(loader.dataset),
                              "weight": weights[name], "probability": weights[name] / total,
                              "frames": len(batch), "image_shape": list(batch[0]["img"].shape),
                              "fields": sorted(batch[0])}), flush=True)
        return
    from accelerate.utils import set_seed
    from abot_recon.training.trainer import run_training, _training_accelerator
    from abot_recon.training.checkpoint import latest_complete_checkpoint, is_complete_checkpoint
    from abot_accel.compression.plan import CompressionPlan
    from .model import build_training_model, compression_metadata

    plan = CompressionPlan.load(cfg.removed, cfg.weights_dir)
    progress("Train loaders ready; preparing validation")
    validation = build_validation_loaders(cfg.data, seed=cfg.data_seed + 10_000) if cfg.validation_enabled else None
    progress("Initializing distributed training")
    accelerator = _training_accelerator(cfg)
    progress(f"Distributed ready: {accelerator.num_processes} ranks")
    set_seed(cfg.seed, device_specific=True)
    if cfg.auto_resume and cfg.resume is None:
        latest = latest_complete_checkpoint(cfg.output_dir)
        if latest is not None:
            cfg.resume = str(latest)
    meta = compression_metadata(cfg, plan)
    if cfg.resume:
        if not is_complete_checkpoint(cfg.resume):
            raise ValueError(f"Incomplete checkpoint: {cfg.resume}")
        if json.loads((Path(cfg.resume) / "compression.json").read_text()) != meta:
            raise ValueError("Resume compression topology/window/capacity mismatch")
    output = Path(cfg.output_dir)
    manifest = output / "compression.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Choose a separate output_dir for another compression configuration")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(meta, indent=2) + "\n")
    # Accelerate save hooks run before native atomic checkpoint finalization.
    # Store topology beside both exported weights, including intermediate epochs.
    def save_topology(models, weights, output_dir):
        if accelerator.is_main_process:
            (Path(output_dir).parent / "compression.json").write_text(json.dumps(meta, indent=2) + "\n")
    accelerator.register_save_state_pre_hook(save_topology)
    progress(f"Building model; resume={cfg.resume}")
    model = build_training_model(cfg, plan, initialize=not (cfg.resume and cfg.skip_pretrained_when_resume), progress=progress)
    progress("Model ready; setting up trainer")
    accelerator.print(f"ABot native supervised fine-tuning: remove {plan.removed}, retain {36-plan.removed}; cuts={plan.cuts}")
    accelerator.print("Frozen encoder; retained blocks, boundary matrices and prediction heads follow trainable_scope.")
    return run_training(cfg, model, train_loaders, mixed, validation_loader=validation, accelerator=accelerator)
