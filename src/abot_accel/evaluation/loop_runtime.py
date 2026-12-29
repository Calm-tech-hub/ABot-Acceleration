"""Use the released ABot LC path with a saved trajectory and a Schur network."""
from pathlib import Path

import torch

from abot_recon.config import InferenceConfig
from abot_recon.loop_closure import LoopClosureConfig, apply_loop_closure, start_descriptor_worker
from abot_recon.model import ReleasedABotReconModel, resolve_attention_backend
from abot_recon.preprocessing import iter_preprocessed

CONFIGS = Path(__file__).resolve().parents[3] / "configs"


class SchurRuntime(ReleasedABotReconModel):
    """Reuse the public infer_paths, including its KV reset for each candidate pair."""

    def __init__(self, config, network):
        # The released __init__ would first construct and load the unpruned network.
        torch.nn.Module.__init__(self)
        self.config = config
        self.network = network
        self.device_name = config.device
        self.compute_dtype = torch.bfloat16
        self.attention_backend = config.attention_backend
        self.eval()


def build_network(variant, checkpoint, device):
    if variant == "329m":
        from abot_accel.compression.schur_329m import build_schur_329m as builder
    elif variant == "278m":
        from abot_accel.compression.schur_278m import build_schur_278m as builder
    elif variant == "416m":
        from abot_accel.compression.schur_416m import build_schur_416m as builder
    else:
        raise ValueError(variant)
    return builder(
        CONFIGS / f"schur_{variant}_arch.json", weights_path=checkpoint, device=device,
        use_paged_kv=True, infer_mode="stream", local_window_frames=12, max_frames=22000,
        enable_confidence=False,
    ).eval()


def load_runtime(variant, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("ABot LC requires a CUDA GPU. Use --check-only to verify inputs on CPU.")
    import faiss  # noqa: F401  fail before extracting descriptors
    resolve_attention_backend("paged")
    config = InferenceConfig(checkpoint=checkpoint, attention_backend="paged", device="cuda")
    if variant == "1b":
        return ReleasedABotReconModel(config)
    return SchurRuntime(config, build_network(variant, checkpoint, config.device))


def describe(paths, config, device):
    # Match ABotRecon.infer: describe the same padded/cropped CPU tensor the
    # model saw. The raw-image fallback of apply_loop_closure resizes differently.
    worker = start_descriptor_worker(
        salad_checkpoint=config.salad_checkpoint, dino_checkpoint=config.dino_checkpoint,
        device=device, batch_size=config.salad_batch_size, queue_size=config.descriptor_queue_size,
    )
    try:
        for frame, _ in iter_preprocessed(paths, height=280, width=504):
            worker.submit(frame[None, None])
        return worker.finish()
    except BaseException:
        worker.cancel()
        raise


def refine(model, paths, poses, output, assets):
    device = torch.device(model.device_name)
    config = LoopClosureConfig(enabled=True, salad_checkpoint=str(assets[0]),
                               dino_checkpoint=str(assets[1]))
    descriptors, stats = describe(paths, config, device)
    refined, info = apply_loop_closure(
        model, paths, torch.from_numpy(poses), device=device, loop_cfg=config,
        save_dir=output, descriptors=descriptors, descriptor_stats=stats,
    )
    return refined.detach().cpu().numpy(), info
