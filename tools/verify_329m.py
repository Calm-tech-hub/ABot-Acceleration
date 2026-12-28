"""Check the original initialization and optional EMA loading on CPU."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abot_accel.compression.schur_329m import build_schur_329m
from abot_accel.training.cli_278m import _install_stage_hooks
import abot_recon.training.trainer as trainer
from abot_recon.training.config import load_config

SHA = "e87ab3fae3aff4f9070d3291db4d0915a1a17462bf0b756ba5962f1b0e00b786"


def compare(model, state):
    assert sum(p.numel() for p in model.parameters()) == 328_812_698
    current = model.state_dict()
    assert len(current) == 712 and current.keys() == state.keys()
    for key, val in current.items():
        assert val.dtype == state[key].dtype and torch.equal(val, state[key]), key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/schur_329m/vitb_39blk_329m.pt")
    parser.add_argument("--roundtrip", action="store_true", help="Also test EMA format (needs 1.4 GB temporary space)")
    args = parser.parse_args()
    check = hashlib.sha256()
    with args.weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            check.update(chunk)
    assert check.hexdigest() == SHA, "Wrong initialization checksum"
    payload = torch.load(args.weights, weights_only=True, mmap=True, map_location="cpu")
    arch = ROOT / "configs/schur_329m_arch.json"
    assert payload["arch"] == json.loads(arch.read_text())
    model = build_schur_329m(args.weights, device="cpu", activation_checkpointing=True)
    compare(model, payload["state_dict"])
    print("Verified Sframe_rot80, 328,812,698 parameters, 712 state entries")
    for stage in (1, 2):
        config = load_config(ROOT / f"configs/train/finetune_schur_329m_stage{stage}.yaml")
        _install_stage_hooks(stage=stage, encoder_lr=5e-6, comp_lr=1.5e-5, enable_encoder_ckpt=True)
        trainer.configure_trainable_scope(model, "all", train_confidence=config.enable_confidence)
        optimizer = trainer.build_optimizer(model, config)
        params = [p for g in optimizer.param_groups for p in g["params"]]
        assert len(params) == len(set(params))
        assert set(params) == {p for p in model.parameters() if p.requires_grad}
        assert all(p.requires_grad == (stage == 2) for p in model.encoder.backbone.parameters())
        assert model.encoder.proj.weight.requires_grad
        print(f"Stage {stage} has {sum(p.numel() for p in params):,} trainable parameters")
        del params, optimizer
    if args.roundtrip:
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            ema = Path(tmp) / "model_ema.safetensors"
            save_file(model.state_dict(), ema)
            del model
            gc.collect()
            restored = build_schur_329m(arch, weights_path=ema, device="cpu")
            compare(restored, payload["state_dict"])
            print("Verified EMA format round trip")


if __name__ == "__main__":
    main()
