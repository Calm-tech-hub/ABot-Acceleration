#!/usr/bin/env python3
"""Re-evaluate saved KITTI/VBR camera trajectories with the official ABot loop closure."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from abot_accel.evaluation.data import pose_metrics, scenes

SUFFIX = "_processed_aligned"
ASSETS = ("dino_salad.ckpt", "dinov2_vitb14_pretrain.pth")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("kitti", "vbr"), required=True)
    p.add_argument("--root", type=Path, required=True, help="Original KITTI dataset or VBR parent")
    p.add_argument("--poses", type=Path, required=True, help="No-LC evaluation directory or one .npy with --scene")
    p.add_argument("--scene", help="One sequence, e.g. 04 or campus_train0. Default: entire dataset")
    p.add_argument("--model", type=str.lower, choices=("329m", "278m", "416m", "1b"), default="329m")
    p.add_argument("--checkpoint", type=Path, help="Same weights as base poses, or checkpoint directory (EMA)")
    p.add_argument("--raw", action="store_true", help="Use non-EMA export in checkpoint directory")
    p.add_argument("--loop-dir", type=Path, default=Path("checkpoints/loop"), help="SALAD and DINOv2 checkpoints")
    p.add_argument("--output", type=Path, help="New output directory, separate from base predictions")
    p.add_argument("--check-only", action="store_true", help="CPU: recompute baseline only, no model or output needed")
    p.add_argument("--resume", action="store_true", help="Reuse completed scenes from this identical LC run")
    args = p.parse_args(argv)
    if not args.check_only and (args.checkpoint is None or args.output is None):
        p.error("--checkpoint and --output are required unless --check-only is set")
    if args.poses.is_file() and not args.scene:
        p.error("Pass --scene for a single .npy")
    if args.raw and (not args.checkpoint or not args.checkpoint.is_dir()):
        p.error("--raw applies only to a checkpoint directory")
    if args.scene and args.dataset == "vbr" and not args.scene.endswith(SUFFIX):
        args.scene += SUFFIX
    return args


def find_pose(root, name):
    if root.is_file():
        return root
    candidates = set()
    for key in {name, name.removesuffix(SUFFIX)}:
        for kind in ("poses", "camera_poses_noloop", "camera_poses"):
            candidates.add(root / f"{key}.{kind}.npy")
            for parent in (root, root / "scenes"):
                candidates.add(parent / key / f"{kind}.npy")
        candidates.add(root / f"{key}.npy")
    found = sorted({p.resolve() for p in candidates if p.is_file()})
    # The official CLI exports both the primary and the uncorrected trajectory.
    explicit = [p for p in found if p.name.endswith("camera_poses_noloop.npy")]
    if len(explicit) == 1:
        return explicit[0]
    if not found:
        raise FileNotFoundError(f"No raw poses for {name} under {root}. Need per-frame .npy, not metrics.")
    if len(found) != 1:
        raise ValueError(f"Ambiguous trajectories for {name}: {found}. Select one with --scene and --poses FILE")
    return found[0]


def load_pose(path, n):
    a = np.load(path, allow_pickle=False)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.shape == (n, 3, 4):
        a = np.concatenate([a, np.broadcast_to([0, 0, 0, 1], (n, 1, 4))], axis=1)
    if a.shape != (n, 4, 4) or not np.isfinite(a).all():
        raise ValueError(f"{path}: expected {n} finite camera-to-world poses, got {a.shape}")
    a = a.astype(np.float64)
    rot = a[:, :3, :3]
    if (not np.allclose(a[:, 3], [0, 0, 0, 1], atol=1e-5)
            or np.any(np.linalg.det(rot) <= 0)
            or not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=0.05)):
        raise ValueError(f"{path}: invalid rigid poses. Supply raw unaligned camera-to-world matrices.")
    return a


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def baseline(args):
    records = scenes(args.dataset, args.root, scene=args.scene)
    for rec in records:
        name, count = rec["name"], len(rec["images"])
        path = find_pose(args.poses, name)
        pred = load_pose(path, count)
        metrics = pose_metrics(pred, rec["gt"])
        rec.update(path=path, poses=pred, before=metrics)
        print(f"{name} | {count} frames | no LC {metrics['ate_m']:.4f} m | {path}", flush=True)
    mean = np.mean([r["before"]["ate_m"] for r in records])
    print(f"{args.dataset} baseline, {len(records)} scene(s): {mean:.4f} m", flush=True)
    return records


def write_json(path, obj):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_run(args, records):
    checkpoint = args.checkpoint
    if checkpoint.is_dir():
        checkpoint /= "abot_recon.safetensors" if args.raw else "abot_recon_ema.safetensors"
    assets = [args.loop_dir / name for name in ASSETS]
    for path in [checkpoint, *assets]:
        if not path.is_file():
            raise FileNotFoundError(path)
    weight_hash = digest(checkpoint)
    source = args.poses / "protocol.json"
    if source.is_file():
        protocol = json.loads(source.read_text())
        if protocol.get("sha256") and protocol["sha256"] != weight_hash:
            raise ValueError("Checkpoint SHA256 does not match the saved baseline. Check epoch and EMA/raw.")
        if protocol.get("dataset", args.dataset) != args.dataset or protocol.get("stride", 1) != 1:
            raise ValueError("Expected matching dataset and stride 1")
    else:
        print("No baseline protocol.json. Verify the checkpoint, EMA/raw, and frame order.", flush=True)
    manifest = dict(
        dataset=args.dataset, model=args.model, checkpoint=str(checkpoint.resolve()),
        sha256=weight_hash, root=str(args.root.resolve()), loop_assets={p.name: digest(p) for p in assets},
        protocol="native LC defaults, BF16 paged, 504x280, stride 1, full-sequence Sim(3), macro mean",
        scenes=[dict(name=r["name"], frames=len(r["images"]), path=str(r["path"].resolve()),
                     poses_sha256=digest(r["path"]), gt_sha256=digest(r["gt_file"])) for r in records],
    )
    out = args.output
    if out.resolve() == args.poses.resolve() or any(out.resolve() == r["path"].resolve().parent for r in records):
        raise ValueError("Use a separate LC output directory")
    protocol_file = out / "protocol.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume or not protocol_file.is_file() or json.loads(protocol_file.read_text()) != manifest:
            raise ValueError("Choose a new --output, or --resume with identical inputs")
    else:
        out.mkdir(exist_ok=True, parents=True)
        write_json(protocol_file, manifest)
    return checkpoint, assets


def evaluate_scene(model, rec, directory, assets):
    from abot_accel.evaluation.loop_runtime import refine

    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # No GT is passed into retrieval, local inference or graph optimization.
    pred, info = refine(model, rec["images"], rec["poses"], directory, assets)
    elapsed = time.perf_counter() - start
    after = pose_metrics(pred, rec["gt"])
    np.save(directory / "camera_poses_loop.npy", pred)
    row = dict(scene=rec["name"], frames=len(pred))
    for key, value in rec["before"].items():
        row[f"before_{key}"] = value
        row[f"after_{key}"] = after[key]
    row.update(delta_ate_m=after["ate_m"] - rec["before"]["ate_m"],
               candidates=info["num_candidates"], edges=info["num_loop_edges"],
               descriptor_s=info["salad_cache_total_sec"], retrieval_s=info["retrieval_sec"],
               reinfer_s=info["reinfer_sec"], pgo_s=info["pgo_sec"], lc_wall_s=elapsed)
    write_json(directory / "metrics.json", row)
    return row


def summarize(dataset, output, rows):
    with (output / "per_scene.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    macro = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]
             if key.startswith(("before_", "after_", "delta_"))}
    result = dict(dataset=dataset, scenes=len(rows), frames=sum(r["frames"] for r in rows),
                  edges=sum(r["edges"] for r in rows), lc_wall_s=sum(r["lc_wall_s"] for r in rows),
                  macro=macro)
    write_json(output / "summary.json", result)
    print(f"{dataset} ({len(rows)} scenes) ATE: {macro['before_ate_m']:.4f} -> "
          f"{macro['after_ate_m']:.4f} m | delta {macro['delta_ate_m']:+.4f} m", flush=True)


def main(argv=None):
    args = arguments(argv)
    records = baseline(args)
    if args.check_only:
        return
    checkpoint, assets = prepare_run(args, records)
    model = None
    rows = []
    for rec in records:
        directory = args.output / "scenes" / rec["name"]
        metric = directory / "metrics.json"
        if args.resume and metric.is_file() and (directory / "camera_poses_loop.npy").is_file():
            row = json.loads(metric.read_text())
        else:
            if model is None:
                from abot_accel.evaluation.loop_runtime import load_runtime
                model = load_runtime(args.model, checkpoint)
            row = evaluate_scene(model, rec, directory, assets)
        rows.append(row)
        print(f"{row['scene']} ATE: {row['before_ate_m']:.4f} -> {row['after_ate_m']:.4f} m "
              f"| {row['edges']} loop edges | {row['lc_wall_s']:.1f}s", flush=True)
    summarize(args.dataset, args.output, rows)


if __name__ == "__main__":
    main()
