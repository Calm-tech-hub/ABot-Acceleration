#!/usr/bin/env python3
"""Prepare real files and evaluate a fine-tuned ABot checkpoint on custom videos.

Requires the feat/eleven-dataset-yaml checkout, pycolmap, tifffile, evo, Open3D.
Default reference assumptions: full-frame camera-Z depth, metres, COLMAP poses.
Original RGB, depth, and COLMAP files are read only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import tifffile


def key(name):
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffixes in ((".tiff", ".tif"), (".jpg", ".jpeg", ".png")):
        for suffix in suffixes:
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
    return name.replace("_", "-")


def indexed(items, name_of=str):
    result = {}
    for item in items:
        k = key(name_of(item))
        if k in result:
            raise ValueError(f"Ambiguous frame name: {name_of(item)} and {name_of(result[k])}")
        result[k] = item
    return result


def frame_id(path):
    match = re.fullmatch(r"(.+)-(\d+)", key(path))
    if match is None:
        raise ValueError(f"Cannot find video prefix and trailing frame number: {path}")
    return match[1], int(match[2])


def read_depth(path, factor=1.0):
    depth = np.asarray(tifffile.imread(path), dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"Expected a single 2D depth image: {path}: {depth.shape}")
    return depth * factor


def rays_for_depth(camera, height, width, kind="z"):
    # COLMAP pixel centres use (0.5, 0.5) for the top-left pixel.
    # shortcut: depth is a full-FOV resize of this camera image; use an explicit
    # pixel transform instead if the exporter cropped or rectified depth alone.
    yy, xx = np.mgrid[:height, :width]
    pixels = np.stack(((xx + .5) * camera.width / width,
                       (yy + .5) * camera.height / height), axis=-1)
    xy = np.asarray(camera.cam_from_img(pixels.reshape(-1, 2)))
    if xy.shape != (height * width, 2):
        raise ValueError("pycolmap cam_from_img did not return Nx2 rays")
    rays = np.concatenate((xy, np.ones((len(xy), 1))), axis=-1)
    if kind == "range":
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays.reshape(height, width, 3).astype(np.float32)


def camera_from_spec(spec):
    import pycolmap
    return pycolmap.Camera(model=spec["model"], width=spec["width"],
                           height=spec["height"], params=np.array(spec["params"]))


def world_points(depth, rays, c2w):
    local = depth[..., None] * rays
    pose = np.asarray(c2w, dtype=np.float64)
    return (local @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def install_repo(repo):
    repo = Path(repo).resolve()
    if not (repo / "src/abot_accel/evaluation/data.py").is_file():
        raise ValueError(f"Not the expected ABot-Acceleration checkout: {repo}")
    sys.path.insert(0, str(repo / "src"))
    import abot_accel  # Select this checkout's vendored model.
    sys.path.insert(0, str(repo / "third_party/abot_eval"))
    return repo


def fov_info(size):
    from mv_recon.fov_preprocess import FovPadInfo
    width, height = size
    resized = max(1, round(height * 504 / width))
    crop = max(0, resized - 280)
    pad = max(0, 280 - resized)
    top = round(crop * .5)
    return FovPadInfo(pad_top=pad // 2, pad_bottom=pad - pad // 2,
                      target_h=280, target_w=504, content_h=min(resized, 280),
                      src_h=height, src_w=width, resized_h=resized,
                      crop_top=top, crop_bottom=crop-top)


def valid_reference(depth, rays, fov):
    mask = np.isfinite(depth) & (depth > 1e-4) & np.isfinite(rays).all(axis=-1)
    observed = np.zeros(depth.shape, dtype=bool)
    observed[fov.gt_content_row_slice(len(depth))] = True
    return mask & observed


def prepare(args):
    import pycolmap
    model_path, rgb_dir, depth_dir = map(lambda p: Path(p).resolve(),
                                        (args.colmap, args.rgb, args.depth))
    reconstruction = pycolmap.Reconstruction(str(model_path))
    registered = indexed(reconstruction.images.values(), lambda im: im.name)
    rgbs = indexed(sorted(p for p in rgb_dir.rglob("*")
                          if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")))
    depths = indexed(sorted(p for p in depth_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in (".tif", ".tiff")))
    if not rgbs:
        raise ValueError(f"No RGB images: {rgb_dir}")
    if not depths:
        raise ValueError(f"No TIFF depth images: {depth_dir}")
    cameras = {}
    for cid, camera in reconstruction.cameras.items():
        # CameraModelId.name is available in both pycolmap 3.10 and 4.x.
        cameras[str(cid)] = dict(model=camera.model.name, width=camera.width,
                                  height=camera.height, params=camera.params.tolist(),
                                  K=camera.calibration_matrix().tolist())
    grouped = defaultdict(list)
    ray_cache = {}
    unmatched_pose, unmatched_depth = [], []
    for n, path in enumerate(rgbs.values()):
        video, number = frame_id(path)
        with Image.open(path) as image:
            size = image.size
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Nontrivial EXIF orientation: {path}; rotate RGB and camera together")
        record = dict(rgb=str(path), number=number, size=list(size), c2w=None,
                      camera_id=None, depth=None, depth_shape=None, valid_pixels=0)
        im = registered.get(key(path))
        if im is None:
            unmatched_pose.append(str(path))
        else:
            pose = im.cam_from_world
            pose = pose() if callable(pose) else pose
            w2c = np.eye(4)
            w2c[:3] = np.asarray(pose.matrix())[:3]
            if not np.isfinite(w2c).all():
                raise ValueError(f"Nonfinite COLMAP pose: {im.name}")
            record.update(c2w=np.linalg.inv(w2c).tolist(), camera_id=str(im.camera_id))
            camera = reconstruction.cameras[im.camera_id]
            if abs(size[0] / size[1] / (camera.width / camera.height) - 1) > .01:
                raise ValueError(f"RGB/camera aspect mismatch: {path}: {size}, "
                                 f"camera={camera.width}x{camera.height}")
        dp = depths.get(key(path))
        if dp is None:
            unmatched_depth.append(str(path))
        elif im is not None:
            depth = read_depth(dp, args.depth_factor)
            h, w = depth.shape
            if abs((w / h) / (size[0] / size[1]) - 1) > .01:
                raise ValueError(f"Depth/RGB FOV aspect mismatch: {dp}: {depth.shape}, RGB={size}")
            cache_key = (im.camera_id, h, w)
            if cache_key not in ray_cache:
                ray_cache[cache_key] = rays_for_depth(camera, h, w, args.depth_kind)
            mask = valid_reference(depth, ray_cache[cache_key], fov_info(size))
            record.update(depth=str(dp), depth_shape=[h, w], valid_pixels=int(mask.sum()))
        grouped[video].append(record)
        if (n + 1) % 100 == 0:
            print(f"Checked {n + 1}/{len(rgbs)} RGB frames", flush=True)
    sequences = []
    for name, records in sorted(grouped.items()):
        records.sort(key=lambda r: r["number"])
        numbers = [r["number"] for r in records]
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"Duplicate frame indices in video: {name}")
        if len({tuple(r["size"]) for r in records}) != 1:
            raise ValueError(f"Frame dimensions change in video: {name}")
        sequences.append(dict(name=name, frames=records,
                              missing_rgb_intervals=[[a, b] for a, b in zip(numbers, numbers[1:])
                                                     if b != a + 1]))
    if not any(r["valid_pixels"] for s in sequences for r in s["frames"]):
        raise ValueError("No usable matched RGB/COLMAP/depth frames; check filenames and model choice")
    report = dict(format="abot-custom-v1", colmap=str(model_path), rgb_dir=str(rgb_dir),
                  depth_dir=str(depth_dir), cameras=cameras, sequences=sequences,
                  depth_factor=args.depth_factor, depth_kind=args.depth_kind,
                  reference_assumption="depth shares RGB FoV and COLMAP camera distortion; units assumed metres",
                  masks="finite positive depth and observed FoV; semantic masks not applied",
                  matching="basename, case-insensitive, _/- equivalent; ambiguous matches rejected",
                  missing_pose=unmatched_pose, missing_depth=unmatched_depth,
                  unused_depth=[str(p) for k, p in depths.items() if k not in rgbs],
                  unused_colmap_images=[im.name for k, im in registered.items() if k not in rgbs])
    output = Path(args.manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for seq in sequences:
        print(seq["name"], dict(rgb=len(seq["frames"]),
              poses=sum(r["c2w"] is not None for r in seq["frames"]),
              geometry_frames=sum(r["valid_pixels"] > 0 for r in seq["frames"]),
              rgb_gaps=seq["missing_rgb_intervals"]))
    print(f"Saved {output}; missing depth={len(unmatched_depth)}, missing pose={len(unmatched_pose)}")


def map_prediction(world, local, fov, shape):
    # Same strip-pad / GT ROI / NEAREST mapping as postprocess_fov_points_to_gt.
    import torch
    from mv_recon.pc_infer_utils import resize_map_to_hw
    rows = fov.gt_content_row_slice(shape[0])
    valid_rows = fov.valid_row_slice()
    target = (rows.stop - rows.start, shape[1])
    points = torch.as_tensor(world[valid_rows]).permute(2, 0, 1)[None]
    z = torch.as_tensor(local[valid_rows, :, 2])[None]
    points = resize_map_to_hw(points, target, nearest=True)[0].permute(1, 2, 0).numpy()
    z = resize_map_to_hw(z, target, nearest=True)[0].numpy()
    output = np.zeros((*shape, 3), dtype=np.float32)
    valid = np.zeros(shape, dtype=bool)
    output[rows] = points
    valid[rows] = np.isfinite(points).all(axis=-1) & np.isfinite(z) & (z > 1e-4)
    return output, valid


def pose_scores(prediction, records):
    from scipy.spatial.transform import Rotation
    from evo.core.trajectory import PoseTrajectory3D
    indices = [i for i, r in enumerate(records) if r["c2w"] is not None]
    if len(indices) < 3:
        raise ValueError("At least 3 reference poses are required for trajectory alignment")
    p = np.array(prediction[indices], dtype=np.float64, copy=True)
    g = np.array([records[i]["c2w"] for i in indices], dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predicted poses")
    for v in (p, g):
        v[:, :3, :3] = Rotation.from_quat(Rotation.from_matrix(v[:, :3, :3]).as_quat()).as_matrix()
    stamps = np.array([records[i]["number"] for i in indices], dtype=float)
    a = PoseTrajectory3D(poses_se3=p, timestamps=stamps)
    b = PoseTrajectory3D(poses_se3=g, timestamps=stamps)
    a.align(b, correct_scale=True)
    p = np.asarray(a.poses_se3)
    ate = float(np.sqrt(np.mean(np.sum((p[:, :3, 3] - g[:, :3, 3])**2, axis=-1))))
    translations, rotations = [], []
    for i in range(len(p) - 1):
        if stamps[i + 1] != stamps[i] + 1:
            continue
        pr = np.linalg.inv(p[i]) @ p[i + 1]
        gr = np.linalg.inv(g[i]) @ g[i + 1]
        error = np.linalg.inv(gr) @ pr
        translations.append(np.linalg.norm(error[:3, 3]))
        rotations.append(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
    if not translations:
        raise ValueError("No genuinely adjacent reference frame pairs for RPE")
    return dict(ate_m=ate, rpe_translation_m=float(np.sqrt(np.mean(np.square(translations)))),
                rpe_rotation_deg=float(np.sqrt(np.mean(np.square(rotations)))),
                pose_frames=len(p), rpe_pairs=len(translations))


def point_scores(pred, truth, valid):
    from mv_recon.lingbot_protocol import evaluate_reconstruction
    result = evaluate_reconstruction(pred, truth, np.ones(len(truth), dtype=bool),
                                    pred_mask=valid, with_scale=True,
                                    voxel_size=4/512, icp_threshold=.1,
                                    eval_threshold=.25, eval_thresholds=[.05, .25])
    return {k: float(result[k]) for k in
            ("accuracy", "completeness", "chamfer", "f1_0.05", "f1_0.25")}


def evaluate(args):
    import torch
    from abot_accel.compression.plan import CompressionPlan
    from abot_accel.training.model import load_finetuned_model, read_checkpoint_metadata
    from abot_recon.preprocessing import iter_preprocessed
    from tqdm import tqdm
    manifest_bytes = Path(args.manifest).read_bytes()
    data = json.loads(manifest_bytes)
    if data["format"] != "abot-custom-v1":
        raise ValueError("Unsupported manifest format")
    checkpoint = Path(args.checkpoint).resolve()
    meta = read_checkpoint_metadata(checkpoint)
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                    checkpoint=str(checkpoint), compression=meta, backend=args.backend,
                    depth_assumption=data["reference_assumption"], depth_kind=data["depth_kind"],
                    depth_factor=data["depth_factor"], masks=data["masks"],
                    inference="all listed RGB frames; fresh history per video prefix; BF16 280x504",
                    pose="one Sim3 per video; RMSE; RPE only consecutive original frame numbers",
                    geometry="reference-depth grid; nearest predicted XYZ; observed FoV; one Sim3 then rigid ICP",
                    voxel_size=4/512, icp_threshold=.1, f1_thresholds=[.05, .25],
                    aggregate="equal mean across video sequences; reference units assumed metres")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    protocol["checkpoint_sha256"] = digest.hexdigest()
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    model = load_finetuned_model(checkpoint, CompressionPlan.load(meta["removed"]),
                                 paged_force_fp32=args.backend == "sdpa")
    ray_cache = {}
    rows = []
    for seq in data["sequences"]:
        records = seq["frames"]
        if len(records) > model.paged_max_total_frames:
            raise ValueError(f"{seq['name']}: exceeds checkpoint position capacity")
        folder = output / seq["name"]
        folder.mkdir()
        count = sum(r["valid_pixels"] for r in records)
        if count < 6:
            raise ValueError(f"{seq['name']}: insufficient geometry reference")
        paths = [folder / name for name in ("reference.work.npy", "prediction.work.npy", "valid.work.npy")]
        truth = np.lib.format.open_memmap(paths[0], mode="w+", dtype="float32", shape=(count, 3))
        pred = np.lib.format.open_memmap(paths[1], mode="w+", dtype="float32", shape=(count, 3))
        valid = np.lib.format.open_memmap(paths[2], mode="w+", dtype="bool", shape=(count,))
        model._paged_manager = model._paged_manager_sig = None
        model._ensure_paged_manager(H=280, W=504, dtype=torch.bfloat16, device=torch.device("cuda"))
        reference = state = None
        poses, offset = [], 0
        for i, (frame, _) in enumerate(tqdm(iter_preprocessed([r["rgb"] for r in records]),
                                          total=len(records), desc=seq["name"])):
            record = records[i]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model._forward_frame_paged(frame[None, None].to("cuda", torch.bfloat16),
                    frame_idx=i, ref_hidden=reference, camera_state=state)
            reference = prediction.get("ref_hidden", reference)
            state = prediction.get("camera_state", state)
            poses.append(prediction["camera_poses"][0, 0].float().cpu().numpy())
            if not record["valid_pixels"]:
                continue
            depth = read_depth(record["depth"], data["depth_factor"])
            shape = tuple(record["depth_shape"])
            if depth.shape != shape:
                raise ValueError(f"Depth changed after manifest preparation: {record['depth']}")
            cid = record["camera_id"]
            cache_key = (cid, *shape)
            if cache_key not in ray_cache:
                ray_cache[cache_key] = rays_for_depth(camera_from_spec(data["cameras"][cid]),
                                                     *shape, data["depth_kind"])
            rays = ray_cache[cache_key]
            fov = fov_info(record["size"])
            mask = valid_reference(depth, rays, fov)
            if mask.sum() != record["valid_pixels"]:
                raise ValueError(f"Reference valid pixels changed: {record['depth']}")
            points, pmask = map_prediction(prediction["points"][0, 0].float().cpu().numpy(),
                prediction["local_points"][0, 0].float().cpu().numpy(), fov, shape)
            end = offset + record["valid_pixels"]
            truth[offset:end] = world_points(depth, rays, record["c2w"])[mask]
            pred[offset:end] = points[mask]
            valid[offset:end] = pmask[mask]
            offset = end
        assert offset == count
        poses = np.stack(poses)
        np.save(folder / "camera_poses.npy", poses)
        row = dict(sequence=seq["name"], frames=len(records), geometry_pixels=count,
                   geometry_frames=sum(r["valid_pixels"] > 0 for r in records))
        print(f"{seq['name']}: scoring {count:,} reference pixels; CPU alignment/ICP may take time", flush=True)
        row.update(pose_scores(poses, records))
        row.update(point_scores(pred, truth, valid))
        (folder / "metrics.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
        rows.append(row)
        del truth, pred, valid
        for path in paths:
            path.unlink()
        print(json.dumps(row, indent=2), flush=True)
    metric_keys = ("ate_m", "rpe_translation_m", "rpe_rotation_deg", "accuracy", "completeness",
                   "chamfer", "f1_0.05", "f1_0.25")
    summary = dict(sequences=rows, macro={k: float(np.mean([r[k] for r in rows])) for k in metric_keys})
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["macro"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, help="feat/eleven-dataset-yaml checkout")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="CPU only; scan actual files and save reference manifest")
    prep.add_argument("--rgb", required=True)
    prep.add_argument("--depth", required=True)
    prep.add_argument("--colmap", required=True, help="directory containing cameras.bin and images.bin")
    prep.add_argument("--manifest", required=True)
    prep.add_argument("--depth-kind", choices=("z", "range"), default="z")
    prep.add_argument("--depth-factor", type=float, default=1.0)
    run = sub.add_parser("evaluate", help="stream GPU inference and score 3 pose + 5 point-cloud metrics")
    run.add_argument("--manifest", required=True)
    run.add_argument("--checkpoint", required=True, help="EMA/raw .safetensors; adjacent compression.json")
    run.add_argument("--output", required=True)
    run.add_argument("--backend", choices=("flashinfer", "sdpa"), default="flashinfer")
    args = p.parse_args()
    if args.command == "prepare" and (not np.isfinite(args.depth_factor) or args.depth_factor <= 0):
        p.error("--depth-factor must be positive and finite")
    install_repo(args.repo)
    (prepare if args.command == "prepare" else evaluate)(args)


if __name__ == "__main__":
    main()
