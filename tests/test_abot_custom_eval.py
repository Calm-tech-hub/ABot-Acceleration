"""CPU checks using real pycolmap binary IO and the repository's metric functions."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np
from PIL import Image
import pycolmap
from scipy.spatial.transform import Rotation
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abot_custom_eval as custom


class CustomEvaluationTests(unittest.TestCase):
    def test_names_and_ambiguity(self):
        self.assertEqual(custom.key("DIR/VID_20260811_152120-000000.JPG"),
                         custom.key("vid_20260811_152120_000000.jpg.tiff"))
        self.assertNotEqual(custom.key("VID_202660811_152120_000000.JPG"),
                            custom.key("VID_20260811_152120-000000.jpg"))
        with self.assertRaises(ValueError):
            custom.indexed(["a_000001.jpg", "a-000001.JPG"])

    def test_real_binary_preparation_missing_depth_and_video_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rgb, depth, text, binary = [root / n for n in ("rgb", "depth", "text", "binary")]
            for directory in (rgb, depth, text, binary):
                directory.mkdir()
            (text / "cameras.txt").write_text("1 PINHOLE 64 36 50 50 32 18\n")
            lines = []
            centres = [[0, 0, 0], [1, 0, 0], [1, 1, 0]]
            for i in range(4):
                name = f"VID_20260811_152120-{i:06d}.JPG"
                Image.new("RGB", (64, 36)).save(rgb / name)
                if i != 1:
                    tifffile.imwrite(depth / (name.lower() + ".tif"), np.full((36, 64), 2, np.float32))
                if i < 3:
                    tx, ty, tz = -np.array(centres[i])
                    lines.append(f"{i+1} 1 0 0 0 {tx} {ty} {tz} 1 {name}\n\n")
            Image.new("RGB", (64, 36)).save(rgb / "VID_20260811_154000-000000.JPG")
            (text / "images.txt").write_text("".join(lines))
            (text / "points3D.txt").write_text("")
            reconstruction = pycolmap.Reconstruction(str(text))
            reconstruction.write_binary(str(binary))
            manifest = root / "manifest.json"
            args = argparse.Namespace(colmap=binary, rgb=rgb, depth=depth,
                                      manifest=manifest, depth_factor=1., depth_kind="z")
            custom.prepare(args)
            data = json.loads(manifest.read_text())
            self.assertEqual(data["cameras"]["1"]["model"], "PINHOLE")
            restored_camera = custom.camera_from_spec(data["cameras"]["1"])
            np.testing.assert_allclose(restored_camera.calibration_matrix(),
                                       [[50, 0, 32], [0, 50, 18], [0, 0, 1]])
            self.assertEqual(len(data["sequences"]), 2)
            first = data["sequences"][0]["frames"]
            self.assertEqual([r["number"] for r in first], [0, 1, 2, 3])
            np.testing.assert_allclose(np.array(first[2]["c2w"])[:3, 3], [1, 1, 0])
            self.assertEqual(sum(r["valid_pixels"] > 0 for r in first), 2)
            self.assertIsNone(first[1]["depth"])
            self.assertIsNone(first[3]["c2w"])
            self.assertEqual(len(data["missing_depth"]), 2)
            self.assertEqual(len(data["missing_pose"]), 2)
            with self.assertRaises(FileExistsError):
                custom.prepare(args)

    def test_camera_rays_and_reference_world(self):
        camera = pycolmap.Camera(model="PINHOLE", width=64, height=36,
                                 params=[50, 50, 32, 18])
        rays = custom.rays_for_depth(camera, 36, 64)
        np.testing.assert_allclose(rays[0, 0], [-31.5/50, -17.5/50, 1], atol=1e-7)
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        xyz = custom.world_points(np.full((36, 64), 2.), rays, pose)
        np.testing.assert_allclose(xyz[0, 0], rays[0, 0] * 2 + [1, 2, 3], atol=1e-6)
        ranges = custom.rays_for_depth(camera, 36, 64, "range")
        np.testing.assert_allclose(np.linalg.norm(ranges, axis=-1), 1, atol=1e-6)

    def test_crop_and_pad_mapping(self):
        fov = custom.fov_info((3840, 2160))
        self.assertEqual((fov.resized_h, fov.crop_top, fov.crop_bottom), (284, 2, 2))
        world = np.ones((280, 504, 3), np.float32)
        local = world.copy()
        mapped, valid = custom.map_prediction(world, local, fov, (252, 448))
        self.assertEqual(mapped.shape, (252, 448, 3))
        self.assertFalse(valid[:2].any())
        self.assertFalse(valid[-2:].any())
        self.assertTrue(valid[2:-2].all())
        local[..., 2] = -1
        self.assertFalse(custom.map_prediction(world, local, fov, (252, 448))[1].any())
        fov = custom.fov_info((1000, 100))
        world[:] = 999
        world[fov.valid_row_slice()] = 2
        local[:] = 1
        mapped, valid = custom.map_prediction(world, local, fov, (100, 1000))
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(mapped, 2)

    def test_pose_matches_repository_and_keeps_gap_out_of_rpe(self):
        from abot_accel.evaluation.data import pose_metrics
        rng = np.random.default_rng(2)
        truth = np.tile(np.eye(4), (8, 1, 1))
        truth[:, :3, 3] = rng.normal(size=(8, 3))
        truth[:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(8, 3)) * .2).as_matrix()
        predicted = truth.copy()
        predicted[:, :3, 3] = 2.3 * truth[:, :3, 3] + [1, -2, 4]
        predicted[:, :3, 3] += rng.normal(size=(8, 3)) * .01
        records = [dict(c2w=pose.tolist(), number=i) for i, pose in enumerate(truth)]
        scores = custom.pose_scores(predicted, records)
        reference = pose_metrics(predicted, truth)
        for k, value in reference.items():
            self.assertAlmostEqual(scores[k], value, places=10)
        for i in range(4, 8):
            records[i]["number"] += 1
        self.assertEqual(custom.pose_scores(predicted, records)["rpe_pairs"], 6)

    def test_real_point_metrics_after_sim3_and_icp(self):
        rng = np.random.default_rng(5)
        truth = rng.normal(size=(400, 3)).astype(np.float32)
        predicted = truth * 2.5 + [1, -3, 4]
        scores = custom.point_scores(predicted, truth, np.ones(len(truth), bool))
        self.assertLess(scores["chamfer"], 1e-6)
        self.assertEqual(scores["f1_0.05"], 100)
        self.assertEqual(scores["f1_0.25"], 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    args, remaining = parser.parse_known_args()
    custom.install_repo(args.repo)
    unittest.main(argv=[__file__, *remaining])
