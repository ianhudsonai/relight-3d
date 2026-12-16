#!/usr/bin/env python3
"""Unit tests for the PBR map extraction pipeline and generated scene assets."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from extract_maps import (  # noqa: E402
    compute_edge_alignment,
    compute_hbao,
    compute_normal_map,
    compute_roughness_ao_map,
    encode_normal_map_uint8,
    refine_depth_map,
    sanitize_scene_id,
)


class TestSanitizeSceneId(unittest.TestCase):
    def test_valid_ids(self) -> None:
        self.assertEqual(sanitize_scene_id("marble-bust"), "marble-bust")
        self.assertEqual(sanitize_scene_id("Studio_Desk_01"), "studio_desk_01")

    def test_rejects_traversal_and_unsafe_chars(self) -> None:
        bad_inputs = [
            "",
            "   ",
            "-rf",
            "--flag",
            "../etc/passwd",
            "foo/bar",
            "foo\\bar",
            "scene\x00name",
            "scene with spaces",
            "scene;rm",
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sanitize_scene_id(bad)


class TestDepthRefinement(unittest.TestCase):
    def test_bounds_monotonicity_and_no_nans(self) -> None:
        h, w = 64, 96
        grad = np.linspace(0.0, 1.0, w, dtype=np.float32)
        depth_raw = np.tile(grad[None, :], (h, 1))
        albedo = np.stack([depth_raw, depth_raw, depth_raw], axis=-1) * 255.0

        refined = refine_depth_map(albedo.astype(np.uint8), depth_raw)
        self.assertEqual(refined.shape, (h, w))
        self.assertFalse(np.isnan(refined).any())
        self.assertGreaterEqual(float(refined.min()), 0.0)
        self.assertLessEqual(float(refined.max()), 1.0)

        # Horizontal profile across the middle row must stay monotonically increasing
        mid_row = refined[h // 2, 6:-6]
        self.assertGreater(float(mid_row[-1] - mid_row[0]), 0.7)
        diffs = np.diff(mid_row)
        self.assertGreater(float(np.mean(diffs >= -1e-4)), 0.95)


class TestNormalMapDerivation(unittest.TestCase):
    def test_flat_plane_points_straight_out(self) -> None:
        flat_depth = np.full((64, 64), 0.5, dtype=np.float32)
        normals = compute_normal_map(flat_depth, albedo_rgb=None, macro_strength=3.0, micro_strength=0.0)
        encoded = encode_normal_map_uint8(normals)

        self.assertEqual(normals.shape, (64, 64, 3))
        np.testing.assert_allclose(normals[..., 0], 0.0, atol=1e-4)
        np.testing.assert_allclose(normals[..., 1], 0.0, atol=1e-4)
        np.testing.assert_allclose(normals[..., 2], 1.0, atol=1e-4)
        self.assertTrue(np.all(encoded[..., 0] == 128))
        self.assertTrue(np.all(encoded[..., 1] == 128))
        self.assertTrue(np.all(encoded[..., 2] == 255))

    def test_unit_length_and_slope_direction(self) -> None:
        # Ramp rising from left (0) to right (1) -> surface tilts left (nx < 0)
        x_ramp = np.tile(np.linspace(0.0, 1.0, 96, dtype=np.float32)[None, :], (64, 1))
        n_x = compute_normal_map(x_ramp, albedo_rgb=None, macro_strength=3.0, micro_strength=0.0)
        lengths = np.linalg.norm(n_x, axis=-1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-4)
        self.assertLess(float(np.mean(n_x[10:-10, 10:-10, 0])), -0.05)

        # Ramp rising from top (0) to bottom (1) -> surface faces upward in +Y (ny > 0)
        y_ramp = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None], (1, 96))
        n_y = compute_normal_map(y_ramp, albedo_rgb=None, macro_strength=3.0, micro_strength=0.0)
        self.assertGreater(float(np.mean(n_y[10:-10, 10:-10, 1])), 0.05)

        # Local hemispherical dome must tilt outward in all four quadrants
        yy, xx = np.mgrid[-1.0:1.0:96j, -1.0:1.0:96j].astype(np.float32)
        dome = np.clip(1.0 - (xx * xx + yy * yy) * 1.4, 0.0, 1.0)
        n_dome = compute_normal_map(dome, albedo_rgb=None, macro_strength=3.2, micro_strength=0.0)
        self.assertLess(float(n_dome[48, 32, 0]), -0.10)     # left side tilts left
        self.assertGreater(float(n_dome[48, 64, 0]), 0.10)   # right side tilts right
        self.assertGreater(float(n_dome[32, 48, 1]), 0.10)   # top side tilts up
        self.assertLess(float(n_dome[64, 48, 1]), -0.10)     # bottom side tilts down


class TestRoughnessAndHbao(unittest.TestCase):
    def test_cavity_darker_than_ridge(self) -> None:
        h, w = 96, 96
        depth = np.full((h, w), 0.75, dtype=np.float32)
        # Carve a recessed cavity in the center and a raised ridge near the corner
        depth[38:58, 38:58] = 0.62
        depth[8:24, 8:24] = 0.88

        ao = compute_hbao(depth)
        self.assertFalse(np.isnan(ao).any())
        cavity_ao = float(np.mean(ao[43:53, 43:53]))
        ridge_ao = float(np.mean(ao[12:20, 12:20]))
        self.assertLess(cavity_ao, ridge_ao - 0.08)

        albedo = np.full((h, w, 3), 160, dtype=np.uint8)
        packed = compute_roughness_ao_map(albedo, depth)
        self.assertEqual(packed.shape, (h, w, 3))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertLess(float(np.mean(packed[43:53, 43:53, 1])), float(np.mean(packed[12:20, 12:20, 1])))


class TestManifestAndAssetIntegrity(unittest.TestCase):
    def test_all_preset_scenes_exist_and_align(self) -> None:
        manifest_path = REPO_ROOT / "assets" / "scenes" / "scenes.json"
        self.assertTrue(manifest_path.exists(), f"Missing manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        scenes = manifest.get("scenes", [])
        scene_ids = {s["id"] for s in scenes}
        self.assertEqual(scene_ids, {"marble-bust", "studio-desk", "gym-iron"})

        for scene in scenes:
            expected_size = (scene["width"], scene["height"])
            self.assertGreaterEqual(scene["edgeAlignmentScore"], 0.85)
            for key in ("albedo", "depth", "normal", "roughnessAo"):
                asset_path = REPO_ROOT / scene["maps"][key]
                self.assertTrue(asset_path.exists(), f"Missing {asset_path}")
                with Image.open(asset_path) as img:
                    self.assertEqual(img.size, expected_size, f"Size mismatch on {asset_path}")
                    arr = np.asarray(img, dtype=np.float32)
                    self.assertGreater(float(arr.std()), 4.0, f"Asset appears blank: {asset_path}")

            # Verify live edge alignment on shipped albedo + depth
            albedo_np = np.asarray(Image.open(REPO_ROOT / scene["maps"]["albedo"]).convert("RGB"))
            depth_np = np.asarray(Image.open(REPO_ROOT / scene["maps"]["depth"]).convert("L"), dtype=np.float32) / 255.0
            score = compute_edge_alignment(albedo_np, depth_np)
            self.assertGreaterEqual(score, 0.85)


if __name__ == "__main__":
    unittest.main()
