#!/usr/bin/env python3
"""
PBR Map Extraction Pipeline for Monocular 2D-to-3D Relighting.

Processes paired (albedo, raw depth) images into web-ready 3D relighting maps:
  - albedo.jpg       : High-quality sRGB base color
  - depth.png        : Edge-refined, normalized grayscale height/depth map
  - normal.png       : Multi-scale tangent-space normal map (OpenGL +Y up)
  - roughness_ao.png : Packed PBR channels (R=Roughness, G=HBAO, B=Metallic)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


SCENE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

SCENE_METADATA: dict[str, dict[str, Any]] = {
    "marble-bust": {
        "title": "Classical Marble Bust",
        "shortTitle": "Marble Bust",
        "subtitle": "Carved travertine bust in a stepped architectural concrete niche",
        "defaultPreset": "architectural",
        "depthScale": 0.38,
        "microStrength": 0.32,
        "macroStrength": 3.3,
    },
    "studio-desk": {
        "title": "Hardware Studio Desk",
        "shortTitle": "Studio Desk",
        "subtitle": "Anodized keyboard, fluted ceramic mug, brushed brass lamp & ribbed concrete",
        "defaultPreset": "golden-hour",
        "depthScale": 0.30,
        "microStrength": 0.28,
        "macroStrength": 3.1,
    },
    "gym-iron": {
        "title": "Cast-Iron Gym Floor",
        "shortTitle": "Gym Iron",
        "subtitle": "Knurled steel hex dumbbell & matte cast-iron kettlebell on rubber flooring",
        "defaultPreset": "neon-rim",
        "depthScale": 0.32,
        "microStrength": 0.38,
        "macroStrength": 3.2,
    },
}


def sanitize_scene_id(scene_id: str) -> str:
    """Validate and sanitize a scene identifier to prevent path traversal or flag injection."""
    if not isinstance(scene_id, str):
        raise ValueError("Scene ID must be a string.")
    if "\x00" in scene_id or "/" in scene_id or "\\" in scene_id or ".." in scene_id:
        raise ValueError(f"Unsafe scene ID rejected: {scene_id!r}")
    cleaned = scene_id.strip().lower()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError(f"Invalid scene ID (empty or leading dash): {scene_id!r}")
    if not SCENE_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Scene ID must match [a-z0-9][a-z0-9_-]{{0,63}}, got: {scene_id!r}"
        )
    return cleaned


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    ksize = 2 * radius + 1
    return cv2.boxFilter(img, ddepth=-1, ksize=(ksize, ksize), borderType=cv2.BORDER_REFLECT101)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 6, eps: float = 1e-3) -> np.ndarray:
    """Edge-preserving guided filter (He et al.) operating on float32 arrays in [0, 1]."""
    guide_f = guide.astype(np.float32)
    src_f = src.astype(np.float32)

    mean_i = _box_filter(guide_f, radius)
    mean_p = _box_filter(src_f, radius)
    mean_ip = _box_filter(guide_f * src_f, radius)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = _box_filter(guide_f * guide_f, radius)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)

    return np.clip(mean_a * guide_f + mean_b, 0.0, 1.0)


def refine_depth_map(albedo_rgb: np.ndarray, depth_raw: np.ndarray) -> np.ndarray:
    """
    Normalize raw grayscale depth to [0, 1] and snap silhouette edges to albedo luminance
    using a bilateral denoise pass followed by a guided edge-refinement pass.
    """
    if depth_raw.ndim == 3:
        depth_gray = cv2.cvtColor(depth_raw, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        depth_gray = depth_raw.astype(np.float32)

    if depth_gray.max() > 1.0:
        depth_gray /= 255.0

    h, w = albedo_rgb.shape[:2]
    if depth_gray.shape[:2] != (h, w):
        depth_gray = cv2.resize(depth_gray, (w, h), interpolation=cv2.INTER_CUBIC)

    depth_gray = np.nan_to_num(depth_gray, nan=0.0, posinf=1.0, neginf=0.0)

    lo, hi = np.percentile(depth_gray, [0.5, 99.5])
    if hi - lo > 1e-5:
        depth_norm = np.clip((depth_gray - lo) / (hi - lo), 0.0, 1.0)
    else:
        depth_norm = np.clip(depth_gray, 0.0, 1.0)

    # Suppress subtle 8-bit quantization steps while keeping object silhouettes razor-sharp.
    depth_bilat = cv2.bilateralFilter(depth_norm.astype(np.float32), d=5, sigmaColor=0.045, sigmaSpace=4.0)

    # Guide depth silhouettes tightly onto albedo luminance edges with a small radius
    # to avoid feathering thin foreground edges (e.g., lamp stems, kettlebell handles).
    albedo_f = albedo_rgb.astype(np.float32)
    if albedo_f.max() > 1.0:
        albedo_f /= 255.0
    lum = (0.2126 * albedo_f[..., 0] + 0.7152 * albedo_f[..., 1] + 0.0722 * albedo_f[..., 2]).astype(np.float32)

    depth_guided = guided_filter(lum, depth_bilat, radius=3, eps=4.0e-4)
    refined = 0.55 * depth_guided + 0.45 * depth_bilat

    # Final clean normalization preserving [0, 1] range.
    r_lo, r_hi = float(refined.min()), float(refined.max())
    if r_hi - r_lo > 1e-5:
        refined = (refined - r_lo) / (r_hi - r_lo)

    return np.clip(np.nan_to_num(refined, nan=0.0), 0.0, 1.0).astype(np.float32)


def compute_normal_map(
    depth: np.ndarray,
    albedo_rgb: np.ndarray | None = None,
    macro_strength: float = 3.2,
    micro_strength: float = 0.35,
) -> np.ndarray:
    """
    Compute a unit-length tangent-space normal map in OpenGL (+Y up, +Z out) convention.

    Fuses multi-scale macro gradients derived from the refined depth field with subtle
    high-pass micro-relief gradients from the albedo luminance.
    Returns float32 array in [-1, 1] of shape (H, W, 3).
    """
    depth_f = np.nan_to_num(depth.astype(np.float32), nan=0.0)
    h, w = depth_f.shape[:2]

    # Multi-scale edge-preserving depth gradients: bilateral filtering smooths interior
    # curved volumes (marble face, kettlebell belly, mug cylinder) while strictly refusing
    # to bleed across foreground/background depth cliffs (zero background normal halos).
    d_fine = cv2.bilateralFilter(depth_f, d=5, sigmaColor=0.05, sigmaSpace=1.4)
    d_med = cv2.bilateralFilter(depth_f, d=9, sigmaColor=0.09, sigmaSpace=3.2)
    d_broad = cv2.bilateralFilter(depth_f, d=17, sigmaColor=0.14, sigmaSpace=8.0)

    gx_fine = cv2.Sobel(d_fine, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
    gy_fine = cv2.Sobel(d_fine, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
    gx_med = cv2.Sobel(d_med, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
    gy_med = cv2.Sobel(d_med, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
    gx_broad = cv2.Sobel(d_broad, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
    gy_broad = cv2.Sobel(d_broad, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)

    # Scale relative to image resolution so physical world-space slopes remain invariant
    # across image sizes (dz_world / dx_world ~ gx * w * depthScale / (2 * aspect)).
    res_scale = max(w, h) / 48.0
    s_fine = res_scale * macro_strength * 0.18
    s_med = res_scale * macro_strength * 0.34
    s_broad = res_scale * macro_strength * 0.56

    dz_du = (
        np.tanh(gx_fine * s_fine) * 0.65
        + np.tanh(gx_med * s_med) * 0.70
        + np.tanh(gx_broad * s_broad) * 0.80
    )
    dz_dv = (
        np.tanh(gy_fine * s_fine) * 0.65
        + np.tanh(gy_med * s_med) * 0.70
        + np.tanh(gy_broad * s_broad) * 0.80
    )

    # Final soft ceiling to prevent grazing edges from turning pitch-black
    dz_du = np.tanh(dz_du * 0.65) * 1.95
    dz_dv = np.tanh(dz_dv * 0.65) * 1.95

    if albedo_rgb is not None and micro_strength > 0.0:
        albedo_f = albedo_rgb.astype(np.float32)
        if albedo_f.max() > 1.0:
            albedo_f /= 255.0
        lum = (0.2126 * albedo_f[..., 0] + 0.7152 * albedo_f[..., 1] + 0.0722 * albedo_f[..., 2]).astype(np.float32)
        low_freq = cv2.GaussianBlur(lum, (0, 0), sigmaX=3.2, borderType=cv2.BORDER_REFLECT101)
        high_pass = lum - low_freq

        mx = cv2.Sobel(high_pass, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)
        my = cv2.Sobel(high_pass, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0, borderType=cv2.BORDER_REFLECT101)

        # Dampen micro-detail on sharp depth silhouettes to avoid halo beveling.
        depth_edge_mag = np.sqrt(gx_fine * gx_fine + gy_fine * gy_fine)
        silhouette_damp = np.exp(-depth_edge_mag * 28.0)

        dz_du += mx * (micro_strength * 5.5) * silhouette_damp
        dz_dv += my * (micro_strength * 5.5) * silhouette_damp

    # OpenGL tangent space (+X right, +Y up, +Z out):
    # Tangent_x = (1, 0, dz/du), Tangent_y = (0, 1, -dz/dv) -> N = (-dz/du, +dz/dv, 1)
    nx = -dz_du
    ny = dz_dv
    nz = np.ones_like(depth_f, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm
    ny /= norm
    nz = np.maximum(nz / norm, 0.05)

    # Re-normalize after nz floor to guarantee unit vectors everywhere.
    norm2 = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normals = np.stack([nx / norm2, ny / norm2, nz / norm2], axis=-1)
    return np.nan_to_num(normals, nan=0.0).astype(np.float32)


def encode_normal_map_uint8(normals: np.ndarray) -> np.ndarray:
    """Encode unit tangent-space normals in [-1, 1] into uint8 RGB [0, 255]."""
    encoded = np.clip(normals * 0.5 + 0.5, 0.0, 1.0)
    return np.rint(encoded * 255.0).astype(np.uint8)


def compute_hbao(depth: np.ndarray, radii: tuple[int, ...] = (4, 12, 26), depth_gain: float = 55.0) -> np.ndarray:
    """
    Compute Horizon-Based Ambient Occlusion (HBAO) deterministically from the depth map.
    Cavities and recessed corners return lower values; exposed ridges stay close to 1.0.
    """
    depth_f = np.nan_to_num(depth.astype(np.float32), nan=0.0)
    h, w = depth_f.shape[:2]

    # 8 compass directions
    angles = [i * (math.pi / 4.0) for i in range(8)]
    occ_accum = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0

    for radius in radii:
        # Closer samples contribute slightly more to crisp contact occlusion.
        r_weight = 1.0 / math.sqrt(float(radius))
        for ang in angles:
            dx = int(round(math.cos(ang) * radius))
            dy = int(round(math.sin(ang) * radius))
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue

            # Shift depth field with border clamping
            shifted = np.pad(
                depth_f,
                ((max(dy, 0), max(-dy, 0)), (max(dx, 0), max(-dx, 0))),
                mode="edge",
            )
            y0 = max(-dy, 0)
            x0 = max(-dx, 0)
            neighbor = shifted[y0 : y0 + h, x0 : x0 + w]

            delta_z = neighbor - depth_f
            # Ignore massive background/foreground cliff jumps so floating silhouettes don't black-halo
            cliff_mask = np.exp(-np.maximum(delta_z - 0.18, 0.0) * 14.0)
            horizon_sin = np.sin(np.arctan(np.maximum(delta_z * depth_gain, 0.0) / dist))
            occ_accum += horizon_sin * cliff_mask * r_weight
            weight_sum += r_weight

    occlusion = occ_accum / max(weight_sum, 1e-6)
    ao = np.clip(1.0 - occlusion * 1.45, 0.22, 1.0)
    ao = cv2.GaussianBlur(ao.astype(np.float32), (0, 0), sigmaX=1.5, borderType=cv2.BORDER_REFLECT101)
    return np.clip(ao, 0.22, 1.0).astype(np.float32)


def compute_roughness_ao_map(albedo_rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Pack physically-motivated PBR channels into uint8 RGB:
      R = Roughness  [0.18 .. 0.92]
      G = HBAO       [0.22 .. 1.00]
      B = Metallic / Specular reflectance mask [0.04 .. 0.90]
    """
    albedo_f = albedo_rgb.astype(np.float32)
    if albedo_f.max() > 1.0:
        albedo_f /= 255.0

    lum = (0.2126 * albedo_f[..., 0] + 0.7152 * albedo_f[..., 1] + 0.0722 * albedo_f[..., 2]).astype(np.float32)
    hsv = cv2.cvtColor((np.clip(albedo_f, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0]  # [0..179]
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    # Local high-frequency micro-contrast (rough/porous surfaces vs smooth satin materials)
    blur_lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=2.2, borderType=cv2.BORDER_REFLECT101)
    local_var = cv2.GaussianBlur((lum - blur_lum) ** 2, (0, 0), sigmaX=3.5, borderType=cv2.BORDER_REFLECT101)
    texture_energy = np.clip(np.sqrt(np.maximum(local_var, 0.0)) * 9.0, 0.0, 1.0)

    ao = compute_hbao(depth)

    # Detect metallic/specular highlights: warm brass/gold hues or crisp neutral steel sheen
    brass_mask = np.clip(
        ((hue >= 14.0) & (hue <= 34.0)).astype(np.float32) * np.clip((sat - 0.18) * 3.0, 0.0, 1.0) * np.clip((val - 0.25) * 2.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    steel_mask = np.clip(
        (sat < 0.14).astype(np.float32) * np.clip((val - 0.42) * 2.4, 0.0, 1.0) * np.clip(texture_energy * 1.4, 0.2, 1.0),
        0.0,
        1.0,
    )
    metallic = np.clip(0.06 + 0.72 * brass_mask + 0.48 * steel_mask, 0.04, 0.90)
    metallic = cv2.GaussianBlur(metallic.astype(np.float32), (0, 0), sigmaX=1.8, borderType=cv2.BORDER_REFLECT101)

    # Roughness: smoother on metallic/bright satin surfaces, rougher on dark matte cavities & pores
    roughness = 0.64 + 0.18 * texture_energy - 0.22 * metallic - 0.14 * np.clip(val - 0.5, 0.0, 0.5) + 0.12 * (1.0 - ao)
    roughness = np.clip(roughness, 0.20, 0.92).astype(np.float32)

    packed = np.stack([roughness, ao, metallic], axis=-1)
    return np.rint(np.clip(packed, 0.0, 1.0) * 255.0).astype(np.uint8)


def compute_edge_alignment(albedo_rgb: np.ndarray, depth: np.ndarray) -> float:
    """
    Measure alignment between depth discontinuities and albedo luminance edges.
    Returns fraction of significant depth edges that fall within 4 px of an albedo edge [0, 1].
    """
    albedo_gray = cv2.cvtColor(albedo_rgb, cv2.COLOR_RGB2GRAY) if albedo_rgb.ndim == 3 else albedo_rgb
    depth_u8 = np.rint(np.clip(depth, 0.0, 1.0) * 255.0).astype(np.uint8)

    albedo_edges = cv2.Canny(albedo_gray, 35, 110)
    depth_edges = cv2.Canny(depth_u8, 18, 60)

    depth_edge_count = int(np.count_nonzero(depth_edges))
    if depth_edge_count == 0:
        return 1.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    albedo_dilated = cv2.dilate(albedo_edges, kernel)
    aligned = int(np.count_nonzero((depth_edges > 0) & (albedo_dilated > 0)))
    return float(aligned / depth_edge_count)


def process_scene(
    scene_id: str,
    albedo_path: Path,
    depth_path: Path,
    output_root: Path,
    max_width: int = 1280,
) -> dict[str, Any]:
    """Process one (albedo, depth_raw) pair into web-ready relighting assets."""
    clean_id = sanitize_scene_id(scene_id)
    out_dir = output_root / clean_id
    out_dir.mkdir(parents=True, exist_ok=True)

    albedo_img = Image.open(albedo_path).convert("RGB")
    depth_img = Image.open(depth_path).convert("L")

    if albedo_img.width > max_width:
        scale = max_width / float(albedo_img.width)
        new_size = (max_width, max(1, int(round(albedo_img.height * scale))))
        albedo_img = albedo_img.resize(new_size, Image.Resampling.LANCZOS)

    if depth_img.size != albedo_img.size:
        depth_img = depth_img.resize(albedo_img.size, Image.Resampling.BICUBIC)

    albedo_np = np.asarray(albedo_img, dtype=np.uint8)
    depth_raw_np = np.asarray(depth_img, dtype=np.uint8)

    meta = SCENE_METADATA.get(
        clean_id,
        {
            "title": clean_id.replace("-", " ").title(),
            "subtitle": "Custom relightable 3D scene",
            "defaultPreset": "golden-hour",
            "depthScale": 0.40,
            "microStrength": 0.32,
            "macroStrength": 3.2,
        },
    )

    depth_refined = refine_depth_map(albedo_np, depth_raw_np)
    normals = compute_normal_map(
        depth_refined,
        albedo_np,
        macro_strength=float(meta["macroStrength"]),
        micro_strength=float(meta["microStrength"]),
    )
    normal_u8 = encode_normal_map_uint8(normals)
    roughness_ao_u8 = compute_roughness_ao_map(albedo_np, depth_refined)
    alignment_score = compute_edge_alignment(albedo_np, depth_refined)

    albedo_out = out_dir / "albedo.jpg"
    depth_out = out_dir / "depth.png"
    normal_out = out_dir / "normal.png"
    roughness_ao_out = out_dir / "roughness_ao.png"

    Image.fromarray(albedo_np, mode="RGB").save(albedo_out, format="JPEG", quality=92, optimize=True)
    Image.fromarray(np.rint(depth_refined * 255.0).astype(np.uint8), mode="L").save(
        depth_out, format="PNG", optimize=True
    )
    Image.fromarray(normal_u8, mode="RGB").save(normal_out, format="PNG", optimize=True)
    Image.fromarray(roughness_ao_u8, mode="RGB").save(roughness_ao_out, format="PNG", optimize=True)

    return {
        "id": clean_id,
        "title": meta["title"],
        "shortTitle": meta.get("shortTitle", meta["title"]),
        "subtitle": meta["subtitle"],
        "defaultPreset": meta["defaultPreset"],
        "depthScale": meta["depthScale"],
        "width": albedo_img.width,
        "height": albedo_img.height,
        "edgeAlignmentScore": round(alignment_score, 4),
        "maps": {
            "albedo": f"assets/scenes/{clean_id}/albedo.jpg",
            "depth": f"assets/scenes/{clean_id}/depth.png",
            "normal": f"assets/scenes/{clean_id}/normal.png",
            "roughnessAo": f"assets/scenes/{clean_id}/roughness_ao.png",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PBR relighting maps from albedo + depth images.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Directory containing <scene-id>/albedo.png and <scene-id>/depth_raw.png",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets/scenes"),
        help="Destination directory for processed scene maps and scenes.json",
    )
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=["marble-bust", "studio-desk", "gym-iron"],
        help="Scene IDs to process in order",
    )
    parser.add_argument("--max-width", type=int, default=1280, help="Maximum texture width in pixels")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_scenes: list[dict[str, Any]] = []

    for scene_id in args.scenes:
        clean_id = sanitize_scene_id(scene_id)
        scene_raw = args.raw_dir / clean_id
        albedo_path = scene_raw / "albedo.png"
        depth_path = scene_raw / "depth_raw.png"
        if not albedo_path.exists() or not depth_path.exists():
            raise FileNotFoundError(
                f"Missing inputs for scene {clean_id}: expected {albedo_path} and {depth_path}"
            )
        entry = process_scene(clean_id, albedo_path, depth_path, args.out_dir, max_width=args.max_width)
        manifest_scenes.append(entry)
        print(
            f"[OK] {clean_id}: {entry['width']}x{entry['height']} | "
            f"edge_alignment={entry['edgeAlignmentScore']:.3f}"
        )

    manifest_path = args.out_dir / "scenes.json"
    manifest_path.write_text(
        json.dumps({"version": 1, "scenes": manifest_scenes}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
