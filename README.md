# Relight 3D Studio

Turn a single flat 2D photograph into an interactive, 60 FPS relightable 3D scene running directly in the browser with **WebGPU (WGSL)** and automatic **WebGL2 (GLSL ES 3.00)** fallback.

No build step, no `node_modules`, and zero runtime server dependencies.

## What It Does

- **3D Displaced Mesh:** Lifts a dense `224 × 126` grid (`56,448` triangles) along Z from a pixel-aligned depth map so camera orbit reveals genuine 3D parallax.
- **Physically-Based Dual-Light Relighting:** Real-time Cook-Torrance GGX specular + Lambert diffuse shading with a draggable 3D key light, secondary rim/fill light, horizon-based ambient occlusion (HBAO), and ACES filmic tone mapping.
- **Dynamic Cast Shadows:** 32-step screen-space heightfield raymarching with low-variance interleaved gradient noise dithering casts smooth moving shadows across surfaces as you drag the light.
- **WebGPU + WebGL2 Parity:** Tries `navigator.gpu` (`src/shaders/relight.wgsl`) first and seamlessly falls back to WebGL2 (`src/shaders/relight-glsl.js`) with matching math and visuals.
- **5 Inspection Modes + Split Wipe:** Switch live between `Final Relit`, `Original 2D`, `Depth Map`, `Surface Normals`, and `3D Wireframe`, or drag the live Before/After split compare handle.
- **Upload Your Own Photo:** Drop any local PNG/JPG/WebP in the browser for instant client-side depth/normal estimation (zero server upload).

## Architecture

```text
2D Neutral Photo + Aligned Depth Map
        │
        ▼  scripts/extract_maps.py (offline PBR bake)
  ┌────────────────────────────────────────────────┐
  │ albedo.jpg        · sRGB base color            │
  │ depth.png         · bilateral + guided depth   │
  │ normal.png        · 3-scale tangent normals    │
  │ roughness_ao.png  · R=Rough, G=HBAO, B=Metal   │
  └────────────────────────────────────────────────┘
        │
        ▼  Browser Static ES Modules (src/main.js)
  ┌────────────────────────────────────────────────┐
  │ createRelightRenderer()                        │
  │  ├── WebGPURenderer (relight.wgsl)             │
  │  └── WebGL2Renderer (relight-glsl.js fallback) │
  └────────────────────────────────────────────────┘
        │
        ▼
  56.4k-triangle 3D mesh · 32-step raymarched shadows · 60 FPS
```

## Quick Start

Serve the repository over any local static HTTP server (required for ES modules and texture fetch):

```bash
python3 -m http.server 8080
```

Open `http://localhost:8080` in Chrome, Edge, Arc, or Safari.

- **Drag on canvas:** Move the 3D key light in X/Y.
- **Shift + Drag** (or click **Orbit 3D**): Rotate the 3D perspective camera.
- **Scroll wheel:** Zoom camera in/out.
- **Query param:** Append `?backend=webgl2` to test the WebGL2 fallback path explicitly.

## Generating Maps for Custom Photos

If you have a neutral-lit photo (`albedo.png`) and a matching grayscale depth map (`depth_raw.png`) inside `raw/<scene-id>/`:

```bash
python3 scripts/extract_maps.py \
  --raw-dir path/to/raw \
  --out-dir assets/scenes \
  --scenes my-scene
```

The pipeline runs bilateral denoising, guided edge refinement against albedo luminance, 3-scale edge-preserving tangent-space normal derivation + micro-relief fusion, and 8-direction Horizon-Based Ambient Occlusion (HBAO).

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

See [GUIDE.md](GUIDE.md) for a plain-English walkthrough of the 3D math, normal maps, raymarched shadows, and WebGPU/WebGL2 renderer design.
