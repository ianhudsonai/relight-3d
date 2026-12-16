# How Relight 3D Works (Plain-English 80/20 Guide)

You do not need a graphics PhD to understand every part of this pipeline. Four core ideas turn a flat 2D picture into a relightable 3D scene running at 60 frames per second in your browser.

---

## 1. Lifting a Flat Photo into 3D (Vertex Displacement)

A normal photo is a flat rectangle of pixels. To give it real 3D parallax when you tilt the camera, the renderer builds a dense sheet of `224 × 126` quads (`56,448` triangles) instead of a single 2-triangle square.

Before drawing each vertex, the **vertex shader** looks up the pixel's brightness in `depth.png`:

- Bright white (`1.0`) = closest to the camera -> pushes the vertex forward along `+Z`.
- Mid-gray (`0.5`) = middle of the scene -> stays near `Z = 0`.
- Deep black (`0.0`) = farthest background -> pushes the vertex backward along `-Z`.

```text
z = (depth - 0.5) * depthScale
```

Switch to **3D Wireframe** mode and toggle **Orbit 3D** to see this displaced triangle mesh directly.

---

## 2. Why Normal Maps Look Purple-Blue (and How They Relight Surfaces)

A depth map tells the GPU *how close* a surface is, but lighting depends on *which direction* the surface is tilted.

A **tangent-space normal map** (`normal.png`) stores a 3D unit arrow `(Nx, Ny, Nz)` at every pixel inside RGB colors:

- **Red (`Nx`)** = tilt left/right (`0` = left, `128` = flat, `255` = right)
- **Green (`Ny`)** = tilt down/up (`0` = down, `128` = flat, `255` = up)
- **Blue (`Nz`)** = pointing out toward the camera (almost always positive -> `128..255`)

That is why a flat wall pointing straight at you has arrow `(0, 0, 1)`, which encodes to RGB `(128, 128, 255)` — classic normal-map lavender-blue!

During offline map prep (`scripts/extract_maps.py`), we derive normals by measuring the slope of the depth map across **three bilateral (edge-preserving) scales** and fusing subtle high-pass surface texture (like dumbbell knurling or marble chisel grooves). Using bilateral filtering instead of a plain Gaussian blur prevents foreground silhouettes from bleeding a glowing normal halo onto the background wall.

At render time, relighting comes down to one dot product:

```text
brightness = max(dot(SurfaceNormal, DirectionToLight), 0.0)
```

When the surface faces the light, `dot(N, L)` is near `1.0` (bright). When it tilts away, it drops smoothly to `0.0` (shadowed). Adding the **GGX specular term** and our packed **roughness / metallic / HBAO map** (`roughness_ao.png`) makes brushed brass and knurled steel catch tight glints while matte rubber and concrete stay softly diffused.

---

## 3. Casting Moving Shadows Without a 3D Raytracer (Heightfield Raymarching)

`dot(N, L)` handles how a surface shades itself, but it cannot tell whether *another object* stands between the pixel and the light (like the marble bust blocking light from hitting the recessed alcove wall behind it).

To cast real moving shadows at 60 FPS, the fragment shader walks **32 steps** from the current pixel straight toward the 3D key light in `(u, v, height)` space:

1. At each step along the ray, compare the ray's height (`rayH`) against the depth map height (`mapH`) stored at that UV coordinate.
2. If `mapH > rayH`, something taller is blocking the light!
3. Record a blended max + soft-average penumbra occlusion value and add tiny per-pixel interleaved gradient noise to the step offset so 32 steps look velvety-smooth instead of stippled or banded.

When you drag the key light from left to right, every pixel re-marches toward the new light position every frame, sweeping real shadows across the background wall and floor.

---

## 4. Native WebGPU + Automatic WebGL2 Fallback

WebGPU is the modern successor to WebGL, with explicit pipelines and the **WGSL** shading language (`src/shaders/relight.wgsl`). However, some browsers, older GPUs, or sandboxed environments do not expose a WebGPU adapter.

`src/engine/renderer.js` hides that split behind one tiny interface (`init`, `setSceneMaps`, `render`, `dispose`):

1. Try `WebGPURenderer` first (`navigator.gpu.requestAdapter()`).
2. If unavailable or if initialization fails, fall back automatically to `WebGL2Renderer` (`src/shaders/relight-glsl.js`).

Both backends share the exact same `Float32Array` uniform layout (`src/engine/math.js`), with one subtle matrix flag (`clipZeroToOne`): WebGPU expects clip-space depth in `[0, 1]`, while WebGL2 expects `[-1, 1]`. Handling that in `mat4Perspective()` keeps framing and depth testing pixel-identical across both backends.
