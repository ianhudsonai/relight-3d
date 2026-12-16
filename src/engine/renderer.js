import { WebGPURenderer } from './webgpu-renderer.js';
import { WebGL2Renderer } from './webgl2-renderer.js';

function withTimeout(promise, ms, label) {
  let timer = null;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms}ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

/**
 * Creates the best available 3D relighting renderer:
 * tries native WebGPU first (with a strict timeout guard so stalled browser adapters
 * never freeze startup), then falls back seamlessly to WebGL2 with identical shaders.
 */
export async function createRelightRenderer(canvas, { forceBackend = null } = {}) {
  const wantsWebGPU = forceBackend !== 'webgl2';

  if (wantsWebGPU && typeof navigator !== 'undefined' && 'gpu' in navigator) {
    try {
      const webgpu = new WebGPURenderer(canvas);
      await withTimeout(webgpu.init(), 2500, 'WebGPU init');
      return webgpu;
    } catch (_err) {
      // Fall back cleanly to WebGL2 when WebGPU adapter/context is unavailable or stalled
    }
  }

  const webgl2 = new WebGL2Renderer(canvas);
  await webgl2.init();
  return webgl2;
}
