/**
 * Zero-backend in-browser PBR map estimator for custom uploaded photos.
 * Produces fast pseudo-depth, Sobel tangent-space normals, and packed roughness/AO maps
 * directly on offscreen canvases so users can test any local photo instantly.
 */

export const ALLOWED_UPLOAD_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
export const MAX_UPLOAD_BYTES = 15 * 1024 * 1024; // 15 MB
export const MAX_UPLOAD_DIMENSION = 960;
export const MAX_UPLOAD_PIXELS = MAX_UPLOAD_DIMENSION * MAX_UPLOAD_DIMENSION; // 921,600 px
export const MIN_UPLOAD_DIMENSION = 64;

export class UploadValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'UploadValidationError';
  }
}

export function validateUploadFile(file, maxBytes = MAX_UPLOAD_BYTES) {
  if (!file || typeof file !== 'object') {
    throw new UploadValidationError('Please choose a valid PNG, JPEG, or WebP image.');
  }
  const type = typeof file.type === 'string' ? file.type.toLowerCase() : '';
  if (!ALLOWED_UPLOAD_TYPES.has(type)) {
    throw new UploadValidationError(
      'Unsupported image format. Please upload a PNG, JPEG, or WebP photo.'
    );
  }
  const size = Number(file.size);
  if (!Number.isFinite(size) || size <= 0) {
    throw new UploadValidationError('Uploaded file is empty. Please choose a valid photo.');
  }
  if (size > maxBytes) {
    const maxMb = Math.round(maxBytes / (1024 * 1024));
    throw new UploadValidationError(
      `Image is too large (max ${maxMb} MB). Please choose a smaller photo.`
    );
  }
}

export function computeClampedDimensions(
  srcWidth,
  srcHeight,
  maxDimension = MAX_UPLOAD_DIMENSION,
  maxPixels = MAX_UPLOAD_PIXELS
) {
  if (
    !Number.isFinite(srcWidth) ||
    !Number.isFinite(srcHeight) ||
    srcWidth <= 0 ||
    srcHeight <= 0
  ) {
    throw new UploadValidationError('Uploaded image has invalid dimensions.');
  }

  const effectiveMaxDim = Math.max(
    2,
    Math.min(MAX_UPLOAD_DIMENSION, Math.floor(Number(maxDimension) || MAX_UPLOAD_DIMENSION))
  );
  const effectiveMaxPixels = Math.max(
    4,
    Math.min(MAX_UPLOAD_PIXELS, Math.floor(Number(maxPixels) || MAX_UPLOAD_PIXELS))
  );

  let scale = Math.min(1.0, effectiveMaxDim / Math.max(srcWidth, srcHeight));

  // Keep tiny valid uploads readable while preserving aspect ratio
  const minTarget = Math.min(MIN_UPLOAD_DIMENSION, effectiveMaxDim);
  if (Math.max(srcWidth, srcHeight) * scale < minTarget) {
    scale = minTarget / Math.max(srcWidth, srcHeight);
  }

  const projectedPixels = srcWidth * scale * (srcHeight * scale);
  if (projectedPixels > effectiveMaxPixels) {
    scale *= Math.sqrt(effectiveMaxPixels / projectedPixels);
  }

  let width = Math.max(2, Math.min(effectiveMaxDim, Math.round(srcWidth * scale)));
  let height = Math.max(2, Math.min(effectiveMaxDim, Math.round(srcHeight * scale)));

  if (width * height > effectiveMaxPixels) {
    const down = Math.sqrt(effectiveMaxPixels / (width * height));
    width = Math.max(2, Math.floor(width * down));
    height = Math.max(2, Math.floor(height * down));
  }

  return { width, height };
}

function boxBlurFloat(src, width, height, radius) {
  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);
  const invSpan = 1.0 / (2 * radius + 1);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let dx = -radius; dx <= radius; dx++) {
      const x = Math.max(0, Math.min(width - 1, dx));
      sum += src[row + x];
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum * invSpan;
      const xOut = Math.max(0, x - radius);
      const xIn = Math.min(width - 1, x + radius + 1);
      sum += src[row + xIn] - src[row + xOut];
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let dy = -radius; dy <= radius; dy++) {
      const y = Math.max(0, Math.min(height - 1, dy));
      sum += tmp[y * width + x];
    }
    for (let y = 0; y < height; y++) {
      dst[y * width + x] = sum * invSpan;
      const yOut = Math.max(0, y - radius);
      const yIn = Math.min(height - 1, y + radius + 1);
      sum += tmp[yIn * width + x] - tmp[yOut * width + x];
    }
  }

  return dst;
}

function makeCanvasFromRgba(rgba, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D canvas context unavailable for map generation.');
  }
  ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
  return canvas;
}

export async function estimateClientMapsFromFile(file, optionsOrMaxDim = MAX_UPLOAD_DIMENSION) {
  const opts =
    typeof optionsOrMaxDim === 'number'
      ? { maxDimension: optionsOrMaxDim }
      : optionsOrMaxDim || {};
  const maxBytes = opts.maxBytes ?? MAX_UPLOAD_BYTES;
  const maxDimension = opts.maxDimension ?? MAX_UPLOAD_DIMENSION;
  const maxPixels = opts.maxPixels ?? MAX_UPLOAD_PIXELS;

  validateUploadFile(file, maxBytes);

  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new UploadValidationError(
      'Could not decode this image. Please try another PNG, JPEG, or WebP file.'
    );
  }

  let width;
  let height;
  let albedoCanvas;
  let imgData;

  try {
    ({ width, height } = computeClampedDimensions(
      bitmap.width,
      bitmap.height,
      maxDimension,
      maxPixels
    ));

    albedoCanvas = document.createElement('canvas');
    albedoCanvas.width = width;
    albedoCanvas.height = height;
    const ctx = albedoCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('2D canvas context unavailable for image processing.');
    }
    ctx.drawImage(bitmap, 0, 0, width, height);
    imgData = ctx.getImageData(0, 0, width, height).data;
  } finally {
    if (typeof bitmap.close === 'function') {
      bitmap.close();
    }
  }

  const count = width * height;
  const lum = new Float32Array(count);
  const sat = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const r = imgData[i * 4] / 255;
    const g = imgData[i * 4 + 1] / 255;
    const b = imgData[i * 4 + 2] / 255;
    lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    sat[i] = mx > 1e-4 ? (mx - mn) / mx : 0;
  }

  // Multi-scale luminance + subtle foreground prior for fast pseudo-depth
  const blurSm = boxBlurFloat(lum, width, height, 3);
  const blurLg = boxBlurFloat(lum, width, height, 14);

  const depthRaw = new Float32Array(count);
  let dMin = Infinity;
  let dMax = -Infinity;

  for (let y = 0; y < height; y++) {
    const v = y / (height - 1);
    const verticalPrior = v * 0.28; // ground/foreground tends lower in frame
    for (let x = 0; x < width; x++) {
      const u = x / (width - 1);
      const centerDist = Math.hypot((u - 0.5) * 1.15, (v - 0.52) * 1.1);
      const centerPrior = Math.max(0, 1.0 - centerDist) * 0.22;
      const idx = y * width + x;
      const d = 0.44 * blurSm[idx] + 0.26 * blurLg[idx] + verticalPrior + centerPrior;
      depthRaw[idx] = d;
      if (d < dMin) dMin = d;
      if (d > dMax) dMax = d;
    }
  }

  const depth = new Float32Array(count);
  const span = Math.max(dMax - dMin, 1e-4);
  for (let i = 0; i < count; i++) {
    depth[i] = Math.max(0, Math.min(1, (depthRaw[i] - dMin) / span));
  }

  const depthRgba = new Uint8ClampedArray(count * 4);
  const normalRgba = new Uint8ClampedArray(count * 4);
  const roughAoRgba = new Uint8ClampedArray(count * 4);

  const strength = 2.8;
  const microGain = 1.6;
  const aoBlur = boxBlurFloat(depth, width, height, 8);

  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const idx = y * width + x;

      const dByte = Math.round(depth[idx] * 255);
      depthRgba[idx * 4] = dByte;
      depthRgba[idx * 4 + 1] = dByte;
      depthRgba[idx * 4 + 2] = dByte;
      depthRgba[idx * 4 + 3] = 255;

      // Sobel gradients on depth + high-pass albedo detail
      const dDu =
        depth[ym * width + xp] + 2 * depth[y * width + xp] + depth[yp * width + xp] -
        (depth[ym * width + xm] + 2 * depth[y * width + xm] + depth[yp * width + xm]);
      const dDv =
        depth[yp * width + xm] + 2 * depth[yp * width + x] + depth[yp * width + xp] -
        (depth[ym * width + xm] + 2 * depth[ym * width + x] + depth[ym * width + xp]);

      const hpR = lum[y * width + xp] - blurSm[y * width + xp];
      const hpL = lum[y * width + xm] - blurSm[y * width + xm];
      const hpD = lum[yp * width + x] - blurSm[yp * width + x];
      const hpU = lum[ym * width + x] - blurSm[ym * width + x];

      const gx = Math.tanh((dDu * strength + (hpR - hpL) * microGain) * 0.7) * 1.6;
      const gy = Math.tanh((dDv * strength + (hpD - hpU) * microGain) * 0.7) * 1.6;

      let nx = -gx;
      let ny = gy;
      let nz = 1.0;
      const len = Math.hypot(nx, ny, nz) || 1.0;
      nx /= len;
      ny /= len;
      nz /= len;

      normalRgba[idx * 4] = Math.round((nx * 0.5 + 0.5) * 255);
      normalRgba[idx * 4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      normalRgba[idx * 4 + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      normalRgba[idx * 4 + 3] = 255;

      const cavity = Math.max(0, aoBlur[idx] - depth[idx]);
      const ao = Math.max(0.32, Math.min(1.0, 1.0 - cavity * 3.8));
      const rough = Math.max(0.24, Math.min(0.88, 0.62 - lum[idx] * 0.16 + (1.0 - ao) * 0.18));
      const metal = Math.max(0.06, Math.min(0.65, sat[idx] < 0.16 && lum[idx] > 0.52 ? 0.42 : 0.1));

      roughAoRgba[idx * 4] = Math.round(rough * 255);
      roughAoRgba[idx * 4 + 1] = Math.round(ao * 255);
      roughAoRgba[idx * 4 + 2] = Math.round(metal * 255);
      roughAoRgba[idx * 4 + 3] = 255;
    }
  }

  return {
    albedo: albedoCanvas,
    depth: makeCanvasFromRgba(depthRgba, width, height),
    normal: makeCanvasFromRgba(normalRgba, width, height),
    roughnessAo: makeCanvasFromRgba(roughAoRgba, width, height),
    aspect: width / height,
    width,
    height,
  };
}
