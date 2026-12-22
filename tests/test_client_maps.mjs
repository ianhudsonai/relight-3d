import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ALLOWED_UPLOAD_TYPES,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_DIMENSION,
  MAX_UPLOAD_PIXELS,
  computeClampedDimensions,
  estimateClientMapsFromFile,
  validateUploadFile,
} from '../src/engine/client-maps.js';

function createMockCanvasEnv() {
  const createdCanvases = [];
  const origDocument = globalThis.document;
  const origImageData = globalThis.ImageData;
  const origCreateImageBitmap = globalThis.createImageBitmap;

  globalThis.ImageData = class MockImageData {
    constructor(data, width, height) {
      this.data = data;
      this.width = width;
      this.height = height;
    }
  };

  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, 'canvas');
      const canvas = {
        width: 0,
        height: 0,
        lastPut: null,
        getContext(type) {
          assert.equal(type, '2d');
          return {
            drawImage() {},
            getImageData(_x, _y, w, h) {
              const data = new Uint8ClampedArray(w * h * 4);
              for (let i = 0; i < w * h; i++) {
                data[i * 4] = (i * 7) % 256;
                data[i * 4 + 1] = (i * 13) % 256;
                data[i * 4 + 2] = (i * 19) % 256;
                data[i * 4 + 3] = 255;
              }
              return { data };
            },
            putImageData(imageData) {
              canvas.lastPut = imageData;
            },
          };
        },
      };
      createdCanvases.push(canvas);
      return canvas;
    },
  };

  return {
    createdCanvases,
    restore() {
      globalThis.document = origDocument;
      globalThis.ImageData = origImageData;
      globalThis.createImageBitmap = origCreateImageBitmap;
    },
  };
}

test('upload bounds constants enforce <= 15 MB and <= 960 max dimension', () => {
  assert.ok(MAX_UPLOAD_BYTES <= 15 * 1024 * 1024);
  assert.ok(MAX_UPLOAD_DIMENSION <= 960);
  assert.ok(MAX_UPLOAD_PIXELS <= 1_000_000);
  assert.ok(ALLOWED_UPLOAD_TYPES.has('image/png'));
  assert.ok(ALLOWED_UPLOAD_TYPES.has('image/jpeg'));
  assert.ok(ALLOWED_UPLOAD_TYPES.has('image/webp'));
  assert.equal(ALLOWED_UPLOAD_TYPES.has('image/svg+xml'), false);
});

test('validateUploadFile rejects oversized, empty, and non-raster files', () => {
  assert.throws(
    () => validateUploadFile({ type: 'image/png', size: MAX_UPLOAD_BYTES + 1 }),
    /15 MB|too large/i
  );
  assert.throws(
    () => validateUploadFile({ type: 'image/png', size: 0 }),
    /empty|valid/i
  );
  assert.throws(
    () => validateUploadFile({ type: 'image/svg+xml', size: 1024 }),
    /unsupported|png|jpeg|webp/i
  );
  assert.throws(
    () => validateUploadFile({ type: 'text/html', size: 512 }),
    /unsupported|png|jpeg|webp/i
  );
  assert.throws(() => validateUploadFile(null), /valid/i);

  assert.doesNotThrow(() => validateUploadFile({ type: 'image/jpeg', size: 1024 * 500 }));
});

test('computeClampedDimensions clamps both width AND height (prevents tall-image OOM)', () => {
  // Tall adversarial image: 960 x 16000 previously escaped width-only clamping!
  const tall = computeClampedDimensions(960, 16000, 960);
  assert.ok(tall.width <= 960, `width ${tall.width} exceeded 960`);
  assert.ok(tall.height <= 960, `height ${tall.height} exceeded 960`);
  assert.ok(tall.width * tall.height <= MAX_UPLOAD_PIXELS);
  assert.ok(tall.width >= 2 && tall.height >= 2);

  // Ultra-wide adversarial image: 16000 x 960
  const wide = computeClampedDimensions(16000, 960, 960);
  assert.ok(wide.width <= 960);
  assert.ok(wide.height <= 960);
  assert.ok(wide.width * wide.height <= MAX_UPLOAD_PIXELS);

  // Portrait 4K photo: 3000 x 4000 -> 720 x 960
  const portrait = computeClampedDimensions(3000, 4000, 960);
  assert.equal(portrait.width, 720);
  assert.equal(portrait.height, 960);

  // Invalid dimensions rejected cleanly
  assert.throws(() => computeClampedDimensions(0, 500, 960));
  assert.throws(() => computeClampedDimensions(-10, 500, 960));
  assert.throws(() => computeClampedDimensions(NaN, 500, 960));
});

test('estimateClientMapsFromFile rejects oversized files before calling createImageBitmap', async () => {
  const env = createMockCanvasEnv();
  let decodeCalled = false;
  globalThis.createImageBitmap = async () => {
    decodeCalled = true;
    return { width: 100, height: 100, close() {} };
  };
  try {
    await assert.rejects(
      () => estimateClientMapsFromFile({ type: 'image/png', size: MAX_UPLOAD_BYTES + 1024 }),
      /15 MB|too large/i
    );
    assert.equal(decodeCalled, false, 'createImageBitmap must not run on oversized files');
  } finally {
    env.restore();
  }
});

test('estimateClientMapsFromFile bounds tall uploads and always closes bitmap in finally', async () => {
  const env = createMockCanvasEnv();
  let closed = false;
  globalThis.createImageBitmap = async () => ({
    width: 960,
    height: 16000,
    close() {
      closed = true;
    },
  });
  try {
    const maps = await estimateClientMapsFromFile({ type: 'image/jpeg', size: 2 * 1024 * 1024 });
    assert.ok(maps.width <= 960);
    assert.ok(maps.height <= 960);
    assert.ok(maps.width * maps.height <= MAX_UPLOAD_PIXELS);
    assert.equal(closed, true, 'ImageBitmap must be closed');
  } finally {
    env.restore();
  }
});

test('estimateClientMapsFromFile closes bitmap even when 2D context is null', async () => {
  const env = createMockCanvasEnv();
  let closed = false;
  globalThis.createImageBitmap = async () => ({
    width: 640,
    height: 480,
    close() {
      closed = true;
    },
  });
  globalThis.document = {
    createElement() {
      return {
        width: 0,
        height: 0,
        getContext() {
          return null;
        },
      };
    },
  };
  try {
    await assert.rejects(
      () => estimateClientMapsFromFile({ type: 'image/png', size: 4096 }),
      /canvas|context/i
    );
    assert.equal(closed, true, 'ImageBitmap must be closed even on error');
  } finally {
    env.restore();
  }
});
