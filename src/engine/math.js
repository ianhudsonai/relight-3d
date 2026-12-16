/**
 * Minimal 3D math and dense displaced-grid geometry helpers.
 * Uses column-major 4x4 matrices compatible with both WGSL and GLSL ES 3.00.
 */

export function mat4Perspective(fovYRad, aspect, near, far, clipZeroToOne) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[11] = -1.0;

  if (clipZeroToOne) {
    // WebGPU NDC z in [0, 1]
    const nf = 1.0 / (near - far);
    out[10] = far * nf;
    out[14] = far * near * nf;
  } else {
    // WebGL2 NDC z in [-1, 1]
    const nf = 1.0 / (near - far);
    out[10] = (far + near) * nf;
    out[14] = 2.0 * far * near * nf;
  }
  return out;
}

export function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1.0;
  zx /= len;
  zy /= len;
  zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1.0;
  xx /= len;
  xy /= len;
  xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0.0;

  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0.0;

  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0.0;

  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1.0;
  return out;
}

export function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export function kelvinToLinearRgb(kelvin) {
  const temp = Math.max(1800, Math.min(12000, kelvin)) / 100.0;
  let r, g, b;

  if (temp <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(temp) - 161.1195681661;
    b = temp <= 19 ? 0 : 138.5177312231 * Math.log(temp - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(temp - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(temp - 60, -0.0755148492);
    b = 255;
  }

  const sr = Math.max(0, Math.min(1, r / 255));
  const sg = Math.max(0, Math.min(1, g / 255));
  const sb = Math.max(0, Math.min(1, b / 255));

  return [Math.pow(sr, 2.2), Math.pow(sg, 2.2), Math.pow(sb, 2.2)];
}

export function hexToLinearRgb(hex) {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
}

/**
 * Generates a dense 3D displaced grid mesh (cols x rows quads = 2 * cols * rows triangles)
 * plus a clean strided wireframe line index buffer for 3D Wireframe inspection mode.
 */
export function createGridGeometry(cols = 224, rows = 126, aspect = 16 / 9) {
  const vxCount = cols + 1;
  const vyCount = rows + 1;
  const vertexCount = vxCount * vyCount;

  // Interleaved vertex format: [x, y, u, v]
  const vertices = new Float32Array(vertexCount * 4);
  let ptr = 0;
  for (let row = 0; row <= rows; row++) {
    const v = row / rows;
    const y = 1.0 - v * 2.0; // +1 at top, -1 at bottom
    for (let col = 0; col <= cols; col++) {
      const u = col / cols;
      const x = (u * 2.0 - 1.0) * aspect;
      vertices[ptr++] = x;
      vertices[ptr++] = y;
      vertices[ptr++] = u;
      vertices[ptr++] = v;
    }
  }

  const triangleCount = cols * rows * 2;
  const indices = new Uint32Array(triangleCount * 3);
  let idx = 0;
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const i00 = row * vxCount + col;
      const i10 = i00 + 1;
      const i01 = i00 + vxCount;
      const i11 = i01 + 1;

      indices[idx++] = i00;
      indices[idx++] = i01;
      indices[idx++] = i10;

      indices[idx++] = i10;
      indices[idx++] = i01;
      indices[idx++] = i11;
    }
  }

  // Strided wireframe (every 2 cells) gives crisp readable 3D topology without aliasing moire
  const step = 2;
  const wireSegments = [];
  for (let row = 0; row <= rows; row += step) {
    for (let col = 0; col < cols; col++) {
      const a = row * vxCount + col;
      wireSegments.push(a, a + 1);
    }
  }
  for (let col = 0; col <= cols; col += step) {
    for (let row = 0; row < rows; row++) {
      const a = row * vxCount + col;
      wireSegments.push(a, a + vxCount);
    }
  }

  return {
    vertices,
    indices,
    wireIndices: new Uint32Array(wireSegments),
    triangleCount,
    vertexCount,
    cols,
    rows,
  };
}

/**
 * Computes camera position and MVP matrix for both WebGPU and WebGL2 backends.
 */
export function computeCameraMatrices(camera, canvasAspect, sceneAspect, clipZeroToOne) {
  const yaw = camera.yaw;
  const pitch = camera.pitch;
  const dist = camera.distance;

  const cosPitch = Math.cos(pitch);
  const eye = [
    Math.sin(yaw) * cosPitch * dist,
    Math.sin(pitch) * dist,
    Math.cos(yaw) * cosPitch * dist,
  ];
  const target = [0.0, 0.0, 0.0];
  const up = [0.0, 1.0, 0.0];

  // Fit scene aspect cleanly inside viewport aspect without clipping hero edges
  const baseFovY = 40.0 * (Math.PI / 180.0);
  let fovY = baseFovY;
  if (canvasAspect < sceneAspect) {
    const tanHalf = Math.tan(baseFovY * 0.5) * (sceneAspect / Math.max(canvasAspect, 0.35));
    fovY = 2.0 * Math.atan(Math.min(tanHalf, 1.15));
  }

  const proj = mat4Perspective(fovY, canvasAspect, 0.08, 25.0, clipZeroToOne);
  const view = mat4LookAt(eye, target, up);
  const mvp = mat4Multiply(proj, view);

  return { eye, mvp };
}

/**
 * Packs uniform parameters into a 176-byte Float32Array (44 floats) matching the WGSL/GLSL structs.
 */
export function packUniforms(state, mvp, eye, sceneAspect, wirePass = 0.0) {
  const data = new Float32Array(44);
  data.set(mvp, 0);

  // cameraPos (xyz) + depthScale (w)
  data[16] = eye[0];
  data[17] = eye[1];
  data[18] = eye[2];
  data[19] = state.depthScale;

  // keyLightPos (xyz) + keyIntensity (w)
  data[20] = state.keyLight.x;
  data[21] = state.keyLight.y;
  data[22] = state.keyLight.z;
  data[23] = state.keyLight.intensity;

  // keyLightColor (rgb) + shadowStrength (w)
  data[24] = state.keyLight.color[0];
  data[25] = state.keyLight.color[1];
  data[26] = state.keyLight.color[2];
  data[27] = state.shadowStrength;

  // rimLightPos (xyz) + rimIntensity (w)
  data[28] = state.rimLight.x;
  data[29] = state.rimLight.y;
  data[30] = state.rimLight.z;
  data[31] = state.rimLight.intensity;

  // rimLightColor (rgb) + ambientIntensity (w)
  data[32] = state.rimLight.color[0];
  data[33] = state.rimLight.color[1];
  data[34] = state.rimLight.color[2];
  data[35] = state.ambientIntensity;

  // renderParams: inspectMode, splitPos (-1 if disabled), exposure, aspect
  data[36] = state.inspectMode;
  data[37] = state.splitCompare ? state.splitPos : -1.0;
  data[38] = state.exposure;
  data[39] = sceneAspect;

  // surfaceParams: normalStrength, specularBoost, aoStrength, wirePass
  data[40] = state.normalStrength;
  data[41] = state.specularBoost;
  data[42] = state.aoStrength;
  data[43] = wirePass;

  return data;
}
