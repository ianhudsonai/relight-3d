import { computeCameraMatrices, createGridGeometry, packUniforms } from './math.js';
import { FRAGMENT_SHADER_GLSL, VERTEX_SHADER_GLSL } from '../shaders/relight-glsl.js';

/**
 * Automatic WebGL2 3D Relighting Renderer with full shader parity to WebGPURenderer.
 */
export class WebGL2Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = 'WebGL2';
    this.gl = null;
    this.program = null;
    this.uniforms = {};

    this.sceneAspect = 16 / 9;
    this.triangleCount = 0;
    this.indexCount = 0;
    this.wireIndexCount = 0;

    this.vaoSolid = null;
    this.vaoWire = null;
    this.vbo = null;
    this.iboSolid = null;
    this.iboWire = null;
    this.textures = {};
    this.hasScene = false;
    this.maxTextureSize = 2048;
  }

  async init() {
    const gl = this.canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      depth: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 context unavailable');
    }
    this.gl = gl;
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 2048;

    const vs = this._compileShader(gl.VERTEX_SHADER, VERTEX_SHADER_GLSL);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_GLSL);

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      throw new Error(`WebGL2 program link error: ${log}`);
    }

    gl.deleteShader(vs);
    gl.deleteShader(fs);
    this.program = program;

    const uniformNames = [
      'uMvp',
      'uCameraPos',
      'uKeyLightPos',
      'uKeyLightColor',
      'uRimLightPos',
      'uRimLightColor',
      'uRenderParams',
      'uSurfaceParams',
      'uAlbedoTex',
      'uDepthTex',
      'uNormalTex',
      'uRoughAoTex',
    ];
    for (const name of uniformNames) {
      this.uniforms[name] = gl.getUniformLocation(program, name);
    }

    gl.useProgram(program);
    gl.uniform1i(this.uniforms.uAlbedoTex, 0);
    gl.uniform1i(this.uniforms.uDepthTex, 1);
    gl.uniform1i(this.uniforms.uNormalTex, 2);
    gl.uniform1i(this.uniforms.uRoughAoTex, 3);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);

    this._uploadGrid(16 / 9);
  }

  _compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`WebGL2 shader compile error: ${log}`);
    }
    return shader;
  }

  _uploadGrid(aspect) {
    const gl = this.gl;
    this.sceneAspect = aspect;
    const grid = createGridGeometry(224, 126, aspect);
    this.triangleCount = grid.triangleCount;
    this.indexCount = grid.indices.length;
    this.wireIndexCount = grid.wireIndices.length;

    if (this.vaoSolid) gl.deleteVertexArray(this.vaoSolid);
    if (this.vaoWire) gl.deleteVertexArray(this.vaoWire);
    if (this.vbo) gl.deleteBuffer(this.vbo);
    if (this.iboSolid) gl.deleteBuffer(this.iboSolid);
    if (this.iboWire) gl.deleteBuffer(this.iboWire);

    this.vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, grid.vertices, gl.STATIC_DRAW);

    const setupVao = (indexData) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);

      const ibo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indexData, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      return { vao, ibo };
    };

    const solid = setupVao(grid.indices);
    this.vaoSolid = solid.vao;
    this.iboSolid = solid.ibo;

    const wire = setupVao(grid.wireIndices);
    this.vaoWire = wire.vao;
    this.iboWire = wire.ibo;
  }

  _uploadTexture(unit, source, existingTex) {
    const gl = this.gl;
    const tex = existingTex || gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    return tex;
  }

  setSceneMaps({ albedo, depth, normal, roughnessAo, aspect }) {
    if (Math.abs(aspect - this.sceneAspect) > 0.005) {
      this._uploadGrid(aspect);
    }

    this.textures.albedo = this._uploadTexture(0, albedo, this.textures.albedo);
    this.textures.depth = this._uploadTexture(1, depth, this.textures.depth);
    this.textures.normal = this._uploadTexture(2, normal, this.textures.normal);
    this.textures.roughnessAo = this._uploadTexture(3, roughnessAo, this.textures.roughnessAo);
    this.hasScene = true;
  }

  _uploadPackedUniforms(packed) {
    const gl = this.gl;
    gl.uniformMatrix4fv(this.uniforms.uMvp, false, packed.subarray(0, 16));
    gl.uniform4fv(this.uniforms.uCameraPos, packed.subarray(16, 20));
    gl.uniform4fv(this.uniforms.uKeyLightPos, packed.subarray(20, 24));
    gl.uniform4fv(this.uniforms.uKeyLightColor, packed.subarray(24, 28));
    gl.uniform4fv(this.uniforms.uRimLightPos, packed.subarray(28, 32));
    gl.uniform4fv(this.uniforms.uRimLightColor, packed.subarray(32, 36));
    gl.uniform4fv(this.uniforms.uRenderParams, packed.subarray(36, 40));
    gl.uniform4fv(this.uniforms.uSurfaceParams, packed.subarray(40, 44));
  }

  render(state) {
    if (!this.hasScene || this.canvas.width === 0 || this.canvas.height === 0) {
      return;
    }

    const gl = this.gl;
    const width = this.canvas.width;
    const height = this.canvas.height;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.035, 0.042, 0.058, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(this.program);

    const canvasAspect = width / height;
    const { eye, mvp } = computeCameraMatrices(state.camera, canvasAspect, this.sceneAspect, false);

    // Solid surface pass
    const solidPacked = packUniforms(state, mvp, eye, this.sceneAspect, 0.0);
    this._uploadPackedUniforms(solidPacked);

    gl.bindVertexArray(this.vaoSolid);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // Optional 3D wireframe overlay pass
    if (state.inspectMode === 4) {
      const wirePacked = packUniforms(state, mvp, eye, this.sceneAspect, 1.0);
      this._uploadPackedUniforms(wirePacked);
      gl.bindVertexArray(this.vaoWire);
      gl.drawElements(gl.LINES, this.wireIndexCount, gl.UNSIGNED_INT, 0);
    }

    gl.bindVertexArray(null);
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    Object.values(this.textures).forEach((tex) => tex && gl.deleteTexture(tex));
    if (this.vaoSolid) gl.deleteVertexArray(this.vaoSolid);
    if (this.vaoWire) gl.deleteVertexArray(this.vaoWire);
    if (this.vbo) gl.deleteBuffer(this.vbo);
    if (this.iboSolid) gl.deleteBuffer(this.iboSolid);
    if (this.iboWire) gl.deleteBuffer(this.iboWire);
    if (this.program) gl.deleteProgram(this.program);
  }
}
