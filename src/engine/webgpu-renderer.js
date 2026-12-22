import { computeCameraMatrices, createGridGeometry, packUniforms } from './math.js';

/**
 * Native WebGPU 3D Relighting Renderer using WGSL displaced grid mesh & PBR shading.
 */
export class WebGPURenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = 'WebGPU';
    this.device = null;
    this.context = null;
    this.format = 'bgra8unorm';
    this.depthTexture = null;
    this.depthSize = { w: 0, h: 0 };

    this.sceneAspect = 16 / 9;
    this.triangleCount = 0;
    this.indexCount = 0;
    this.wireIndexCount = 0;

    this.vertexBuffer = null;
    this.indexBuffer = null;
    this.wireIndexBuffer = null;
    this.solidUniformBuffer = null;
    this.wireUniformBuffer = null;
    this.sampler = null;
    this.bindGroupLayout = null;
    this.solidPipeline = null;
    this.wirePipeline = null;
    this.solidBindGroup = null;
    this.wireBindGroup = null;
    this.textures = [];
    this.maxTextureSize = 2048;
  }

  async init() {
    if (!navigator.gpu) {
      throw new Error('WebGPU API not available');
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No WebGPU adapter available');
    }

    this.device = await adapter.requestDevice();
    this.maxTextureSize = this.device.limits?.maxTextureDimension2D || 2048;

    const response = await fetch('src/shaders/relight.wgsl');
    if (!response.ok) {
      throw new Error(`Failed to fetch WGSL shader (${response.status})`);
    }
    const wgslSource = await response.text();
    const shaderModule = this.device.createShaderModule({ code: wgslSource });

    const compilationInfo = await shaderModule.getCompilationInfo();
    const errors = compilationInfo.messages.filter((m) => m.type === 'error');
    if (errors.length > 0) {
      throw new Error(`WGSL compilation error: ${errors.map((e) => e.message).join('; ')}`);
    }

    // Only claim the canvas context after adapter, device, and WGSL compilation succeed
    // so a failed or timed-out WebGPU startup never blocks WebGL2 fallback on the same canvas.
    this.context = this.canvas.getContext('webgpu');
    if (!this.context) {
      throw new Error('Could not obtain WebGPU canvas context');
    }

    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque',
    });

    this.bindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout],
    });

    const vertexBufferLayout = {
      arrayStride: 16,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x2' },
        { shaderLocation: 1, offset: 8, format: 'float32x2' },
      ],
    };

    const basePipelineDesc = {
      layout: pipelineLayout,
      vertex: {
        module: shaderModule,
        entryPoint: 'vs_main',
        buffers: [vertexBufferLayout],
      },
      fragment: {
        module: shaderModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    };

    this.solidPipeline = this.device.createRenderPipeline({
      ...basePipelineDesc,
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    this.wirePipeline = this.device.createRenderPipeline({
      ...basePipelineDesc,
      primitive: { topology: 'line-list', cullMode: 'none' },
    });

    this.sampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // 44 floats = 176 bytes (16-byte aligned)
    this.solidUniformBuffer = this.device.createBuffer({
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.wireUniformBuffer = this.device.createBuffer({
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._uploadGrid(16 / 9);
  }

  _uploadGrid(aspect) {
    this.sceneAspect = aspect;
    const grid = createGridGeometry(224, 126, aspect);
    this.triangleCount = grid.triangleCount;
    this.indexCount = grid.indices.length;
    this.wireIndexCount = grid.wireIndices.length;

    if (this.vertexBuffer) this.vertexBuffer.destroy();
    if (this.indexBuffer) this.indexBuffer.destroy();
    if (this.wireIndexBuffer) this.wireIndexBuffer.destroy();

    this.vertexBuffer = this.device.createBuffer({
      size: grid.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.vertexBuffer, 0, grid.vertices);

    this.indexBuffer = this.device.createBuffer({
      size: grid.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.indexBuffer, 0, grid.indices);

    this.wireIndexBuffer = this.device.createBuffer({
      size: grid.wireIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.wireIndexBuffer, 0, grid.wireIndices);
  }

  _createTextureFromSource(source) {
    const width = source.width || source.naturalWidth;
    const height = source.height || source.naturalHeight;
    const texture = this.device.createTexture({
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.device.queue.copyExternalImageToTexture(
      { source },
      { texture },
      [width, height]
    );
    return texture;
  }

  setSceneMaps({ albedo, depth, normal, roughnessAo, aspect }) {
    if (Math.abs(aspect - this.sceneAspect) > 0.005) {
      this._uploadGrid(aspect);
    }

    for (const tex of this.textures) {
      tex.destroy();
    }

    const albedoTex = this._createTextureFromSource(albedo);
    const depthTex = this._createTextureFromSource(depth);
    const normalTex = this._createTextureFromSource(normal);
    const roughAoTex = this._createTextureFromSource(roughnessAo);
    this.textures = [albedoTex, depthTex, normalTex, roughAoTex];

    const makeGroup = (uniformBuffer) =>
      this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: albedoTex.createView() },
          { binding: 3, resource: depthTex.createView() },
          { binding: 4, resource: normalTex.createView() },
          { binding: 5, resource: roughAoTex.createView() },
        ],
      });

    this.solidBindGroup = makeGroup(this.solidUniformBuffer);
    this.wireBindGroup = makeGroup(this.wireUniformBuffer);
  }

  _ensureDepthTexture(width, height) {
    if (this.depthTexture && this.depthSize.w === width && this.depthSize.h === height) {
      return;
    }
    if (this.depthTexture) {
      this.depthTexture.destroy();
    }
    this.depthTexture = this.device.createTexture({
      size: [width, height, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthSize = { w: width, h: height };
  }

  render(state) {
    if (!this.solidBindGroup || this.canvas.width === 0 || this.canvas.height === 0) {
      return;
    }

    const width = this.canvas.width;
    const height = this.canvas.height;
    this._ensureDepthTexture(width, height);

    const canvasAspect = width / height;
    const { eye, mvp } = computeCameraMatrices(state.camera, canvasAspect, this.sceneAspect, true);

    const solidUniforms = packUniforms(state, mvp, eye, this.sceneAspect, 0.0);
    this.device.queue.writeBuffer(this.solidUniformBuffer, 0, solidUniforms);

    const showWire = state.inspectMode === 4;
    if (showWire) {
      const wireUniforms = packUniforms(state, mvp, eye, this.sceneAspect, 1.0);
      this.device.queue.writeBuffer(this.wireUniformBuffer, 0, wireUniforms);
    }

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.042, b: 0.058, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    pass.setPipeline(this.solidPipeline);
    pass.setBindGroup(0, this.solidBindGroup);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.setIndexBuffer(this.indexBuffer, 'uint32');
    pass.drawIndexed(this.indexCount);

    if (showWire) {
      pass.setPipeline(this.wirePipeline);
      pass.setBindGroup(0, this.wireBindGroup);
      pass.setVertexBuffer(0, this.vertexBuffer);
      pass.setIndexBuffer(this.wireIndexBuffer, 'uint32');
      pass.drawIndexed(this.wireIndexCount);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  dispose() {
    for (const tex of this.textures) tex.destroy();
    if (this.depthTexture) this.depthTexture.destroy();
    if (this.vertexBuffer) this.vertexBuffer.destroy();
    if (this.indexBuffer) this.indexBuffer.destroy();
    if (this.wireIndexBuffer) this.wireIndexBuffer.destroy();
    if (this.solidUniformBuffer) this.solidUniformBuffer.destroy();
    if (this.wireUniformBuffer) this.wireUniformBuffer.destroy();
  }
}
