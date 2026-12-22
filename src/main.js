import { createRelightRenderer } from './engine/renderer.js';
import {
  MAX_UPLOAD_DIMENSION,
  UploadValidationError,
  estimateClientMapsFromFile,
} from './engine/client-maps.js';
import { hexToLinearRgb, kelvinToLinearRgb } from './engine/math.js';

const PRESETS = {
  'golden-hour': {
    label: 'Golden Hour',
    autoOrbit: false,
    keyLight: { x: -1.18, y: 0.34, z: 0.58, intensity: 6.8, tempK: 2800, colorHex: null },
    rimLight: { x: 1.42, y: 0.44, z: 0.78, intensity: 2.3, colorHex: '#5b8de0' },
    ambientIntensity: 0.42,
    shadowStrength: 0.90,
    exposure: 1.18,
    normalStrength: 1.15,
    specularBoost: 1.18,
    aoStrength: 0.85,
  },
  'neon-rim': {
    label: 'Neon Rim',
    autoOrbit: false,
    keyLight: { x: -1.12, y: 0.42, z: 0.60, intensity: 6.4, tempK: 8200, colorHex: '#2ee6ff' },
    rimLight: { x: 1.28, y: 0.24, z: 0.50, intensity: 6.2, colorHex: '#ff2b8a' },
    ambientIntensity: 0.28,
    shadowStrength: 0.92,
    exposure: 1.24,
    normalStrength: 1.22,
    specularBoost: 1.38,
    aoStrength: 0.90,
  },
  architectural: {
    label: 'Architectural Key',
    autoOrbit: false,
    keyLight: { x: -0.92, y: 0.68, z: 0.72, intensity: 7.4, tempK: 4200, colorHex: null },
    rimLight: { x: 1.38, y: -0.25, z: 0.82, intensity: 1.4, colorHex: '#7da5db' },
    ambientIntensity: 0.30,
    shadowStrength: 0.94,
    exposure: 1.20,
    normalStrength: 1.18,
    specularBoost: 1.15,
    aoStrength: 0.92,
  },
  'auto-orbit': {
    label: 'Auto Orbit',
    autoOrbit: true,
    keyLight: { x: -1.0, y: 0.45, z: 0.64, intensity: 6.8, tempK: 3600, colorHex: null },
    rimLight: { x: 1.25, y: 0.30, z: 0.56, intensity: 3.4, colorHex: '#46c4ff' },
    ambientIntensity: 0.36,
    shadowStrength: 0.90,
    exposure: 1.18,
    normalStrength: 1.18,
    specularBoost: 1.25,
    aoStrength: 0.88,
  },
};

const state = {
  scenes: [],
  activeSceneId: null,
  activePreset: 'architectural',
  inspectMode: 0,
  splitCompare: false,
  splitPos: 0.5,
  dragMode: 'light', // 'light' | 'orbit'
  autoOrbit: false,
  autoPhase: 0,
  sceneAspect: 16 / 9,
  depthScale: 0.42,
  normalStrength: 1.18,
  specularBoost: 1.15,
  aoStrength: 0.92,
  shadowStrength: 0.94,
  ambientIntensity: 0.30,
  exposure: 1.20,
  camera: {
    yaw: 0.0,
    pitch: 0.0,
    distance: 2.52,
  },
  keyLight: {
    x: -0.92,
    y: 0.68,
    z: 0.72,
    intensity: 7.4,
    tempK: 4200,
    colorHex: null,
    color: kelvinToLinearRgb(4200),
  },
  rimLight: {
    x: 1.38,
    y: -0.25,
    z: 0.82,
    intensity: 1.4,
    colorHex: '#7da5db',
    color: hexToLinearRgb('#7da5db'),
  },
};

let renderer = null;
let fpsSmoothed = 60;
let lastFrameTs = performance.now();
const imageCache = new Map();

// DOM references
const canvas = document.getElementById('glCanvas');
const viewportStage = document.getElementById('viewportStage');
const backendLabel = document.getElementById('backendLabel');
const fpsLabel = document.getElementById('fpsLabel');
const triLabel = document.getElementById('triLabel');
const sceneSubtitle = document.getElementById('sceneSubtitle');
const sceneGrid = document.getElementById('sceneGrid');
const presetGrid = document.getElementById('presetGrid');
const inspectGrid = document.getElementById('inspectGrid');
const btnSplitCompare = document.getElementById('btnSplitCompare');
const splitDivider = document.getElementById('splitDivider');
const lightGizmo = document.getElementById('lightGizmo');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const btnDragLight = document.getElementById('btnDragLight');
const btnDragOrbit = document.getElementById('btnDragOrbit');
const btnResetCamera = document.getElementById('btnResetCamera');
const photoUploadInput = document.getElementById('photoUploadInput');
const uploadNote = document.getElementById('uploadNote');

const sliders = {
  keyIntensity: document.getElementById('sliderKeyIntensity'),
  keyZ: document.getElementById('sliderKeyZ'),
  keyTemp: document.getElementById('sliderKeyTemp'),
  rimIntensity: document.getElementById('sliderRimIntensity'),
  depthScale: document.getElementById('sliderDepthScale'),
  shadow: document.getElementById('sliderShadow'),
};

const sliderVals = {
  keyIntensity: document.getElementById('valKeyIntensity'),
  keyZ: document.getElementById('valKeyZ'),
  keyTemp: document.getElementById('valKeyTemp'),
  rimIntensity: document.getElementById('valRimIntensity'),
  depthScale: document.getElementById('valDepthScale'),
  shadow: document.getElementById('valShadow'),
};

function setLoading(visible, message = 'Loading 3D PBR maps…') {
  loadingText.textContent = message;
  loadingOverlay.classList.toggle('is-hidden', !visible);
}

async function loadImageBitmap(url) {
  if (imageCache.has(url)) {
    return imageCache.get(url);
  }
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load texture ${url} (${res.status})`);
  }
  const blob = await res.blob();
  const bitmap = await createImageBitmap(blob);
  imageCache.set(url, bitmap);
  return bitmap;
}

function syncUiFromState() {
  sliders.keyIntensity.value = state.keyLight.intensity.toFixed(1);
  sliderVals.keyIntensity.textContent = state.keyLight.intensity.toFixed(1);

  sliders.keyZ.value = state.keyLight.z.toFixed(2);
  sliderVals.keyZ.textContent = state.keyLight.z.toFixed(2);

  sliders.keyTemp.value = String(Math.round(state.keyLight.tempK));
  sliderVals.keyTemp.textContent = state.keyLight.colorHex
    ? state.keyLight.colorHex.toUpperCase()
    : `${Math.round(state.keyLight.tempK)}K`;

  sliders.rimIntensity.value = state.rimLight.intensity.toFixed(1);
  sliderVals.rimIntensity.textContent = state.rimLight.intensity.toFixed(1);

  sliders.depthScale.value = state.depthScale.toFixed(2);
  sliderVals.depthScale.textContent = state.depthScale.toFixed(2);

  sliders.shadow.value = state.shadowStrength.toFixed(2);
  sliderVals.shadow.textContent = `${Math.round(state.shadowStrength * 100)}%`;

  // Presets
  presetGrid.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.preset === state.activePreset);
  });

  // Inspect modes
  inspectGrid.querySelectorAll('[data-mode]').forEach((btn) => {
    btn.classList.toggle('is-active', Number(btn.dataset.mode) === state.inspectMode);
  });

  // Split compare
  btnSplitCompare.classList.toggle('is-active', state.splitCompare);
  btnSplitCompare.setAttribute('aria-pressed', String(state.splitCompare));
  splitDivider.classList.toggle('is-hidden', !state.splitCompare);
  splitDivider.style.left = `${(state.splitPos * 100).toFixed(2)}%`;
  splitDivider.setAttribute('aria-valuenow', String(Math.round(state.splitPos * 100)));

  // Drag mode
  btnDragLight.classList.toggle('is-active', state.dragMode === 'light');
  btnDragOrbit.classList.toggle('is-active', state.dragMode === 'orbit');
  viewportStage.classList.toggle('is-orbit-mode', state.dragMode === 'orbit');

  updateLightGizmoPosition();
}

function updateLightGizmoPosition() {
  const showGizmo = state.inspectMode === 0 && !state.splitCompare;
  lightGizmo.classList.toggle('is-hidden', !showGizmo);
  if (!showGizmo) return;

  // Approximate viewport projection of light X/Y inside centered 16:9 stage
  const rect = viewportStage.getBoundingClientRect();
  const stageAspect = rect.width / Math.max(rect.height, 1);
  const scaleX = stageAspect > state.sceneAspect ? state.sceneAspect / stageAspect : 1.0;
  const scaleY = stageAspect < state.sceneAspect ? stageAspect / state.sceneAspect : 1.0;

  const normX = (state.keyLight.x / (state.sceneAspect * 1.15)) * 0.5 * scaleX + 0.5;
  const normY = 0.5 - (state.keyLight.y / 1.15) * 0.5 * scaleY;

  const clampedX = Math.max(0.04, Math.min(0.96, normX));
  const clampedY = Math.max(0.06, Math.min(0.94, normY));
  lightGizmo.style.left = `${(clampedX * 100).toFixed(2)}%`;
  lightGizmo.style.top = `${(clampedY * 100).toFixed(2)}%`;
}

function applyPreset(presetKey) {
  const preset = PRESETS[presetKey];
  if (!preset) return;

  state.activePreset = presetKey;
  state.autoOrbit = preset.autoOrbit;
  state.keyLight.x = preset.keyLight.x;
  state.keyLight.y = preset.keyLight.y;
  state.keyLight.z = preset.keyLight.z;
  state.keyLight.intensity = preset.keyLight.intensity;
  state.keyLight.tempK = preset.keyLight.tempK;
  state.keyLight.colorHex = preset.keyLight.colorHex;
  state.keyLight.color = preset.keyLight.colorHex
    ? hexToLinearRgb(preset.keyLight.colorHex)
    : kelvinToLinearRgb(preset.keyLight.tempK);

  state.rimLight.x = preset.rimLight.x;
  state.rimLight.y = preset.rimLight.y;
  state.rimLight.z = preset.rimLight.z;
  state.rimLight.intensity = preset.rimLight.intensity;
  state.rimLight.colorHex = preset.rimLight.colorHex;
  state.rimLight.color = hexToLinearRgb(preset.rimLight.colorHex);

  state.ambientIntensity = preset.ambientIntensity;
  state.shadowStrength = preset.shadowStrength;
  state.exposure = preset.exposure;
  state.normalStrength = preset.normalStrength;
  state.specularBoost = preset.specularBoost;
  state.aoStrength = preset.aoStrength;

  if (!preset.autoOrbit) {
    // Keep camera user-controlled when switching static presets
  }
  syncUiFromState();
}

function renderSceneCards() {
  sceneGrid.replaceChildren();
  for (const scene of state.scenes) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'scene-card';
    btn.dataset.sceneId = scene.id;
    btn.setAttribute('role', 'option');
    btn.setAttribute('aria-selected', String(scene.id === state.activeSceneId));
    if (scene.id === state.activeSceneId) {
      btn.classList.add('is-active');
    }

    const img = document.createElement('img');
    img.className = 'scene-thumb';
    img.src = scene.maps.albedo;
    img.alt = scene.title;
    img.loading = 'eager';

    const label = document.createElement('span');
    label.className = 'scene-name';
    label.textContent = scene.shortTitle || scene.title;

    btn.append(img, label);
    btn.addEventListener('click', () => {
      loadSceneById(scene.id).catch(() => {
        uploadNote.textContent = 'Could not load that preset scene. Please try again.';
      });
    });
    sceneGrid.appendChild(btn);
  }
}

async function loadSceneById(sceneId, { keepPreset = false } = {}) {
  const scene = state.scenes.find((s) => s.id === sceneId);
  if (!scene) return;

  setLoading(true, `Loading ${scene.title}…`);
  try {
    const [albedo, depth, normal, roughnessAo] = await Promise.all([
      loadImageBitmap(scene.maps.albedo),
      loadImageBitmap(scene.maps.depth),
      loadImageBitmap(scene.maps.normal),
      loadImageBitmap(scene.maps.roughnessAo),
    ]);

    const aspect = scene.width / scene.height;
    state.activeSceneId = scene.id;
    state.sceneAspect = aspect;
    state.depthScale = scene.depthScale ?? 0.42;

    renderer.setSceneMaps({ albedo, depth, normal, roughnessAo, aspect });
    sceneSubtitle.textContent = scene.subtitle;
    uploadNote.textContent =
      'Presets use precomputed semantic depth maps; browser uploads use fast client-side depth estimation.';

    if (!keepPreset && scene.defaultPreset && PRESETS[scene.defaultPreset]) {
      applyPreset(scene.defaultPreset);
    }

    sceneGrid.querySelectorAll('.scene-card').forEach((card) => {
      const isActive = card.dataset.sceneId === scene.id;
      card.classList.toggle('is-active', isActive);
      card.setAttribute('aria-selected', String(isActive));
    });

    triLabel.textContent = `${(renderer.triangleCount / 1000).toFixed(1)}k tris`;
    syncUiFromState();
  } finally {
    setLoading(false);
  }
}

async function handleCustomUpload(file) {
  if (!file) return;
  setLoading(true, 'Estimating client-side depth & normals…');
  try {
    const maxDimension = Math.min(
      MAX_UPLOAD_DIMENSION,
      renderer?.maxTextureSize || MAX_UPLOAD_DIMENSION
    );
    const maps = await estimateClientMapsFromFile(file, { maxDimension });
    state.activeSceneId = 'custom-upload';
    state.sceneAspect = maps.aspect;
    state.depthScale = 0.34;

    renderer.setSceneMaps(maps);
    sceneSubtitle.textContent = `Custom upload (${maps.width}×${maps.height}) · Client-side depth estimator`;
    uploadNote.textContent =
      'Active: fast in-browser client-side depth estimation (presets use precomputed semantic depth maps).';

    sceneGrid.querySelectorAll('.scene-card').forEach((card) => {
      card.classList.remove('is-active');
      card.setAttribute('aria-selected', 'false');
    });

    triLabel.textContent = `${(renderer.triangleCount / 1000).toFixed(1)}k tris`;
    syncUiFromState();
  } catch (err) {
    uploadNote.textContent =
      err instanceof UploadValidationError
        ? err.message
        : 'Could not process that image. Please upload a PNG, JPEG, or WebP photo up to 15 MB.';
  } finally {
    setLoading(false);
  }
}

function resizeCanvas() {
  const rect = viewportStage.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  updateLightGizmoPosition();
}

function setupCanvasInteractions() {
  let pointerActive = false;
  let activeAction = null; // 'light' | 'orbit' | 'split'
  let lastX = 0;
  let lastY = 0;

  function moveLightFromClient(clientX, clientY) {
    const rect = viewportStage.getBoundingClientRect();
    const nx = ((clientX - rect.left) / Math.max(rect.width, 1)) * 2.0 - 1.0;
    const ny = 1.0 - ((clientY - rect.top) / Math.max(rect.height, 1)) * 2.0;

    state.autoOrbit = false;
    if (state.activePreset === 'auto-orbit') {
      state.activePreset = '';
    }
    state.keyLight.x = Math.max(-2.2, Math.min(2.2, nx * state.sceneAspect * 1.12));
    state.keyLight.y = Math.max(-1.45, Math.min(1.45, ny * 1.15));
    // Mirror rim light softly to opposite quadrant for natural studio balance
    state.rimLight.x = -state.keyLight.x * 1.05;
    syncUiFromState();
  }

  function updateSplitFromClient(clientX) {
    const rect = viewportStage.getBoundingClientRect();
    const frac = (clientX - rect.left) / Math.max(rect.width, 1);
    state.splitPos = Math.max(0.05, Math.min(0.95, frac));
    syncUiFromState();
  }

  splitDivider.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    pointerActive = true;
    activeAction = 'split';
    splitDivider.setPointerCapture(e.pointerId);
    updateSplitFromClient(e.clientX);
  });

  splitDivider.addEventListener('pointermove', (e) => {
    if (!pointerActive || activeAction !== 'split') return;
    updateSplitFromClient(e.clientX);
  });

  splitDivider.addEventListener('pointerup', (e) => {
    if (activeAction === 'split') {
      pointerActive = false;
      activeAction = null;
      splitDivider.releasePointerCapture(e.pointerId);
    }
  });

  splitDivider.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
      state.splitPos = Math.max(0.05, state.splitPos - 0.04);
      syncUiFromState();
    } else if (e.key === 'ArrowRight') {
      state.splitPos = Math.min(0.95, state.splitPos + 0.04);
      syncUiFromState();
    }
  });

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('pointerdown', (e) => {
    pointerActive = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);

    const isOrbitGesture = state.dragMode === 'orbit' || e.shiftKey || e.button === 2;
    activeAction = isOrbitGesture ? 'orbit' : 'light';

    if (activeAction === 'light') {
      moveLightFromClient(e.clientX, e.clientY);
    } else {
      state.autoOrbit = false;
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!pointerActive) return;
    if (activeAction === 'light') {
      moveLightFromClient(e.clientX, e.clientY);
    } else if (activeAction === 'orbit') {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      state.camera.yaw = Math.max(-0.52, Math.min(0.52, state.camera.yaw + dx * 0.0045));
      state.camera.pitch = Math.max(-0.34, Math.min(0.34, state.camera.pitch + dy * 0.0045));
    }
  });

  canvas.addEventListener('pointerup', (e) => {
    if (pointerActive) {
      pointerActive = false;
      activeAction = null;
      canvas.releasePointerCapture(e.pointerId);
    }
  });

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      state.camera.distance = Math.max(1.85, Math.min(3.85, state.camera.distance + e.deltaY * 0.0018));
    },
    { passive: false }
  );
}

function setupControls() {
  presetGrid.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-preset]');
    if (!btn) return;
    applyPreset(btn.dataset.preset);
  });

  inspectGrid.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-mode]');
    if (!btn) return;
    state.inspectMode = Number(btn.dataset.mode);
    syncUiFromState();
  });

  btnSplitCompare.addEventListener('click', () => {
    state.splitCompare = !state.splitCompare;
    if (state.splitCompare && state.inspectMode === 1) {
      state.inspectMode = 0;
    }
    syncUiFromState();
  });

  btnDragLight.addEventListener('click', () => {
    state.dragMode = 'light';
    syncUiFromState();
  });

  btnDragOrbit.addEventListener('click', () => {
    state.dragMode = 'orbit';
    syncUiFromState();
  });

  btnResetCamera.addEventListener('click', () => {
    state.autoOrbit = false;
    state.camera.yaw = 0.0;
    state.camera.pitch = 0.0;
    state.camera.distance = 2.52;
    syncUiFromState();
  });

  sliders.keyIntensity.addEventListener('input', () => {
    state.keyLight.intensity = Number(sliders.keyIntensity.value);
    syncUiFromState();
  });

  sliders.keyZ.addEventListener('input', () => {
    state.keyLight.z = Number(sliders.keyZ.value);
    syncUiFromState();
  });

  sliders.keyTemp.addEventListener('input', () => {
    state.keyLight.tempK = Number(sliders.keyTemp.value);
    state.keyLight.colorHex = null;
    state.keyLight.color = kelvinToLinearRgb(state.keyLight.tempK);
    syncUiFromState();
  });

  sliders.rimIntensity.addEventListener('input', () => {
    state.rimLight.intensity = Number(sliders.rimIntensity.value);
    syncUiFromState();
  });

  sliders.depthScale.addEventListener('input', () => {
    state.depthScale = Number(sliders.depthScale.value);
    syncUiFromState();
  });

  sliders.shadow.addEventListener('input', () => {
    state.shadowStrength = Number(sliders.shadow.value);
    syncUiFromState();
  });

  photoUploadInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) {
      handleCustomUpload(file);
    }
    e.target.value = '';
  });
}

function renderFrame(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTs) / 1000));
  lastFrameTs = now;

  const instFps = 1.0 / dt;
  fpsSmoothed = fpsSmoothed * 0.9 + instFps * 0.1;
  fpsLabel.textContent = `${Math.round(fpsSmoothed)} FPS`;

  if (state.autoOrbit) {
    state.autoPhase += dt * 0.95;
    state.keyLight.x = Math.cos(state.autoPhase) * 1.35;
    state.keyLight.y = 0.36 + Math.sin(state.autoPhase * 1.3) * 0.34;
    state.rimLight.x = -state.keyLight.x * 1.05;
    state.camera.yaw = Math.sin(state.autoPhase * 0.65) * 0.24;
    state.camera.pitch = Math.cos(state.autoPhase * 0.5) * 0.08;
    updateLightGizmoPosition();
  }

  resizeCanvas();
  renderer.render(state);
  requestAnimationFrame(renderFrame);
}

// Deterministic controller API for QA verification & inspection
window.__relightStudio = {
  getStatus: () => ({
    ready: Boolean(renderer && state.activeSceneId),
    backend: renderer ? renderer.backend : null,
    activeSceneId: state.activeSceneId,
    activePreset: state.activePreset,
    inspectMode: state.inspectMode,
    splitCompare: state.splitCompare,
    splitPos: state.splitPos,
    triangleCount: renderer ? renderer.triangleCount : 0,
    fps: Math.round(fpsSmoothed),
    canvasWidth: canvas.width,
    canvasHeight: canvas.height,
    camera: { ...state.camera },
    keyLight: { x: state.keyLight.x, y: state.keyLight.y, z: state.keyLight.z },
  }),
  setScene: async (id, opts) => {
    await loadSceneById(id, opts);
    renderer.render(state);
  },
  setPreset: (key) => {
    applyPreset(key);
    renderer.render(state);
  },
  setInspectMode: (mode) => {
    state.inspectMode = Number(mode);
    syncUiFromState();
    renderer.render(state);
  },
  setSplitCompare: (enabled, pos = 0.5) => {
    state.splitCompare = Boolean(enabled);
    state.splitPos = pos;
    syncUiFromState();
    renderer.render(state);
  },
  setLight: ({ x, y, z, intensity, tempK, colorHex }) => {
    state.autoOrbit = false;
    if (x !== undefined) state.keyLight.x = x;
    if (y !== undefined) state.keyLight.y = y;
    if (z !== undefined) state.keyLight.z = z;
    if (intensity !== undefined) state.keyLight.intensity = intensity;
    if (colorHex !== undefined) {
      state.keyLight.colorHex = colorHex;
      state.keyLight.color = hexToLinearRgb(colorHex);
    } else if (tempK !== undefined) {
      state.keyLight.tempK = tempK;
      state.keyLight.colorHex = null;
      state.keyLight.color = kelvinToLinearRgb(tempK);
    }
    syncUiFromState();
    renderer.render(state);
  },
  setCamera: ({ yaw, pitch, distance }) => {
    state.autoOrbit = false;
    if (yaw !== undefined) state.camera.yaw = yaw;
    if (pitch !== undefined) state.camera.pitch = pitch;
    if (distance !== undefined) state.camera.distance = distance;
    syncUiFromState();
    renderer.render(state);
  },
  renderNow: () => {
    resizeCanvas();
    renderer.render(state);
  },
};

async function bootstrap() {
  setLoading(true, 'Initializing GPU backend…');
  try {
    const params = new URLSearchParams(window.location.search);
    const forceBackend = params.get('backend');

    renderer = await createRelightRenderer(canvas, { forceBackend });
    backendLabel.textContent = renderer.backend;
    triLabel.textContent = `${(renderer.triangleCount / 1000).toFixed(1)}k tris`;

    const manifestRes = await fetch('assets/scenes/scenes.json');
    if (!manifestRes.ok) {
      throw new Error(`Could not load scene manifest (${manifestRes.status})`);
    }
    const manifest = await manifestRes.json();
    state.scenes = manifest.scenes || [];

    renderSceneCards();
    setupControls();
    setupCanvasInteractions();
    window.addEventListener('resize', resizeCanvas);

    if (state.scenes.length > 0) {
      await loadSceneById(state.scenes[0].id);
    }

    requestAnimationFrame(renderFrame);
  } catch (err) {
    backendLabel.textContent = 'Unavailable';
    setLoading(true, `Renderer error: ${err.message}`);
  }
}

bootstrap();
