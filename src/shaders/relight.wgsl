struct Uniforms {
  mvp: mat4x4<f32>,
  cameraPos: vec4<f32>,      // xyz = eye, w = depthScale
  keyLightPos: vec4<f32>,    // xyz = key light pos, w = keyIntensity
  keyLightColor: vec4<f32>,  // rgb = linear color, w = shadowStrength
  rimLightPos: vec4<f32>,    // xyz = rim light pos, w = rimIntensity
  rimLightColor: vec4<f32>,  // rgb = linear color, w = ambientIntensity
  renderParams: vec4<f32>,   // x = inspectMode, y = splitPos, z = exposure, w = aspect
  surfaceParams: vec4<f32>,  // x = normalStrength, y = specularBoost, z = aoStrength, w = wirePass
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var texSampler: sampler;
@group(0) @binding(2) var albedoTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_2d<f32>;
@group(0) @binding(4) var normalTex: texture_2d<f32>;
@group(0) @binding(5) var roughAoTex: texture_2d<f32>;

struct VertexInput {
  @location(0) pos: vec2<f32>,
  @location(1) uv: vec2<f32>,
};

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) worldPos: vec3<f32>,
  @location(2) clipPos: vec4<f32>,
  @location(3) vertexDepth: f32,
};

const PI: f32 = 3.14159265359;

fn sampleSmoothVertexDepth(uv: vec2<f32>) -> f32 {
  let eps = vec2<f32>(0.0022, 0.0038);
  let c = textureSampleLevel(depthTex, texSampler, uv, 0.0).r;
  let l = textureSampleLevel(depthTex, texSampler, clamp(uv - vec2<f32>(eps.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let r = textureSampleLevel(depthTex, texSampler, clamp(uv + vec2<f32>(eps.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let t = textureSampleLevel(depthTex, texSampler, clamp(uv - vec2<f32>(0.0, eps.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  let b = textureSampleLevel(depthTex, texSampler, clamp(uv + vec2<f32>(0.0, eps.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
  return (c * 2.0 + l + r + t + b) / 6.0;
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
  let depth = sampleSmoothVertexDepth(input.uv);
  let zBias = select(0.0, 0.004, u.surfaceParams.w > 0.5);
  let z = (depth - 0.5) * u.cameraPos.w + zBias;
  let worldPos = vec3<f32>(input.pos.x, input.pos.y, z);
  let clip = u.mvp * vec4<f32>(worldPos, 1.0);

  var out: VertexOutput;
  out.position = clip;
  out.uv = input.uv;
  out.worldPos = worldPos;
  out.clipPos = clip;
  out.vertexDepth = depth;
  return out;
}

fn distributionGGX(NdotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  return a2 / max(PI * denom * denom, 0.0001);
}

fn geometrySchlickGGX(NdotV: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

fn geometrySmith(NdotV: f32, NdotL: f32, roughness: f32) -> f32 {
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

fn fresnelSchlick(cosTheta: f32, F0: vec3<f32>) -> vec3<f32> {
  return F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn depthColorRamp(t: f32) -> vec3<f32> {
  // Perceptual studio depth palette: deep indigo-black (far) -> teal -> warm amber -> ivory (near)
  let c0 = vec3<f32>(0.04, 0.05, 0.12);
  let c1 = vec3<f32>(0.12, 0.20, 0.44);
  let c2 = vec3<f32>(0.11, 0.56, 0.62);
  let c3 = vec3<f32>(0.91, 0.64, 0.24);
  let c4 = vec3<f32>(0.99, 0.96, 0.88);
  let s = clamp(t, 0.0, 1.0) * 4.0;
  if (s < 1.0) { return mix(c0, c1, s); }
  if (s < 2.0) { return mix(c1, c2, s - 1.0); }
  if (s < 3.0) { return mix(c2, c3, s - 2.0); }
  return mix(c3, c4, s - 3.0);
}

fn interleavedNoise(pixelPos: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixelPos, vec2<f32>(0.06711056, 0.00583715))));
}

fn raymarchHeightShadow(uv: vec2<f32>, baseDepth: f32, pixelPos: vec2<f32>) -> f32 {
  let aspect = max(u.renderParams.w, 0.5);
  let depthScale = max(u.cameraPos.w, 0.06);

  // Convert key light world position into (u, v, normalizedDepth) heightfield space
  let lightUv = vec2<f32>(
    u.keyLightPos.x / aspect * 0.5 + 0.5,
    0.5 - u.keyLightPos.y * 0.5
  );
  let lightH = u.keyLightPos.z / depthScale + 0.5;

  let toLightUv = lightUv - uv;
  let distUv = length(toLightUv);
  if (distUv < 0.002) {
    return 1.0;
  }

  let maxMarch = min(distUv, 0.34);
  let stepDirUv = (toLightUv / distUv) * maxMarch;
  let stepDirH = (lightH - baseDepth) * (maxMarch / max(distUv, 0.001));

  let jitter = interleavedNoise(pixelPos);
  var maxOcc: f32 = 0.0;
  var avgOcc: f32 = 0.0;
  let steps: i32 = 32;

  for (var i: i32 = 1; i <= steps; i = i + 1) {
    let frac = (f32(i) - 0.35 + jitter * 0.42) / f32(steps);
    let sampleUv = uv + stepDirUv * frac;
    if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
      break;
    }
    let rayH = baseDepth + stepDirH * frac;
    let mapH = textureSampleLevel(depthTex, texSampler, sampleUv, 0.0).r;
    let delta = mapH - rayH;

    // Smooth penumbra over local height occluders while suppressing self-shadow acne
    if (delta > 0.020 && delta < 0.50) {
      let penumbra = smoothstep(0.020, 0.095, delta) * (1.0 - frac * 0.42);
      maxOcc = max(maxOcc, penumbra);
      avgOcc += penumbra;
    }
  }

  let softOcc = mix(maxOcc, clamp(avgOcc * 0.22, 0.0, 1.0), 0.38);
  return 1.0 - clamp(softOcc * u.keyLightColor.w, 0.0, 0.90);
}

fn evalPbrLight(
  N: vec3<f32>,
  V: vec3<f32>,
  worldPos: vec3<f32>,
  lightPos: vec3<f32>,
  lightColor: vec3<f32>,
  lightIntensity: f32,
  albedoLin: vec3<f32>,
  roughness: f32,
  metallic: f32,
  specBoost: f32,
  shadowFactor: f32,
  isRim: bool
) -> vec3<f32> {
  let Lvec = lightPos - worldPos;
  let dist = length(Lvec);
  let L = Lvec / max(dist, 0.001);
  let H = normalize(V + L);

  let NdotV = max(dot(N, V), 0.001);
  let rawNdotL = dot(N, L);
  let NdotL = select(max(rawNdotL, 0.0), max((rawNdotL + 0.18) / 1.18, 0.0), isRim);
  let NdotH = max(dot(N, H), 0.0);
  let HdotV = max(dot(H, V), 0.0);

  let atten = 1.0 / (1.0 + 0.16 * dist + 0.09 * dist * dist);
  let radiance = lightColor * lightIntensity * atten;

  let F0 = mix(vec3<f32>(0.04), albedoLin, metallic);
  let D = distributionGGX(NdotH, roughness);
  let G = geometrySmith(NdotV, max(rawNdotL, 0.001), roughness);
  let F = fresnelSchlick(HdotV, F0);

  let spec = (D * G * F) / max(4.0 * NdotV * max(rawNdotL, 0.001), 0.001) * specBoost * max(rawNdotL, 0.0);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
  let diffuse = kD * albedoLin / PI;

  var contrib = (diffuse * NdotL + spec) * radiance * shadowFactor;

  if (isRim) {
    // Grazing Fresnel rim highlight along sculptural edges
    let grazing = pow(1.0 - NdotV, 2.6) * smoothstep(-0.25, 0.65, rawNdotL + 0.25);
    contrib += lightColor * lightIntensity * atten * grazing * (0.28 + 0.45 * (1.0 - roughness));
  }

  return contrib;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
  let depth = textureSample(depthTex, texSampler, in.uv).r;

  // Wireframe overlay pass
  if (u.surfaceParams.w > 0.5) {
    let wireCol = mix(vec3<f32>(0.18, 0.55, 0.85), vec3<f32>(0.55, 0.96, 1.0), depth);
    return vec4<f32>(wireCol, 1.0);
  }

  let albedoSrgb = textureSample(albedoTex, texSampler, in.uv).rgb;
  let albedoLin = pow(max(albedoSrgb, vec3<f32>(0.0001)), vec3<f32>(2.2));

  let nSample = textureSample(normalTex, texSampler, in.uv).rgb * 2.0 - vec3<f32>(1.0);
  let N = normalize(vec3<f32>(nSample.x * u.surfaceParams.x, nSample.y * u.surfaceParams.x, max(nSample.z, 0.06)));

  let pbr = textureSample(roughAoTex, texSampler, in.uv).rgb;
  let roughness = clamp(pbr.r, 0.16, 0.95);
  let ao = mix(1.0, pbr.g, u.surfaceParams.z);
  let metallic = clamp(pbr.b, 0.0, 0.92);

  let mode = i32(round(u.renderParams.x));
  let screenX = (in.clipPos.x / max(in.clipPos.w, 0.0001)) * 0.5 + 0.5;
  let splitPos = u.renderParams.y;

  // Split compare shows unlit Original 2D on the left side of the wipe line
  if (splitPos >= 0.0 && screenX < splitPos) {
    return vec4<f32>(albedoSrgb, 1.0);
  }

  if (mode == 1) {
    return vec4<f32>(albedoSrgb, 1.0);
  }
  if (mode == 2) {
    return vec4<f32>(depthColorRamp(depth), 1.0);
  }
  if (mode == 3) {
    return vec4<f32>(N * 0.5 + vec3<f32>(0.5), 1.0);
  }
  if (mode == 4) {
    // Dark shaded base under the 3D wireframe pass
    let baseTint = mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.09, 0.13, 0.20), depth);
    return vec4<f32>(baseTint * (0.65 + 0.35 * ao), 1.0);
  }

  // Mode 0: Full 3D PBR Relighting
  let aspect = u.renderParams.w;
  let pixelWorld = vec3<f32>(
    (in.uv.x * 2.0 - 1.0) * aspect,
    1.0 - in.uv.y * 2.0,
    (depth - 0.5) * u.cameraPos.w
  );
  let V = normalize(u.cameraPos.xyz - pixelWorld);

  let shadow = raymarchHeightShadow(in.uv, depth, in.position.xy);

  let keyContrib = evalPbrLight(
    N, V, pixelWorld,
    u.keyLightPos.xyz, u.keyLightColor.rgb, u.keyLightPos.w,
    albedoLin, roughness, metallic, u.surfaceParams.y, shadow, false
  );

  let rimContrib = evalPbrLight(
    N, V, pixelWorld,
    u.rimLightPos.xyz, u.rimLightColor.rgb, u.rimLightPos.w,
    albedoLin, roughness, metallic, u.surfaceParams.y * 0.9, 1.0, true
  );

  // Subtle architectural hemisphere ambient so shadowed crevices keep natural form
  let hemiUp = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  let ambientColor = mix(vec3<f32>(0.10, 0.11, 0.14), vec3<f32>(0.22, 0.25, 0.31), hemiUp);
  let ambient = albedoLin * ambientColor * u.rimLightColor.w * ao;

  // Attenuate stretched silhouette-cliff triangles during 3D orbit so foreground
  // rim/specular colors never smear across steep depth discontinuities.
  let cliffStretch = smoothstep(0.07, 0.22, abs(depth - in.vertexDepth));
  let rimAtten = 1.0 - cliffStretch * 0.78;
  let seamShade = 1.0 - cliffStretch * 0.45;

  // Modulate direct lighting gently by AO in deep crevices
  let directAo = mix(1.0, ao, 0.55);
  let hdr = (ambient + (keyContrib + rimContrib * rimAtten) * directAo) * seamShade;

  let mapped = acesToneMap(hdr * u.renderParams.z);
  let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
