/**
 * Matching GLSL ES 3.00 shaders for the automatic WebGL2 backend.
 * Maintains 100% mathematical and visual parity with src/shaders/relight.wgsl.
 */

export const VERTEX_SHADER_GLSL = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uMvp;
uniform vec4 uCameraPos;     // xyz = eye, w = depthScale
uniform vec4 uSurfaceParams; // x = normalStrength, y = specularBoost, z = aoStrength, w = wirePass
uniform sampler2D uDepthTex;

out vec2 vUv;
out vec3 vWorldPos;
out vec4 vClipPos;
out float vVertexDepth;

float sampleSmoothVertexDepth(vec2 uv) {
  vec2 eps = vec2(0.0022, 0.0038);
  float c = textureLod(uDepthTex, uv, 0.0).r;
  float l = textureLod(uDepthTex, clamp(uv - vec2(eps.x, 0.0), 0.0, 1.0), 0.0).r;
  float r = textureLod(uDepthTex, clamp(uv + vec2(eps.x, 0.0), 0.0, 1.0), 0.0).r;
  float t = textureLod(uDepthTex, clamp(uv - vec2(0.0, eps.y), 0.0, 1.0), 0.0).r;
  float b = textureLod(uDepthTex, clamp(uv + vec2(0.0, eps.y), 0.0, 1.0), 0.0).r;
  return (c * 2.0 + l + r + t + b) / 6.0;
}

void main() {
  float depth = sampleSmoothVertexDepth(aUv);
  float zBias = uSurfaceParams.w > 0.5 ? 0.004 : 0.0;
  float z = (depth - 0.5) * uCameraPos.w + zBias;
  vec3 worldPos = vec3(aPos.x, aPos.y, z);
  vec4 clip = uMvp * vec4(worldPos, 1.0);

  gl_Position = clip;
  vUv = aUv;
  vWorldPos = worldPos;
  vClipPos = clip;
  vVertexDepth = depth;
}
`;

export const FRAGMENT_SHADER_GLSL = `#version 300 es
precision highp float;

in vec2 vUv;
in vec3 vWorldPos;
in vec4 vClipPos;
in float vVertexDepth;

uniform vec4 uCameraPos;      // xyz = eye, w = depthScale
uniform vec4 uKeyLightPos;    // xyz = key light pos, w = keyIntensity
uniform vec4 uKeyLightColor;  // rgb = linear color, w = shadowStrength
uniform vec4 uRimLightPos;    // xyz = rim light pos, w = rimIntensity
uniform vec4 uRimLightColor;  // rgb = linear color, w = ambientIntensity
uniform vec4 uRenderParams;   // x = inspectMode, y = splitPos, z = exposure, w = aspect
uniform vec4 uSurfaceParams;  // x = normalStrength, y = specularBoost, z = aoStrength, w = wirePass

uniform sampler2D uAlbedoTex;
uniform sampler2D uDepthTex;
uniform sampler2D uNormalTex;
uniform sampler2D uRoughAoTex;

out vec4 fragColor;

const float PI = 3.14159265359;

float distributionGGX(float NdotH, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  return a2 / max(PI * denom * denom, 0.0001);
}

float geometrySchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float geometrySmith(float NdotV, float NdotL, float roughness) {
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 acesToneMap(vec3 x) {
  float a = 2.51;
  float b = 0.03;
  float c = 2.43;
  float d = 0.59;
  float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3(0.0), vec3(1.0));
}

vec3 depthColorRamp(float t) {
  vec3 c0 = vec3(0.04, 0.05, 0.12);
  vec3 c1 = vec3(0.12, 0.20, 0.44);
  vec3 c2 = vec3(0.11, 0.56, 0.62);
  vec3 c3 = vec3(0.91, 0.64, 0.24);
  vec3 c4 = vec3(0.99, 0.96, 0.88);
  float s = clamp(t, 0.0, 1.0) * 4.0;
  if (s < 1.0) return mix(c0, c1, s);
  if (s < 2.0) return mix(c1, c2, s - 1.0);
  if (s < 3.0) return mix(c2, c3, s - 2.0);
  return mix(c3, c4, s - 3.0);
}

float interleavedNoise(vec2 pixelPos) {
  return fract(52.9829189 * fract(dot(pixelPos, vec2(0.06711056, 0.00583715))));
}

float raymarchHeightShadow(vec2 uv, float baseDepth, vec2 pixelPos) {
  float aspect = max(uRenderParams.w, 0.5);
  float depthScale = max(uCameraPos.w, 0.06);

  vec2 lightUv = vec2(
    uKeyLightPos.x / aspect * 0.5 + 0.5,
    0.5 - uKeyLightPos.y * 0.5
  );
  float lightH = uKeyLightPos.z / depthScale + 0.5;

  vec2 toLightUv = lightUv - uv;
  float distUv = length(toLightUv);
  if (distUv < 0.002) {
    return 1.0;
  }

  float maxMarch = min(distUv, 0.34);
  vec2 stepDirUv = (toLightUv / distUv) * maxMarch;
  float stepDirH = (lightH - baseDepth) * (maxMarch / max(distUv, 0.001));

  float jitter = interleavedNoise(pixelPos);
  float maxOcc = 0.0;
  float avgOcc = 0.0;
  const int STEPS = 32;

  for (int i = 1; i <= STEPS; i++) {
    float frac = (float(i) - 0.35 + jitter * 0.42) / float(STEPS);
    vec2 sampleUv = uv + stepDirUv * frac;
    if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
      break;
    }
    float rayH = baseDepth + stepDirH * frac;
    float mapH = textureLod(uDepthTex, sampleUv, 0.0).r;
    float delta = mapH - rayH;

    if (delta > 0.020 && delta < 0.50) {
      float penumbra = smoothstep(0.020, 0.095, delta) * (1.0 - frac * 0.42);
      maxOcc = max(maxOcc, penumbra);
      avgOcc += penumbra;
    }
  }

  float softOcc = mix(maxOcc, clamp(avgOcc * 0.22, 0.0, 1.0), 0.38);
  return 1.0 - clamp(softOcc * uKeyLightColor.w, 0.0, 0.90);
}

vec3 evalPbrLight(
  vec3 N,
  vec3 V,
  vec3 worldPos,
  vec3 lightPos,
  vec3 lightColor,
  float lightIntensity,
  vec3 albedoLin,
  float roughness,
  float metallic,
  float specBoost,
  float shadowFactor,
  bool isRim
) {
  vec3 Lvec = lightPos - worldPos;
  float dist = length(Lvec);
  vec3 L = Lvec / max(dist, 0.001);
  vec3 H = normalize(V + L);

  float NdotV = max(dot(N, V), 0.001);
  float rawNdotL = dot(N, L);
  float NdotL = isRim ? max((rawNdotL + 0.18) / 1.18, 0.0) : max(rawNdotL, 0.0);
  float NdotH = max(dot(N, H), 0.0);
  float HdotV = max(dot(H, V), 0.0);

  float atten = 1.0 / (1.0 + 0.16 * dist + 0.09 * dist * dist);
  vec3 radiance = lightColor * lightIntensity * atten;

  vec3 F0 = mix(vec3(0.04), albedoLin, metallic);
  float D = distributionGGX(NdotH, roughness);
  float G = geometrySmith(NdotV, max(rawNdotL, 0.001), roughness);
  vec3 F = fresnelSchlick(HdotV, F0);

  vec3 spec = (D * G * F) / max(4.0 * NdotV * max(rawNdotL, 0.001), 0.001) * specBoost * max(rawNdotL, 0.0);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
  vec3 diffuse = kD * albedoLin / PI;

  vec3 contrib = (diffuse * NdotL + spec) * radiance * shadowFactor;

  if (isRim) {
    float grazing = pow(1.0 - NdotV, 2.6) * smoothstep(-0.25, 0.65, rawNdotL + 0.25);
    contrib += lightColor * lightIntensity * atten * grazing * (0.28 + 0.45 * (1.0 - roughness));
  }

  return contrib;
}

void main() {
  float depth = texture(uDepthTex, vUv).r;

  if (uSurfaceParams.w > 0.5) {
    vec3 wireCol = mix(vec3(0.18, 0.55, 0.85), vec3(0.55, 0.96, 1.0), depth);
    fragColor = vec4(wireCol, 1.0);
    return;
  }

  vec3 albedoSrgb = texture(uAlbedoTex, vUv).rgb;
  vec3 albedoLin = pow(max(albedoSrgb, vec3(0.0001)), vec3(2.2));

  vec3 nSample = texture(uNormalTex, vUv).rgb * 2.0 - vec3(1.0);
  vec3 N = normalize(vec3(nSample.x * uSurfaceParams.x, nSample.y * uSurfaceParams.x, max(nSample.z, 0.06)));

  vec3 pbr = texture(uRoughAoTex, vUv).rgb;
  float roughness = clamp(pbr.r, 0.16, 0.95);
  float ao = mix(1.0, pbr.g, uSurfaceParams.z);
  float metallic = clamp(pbr.b, 0.0, 0.92);

  int mode = int(floor(uRenderParams.x + 0.5));
  float screenX = (vClipPos.x / max(vClipPos.w, 0.0001)) * 0.5 + 0.5;
  float splitPos = uRenderParams.y;

  if (splitPos >= 0.0 && screenX < splitPos) {
    fragColor = vec4(albedoSrgb, 1.0);
    return;
  }

  if (mode == 1) {
    fragColor = vec4(albedoSrgb, 1.0);
    return;
  }
  if (mode == 2) {
    fragColor = vec4(depthColorRamp(depth), 1.0);
    return;
  }
  if (mode == 3) {
    fragColor = vec4(N * 0.5 + vec3(0.5), 1.0);
    return;
  }
  if (mode == 4) {
    vec3 baseTint = mix(vec3(0.03, 0.04, 0.07), vec3(0.09, 0.13, 0.20), depth);
    fragColor = vec4(baseTint * (0.65 + 0.35 * ao), 1.0);
    return;
  }

  float aspect = uRenderParams.w;
  vec3 pixelWorld = vec3(
    (vUv.x * 2.0 - 1.0) * aspect,
    1.0 - vUv.y * 2.0,
    (depth - 0.5) * uCameraPos.w
  );
  vec3 V = normalize(uCameraPos.xyz - pixelWorld);

  float shadow = raymarchHeightShadow(vUv, depth, gl_FragCoord.xy);

  vec3 keyContrib = evalPbrLight(
    N, V, pixelWorld,
    uKeyLightPos.xyz, uKeyLightColor.rgb, uKeyLightPos.w,
    albedoLin, roughness, metallic, uSurfaceParams.y, shadow, false
  );

  vec3 rimContrib = evalPbrLight(
    N, V, pixelWorld,
    uRimLightPos.xyz, uRimLightColor.rgb, uRimLightPos.w,
    albedoLin, roughness, metallic, uSurfaceParams.y * 0.9, 1.0, true
  );

  float hemiUp = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 ambientColor = mix(vec3(0.10, 0.11, 0.14), vec3(0.22, 0.25, 0.31), hemiUp);
  vec3 ambient = albedoLin * ambientColor * uRimLightColor.w * ao;

  float cliffStretch = smoothstep(0.07, 0.22, abs(depth - vVertexDepth));
  float rimAtten = 1.0 - cliffStretch * 0.78;
  float seamShade = 1.0 - cliffStretch * 0.45;

  float directAo = mix(1.0, ao, 0.55);
  vec3 hdr = (ambient + (keyContrib + rimContrib * rimAtten) * directAo) * seamShade;

  vec3 mapped = acesToneMap(hdr * uRenderParams.z);
  vec3 srgb = pow(mapped, vec3(1.0 / 2.2));
  fragColor = vec4(srgb, 1.0);
}
`;
