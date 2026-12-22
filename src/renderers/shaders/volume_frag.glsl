#version 300 es
#pragma inject_defines
precision highp float;

#include ./common/srgb_to_linear.glsl

layout (location = 0) out vec4 fragColor;
// Second set of sums for the synthetic projection, unused otherwise
layout (location = 1) out vec4 fragExtra;

// This shader could be optimised by creating four separate shader variants
#if defined TEXTURE_DATA_TYPE_INT
precision mediump isampler3D;
uniform isampler3D u_channel0Sampler;
uniform isampler3D u_channel1Sampler;
uniform isampler3D u_channel2Sampler;
uniform isampler3D u_channel3Sampler;
#elif defined TEXTURE_DATA_TYPE_UINT
precision mediump usampler3D;
uniform usampler3D u_channel0Sampler;
uniform usampler3D u_channel1Sampler;
uniform usampler3D u_channel2Sampler;
uniform usampler3D u_channel3Sampler;
#else
precision mediump sampler3D;
uniform sampler3D u_channel0Sampler;
uniform sampler3D u_channel1Sampler;
uniform sampler3D u_channel2Sampler;
uniform sampler3D u_channel3Sampler;
#endif

uniform vec3 u_voxelScale;
in highp vec3 v_positionModel;
in highp vec4 v_clipPosition;

// The bounding box in model space is normalized to -0.5 to 0.5
vec3 boundingboxMin = vec3(-0.50);
vec3 boundingboxMax = vec3(0.50);

// Volume rendering parameters
uniform bool u_debugShowDegenerateRays;
uniform float u_relativeStepSize;
uniform float u_opacityMultiplier;
uniform float u_earlyTerminationAlpha;

// Synthetic projection: 0 off, 1 value and depth, 2 scale bands.
// Sums are written for a resolve pass to normalize.
uniform int u_projectionMode;
uniform mat4 u_modelView;
// Maps a view-space position to depth through the slab, 0 to 1
uniform vec4 u_slabPlane;
uniform float u_synthSign;
uniform vec4 u_synthSigma;
uniform float u_synthSaturation;
uniform float u_synthSharpness;
uniform float u_synthFloor;
uniform float u_synthLod;
uniform float u_synthValueLod;
uniform vec2 u_synthClip;
uniform float u_synthTintSharpness;
// Fraction of the slow density variation to remove, and the value it varies about
uniform vec2 u_synthFlatten;
uniform float u_synthSmoothRadius;
// Density past the baseline that marks contamination, the baseline, and how
// far in voxels the mask reaches around it. A density of 0 turns it off.
uniform vec3 u_synthMask;
// 0 none, 1 view-space gradient, 2 view-space structure tensor, 3 depth
// and salience averaged by salience alone
uniform int u_synthExtra;
// Depth through the slab that is in focus, the width of that window, and
// the weight left to everything outside it. A width of 0 turns it off.
uniform vec3 u_synthFocus;
// How strongly material nearer the camera is preferred, per slab thickness,
// and the view depth that preference is measured from
uniform vec2 u_synthFront;

// Multi-channel support (max 4 channels, could support more with arrays if needed)
uniform vec4 u_visible;
uniform vec4 u_valueOffset;
uniform vec4 u_valueScale;
uniform vec4 u_channelOpacity;
uniform vec4 u_channelEmission;
uniform vec3 u_color[4];
uniform vec4 u_hasColorMap;
uniform vec3 u_colorMap[4 * 48];

// Optionally terminate rays at some predetermined scene depth
uniform bool u_hasSceneDepth;
uniform highp sampler2D u_sceneDepth;
uniform mat4 u_mvpInverse;

float distanceAlongRayAtWindowDepth(float windowDepth, vec3 rayOrigin, vec3 rayDir) {
    vec3 ndc = vec3(v_clipPosition.xy / v_clipPosition.w, windowDepth * 2.0 - 1.0);
    vec4 positionModel = u_mvpInverse * vec4(ndc, 1.0);
    return dot(positionModel.xyz / positionModel.w - rayOrigin, rayDir);
}

vec2 findBoxIntersectionsAlongRay(vec3 rayOrigin, vec3 rayDir, vec3 boxMin, vec3 boxMax) {
    vec3 reciprocalRayDir = 1.0 / rayDir;
    vec3 t0 = (boxMin - rayOrigin) * reciprocalRayDir;
    vec3 t1 = (boxMax - rayOrigin) * reciprocalRayDir;

    vec3 tMin = min(t0, t1);
    vec3 tMax = max(t0, t1);

    float tEnter = max(max(tMin.x, tMin.y), tMin.z);
    float tExit = min(min(tMax.x, tMax.y), tMax.z);
    tEnter = max(0.0, tEnter);
    tExit = max(tEnter, tExit);

    return vec2(tEnter, tExit);
}

// Returns channels in .xyzw (missing channels are 0)
vec4 sampleChannels(vec3 uvw) {
  vec4 c = vec4(0.0);

  if (bool(u_visible.x)) c.x = float(textureLod(u_channel0Sampler, uvw, 0.0).r);
  if (bool(u_visible.y)) c.y = float(textureLod(u_channel1Sampler, uvw, 0.0).r);
  if (bool(u_visible.z)) c.z = float(textureLod(u_channel2Sampler, uvw, 0.0).r);
  if (bool(u_visible.w)) c.w = float(textureLod(u_channel3Sampler, uvw, 0.0).r);

  return (c + u_valueOffset) * u_valueScale;
}

// Four taps half a texel out, which hides the mip level's voxel grid
float sampleSmoothLevel(vec3 uvw, float lod, vec3 texel) {
  vec3 o = 0.5 * exp2(lod) * texel;
  return 0.25 * (
    float(textureLod(u_channel0Sampler, uvw + o * vec3(1.0, 1.0, 1.0), lod).r) +
    float(textureLod(u_channel0Sampler, uvw + o * vec3(1.0, -1.0, -1.0), lod).r) +
    float(textureLod(u_channel0Sampler, uvw + o * vec3(-1.0, 1.0, -1.0), lod).r) +
    float(textureLod(u_channel0Sampler, uvw + o * vec3(-1.0, -1.0, 1.0), lod).r)
  );
}

// Four successive mip levels of the first channel, in data units. Clipping
// keeps a few extreme voxels from owning the selection and the display range.
vec4 sampleLevels(vec3 uvw, vec3 texel) {
  return clamp(vec4(
    float(textureLod(u_channel0Sampler, uvw, u_synthLod).r),
    float(textureLod(u_channel0Sampler, uvw, u_synthLod + 1.0).r),
    sampleSmoothLevel(uvw, u_synthLod + 2.0, texel),
    sampleSmoothLevel(uvw, u_synthLod + 3.0, texel)
  ), u_synthClip.x, u_synthClip.y);
}

float salienceSquared(vec3 uvw) {
  vec2 levels = clamp(vec2(
    float(textureLod(u_channel0Sampler, uvw, u_synthLod + 1.0).r),
    float(textureLod(u_channel0Sampler, uvw, u_synthLod + 3.0).r)
  ), u_synthClip.x, u_synthClip.y);
  float salience = max(u_synthSign * (levels.x - levels.y) / u_synthSigma.w, 0.0);
  return salience * salience;
}

// How far a point is into contamination, 1 being the limit
float contamination(vec3 uvw) {
  float level = float(textureLod(u_channel0Sampler, uvw, u_synthLod + 2.0).r);
  return u_synthSign * (level - u_synthMask.y) / u_synthMask.x;
}

// 0 in and around material much denser than the specimen, 1 elsewhere
float contaminationMask(vec3 uvw, vec3 texel) {
  float densest = contamination(uvw);
  vec3 o = u_synthMask.z * 0.577 * texel;
  for (int i = 0; i < 8; i++) {
    vec3 corner = vec3((i & 1) * 2 - 1, (i & 2) - 1, (i & 4) / 2 - 1);
    densest = max(densest, contamination(uvw + o * corner));
  }
  return 1.0 - smoothstep(0.9, 1.1, densest);
}

// Central differences of the selection band's finer level, per step of `h`
vec3 levelGradient(vec3 uvw, vec3 h) {
  float lod = u_synthLod + 1.0;
  vec3 hi = vec3(
    float(textureLod(u_channel0Sampler, uvw + vec3(h.x, 0.0, 0.0), lod).r),
    float(textureLod(u_channel0Sampler, uvw + vec3(0.0, h.y, 0.0), lod).r),
    float(textureLod(u_channel0Sampler, uvw + vec3(0.0, 0.0, h.z), lod).r)
  );
  vec3 lo = vec3(
    float(textureLod(u_channel0Sampler, uvw - vec3(h.x, 0.0, 0.0), lod).r),
    float(textureLod(u_channel0Sampler, uvw - vec3(0.0, h.y, 0.0), lod).r),
    float(textureLod(u_channel0Sampler, uvw - vec3(0.0, 0.0, h.z), lod).r)
  );
  return 0.5 * (clamp(hi, u_synthClip.x, u_synthClip.y) - clamp(lo, u_synthClip.x, u_synthClip.y));
}

vec3 getTextureSize() {
    if (bool(u_visible.x)) return vec3(textureSize(u_channel0Sampler, 0));
    else if (bool(u_visible.y)) return vec3(textureSize(u_channel1Sampler, 0));
    else if (bool(u_visible.z)) return vec3(textureSize(u_channel2Sampler, 0));
    else if (bool(u_visible.w)) return vec3(textureSize(u_channel3Sampler, 0));
    return vec3(1.0); // Ideally at least one channel should be visible
}

void main() {
    // Step 1 - calculate where the ray enters and exits the volume

    // The ray goes from this pixel on the near plane to the point on the back face
    vec4 nearPoint = u_mvpInverse * vec4(v_clipPosition.xy / v_clipPosition.w, -1.0, 1.0);
    vec3 rayOrigin = nearPoint.xyz / nearPoint.w;
    vec3 RayDirModel = normalize(v_positionModel - rayOrigin);

    vec2 rayIntersections = findBoxIntersectionsAlongRay(rayOrigin, RayDirModel, boundingboxMin, boundingboxMax);
    float tEnter = rayIntersections.x;
    float tExit = rayIntersections.y;

    if (u_debugShowDegenerateRays && (tExit == tEnter)) {
        fragColor = vec4(1.0, 0.0, 0.0, 1.0);
        return;
    }

    if (u_hasSceneDepth) {
        float sceneWindowDepth = texelFetch(u_sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
        if (sceneWindowDepth < 1.0) {
            float tScene = distanceAlongRayAtWindowDepth(sceneWindowDepth, rayOrigin, RayDirModel);
            if (tScene < tEnter) discard;
            tExit = min(tExit, tScene);
        }
    }

    vec3 entryPoint = rayOrigin + RayDirModel * tEnter;
    entryPoint = clamp(entryPoint + 0.5, 0.0, 1.0);
    vec3 exitPoint = rayOrigin + RayDirModel * tExit;
    exitPoint = clamp(exitPoint + 0.5, 0.0, 1.0);

    // Step 2 - calculate the number of samples based on the length of the ray
    vec3 rayWithinModel = exitPoint - entryPoint;

    // Get texture dimensions and convert ray to voxel space
    vec3 textureSize = getTextureSize();
    vec3 rayInVoxels = rayWithinModel * textureSize;
    float rayLengthInVoxels = length(rayInVoxels);
    int numSamples = max(int(ceil(rayLengthInVoxels / u_relativeStepSize)), 1);
    vec3 stepIncrement = rayWithinModel / float(numSamples);

    // Calculate actual world-space step size for opacity correction.
    // This accounts for anisotropic voxels so brightness stays constant regardless
    // of viewing angle. For anisotropic voxels (e.g., 1x1x3 microns), rays along
    // different axes traverse different amounts of material per step.
    vec3 stepInWorldSpace = stepIncrement * textureSize * u_voxelScale;
    float worldSpaceStepSize = length(stepInWorldSpace);
    float intensityScale = u_opacityMultiplier * worldSpaceStepSize;

    if (u_projectionMode != 0) {
        float depthEnter = dot(u_modelView * vec4(entryPoint - 0.5, 1.0), u_slabPlane);
        float depthExit = dot(u_modelView * vec4(exitPoint - 0.5, 1.0), u_slabPlane);
        float slabScale = length(u_slabPlane.xyz);
        float frontEnter = -(u_modelView * vec4(entryPoint - 0.5, 1.0)).z - u_synthFront.y;
        float frontExit = -(u_modelView * vec4(exitPoint - 0.5, 1.0)).z - u_synthFront.y;
        float sampleLength = rayLengthInVoxels / float(numSamples);
        vec3 samplePosition = entryPoint + 0.5 * stepIncrement;
        vec3 rayDirection = normalize(rayInVoxels + vec3(0.0, 0.0, 1e-6));
        vec3 lateralA = normalize(cross(rayDirection, abs(rayDirection.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
        vec3 lateralB = cross(rayDirection, lateralA);
        lateralA *= u_synthSmoothRadius / textureSize;
        lateralB *= u_synthSmoothRadius / textureSize;
        vec3 gradientStep = exp2(u_synthLod + 1.0) / textureSize;
        // Gradients are covectors, so they turn with the inverse transpose
        mat3 toView = transpose(inverse(mat3(u_modelView)));
        vec4 sums = vec4(0.0);
        vec4 extra = vec4(0.0);
        for (int i = 0; i < numSamples; i++) {
            vec4 levels = sampleLevels(samplePosition, 1.0 / textureSize);
            // The band between the second and fourth level picks what to show
            float salience = max(u_synthSign * (levels.y - levels.w) / u_synthSigma.w, 0.0);
            if (u_synthSmoothRadius > 0.0) {
                // Neighbouring rays then pick the same depth, so the result
                // reads as a slice and not a maximum projection
                float sum = salience * salience;
                for (int tap = 0; tap < 8; tap++) {
                    float angle = 0.7853982 * float(tap);
                    // Alternate rings, so the footprint is filled and round
                    float radius = (tap & 1) == 0 ? 1.0 : 0.55;
                    sum += salienceSquared(samplePosition +
                        radius * (cos(angle) * lateralA + sin(angle) * lateralB));
                }
                salience = sqrt(sum / 9.0);
            }
            float depth = mix(depthEnter, depthExit, (float(i) + 0.5) / float(numSamples));
            float weight = pow(min(salience / u_synthSaturation, 1.0), 2.0 * u_synthSharpness);
            // The window holds for averaged rays too, or whatever lies outside
            // it would still wash them out
            float floorWeight = u_synthFloor;
            if (u_synthFocus.y > 0.0) {
                float offset = (depth - u_synthFocus.x) / u_synthFocus.y;
                float window = mix(u_synthFocus.z, 1.0, exp(-0.5 * offset * offset));
                weight *= window;
                floorWeight *= window;
            }
            if (u_synthMask.x > 0.0) {
                float keep = contaminationMask(samplePosition, 1.0 / textureSize);
                weight *= keep;
                // A ray that is masked all the way still needs a value
                floorWeight *= max(keep, 1e-6);
            }
            if (u_synthFront.x > 0.0) {
                float behind = slabScale * mix(frontEnter, frontExit, (float(i) + 0.5) / float(numSamples));
                weight *= exp(clamp(-u_synthFront.x * behind, -30.0, 30.0));
            }
            // The same focus and front bias as the values, but not the floor
            float tintWeight = 0.0;
            if (u_synthExtra == 3) {
                float selected = pow(min(salience / u_synthSaturation, 1.0), 2.0 * u_synthSharpness);
                float bias = selected > 0.0 ? weight / selected : 0.0;
                tintWeight = bias * sampleLength *
                    pow(min(salience / u_synthSaturation, 1.0), 2.0 * u_synthTintSharpness);
            }
            weight = (weight + floorWeight) * sampleLength;
            if (u_projectionMode == 2) {
                vec3 bands = u_synthSign * vec3(levels.x - levels.y, levels.y - levels.z, levels.z - levels.w) / u_synthSigma.xyz;
                sums += weight * vec4(max(bands, 0.0), 1.0);
            } else {
                float value = u_synthValueLod < 1.0
                    ? mix(levels.x, levels.y, u_synthValueLod)
                    : u_synthValueLod < 2.0
                        ? mix(levels.y, levels.z, u_synthValueLod - 1.0)
                        : mix(levels.z, levels.w, u_synthValueLod - 2.0);
                if (u_synthFlatten.x > 0.0) {
                    float slow = clamp(
                        sampleSmoothLevel(samplePosition, u_synthLod + 4.0, 1.0 / textureSize),
                        u_synthClip.x, u_synthClip.y);
                    value -= u_synthFlatten.x * (slow - u_synthFlatten.y);
                }
                value = (value + u_valueOffset.x) * u_valueScale.x;
                sums += weight * vec4(value, depth, salience, 1.0);
                vec3 tail = vec3(0.0);
                if (u_synthExtra == 1 || u_synthExtra == 2) {
                    vec3 gradient = levelGradient(samplePosition, gradientStep);
                    float strength = length(gradient) / u_synthSigma.w;
                    // Points out of dense material
                    vec3 direction = -u_synthSign * normalize(toView * (gradient * textureSize) + 1e-20);
                    vec3 g = strength * direction;
                    tail = u_synthExtra == 1
                        ? vec3(g.xy, 0.0)
                        : vec3(g.x * g.x - g.y * g.y, 2.0 * g.x * g.y, dot(g, g));
                }
                extra += weight * vec4(depth * depth, tail);
                extra.yzw += tintWeight * vec3(depth, salience, 1.0);
            }
            samplePosition += stepIncrement;
        }
        fragColor = sums;
        fragExtra = extra;
        return;
    }

    // Step 3 - perform the ray marching and compositing in front to back order
    vec3 position = entryPoint;
    vec4 accumulatedColor = vec4(0.0);

    vec3 linearColors[4];
    for (int ch = 0; ch < 4; ch++) {
        linearColors[ch] = srgbToLinear(u_color[ch]);
    }

    vec3 sampleColor = vec3(0.0);
    float sampleAlpha, blendedSampleAlpha;
    for (int i = 0; i < numSamples && accumulatedColor.a < u_earlyTerminationAlpha; i++) {

        vec4 sampleValues = sampleChannels(position);
        // Combine color per channel
        for (int ch = 0; ch < 4; ch++) {
            if (!bool(u_visible[ch]) || sampleValues[ch] == 0.0) continue;
            sampleColor = linearColors[ch];

            if (bool(u_hasColorMap[ch])) {
                float x = clamp(sampleValues[ch], 0.0, 1.0) * 47.0;
                int i = min(int(x), 46);
                sampleColor = mix(
                    srgbToLinear(u_colorMap[ch * 48 + i]),
                    srgbToLinear(u_colorMap[ch * 48 + i + 1]),
                    x - float(i)
                );
            }

            sampleAlpha = clamp(sampleValues[ch] * intensityScale * u_channelOpacity[ch], 0.0, 1.0);
            blendedSampleAlpha = (1.0 - accumulatedColor.a) * sampleAlpha;

            // Front-to-back compositing
            accumulatedColor.a += blendedSampleAlpha;
            accumulatedColor.rgb +=
                sampleColor * u_channelEmission[ch] * blendedSampleAlpha;
        }

        position += stepIncrement;
    }

    fragColor = accumulatedColor;
}
