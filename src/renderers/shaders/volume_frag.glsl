#version 300 es
#pragma inject_defines
precision highp float;

#include ./common/srgb_to_linear.glsl

layout (location = 0) out vec4 fragColor;

#ifdef ATLAS
#define MAX_CHANNELS 8
#else
#define MAX_CHANNELS 4
#endif

// With an atlas every channel is a slot of one texture; otherwise each
// channel has its own texture.
#if defined TEXTURE_DATA_TYPE_INT
precision mediump isampler3D;
#define SAMPLER isampler3D
#elif defined TEXTURE_DATA_TYPE_UINT
precision mediump usampler3D;
#define SAMPLER usampler3D
#else
precision mediump sampler3D;
#define SAMPLER sampler3D
#endif

#ifdef ATLAS
// Atlas pages holding this chunk's channels; each channel names its page.
uniform SAMPLER u_atlas0;
uniform SAMPLER u_atlas1;
uniform SAMPLER u_atlas2;
uniform SAMPLER u_atlas3;
uniform float u_slotPage[MAX_CHANNELS];
uniform vec3 u_slotOrigin[MAX_CHANNELS];
uniform vec3 u_chunkSize;
#else
uniform SAMPLER u_channel0Sampler;
uniform SAMPLER u_channel1Sampler;
uniform SAMPLER u_channel2Sampler;
uniform SAMPLER u_channel3Sampler;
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

// The visible channels, packed from index 0.
uniform int u_channelCount;
uniform float u_valueOffset[MAX_CHANNELS];
uniform float u_valueScale[MAX_CHANNELS];
uniform float u_channelOpacity[MAX_CHANNELS];
uniform float u_channelEmission[MAX_CHANNELS];
uniform vec3 u_color[MAX_CHANNELS];
uniform float u_hasColorMap[MAX_CHANNELS];
uniform vec3 u_colorMap[MAX_CHANNELS * 48];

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

// Normalized value of channel `ch` at `uvw` in the chunk.
float sampleChannel(int ch, vec3 uvw) {
#ifdef ATLAS
    // Nearest sampling, clamped to the slot like clamp-to-edge.
    ivec3 size = ivec3(u_chunkSize);
    ivec3 texel = ivec3(u_slotOrigin[ch])
        + clamp(ivec3(uvw * u_chunkSize), ivec3(0), size - 1);
    int page = int(u_slotPage[ch]);
    float value;
    if (page == 0) value = float(texelFetch(u_atlas0, texel, 0).r);
    else if (page == 1) value = float(texelFetch(u_atlas1, texel, 0).r);
    else if (page == 2) value = float(texelFetch(u_atlas2, texel, 0).r);
    else value = float(texelFetch(u_atlas3, texel, 0).r);
#else
    float value = 0.0;
    if (ch == 0) value = float(texture(u_channel0Sampler, uvw).r);
    else if (ch == 1) value = float(texture(u_channel1Sampler, uvw).r);
    else if (ch == 2) value = float(texture(u_channel2Sampler, uvw).r);
    else value = float(texture(u_channel3Sampler, uvw).r);
#endif
    return (value + u_valueOffset[ch]) * u_valueScale[ch];
}

vec3 getTextureSize() {
#ifdef ATLAS
    return u_chunkSize;
#else
    return vec3(textureSize(u_channel0Sampler, 0));
#endif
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

    // Step 3 - perform the ray marching and compositing in front to back order
    vec3 position = entryPoint;
    vec4 accumulatedColor = vec4(0.0);

    vec3 linearColors[MAX_CHANNELS];
    for (int ch = 0; ch < u_channelCount; ch++) {
        linearColors[ch] = srgbToLinear(u_color[ch]);
    }

    vec3 sampleColor = vec3(0.0);
    float sampleAlpha, blendedSampleAlpha;
    for (int i = 0; i < numSamples && accumulatedColor.a < u_earlyTerminationAlpha; i++) {

        // Combine color per channel
        for (int ch = 0; ch < u_channelCount; ch++) {
            float value = sampleChannel(ch, position);
            if (value == 0.0) continue;
            sampleColor = linearColors[ch];

            if (u_hasColorMap[ch] > 0.5) {
                float x = clamp(value, 0.0, 1.0) * 47.0;
                int i = min(int(x), 46);
                sampleColor = mix(
                    srgbToLinear(u_colorMap[ch * 48 + i]),
                    srgbToLinear(u_colorMap[ch * 48 + i + 1]),
                    x - float(i)
                );
            }

            sampleAlpha = clamp(value * intensityScale * u_channelOpacity[ch], 0.0, 1.0);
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
