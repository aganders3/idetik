#version 300 es
#pragma inject_defines
precision highp float;
precision highp int;

#include ./common/srgb_to_linear.glsl

layout (location = 0) out vec4 fragColor;

#define MAX_CHANNELS 8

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
precision highp usampler3D;

// Atlas pages holding the volume's chunks.
uniform SAMPLER u_page0;
uniform SAMPLER u_page1;
uniform SAMPLER u_page2;
uniform SAMPLER u_page3;
uniform SAMPLER u_page4;
uniform SAMPLER u_page5;
uniform SAMPLER u_page6;
uniform SAMPLER u_page7;

// One texel per chunk and channel, at (x, y, z + c * grid.z): the chunk's
// texel origin in its page and the page index + 1, or 0 when not resident.
// Positions are in voxels of the volume's LOD.
uniform usampler3D u_slots;
uniform vec3 u_grid;
uniform vec3 u_chunkShape;
uniform vec3 u_volumeSize;

// A coarser LOD sampled where a chunk of the volume's LOD is missing.
uniform bool u_hasFallback;
uniform usampler3D u_fallbackSlots;
uniform vec3 u_fallbackGrid;
uniform vec3 u_fallbackChunkShape;
uniform vec3 u_fallbackSize;
// Maps a voxel of the volume's LOD to a voxel of the fallback LOD.
uniform vec3 u_fallbackScale;
uniform vec3 u_fallbackOffset;

uniform vec3 u_voxelScale;
in highp vec3 v_positionModel;
in highp vec4 v_clipPosition;

// The bounding box in model space is normalized to -0.5 to 0.5
vec3 boundingboxMin = vec3(-0.50);
vec3 boundingboxMax = vec3(0.50);

uniform bool u_debugShowDegenerateRays;
uniform float u_relativeStepSize;
uniform float u_opacityMultiplier;
uniform float u_earlyTerminationAlpha;
#ifdef MIP
// Each sample is dimmed by exp(-attenuation * the normalized intensity in
// front of it, summed per voxel). Zero is a plain maximum intensity projection.
uniform float u_attenuation;
#endif

// The visible channels, packed from index 0, and their source channels.
uniform int u_channelCount;
uniform int u_channel[MAX_CHANNELS];
uniform float u_valueOffset[MAX_CHANNELS];
uniform float u_valueScale[MAX_CHANNELS];
uniform float u_channelOpacity[MAX_CHANNELS];
uniform float u_channelEmission[MAX_CHANNELS];
uniform vec3 u_color[MAX_CHANNELS];
uniform float u_hasColorMap[MAX_CHANNELS];
uniform vec3 u_colorMap[MAX_CHANNELS * 48];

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

vec3 channelColor(int k, float value, vec3 linearColor) {
    if (u_hasColorMap[k] < 0.5) return linearColor;
    float x = clamp(value, 0.0, 1.0) * 47.0;
    int j = min(int(x), 46);
    return mix(
        srgbToLinear(u_colorMap[k * 48 + j]),
        srgbToLinear(u_colorMap[k * 48 + j + 1]),
        x - float(j)
    );
}

float fetchPage(int page, ivec3 texel) {
    if (page == 0) return float(texelFetch(u_page0, texel, 0).r);
    if (page == 1) return float(texelFetch(u_page1, texel, 0).r);
    if (page == 2) return float(texelFetch(u_page2, texel, 0).r);
    if (page == 3) return float(texelFetch(u_page3, texel, 0).r);
    if (page == 4) return float(texelFetch(u_page4, texel, 0).r);
    if (page == 5) return float(texelFetch(u_page5, texel, 0).r);
    if (page == 6) return float(texelFetch(u_page6, texel, 0).r);
    return float(texelFetch(u_page7, texel, 0).r);
}

// Steps of `dir` from `origin` until leaving the box.
float stepsToExit(vec3 origin, vec3 dir, vec3 boxMin, vec3 boxMax) {
    vec3 bound = mix(boxMin, boxMax, step(0.0, dir));
    vec3 t = (bound - origin) / dir;
    t = mix(t, vec3(1e30), equal(dir, vec3(0.0)));
    return min(min(t.x, t.y), t.z);
}

void main() {
    // The ray goes from this pixel on the near plane to the point on the back face
    vec4 nearPoint = u_mvpInverse * vec4(v_clipPosition.xy / v_clipPosition.w, -1.0, 1.0);
    vec3 rayOrigin = nearPoint.xyz / nearPoint.w;
    vec3 rayDirModel = normalize(v_positionModel - rayOrigin);

    vec2 rayIntersections = findBoxIntersectionsAlongRay(rayOrigin, rayDirModel, boundingboxMin, boundingboxMax);
    float tEnter = rayIntersections.x;
    float tExit = rayIntersections.y;

    if (u_debugShowDegenerateRays && (tExit == tEnter)) {
        fragColor = vec4(1.0, 0.0, 0.0, 1.0);
        return;
    }

    if (u_hasSceneDepth) {
        float sceneWindowDepth = texelFetch(u_sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
        if (sceneWindowDepth < 1.0) {
            float tScene = distanceAlongRayAtWindowDepth(sceneWindowDepth, rayOrigin, rayDirModel);
            if (tScene < tEnter) discard;
            tExit = min(tExit, tScene);
        }
    }

    // March in voxels of the volume's LOD.
    vec3 entry = clamp(rayOrigin + rayDirModel * tEnter + 0.5, 0.0, 1.0) * u_volumeSize;
    vec3 exit = clamp(rayOrigin + rayDirModel * tExit + 0.5, 0.0, 1.0) * u_volumeSize;
    vec3 ray = exit - entry;
    int numSamples = max(int(ceil(length(ray) / u_relativeStepSize)), 1);
    vec3 stepVoxels = ray / float(numSamples);

    // World step length keeps brightness independent of the view angle for
    // anisotropic voxels.
    float intensityScale = u_opacityMultiplier * length(stepVoxels * u_voxelScale);

    vec3 linearColors[MAX_CHANNELS];
    for (int ch = 0; ch < u_channelCount; ch++) {
        linearColors[ch] = srgbToLinear(u_color[ch]);
    }

    ivec3 grid = ivec3(u_grid);
    ivec3 fallbackGrid = ivec3(u_fallbackGrid);
    vec3 lastVoxel = u_volumeSize - 1e-3;

    // Slots of the chunk the ray is in, looked up when it enters a chunk.
    ivec3 cell = ivec3(-1);
    vec3 cellMin = vec3(0.0);
    // Page and texel origin of each channel's slot; page -1 when missing.
    int slotPage[MAX_CHANNELS];
    ivec3 slotOrigin[MAX_CHANNELS];
    bool cellEmpty = true;
    ivec3 lastOffset = ivec3(u_chunkShape) - 1;

    vec4 accumulatedColor = vec4(0.0);
#ifdef MIP
    // Per channel: the brightest attenuated sample, and the attenuation of
    // the next sample, which bounds every later one.
    float mipMax[MAX_CHANNELS];
    float mipAttenuation[MAX_CHANNELS];
    for (int k = 0; k < u_channelCount; k++) {
        mipMax[k] = 0.0;
        mipAttenuation[k] = 1.0;
    }
    float attenuationPerStep = u_attenuation * length(stepVoxels);
#endif
    int i = 0;
    while (i < numSamples && accumulatedColor.a < u_earlyTerminationAlpha) {
        vec3 p = clamp(entry + stepVoxels * float(i), vec3(0.0), lastVoxel);
        ivec3 c = min(ivec3(p / u_chunkShape), grid - 1);
        if (c != cell) {
            cell = c;
            cellMin = vec3(c) * u_chunkShape;
            cellEmpty = true;
            for (int k = 0; k < u_channelCount; k++) {
                uvec4 slot = texelFetch(u_slots, ivec3(c.xy, c.z + u_channel[k] * grid.z), 0);
                slotPage[k] = int(slot.a) - 1;
                slotOrigin[k] = ivec3(slot.xyz);
                cellEmpty = cellEmpty && slot.a == 0u;
            }
        }

        if (cellEmpty && !u_hasFallback) {
            // Skip the rest of a chunk with nothing to sample.
            vec3 cellMax = min(cellMin + u_chunkShape, u_volumeSize);
            i = max(i + 1, int(ceil(stepsToExit(entry, stepVoxels, cellMin, cellMax))));
            continue;
        }

        ivec3 local = min(ivec3(p - cellMin), lastOffset);

        for (int k = 0; k < u_channelCount; k++) {
            int page = slotPage[k];
            ivec3 texel = slotOrigin[k] + local;
            if (page < 0) {
                if (!u_hasFallback) continue;
                vec3 q = clamp(p * u_fallbackScale + u_fallbackOffset, vec3(0.0), u_fallbackSize - 1e-3);
                ivec3 fallbackCell = min(ivec3(q / u_fallbackChunkShape), fallbackGrid - 1);
                vec3 fallbackLocal = q - vec3(fallbackCell) * u_fallbackChunkShape;
                uvec4 slot = texelFetch(u_fallbackSlots, ivec3(fallbackCell.xy, fallbackCell.z + u_channel[k] * fallbackGrid.z), 0);
                if (slot.a == 0u) continue;
                page = int(slot.a) - 1;
                texel = ivec3(slot.xyz) + min(ivec3(fallbackLocal), ivec3(u_fallbackChunkShape) - 1);
            }

            float raw = fetchPage(page, texel);
            float value = (raw + u_valueOffset[k]) * u_valueScale[k];
#ifdef MIP
            value = clamp(value, 0.0, 1.0);
            if (value == 0.0) continue;
            mipMax[k] = max(mipMax[k], value * mipAttenuation[k]);
            mipAttenuation[k] *= exp(-attenuationPerStep * value);
#else
            if (value == 0.0) continue;

            vec3 sampleColor = channelColor(k, value, linearColors[k]);
            float sampleAlpha = clamp(value * intensityScale * u_channelOpacity[k], 0.0, 1.0);
            float blendedSampleAlpha = (1.0 - accumulatedColor.a) * sampleAlpha;
            accumulatedColor.a += blendedSampleAlpha;
            accumulatedColor.rgb += sampleColor * u_channelEmission[k] * blendedSampleAlpha;
#endif
        }
        i++;
#ifdef MIP
        // Stop once no later sample can beat any channel's maximum.
        bool done = true;
        for (int k = 0; k < u_channelCount; k++) {
            done = done && mipAttenuation[k] <= mipMax[k];
        }
        if (done) break;
#endif
    }

#ifdef MIP
    // Channels add, each as opaque as its maximum.
    for (int k = 0; k < u_channelCount; k++) {
        float alpha = clamp(mipMax[k] * u_channelOpacity[k], 0.0, 1.0);
        vec3 color = channelColor(k, mipMax[k], linearColors[k]);
        accumulatedColor.rgb += color * u_channelEmission[k] * alpha;
        accumulatedColor.a = max(accumulatedColor.a, alpha);
    }
#endif

    fragColor = accumulatedColor;
}
