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

#define MAX_LEVELS 8

// One texel per chunk, channel and LOD: the chunk's texel origin in its page
// and the page index + 1, or 0 when not resident. Each LOD's grid is a block
// of layers from u_levelZ, channel by channel.
uniform usampler3D u_slots;

// The LODs drawn, finest first; the ray marches in voxels of the first, and
// the last is the fallback. Per LOD: its voxel = volume voxel * scale + offset,
// its size, chunk shape and grid, and the depth (clipW) where it is wanted.
uniform int u_levelCount;
uniform int u_lodMin;
uniform vec3 u_volumeSize;
uniform vec3 u_levelScale[MAX_LEVELS];
uniform vec3 u_levelOffset[MAX_LEVELS];
uniform vec3 u_levelSize[MAX_LEVELS];
uniform vec3 u_levelChunkShape[MAX_LEVELS];
uniform vec3 u_levelGrid[MAX_LEVELS];
uniform float u_levelZ[MAX_LEVELS];
uniform float u_levelStart[MAX_LEVELS];
// Voxel size of each LOD in volume voxels; rays step this many times farther
// where the LOD is wanted.
uniform float u_levelStep[MAX_LEVELS];
// clipW = dot(u_clipWGrad, p) + u_clipW0 for p in volume voxels.
uniform vec3 u_clipWGrad;
uniform float u_clipW0;

// 0 off, 1 tint by LOD, 2 show fallback, 3 chunk edges.
uniform int u_debugMode;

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

const vec3 LOD_COLORS[8] = vec3[8](
    vec3(0.16, 0.45, 1.0), vec3(0.1, 0.85, 0.6), vec3(1.0, 0.75, 0.1),
    vec3(0.75, 0.4, 1.0), vec3(1.0, 0.35, 0.3), vec3(0.6, 0.9, 0.2),
    vec3(0.3, 0.9, 1.0), vec3(1.0, 0.5, 0.8)
);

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

    vec3 lastVoxel = u_volumeSize - 1e-3;
    float clipWEntry = dot(u_clipWGrad, entry) + u_clipW0;
    float clipWStep = dot(u_clipWGrad, stepVoxels);

    // All channels sample one level: the finest from the wanted one where
    // every channel is resident. Per channel, its page and the offset from
    // level voxels to its atlas texels; the region of volume voxels where
    // this holds; the level's voxel bounds in that chunk.
    int slotPage[MAX_CHANNELS];
    ivec3 slotBase[MAX_CHANNELS];
    int sampleLevel = 0;
    ivec3 voxelMin = ivec3(0);
    ivec3 voxelMax = ivec3(0);
    vec3 regionLo = vec3(1e30);
    vec3 regionHi = vec3(-1e30);
    bool anyResident = false;
    int wanted = 0;
    float levelLo = -1e30;
    float levelHi = u_levelCount > 1 ? u_levelStart[1] : 1e30;
    float edgeAlpha = 0.0;

    vec4 accumulatedColor = vec4(0.0);
#ifdef MIP
    // Per channel: the brightest attenuated sample, and the attenuation of
    // the next sample, which bounds every later one.
    float mipMax[MAX_CHANNELS];
    float mipAttenuation[MAX_CHANNELS];
    int mipLevel[MAX_CHANNELS];
    bool mipFallback[MAX_CHANNELS];
    for (int k = 0; k < u_channelCount; k++) {
        mipMax[k] = 0.0;
        mipAttenuation[k] = 1.0;
        mipLevel[k] = 0;
        mipFallback[k] = false;
    }
    float attenuationPerStep = u_attenuation * length(stepVoxels);
#endif
    // Sample positions are entry + stepVoxels * s. Within a band of one
    // wanted level s = bandStart + bandStep * stride, the stride being the level's
    // voxel size, so coarse regions take coarse steps.
    float bandStart = 0.0;
    float stride = 1.0;
    float stepScale = intensityScale;
    int bandStep = 0;
    float sampleIndex = 0.0;
    while (sampleIndex < float(numSamples) - 0.5 * stride && accumulatedColor.a < u_earlyTerminationAlpha) {
        vec3 p = clamp(entry + stepVoxels * sampleIndex, vec3(0.0), lastVoxel);

        // The level this depth wants; a change re-resolves the slots.
        float clipW = clipWEntry + clipWStep * sampleIndex;
        bool levelChanged = clipW >= levelHi || clipW < levelLo;
        if (levelChanged) {
            int level = wanted;
            while (level + 1 < u_levelCount && clipW >= u_levelStart[level + 1]) level++;
            while (level > 0 && clipW < u_levelStart[level]) level--;
            if (level != wanted) {
                bandStart = sampleIndex;
                bandStep = 0;
                stride = u_levelStep[level];
                stepScale = intensityScale * stride;
            }
            wanted = level;
            levelLo = level > 0 ? u_levelStart[level] : -1e30;
            levelHi = level + 1 < u_levelCount ? u_levelStart[level + 1] : 1e30;
        }

        if (levelChanged || any(lessThan(p, regionLo)) || any(greaterThanEqual(p, regionHi))) {
            regionLo = vec3(-1e30);
            regionHi = vec3(1e30);
            for (int lv = 0; lv < MAX_LEVELS; lv++) {
                if (lv < wanted) continue;
                vec3 scale = u_levelScale[lv];
                vec3 offset = u_levelOffset[lv];
                vec3 shape = u_levelChunkShape[lv];
                ivec3 grid = ivec3(u_levelGrid[lv]);
                vec3 q = clamp(p * scale + offset, vec3(0.0), u_levelSize[lv] - 1e-3);
                ivec3 cell = min(ivec3(q / shape), grid - 1);
                vec3 cellMin = vec3(cell) * shape;
                regionLo = max(regionLo, (cellMin - offset) / scale);
                regionHi = min(regionHi, (cellMin + shape - offset) / scale);
                bool allResident = true;
                anyResident = false;
                int layer = int(u_levelZ[lv]) + cell.z;
                for (int k = 0; k < u_channelCount; k++) {
                    uvec4 slot = texelFetch(u_slots, ivec3(cell.xy, layer + u_channel[k] * grid.z), 0);
                    slotPage[k] = int(slot.a) - 1;
                    slotBase[k] = ivec3(slot.xyz) - ivec3(cellMin);
                    allResident = allResident && slot.a != 0u;
                    anyResident = anyResident || slot.a != 0u;
                }
                if (allResident || lv + 1 >= u_levelCount) {
                    sampleLevel = lv;
                    voxelMin = ivec3(cellMin);
                    voxelMax = voxelMin + ivec3(shape) - 1;
                    break;
                }
            }
        }

        if (!anyResident) {
            // Skip the rest of a region with nothing to sample.
            float exitIndex = stepsToExit(entry, stepVoxels, regionLo, min(regionHi, u_volumeSize));
            bandStep = max(bandStep + 1, int(ceil((exitIndex - bandStart) / stride)));
            sampleIndex = bandStart + float(bandStep) * stride;
            continue;
        }

        vec3 q = clamp(p * u_levelScale[sampleLevel] + u_levelOffset[sampleLevel], vec3(0.0), u_levelSize[sampleLevel] - 1e-3);
        ivec3 voxel = clamp(ivec3(q), voxelMin, voxelMax);
        int lv = sampleLevel;

        if (u_debugMode == 3 && edgeAlpha == 0.0) {
            // Near two faces of the chunk at once: on one of its edges.
            vec3 local = q - vec3(voxelMin);
            vec3 toFace = min(local, vec3(voxelMax + 1 - voxelMin) - local);
            vec3 near = vec3(lessThan(toFace, vec3(0.75)));
            if (near.x + near.y + near.z >= 2.0) edgeAlpha = 0.85 * (1.0 - accumulatedColor.a);
        }

        for (int k = 0; k < u_channelCount; k++) {
            int page = slotPage[k];
            if (page < 0) continue;
            float raw = fetchPage(page, slotBase[k] + voxel);
            float value = (raw + u_valueOffset[k]) * u_valueScale[k];
#ifdef MIP
            value = clamp(value, 0.0, 1.0);
            if (value == 0.0) continue;
            float attenuated = value * mipAttenuation[k];
            if (attenuated > mipMax[k]) {
                mipMax[k] = attenuated;
                mipLevel[k] = lv;
                mipFallback[k] = lv > wanted;
            }
            mipAttenuation[k] *= exp(-attenuationPerStep * stride * value);
#else
            if (value == 0.0) continue;

            vec3 sampleColor = channelColor(k, value, linearColors[k]);
            if (u_debugMode == 1) sampleColor = LOD_COLORS[(u_lodMin + lv) % 8];
            else if (u_debugMode == 2 && lv > wanted) sampleColor = vec3(1.0, 0.1, 0.1);
            float sampleAlpha = clamp(value * stepScale * u_channelOpacity[k], 0.0, 1.0);
            float blendedSampleAlpha = (1.0 - accumulatedColor.a) * sampleAlpha;
            accumulatedColor.a += blendedSampleAlpha;
            accumulatedColor.rgb += sampleColor * u_channelEmission[k] * blendedSampleAlpha;
#endif
        }
        bandStep++;
        sampleIndex = bandStart + float(bandStep) * stride;
#ifdef MIP
        // Stop once no later sample can beat any channel's maximum.
        bool done = u_debugMode != 3;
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
        if (u_debugMode == 1) color = LOD_COLORS[(u_lodMin + mipLevel[k]) % 8];
        else if (u_debugMode == 2 && mipFallback[k]) color = vec3(1.0, 0.1, 0.1);
        accumulatedColor.rgb += color * u_channelEmission[k] * alpha;
        accumulatedColor.a = max(accumulatedColor.a, alpha);
    }
#endif

    if (edgeAlpha > 0.0) {
        accumulatedColor.rgb = mix(accumulatedColor.rgb, vec3(1.0), edgeAlpha);
        accumulatedColor.a = max(accumulatedColor.a, edgeAlpha);
    }
    fragColor = accumulatedColor;
}
