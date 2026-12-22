#version 300 es
precision highp float;

#include ./common/srgb_to_linear.glsl

layout (location = 0) out vec4 fragColor;

// Sums written by the volume shader's synthetic projection, total weight in alpha
uniform highp sampler2D u_accumSampler;
// Sum of squared depth, then gradient or structure tensor sums
uniform highp sampler2D u_extraSampler;
// 0 gray, 1 depth, 2 scale bands, 3 depth spread, 4 orientation
uniform int u_tint;
// Depth spread range over which a pixel stops counting as one feature
uniform vec2 u_spread;
uniform float u_relief;
uniform float u_reliefScale;
uniform float u_invert;
uniform float u_gamma;
uniform vec2 u_confidence;
uniform float u_scaleGain;
uniform float u_tintStrength;
uniform float u_depthContrast;
// Depth that gets the middle of the color ramp
uniform float u_depthCenter;
uniform float u_depthFade;
uniform float u_opacity;
// Background's place in the display window, and extra contrast about it for
// rays that average many depths
uniform float u_baseline;
uniform float u_spreadGain;
// The extra sums hold depth, salience and weight for the tint alone
uniform bool u_tintMoment;
// Salience range over which that tint fades in
uniform vec2 u_tintConfidence;

// The start of the slab is warm, the end is cool
vec3 depthColor(float depth) {
    const vec3 stops[5] = vec3[5](
        vec3(1.0, 0.25, 0.05),
        vec3(1.0, 0.7, 0.1),
        vec3(0.9, 0.95, 0.75),
        vec3(0.15, 0.75, 1.0),
        vec3(0.2, 0.3, 1.0)
    );
    float x = clamp(depth, 0.0, 1.0) * 4.0;
    int i = min(int(x), 3);
    return mix(stops[i], stops[i + 1], x - float(i));
}

vec3 hueColor(float hue) {
    return clamp(abs(fract(hue + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

void main() {
    vec4 sums = texelFetch(u_accumSampler, ivec2(gl_FragCoord.xy), 0);
    if (sums.a <= 0.0) discard;
    vec3 mean = sums.rgb / sums.a;
    vec4 extra = texelFetch(u_extraSampler, ivec2(gl_FragCoord.xy), 0) / sums.a;

    vec3 color;
    if (u_tint == 2) {
        // fine, mid and coarse bands as blue, green and red
        color = pow(clamp(mean.zyx * u_scaleGain, 0.0, 1.0), vec3(0.8));
    } else {
        // Rays that cross several features have a wide spread of depths
        float spread = sqrt(max(extra.x - mean.y * mean.y, 0.0));
        // Relative to an even average over the whole slab
        float averaged = min(spread * 3.4641, 1.0);
        float gain = 1.0 + u_spreadGain * averaged * averaged;
        float gray = clamp(u_baseline + gain * (mean.x - u_baseline), 0.0, 1.0);
        gray = pow(mix(gray, 1.0 - gray, u_invert), u_gamma);
        if (u_relief > 0.0 && u_tint != 4) {
            const vec3 light = vec3(-0.45, 0.55, 0.7);
            // Relative to the feature's own strength, so the slope does not
            // depend on the data's units
            vec3 normal = normalize(vec3(extra.yz / (mean.z + 1.0) * u_reliefScale, 1.0));
            float shade = clamp(dot(normal, light) / light.z, 0.4, 1.6);
            gray = clamp(gray * mix(1.0, shade, u_relief), 0.0, 1.0);
        }
        color = vec3(gray);
        float confidence = clamp(
            (mean.z - u_confidence.x) / (u_confidence.y - u_confidence.x), 0.0, 1.0);
        float overlap = smoothstep(u_spread.x, u_spread.y, spread);
        if (u_tint == 3) {
            vec3 tint = mix(vec3(0.25, 0.85, 1.0), vec3(1.0, 0.35, 0.2), overlap);
            color = gray * mix(vec3(0.8), tint, confidence * u_tintStrength);
        } else if (u_tint == 4) {
            // Doubled angle, so opposite gradients share a hue
            float hue = atan(extra.z, extra.y) / 6.2831853;
            float coherence = clamp(length(extra.yz) / max(extra.w, 1e-20), 0.0, 1.0);
            vec3 tint = mix(vec3(0.8), hueColor(hue), coherence * confidence * u_tintStrength);
            color = gray * tint;
        } else if (u_tint == 1) {
            float tintDepth = mean.y;
            if (u_tintMoment) {
                vec2 moments = extra.yz / max(extra.w, 1e-30);
                tintDepth = moments.x;
                // No fade for overlap: a ray through several depths already lands
                // near the middle of the ramp, which is close to neutral
                overlap = 0.0;
                confidence = smoothstep(u_tintConfidence.x, u_tintConfidence.y, moments.y);
            }
            confidence *= 1.0 - overlap;
            // Stretched, since the specimen rarely fills the box
            float depth = clamp(0.5 + (tintDepth - u_depthCenter) * u_depthContrast, 0.0, 1.0);
            vec3 tint = mix(vec3(0.8), 0.15 + 0.85 * depthColor(depth), confidence * u_tintStrength);
            color = gray * tint * (1.0 - u_depthFade * (1.0 - depth) * confidence);
        }
    }

    fragColor = vec4(srgbToLinear(color) * u_opacity, u_opacity);
}
