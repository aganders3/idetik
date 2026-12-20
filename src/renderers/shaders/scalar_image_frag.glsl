#version 300 es
#pragma inject_defines

precision highp float;

#include ./common/srgb_to_linear.glsl

layout (location = 0) out vec4 fragColor;

#if defined TEXTURE_DATA_TYPE_INT
uniform mediump isampler3D u_imageSampler;
#elif defined TEXTURE_DATA_TYPE_UINT
uniform mediump usampler3D u_imageSampler;
#else
uniform mediump sampler3D u_imageSampler;
#endif

uniform vec3 u_color;
uniform bool u_hasColorMap;
uniform bool u_hasOpacityMap;
uniform vec4 u_colorMap[48];
uniform float u_valueOffset;
uniform float u_valueScale;
uniform float u_opacity;
uniform float u_emission;
uniform bool u_premultiplyAlpha;

in vec3 v_texCoords;

void main() {
    float texel = float(texture(u_imageSampler, v_texCoords).r);
    float value = (texel + u_valueOffset) * u_valueScale;
    vec3 displayColor = clamp(value * u_color, 0.0, 1.0);
    fragColor = vec4(srgbToLinear(displayColor), u_opacity);

    if (u_hasColorMap) {
        float x = clamp(value, 0.0, 1.0) * 47.0;
        int i = min(int(x), 46);
        vec4 lo = u_colorMap[i];
        vec4 hi = u_colorMap[i + 1];
        vec4 entry = mix(
            vec4(srgbToLinear(lo.rgb), lo.a),
            vec4(srgbToLinear(hi.rgb), hi.a),
            x - float(i)
        );
        fragColor.rgb = entry.rgb;
        if (u_hasOpacityMap) fragColor.a *= entry.a;
    }

    fragColor.rgb *= u_emission;
    if (u_premultiplyAlpha) fragColor.rgb *= fragColor.a;
}
