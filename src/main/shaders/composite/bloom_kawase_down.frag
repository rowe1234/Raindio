#version 450
#include "common/raindio_uniforms.glsl"

// ============================================================================
// Dual-Kawase Bloom — 5-Tap Bilinear Downsample Pass
//   - Center tap (0.50) + 4 half-texel diagonal taps (4 x 0.125)
//   - Zero ringing, energy-conserving, ultra-low TBDR memory bandwidth
// ============================================================================

layout(location = 0) in vec2 texCoord;

layout(set = 0, binding = 1) uniform sampler2D uSrcMip;

layout(location = 0) out vec4 fragColor;

void main() {
    vec2 uv = texCoord;
    vec2 halfPixel = 0.5 / vec2(max(textureSize(uSrcMip, 0), ivec2(1)));

    vec3 sum = max(texture(uSrcMip, uv).rgb, vec3(0.0)) * 4.0;
    sum += max(texture(uSrcMip, clamp(uv + vec2(-halfPixel.x, -halfPixel.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    sum += max(texture(uSrcMip, clamp(uv + vec2( halfPixel.x, -halfPixel.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    sum += max(texture(uSrcMip, clamp(uv + vec2(-halfPixel.x,  halfPixel.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    sum += max(texture(uSrcMip, clamp(uv + vec2( halfPixel.x,  halfPixel.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));

    vec3 outCol = sum * (1.0 / 8.0);
    if (any(isnan(outCol)) || any(isinf(outCol))) outCol = vec3(0.0);
    fragColor = vec4(clamp(outCol, vec3(0.0), vec3(32.0)), 1.0);
}
