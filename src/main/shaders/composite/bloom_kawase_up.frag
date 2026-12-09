#version 450
#include "common/raindio_uniforms.glsl"

// ============================================================================
// Dual-Kawase Bloom — 8-Tap Tent Upsample + Skip-Connection Pyramid Blend
//   - 4 cardinal taps (weight 1) + 4 diagonal taps (weight 2) -> smooth circular PSF
//   - Accumulates with matching downsample mip (uSkipMip) for multi-scale tight + wide glow
// ============================================================================

layout(location = 0) in vec2 texCoord;

layout(set = 0, binding = 1) uniform sampler2D uLowMip;
layout(set = 0, binding = 2) uniform sampler2D uSkipMip;

layout(location = 0) out vec4 fragColor;

void main() {
    vec2 uv = texCoord;
    vec2 hp = 0.5 / vec2(max(textureSize(uLowMip, 0), ivec2(1)));

    vec3 up = vec3(0.0);
    // 4 cardinal taps (weight 1.0 each)
    up += max(texture(uLowMip, clamp(uv + vec2(-hp.x * 2.0, 0.0), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    up += max(texture(uLowMip, clamp(uv + vec2( hp.x * 2.0, 0.0), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    up += max(texture(uLowMip, clamp(uv + vec2(0.0, -hp.y * 2.0), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));
    up += max(texture(uLowMip, clamp(uv + vec2(0.0,  hp.y * 2.0), vec2(0.001), vec2(0.999))).rgb, vec3(0.0));

    // 4 diagonal taps (weight 2.0 each)
    up += max(texture(uLowMip, clamp(uv + vec2(-hp.x, -hp.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0)) * 2.0;
    up += max(texture(uLowMip, clamp(uv + vec2( hp.x, -hp.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0)) * 2.0;
    up += max(texture(uLowMip, clamp(uv + vec2(-hp.x,  hp.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0)) * 2.0;
    up += max(texture(uLowMip, clamp(uv + vec2( hp.x,  hp.y), vec2(0.001), vec2(0.999))).rgb, vec3(0.0)) * 2.0;

    up *= (1.0 / 12.0);
    vec3 skip = max(texture(uSkipMip, uv).rgb, vec3(0.0));

    // Progressive pyramid blend: preserves crisp highlight core while building silky-wide atmospheric aura
    vec3 outCol = skip * 0.42 + up * 0.68;
    if (any(isnan(outCol)) || any(isinf(outCol))) outCol = vec3(0.0);
    fragColor = vec4(clamp(outCol, vec3(0.0), vec3(32.0)), 1.0);
}
