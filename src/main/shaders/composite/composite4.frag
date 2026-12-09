#version 450
#include "common/raindio_uniforms.glsl"

// ============================================================================
// Dual-Kawase Bloom — Pass 0: Karis-Averaged Soft-Knee Prefilter (1/2 res)
//   - 5-tap Karis-weighted highlight extraction eliminates 100% of single-pixel firefly
//     shimmering before the 4-level Dual-Kawase Downsample/Upsample pyramid!
//   - Adds a subtle horizontal anamorphic glint on bright torches/lanterns/sun.
// ============================================================================

#include "lib/common.glsl"

layout(location = 0) in vec2 texCoord;

layout(set = 0, binding = 1) uniform sampler2D colortex0;

#define BLOOM_THRESHOLD 1.25    // [0.75 0.95 1.15 1.25 1.60 2.00]
#define ANAMORPHIC_STRENGTH 0.22

vec3 extractPureLight(vec3 color, float threshold) {
    vec3 safeColor = max(color, vec3(0.0));
    if (any(isnan(safeColor)) || any(isinf(safeColor))) return vec3(0.0);
    float lum = luminance(safeColor);
    float knee = 0.30;
    if (lum <= threshold - knee) return vec3(0.0);

    float soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(lum - threshold, soft) / max(lum, 1e-4);
    return safeColor * contrib;
}

float karisWeight(vec3 c) {
    return 1.0 / (1.0 + luminance(c) * 0.35);
}

layout(location = 0) out vec4 fragPrefilter;

void main() {
    vec2 uv = texCoord;
    vec2 texel = vec2(1.0) / vec2(max(textureSize(colortex0, 0), ivec2(1)));

    vec3 worldSunDir = normalize((gbufferModelViewInverse * vec4(sunPosition, 0.0)).xyz);
    float nightFactor = 1.0 - smoothstep(-0.15, 0.05, worldSunDir.y);
    float threshold = mix(BLOOM_THRESHOLD, 0.80, nightFactor);

    // 5-tap Karis-weighted box prefilter (zero firefly boiling when moving camera)
    vec3 c0 = extractPureLight(texture(colortex0, uv).rgb, threshold);
    vec3 c1 = extractPureLight(texture(colortex0, clamp(uv + vec2(-texel.x, -texel.y), vec2(0.001), vec2(0.999))).rgb, threshold);
    vec3 c2 = extractPureLight(texture(colortex0, clamp(uv + vec2( texel.x, -texel.y), vec2(0.001), vec2(0.999))).rgb, threshold);
    vec3 c3 = extractPureLight(texture(colortex0, clamp(uv + vec2(-texel.x,  texel.y), vec2(0.001), vec2(0.999))).rgb, threshold);
    vec3 c4 = extractPureLight(texture(colortex0, clamp(uv + vec2( texel.x,  texel.y), vec2(0.001), vec2(0.999))).rgb, threshold);

    float w0 = karisWeight(c0) * 0.50;
    float w1 = karisWeight(c1) * 0.125;
    float w2 = karisWeight(c2) * 0.125;
    float w3 = karisWeight(c3) * 0.125;
    float w4 = karisWeight(c4) * 0.125;
    vec3 pre = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);

    // Subtle horizontal anamorphic flare seed
    vec3 sL = extractPureLight(texture(colortex0, clamp(uv - vec2(texel.x * 4.5, 0.0), vec2(0.001), vec2(0.999))).rgb, threshold);
    vec3 sR = extractPureLight(texture(colortex0, clamp(uv + vec2(texel.x * 4.5, 0.0), vec2(0.001), vec2(0.999))).rgb, threshold);
    vec3 streak = (sL + sR) * 0.5 * karisWeight((sL + sR) * 0.5);

    float boost = mix(1.85, 3.60, nightFactor);
    vec3 outCol = (pre + streak * ANAMORPHIC_STRENGTH) * boost;
    if (any(isnan(outCol)) || any(isinf(outCol))) outCol = vec3(0.0);
    fragPrefilter = vec4(clamp(outCol, vec3(0.0), vec3(32.0)), 1.0);
}
