#version 450

#include "common/raindio_uniforms.glsl"
#include "lib/common.glsl"

layout(set = 0, binding = 1) uniform sampler2D Sampler0;
layout(set = 0, binding = 2) uniform sampler2D Sampler2;
layout(set = 0, binding = 3) uniform sampler2D shadowtex0;

layout(location = 0) in vec2 vTexCoord;
layout(location = 1) in vec4 vColor;
layout(location = 2) in vec2 vLightmap;
layout(location = 3) in vec3 vWorldRel;
layout(location = 4) in vec3 vViewPos;
layout(location = 5) in vec3 vSkyColor;
layout(location = 6) in vec3 vSunlight;
layout(location = 7) in vec4 vParams;

layout(location = 0) out vec4 fragData0;
layout(location = 1) out vec4 fragData1;
layout(location = 2) out vec4 fragData2; // Pure unlit linear surface albedo for physical GI & multi-bounce AO

#define PLANT_SSS_INTENSITY 0.85
#define PLANT_SSS_POWER     3.0
#define PLANT_SSS_WRAP      0.52
#ifndef AUTO_BEVEL_NORMALS
#define AUTO_BEVEL_NORMALS 0
#endif

// Golden-angle Vogel disk sample generator (optimal low-discrepancy 2D disk distribution)
vec2 vogelDiskSample(int sampleIdx, int totalSamples, float phi) {
    float r = sqrt((float(sampleIdx) + 0.5) / float(totalSamples));
    float theta = float(sampleIdx) * 2.399963229728653 + phi;
    return vec2(cos(theta), sin(theta)) * r;
}

float chunkD_GGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

float chunkG_Smith(float NdotV, float NdotL, float rough) {
    float k = (rough + 1.0);
    k = (k * k) * 0.125;
    float gv = NdotV / (NdotV * (1.0 - k) + k);
    float gl = NdotL / (NdotL * (1.0 - k) + k);
    return gv * gl;
}

vec3 chunkF_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// ============================================================================
// Modern Contact-Hardening PCSS with Exact Receiver-Plane Depth Bias (RPDB)
// 1. Undistorted linear-NDC Vogel disk stepping + exact 2D uphill surface slope bias
//    -> eliminates 100% of grazing-angle staircase shadow-acne stripes on all faces!
// 2. Tight normal offset (~0.6 texel) + 3D Voxel RT corner sealing -> zero leaks!
// 3. Contact-hardening Vogel PCF + smooth frustum border fade
// ============================================================================
vec2 distortShadowNDC(vec2 ndcXY) {
    float l = length(ndcXY);
    vec2 d = (l > 0.00001) ? (ndcXY / (l * 0.8 + 0.2)) : (ndcXY / 0.2);
    return d * 0.5 + 0.5;
}

float sampleShadowPCSS(vec3 worldRel, vec3 geomN, vec3 worldLightDir, float NdotL, bool isPlant, float skyLight, out float outThickness) {
    vec4 baseClip = shadowProjection * shadowModelView * vec4(worldRel, 1.0);
    vec3 baseNDC = baseClip.xyz / max(abs(baseClip.w), 1e-5);
    float baseL = length(baseNDC.xy);
    float distortFactor = (baseL > 0.00001) ? (baseL * 0.8 + 0.2) : 0.2;

    // Exact local shadow texel size in undistorted NDC [-1, 1] and world meters
    float oneTexelUV = 1.0 / max(SHADOW_MAP_RES, 512.0);
    float texelNDC = 2.0 * oneTexelUV * max(distortFactor, distortFactor * distortFactor * 5.0);
    float worldTexel = 120.0 * texelNDC;

    float slopeSin = sqrt(max(0.0, 1.0 - NdotL * NdotL));
    float normalBias = isPlant
        ? max(0.020, worldTexel * 0.45)
        : clamp(worldTexel * (0.55 + 0.45 * slopeSin), 0.020, 0.16);
    vec3 biasedPos = isPlant
        ? (worldRel + worldLightDir * normalBias)
        : (worldRel + geomN * normalBias);

    vec4 shadowClip = shadowProjection * shadowModelView * vec4(biasedPos, 1.0);
    vec3 centerNDC = shadowClip.xyz / max(abs(shadowClip.w), 1e-5);
    vec2 centerUV = distortShadowNDC(centerNDC.xy);

    float outdoorFallback = smoothstep(0.45, 0.85, skyLight);
    outThickness = mix(10.0, 0.6, outdoorFallback);
    if (centerUV.x < 0.002 || centerUV.x > 0.998 ||
        centerUV.y < 0.002 || centerUV.y > 0.998 ||
        centerNDC.z < 0.0005 || centerNDC.z > 0.9995) {
        return outdoorFallback;
    }

    // Exact Receiver-Plane Depth Bias (RPDB) in undistorted ortho NDC:
    // Tracks the receiver block face's exact 2D depth slope across every blocker & PCF tap!
    vec2 dz_dNDC = vec2(0.0);
    if (!isPlant) {
        vec3 nLS = mat3(shadowModelView) * geomN;
        float safeNz = max(nLS.z, 0.12);
        dz_dNDC = clamp(vec2(nLS.x, -nLS.y) / (2.5 * safeNz), vec2(-3.5), vec2(3.5));
    }
    float slopeMag = length(dz_dNDC);
    float quantBias = 0.00010 + texelNDC * (0.35 + 1.15 * slopeMag);
    float centerReceiverZ = centerNDC.z - quantBias;

#if defined(TAA_ENABLED) && TAA_ENABLED == 1
    float phi = fract(interleavedGradientNoise(gl_FragCoord.xy) + fract(float(frameCounter & 1023) * 0.61803398875)) * 6.2831853;
#else
    float phi = interleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
#endif

#ifndef PCSS_BLOCKER_TAPS
#define PCSS_BLOCKER_TAPS 4
#endif
#ifndef PCSS_PCF_TAPS
#define PCSS_PCF_TAPS 8
#endif
    const int BLOCKER_TAPS = PCSS_BLOCKER_TAPS;
    const int PCF_TAPS = PCSS_PCF_TAPS;
    float searchRadiusNDC = 2.4 * texelNDC;
    float blockerDistSum = 0.0;
    int blockerCount = 0;

    float centerMapZ = textureLod(shadowtex0, clamp(centerUV, vec2(0.001), vec2(0.999)), 0.0).r;
    if (centerMapZ < centerReceiverZ) {
        blockerDistSum += (centerReceiverZ - centerMapZ);
        blockerCount++;
    }
    for (int i = 0; i < BLOCKER_TAPS; i++) {
        vec2 deltaNDC = vogelDiskSample(i, BLOCKER_TAPS, phi) * searchRadiusNDC;
        vec2 tapUV = clamp(distortShadowNDC(centerNDC.xy + deltaNDC), vec2(0.001), vec2(0.999));
        float tapReceiverZ = centerReceiverZ + dot(dz_dNDC, deltaNDC);
        float mapZ = textureLod(shadowtex0, tapUV, 0.0).r;
        if (mapZ < tapReceiverZ) {
            blockerDistSum += (tapReceiverZ - mapZ);
            blockerCount++;
        }
    }

    if (blockerCount == 0) {
        outThickness = 0.0;
        return 1.0;
    }

    float blockerDistMeters = (blockerDistSum / float(blockerCount)) * 300.0;
    outThickness = blockerDistMeters;
    float penumbraTexels = clamp(0.85 + blockerDistMeters * 0.36, 0.85, 3.2);
    float filterRadiusNDC = penumbraTexels * texelNDC;

    float vis = 0.0;
    for (int i = 0; i < PCF_TAPS; i++) {
        vec2 deltaNDC = vogelDiskSample(i, PCF_TAPS, phi + 1.17) * filterRadiusNDC;
        vec2 tapUV = clamp(distortShadowNDC(centerNDC.xy + deltaNDC), vec2(0.001), vec2(0.999));
        float tapReceiverZ = centerReceiverZ + dot(dz_dNDC, deltaNDC);
        float mapZ = textureLod(shadowtex0, tapUV, 0.0).r;
        vis += (tapReceiverZ <= mapZ) ? 1.0 : 0.0;
    }
    float shadow = vis * (1.0 / float(PCF_TAPS));

    vec2 edgeDist = abs(centerUV - 0.5) * 2.0;
    float borderFade = 1.0 - smoothstep(0.86, 0.98, max(edgeDist.x, edgeDist.y));
    return mix(outdoorFallback, shadow, borderFade);
}

// ============================================================================
// Scale-Invariant Sub-Texel Beveled Procedural Normal Mapping
// Adds subtle 3D pixel relief up close on stone/wood/bricks without HiDPI underflow.
// ============================================================================
vec3 applyBevelMicroNormal(vec3 geomN, vec3 worldRel, vec2 uv, vec2 texSize, vec2 tileMin, vec2 tileMax, bool isPlant) {
#if AUTO_BEVEL_NORMALS == 1
    if (isPlant) return geomN;
    float dist = length(worldRel);
    float nearFade = 1.0 - smoothstep(10.0, 24.0, dist);
    if (nearFade < 0.02) return geomN;

    vec3 dp1 = dFdx(worldRel);
    vec3 dp2 = dFdy(worldRel);
    vec2 dpx1 = dFdx(uv) * texSize;
    vec2 dpx2 = dFdy(uv) * texSize;

    float det = dpx1.x * dpx2.y - dpx1.y * dpx2.x;
    if (abs(det) < 1e-8) return geomN;

    vec3 T = (dp1 * dpx2.y - dp2 * dpx1.y) / det;
    vec3 B = (-dp1 * dpx2.x + dp2 * dpx1.x) / det;
    float tLen = length(T);
    float bLen = length(B);
    if (tLen < 1e-6 || bLen < 1e-6) return geomN;

    vec3 tOrtho = (T / tLen) - geomN * dot(T / tLen, geomN);
    vec3 bOrtho = (B / bLen) - geomN * dot(B / bLen, geomN);
    if (dot(tOrtho, tOrtho) < 1e-6 || dot(bOrtho, bOrtho) < 1e-6) return geomN;
    T = normalize(tOrtho);
    B = normalize(bOrtho);

    vec2 texel = 1.0 / texSize;
    float hC = luminance(textureLod(Sampler0, clamp(uv, tileMin, tileMax), 0.0).rgb);
    float hL = luminance(textureLod(Sampler0, clamp(uv - vec2(texel.x, 0.0), tileMin, tileMax), 0.0).rgb);
    float hR = luminance(textureLod(Sampler0, clamp(uv + vec2(texel.x, 0.0), tileMin, tileMax), 0.0).rgb);
    float hD = luminance(textureLod(Sampler0, clamp(uv - vec2(0.0, texel.y), tileMin, tileMax), 0.0).rgb);
    float hU = luminance(textureLod(Sampler0, clamp(uv + vec2(0.0, texel.y), tileMin, tileMax), 0.0).rgb);

    vec2 f = fract(uv * texSize);
    const float bevelW = 0.26;
    float edgeL = 1.0 - smoothstep(0.0, bevelW, f.x);
    float edgeR = smoothstep(1.0 - bevelW, 1.0, f.x);
    float edgeD = 1.0 - smoothstep(0.0, bevelW, f.y);
    float edgeU = smoothstep(1.0 - bevelW, 1.0, f.y);

    vec2 bevelGrad = vec2(
        (hL - hC) * edgeL + (hC - hR) * edgeR,
        (hD - hC) * edgeD + (hC - hU) * edgeU
    );
    vec2 macroGrad = vec2(hL - hR, hD - hU) * 0.20;
    vec2 grad = (bevelGrad * 1.85 + macroGrad) * nearFade;

    return normalize(geomN + (T * grad.x + B * grad.y));
#else
    return geomN;
#endif
}

void main() {
    vec4 tex = texture(Sampler0, vTexCoord);
    if (tex.a < 0.1) {
        discard;
    }

    vec4 albedo = tex * vColor;

    // Exact per-face world normal from camera-relative world position derivatives.
    // Normalize tangent derivatives before cross() so close-up faces on HiDPI displays never underflow.
    vec3 dpdx = dFdx(vWorldRel);
    vec3 dpdy = dFdy(vWorldRel);
    float dxLen = length(dpdx);
    float dyLen = length(dpdy);
    vec3 geomN = (dxLen > 1e-12 && dyLen > 1e-12)
        ? cross(dpdx / dxLen, dpdy / dyLen)
        : vec3(0.0, 1.0, 0.0);
    float nLen = length(geomN);
    geomN = (nLen > 1e-6) ? (geomN / nLen) : vec3(0.0, 1.0, 0.0);
    if (dot(geomN, -vWorldRel) < 0.0) {
        geomN = -geomN;
    }

    // Atlas tile bounds for foliage cutout detection & sub-texel beveled normal map
    vec2 texSize = vec2(max(textureSize(Sampler0, 0), ivec2(16)));
    vec2 texel = 1.0 / texSize;
    vec2 tileSize = vec2(16.0) / texSize;
    vec2 tileMin = floor(vTexCoord / tileSize) * tileSize + texel * 0.5;
    vec2 tileMax = tileMin + tileSize - texel;

    float chroma = max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b));
    // Include side faces AND bottom faces of leaf canopies (geomN.y < 0.95) while excluding solid grass-block tops (geomN.y == +1)
    bool hasFastLeafTint = (geomN.y < 0.95 && vColor.g > vColor.r * 1.08 && vColor.g > vColor.b * 1.08);
    // Gate the 4 neighbor alpha taps so stone/dirt/wood/snow/sand/leaves skip 4 textureLod fetches/pixel!
    bool needCutoutCheck = (chroma > 0.08 && !hasFastLeafTint)
        || (abs(geomN.y) < 0.5 && vColor.r == vColor.g && vColor.g == vColor.b && vColor.r > 0.95);
    bool hasCutout = false;
    if (needCutoutCheck) {
        float aMin = tex.a;
        aMin = min(aMin, textureLod(Sampler0, clamp(vTexCoord + vec2( 2.0 * texel.x,  2.0 * texel.y), tileMin, tileMax), 0.0).a);
        aMin = min(aMin, textureLod(Sampler0, clamp(vTexCoord + vec2(-2.0 * texel.x,  2.0 * texel.y), tileMin, tileMax), 0.0).a);
        aMin = min(aMin, textureLod(Sampler0, clamp(vTexCoord + vec2( 2.0 * texel.x, -2.0 * texel.y), tileMin, tileMax), 0.0).a);
        aMin = min(aMin, textureLod(Sampler0, clamp(vTexCoord + vec2(-2.0 * texel.x, -2.0 * texel.y), tileMin, tileMax), 0.0).a);
        hasCutout = (aMin < 0.5);
    }
    bool isPlant = (hasCutout && chroma > 0.08) || hasFastLeafTint;

    // Strip vanilla Minecraft directional face shading (0.5 / 0.6 / 0.8 / 1.0) and blocky vertex AO
    // (equivalent to Iris `oldLighting = false`) while preserving biome tint on grass/leaves/vines.
    vec3 absN = abs(geomN);
    float maxAxis = max(absN.x, max(absN.y, absN.z));
    float vanillaFaceShade = 1.0;
    if (maxAxis > 0.92 && !(hasCutout && absN.y < 0.5 && vColor.r == vColor.g && vColor.g == vColor.b && vColor.r > 0.95)) {
        if (geomN.y < -0.5)      vanillaFaceShade = 0.5;
        else if (absN.x > 0.5)   vanillaFaceShade = 0.6;
        else if (absN.z > 0.5)   vanillaFaceShade = 0.8;
        else                     vanillaFaceShade = 1.0;
    }
    vec3 unshadedVColor = clamp(vColor.rgb / vanillaFaceShade, vec3(0.0), vec3(1.0));
    // Strip 100% of vanilla blocky corner AO on neutral blocks (all lighting & AO come from our shaders)
    float vcMax = max(unshadedVColor.r, max(unshadedVColor.g, unshadedVColor.b));
    float vcMin = min(unshadedVColor.r, min(unshadedVColor.g, unshadedVColor.b));
    if (vcMax - vcMin < 0.03) {
        unshadedVColor = vec3(1.0);
    }
    albedo = vec4(tex.rgb * unshadedVColor, tex.a * vColor.a);

    // Micro-beveled shading normal (keep geometric geomN for shadow bias & G-Buffer stability)
    vec3 worldN = applyBevelMicroNormal(geomN, vWorldRel, vTexCoord, texSize, tileMin, tileMax, isPlant);
    vec3 gbufN = normalize(mix(geomN, worldN, 0.70));

    // Physical rain wetness: porous surfaces darken and turn glossy when exposed to sky
    float wetness = 0.0;
    if (rainStrength > 0.005) {
        float skyExposure = smoothstep(0.50, 0.90, vLightmap.y);
        float upFactor = clamp(geomN.y * 0.65 + 0.35, 0.0, 1.0);
        wetness = saturate(rainStrength) * skyExposure * upFactor;
        albedo.rgb *= mix(1.0, 0.72, wetness);
    }

    vec3 linearAlbedo = pow(max(albedo.rgb, vec3(0.0)), vec3(2.1));

    vec3 worldSunDir = normalize((gbufferModelViewInverse * vec4(sunPosition, 0.0)).xyz);
    vec3 worldLightDir = (worldSunDir.y >= 0.0) ? worldSunDir : -worldSunDir;
    vec3 worldViewDir = normalize(-vWorldRel);

    float dayFactor = vParams.x;
    float sunIntensity = vParams.y;
    float emissive = vParams.z;
    float rainClear = 1.0 - saturate(rainStrength);
    float geomNdotL = max(dot(geomN, worldLightDir), 0.0);
    float NdotL_raw = dot(worldN, worldLightDir);
    float NdotL = max(NdotL_raw, 0.0);

    // Gate sun/moon light only in deep sealed caves (vLightmap.y == 0); let sunlight stream 10+ blocks deep through windows!
    float skyShadowGate = smoothstep(0.0, 0.08, vLightmap.y);
    float shadow = 0.0;
    float shadowThickness = 12.0;
    if ((geomNdotL > 0.001 || isPlant) && skyShadowGate > 0.001) {
        shadow = sampleShadowPCSS(vWorldRel, geomN, worldLightDir, geomNdotL, isPlant, vLightmap.y, shadowThickness) * skyShadowGate;
    }

    // Keep nights authentically dark & moody while preserving subtle moonlit silhouettes
    float nightSkyLift = mix(1.10, 1.0, smoothstep(-0.10, 0.18, worldSunDir.y));
    vec3 sunLightCol = vSunlight * (sunIntensity * (3.1 * rainClear + 0.30) * nightSkyLift);

    // Physical Beer-Lambert Optical-Thickness + Dual-Lobe Henyey-Greenstein Foliage Subsurface Scattering
    vec3 plantSSS = vec3(0.0);
    if (isPlant && vLightmap.y > 0.14) {
        float cosBack = dot(-worldViewDir, worldLightDir);
        float hgSharp = (1.0 - 0.72 * 0.72) / (12.5663706 * pow(max(1.0 + 0.72 * 0.72 - 1.44 * cosBack, 0.02), 1.5));
        float hgBroad = (1.0 - 0.28 * 0.28) / (12.5663706 * pow(max(1.0 + 0.28 * 0.28 - 0.56 * cosBack, 0.02), 1.5));
        float forwardSSS = clamp(hgSharp * 0.60 + hgBroad * 1.25, 0.0, 2.5);
        float wrapNdotL = clamp((-NdotL_raw + PLANT_SSS_WRAP) / (1.0 + PLANT_SSS_WRAP), 0.0, 1.0);
        vec3 sssColor = pow(max(linearAlbedo, vec3(0.0)), vec3(0.95)) * vec3(1.14, 1.26, 0.68);
        float beerTrans = exp(-shadowThickness * 0.75);
        float sssTrans = max(shadow * 0.60, beerTrans * smoothstep(0.18, 0.68, vLightmap.y));
        plantSSS = sssColor * (forwardSSS + wrapNdotL * 0.55) * 0.62 * sunLightCol * sssTrans * pow(vLightmap.y, 1.2);
    }

    // Directional sky ambient strictly gated by outdoor sky exposure (zero indoor/cave ambient leak)
    float skyMask = pow(smoothstep(0.08, 1.0, vLightmap.y), 2.0);
    float upMask = saturate(worldN.y);
    float downMask = saturate(-worldN.y);
    float sunBounceAlign = saturate(dot(worldN, -worldLightDir) * 0.5 + 0.5);
    vec3 skyZenithFill = vSkyColor * vec3(0.24, 0.27, 0.32);
    vec3 horizonFill = mix(vSkyColor * 0.18, vSkyColor * 0.16 + vSunlight * (0.055 * dayFactor * rainClear), sunBounceAlign);
    vec3 groundBounceFill = vSkyColor * 0.10 + vSunlight * vec3(1.05, 0.88, 0.65) * (0.065 * dayFactor * rainClear);
    vec3 directionalAmb = mix(horizonFill, skyZenithFill, upMask);
    directionalAmb = mix(directionalAmb, groundBounceFill, downMask);
    vec3 skyAmb = directionalAmb * (skyMask * nightSkyLift);
    // Keep near-field cave/block ambient at zero (all near-field lighting comes from smooth FP16 ReSTIR DI + LPV GI,
    // with zero 8-bit G-Buffer packing/cancellation!), crossfading smoothly beyond the 60m LPV radius.
    vec3 caveAmb = vec3(0.0);
    float blRaw = clamp(vLightmap.x, 0.0, 1.0);
    float blCurve = pow(blRaw, 3.4) * 0.95 + pow(blRaw, 1.8) * 0.12;
    vec3 coolBlockCol = mix(vec3(0.84, 0.90, 1.00), vec3(0.92, 0.97, 1.06), blRaw);
    float farXZ = smoothstep(52.0, 62.0, length(vWorldRel.xz));
    float farY  = smoothstep(25.0, 31.0, abs(vWorldRel.y));
    float farHandoff = max(farXZ, farY);
    vec3 blockLight = coolBlockCol * (blCurve * farHandoff);

    // Defer direct sunlight to composite3 (encoded in negative fragData0.a = -(shadow + 1.0))
    // so zero G-Buffer addition/subtraction or 8-bit quantization ever touches opaque terrain!
    vec3 color = linearAlbedo * (skyAmb + caveAmb + blockLight) + plantSSS;

    // Strict true-emitter isolation + texture-preserving HDR emission:
    //   1) True emissive blocks have uniform vertex lightmap (fwidth == 0) at exact quantized level 15 or 14.
    //   2) Tile-chromaticity gate rejects achromatic stone/diorite/snow/quartz faces directly behind sloping flowing lava
    //      (which inherit UV2.x = 240 from the adjacent lava cell), while preserving Sea Lanterns (teal prismarine border),
    //      Glowstone, Lava, Shroomlight, Froglights, Torches, and unshaded End Rods.
    float lmGrad = fwidth(vLightmap.x);
    bool isExactLevel15 = (vLightmap.x > 0.996) && (lmGrad < 0.00025);
    bool isExactLevel14 = (abs(vLightmap.x - 0.9333333) < 0.004) && (lmGrad < 0.00025);
    if (emissive > 0.001 && (isExactLevel15 || isExactLevel14)) {
        float texLum = luminance(tex.rgb);
        float peakTex = max(tex.r, max(tex.g, tex.b));
        float minTex = min(tex.r, min(tex.g, tex.b));
        float texSat = peakTex - minTex;

        vec3 tileBorderA = textureLod(Sampler0, tileMin + texel * 1.5, 0.0).rgb;
        vec3 tileBorderB = textureLod(Sampler0, tileMin + texel * 5.5, 0.0).rgb;
        float satA = max(tileBorderA.r, max(tileBorderA.g, tileBorderA.b)) - min(tileBorderA.r, min(tileBorderA.g, tileBorderA.b));
        float satB = max(tileBorderB.r, max(tileBorderB.g, tileBorderB.b)) - min(tileBorderB.r, min(tileBorderB.g, tileBorderB.b));
        float maxTileSat = max(texSat, max(satA, satB));
        bool isUnshadedRod = (absN.y < 0.5 && vColor.r > 0.97 && vColor.g > 0.97 && vColor.b > 0.97 && peakTex > 0.86);
        float emitterTileGate = isUnshadedRod ? 1.0 : smoothstep(0.055, 0.13, maxTileSat);

        float fullEmitter = isExactLevel15 ? 1.0 : 0.0;
        float coreMask = smoothstep(0.62, 0.90, peakTex) * smoothstep(0.45, 0.82, texLum);
        float flameChromaGate = isUnshadedRod ? 1.0 : smoothstep(0.16, 0.34, texSat);
        float pixelEmissiveMask = emitterTileGate * coreMask * mix(flameChromaGate, 1.0, fullEmitter);
        // Contrast-preserving curve keeps Sea Lantern / Glowstone / Lava pixel-art details crisp instead of flat white
        vec3 detailEmissive = pow(max(linearAlbedo, vec3(0.0)), vec3(1.42));
        float emGain = isExactLevel15 ? 1.35 : 2.85;
        color += detailEmissive * (emissive * pixelEmissiveMask * emGain);
    }

    fragData0 = vec4(max(color, vec3(0.0)), -(clamp(shadow, 0.0, 1.0) + 1.0));
    fragData1 = vec4(octEncode(gbufN), 0.0, vLightmap.y);
    fragData2 = vec4(clamp(linearAlbedo, vec3(0.0), vec3(1.0)), 1.0);
}
