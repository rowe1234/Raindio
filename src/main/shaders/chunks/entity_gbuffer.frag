#version 450

#include "common/raindio_uniforms.glsl"
#include "lib/common.glsl"

layout(set = 0, binding = 1) uniform sampler2D Sampler0;
layout(set = 0, binding = 2) uniform sampler2D shadowtex0;

layout(location = 0) in vec2 vTexCoord;
layout(location = 1) in vec4 vColor;
layout(location = 2) in vec2 vLightmap;
layout(location = 3) in vec3 vWorldRel;
layout(location = 4) in vec3 vWorldNormal;
layout(location = 5) in vec3 vSkyColor;
layout(location = 6) in vec3 vSunlight;
layout(location = 7) in vec4 vParams;

layout(location = 0) out vec4 fragData0;
layout(location = 1) out vec4 fragData1;
layout(location = 2) out vec4 fragData2;

vec2 vogelDiskSample(int sampleIdx, int totalSamples, float phi) {
    float r = sqrt((float(sampleIdx) + 0.5) / float(totalSamples));
    float theta = float(sampleIdx) * 2.399963229728653 + phi;
    return vec2(cos(theta), sin(theta)) * r;
}

float entityD_GGX(float NdotH, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

float entityG_Smith(float NdotV, float NdotL, float rough) {
    float k = (rough + 1.0);
    k = (k * k) * 0.125;
    float gv = NdotV / (NdotV * (1.0 - k) + k);
    float gl = NdotL / (NdotL * (1.0 - k) + k);
    return gv * gl;
}

vec3 entityF_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec2 distortEntityShadowNDC(vec2 ndcXY) {
    float l = length(ndcXY);
    vec2 d = (l > 0.00001) ? (ndcXY / (l * 0.8 + 0.2)) : (ndcXY / 0.2);
    return d * 0.5 + 0.5;
}

// Same Receiver-Plane Depth Bias PCSS as chunk_terrain.frag so entity shadows have zero acne stripes
float sampleShadowPCSS(vec3 worldRel, vec3 geomN, float NdotL, float skyLight) {
    vec4 baseClip = shadowProjection * shadowModelView * vec4(worldRel, 1.0);
    vec3 baseNDC = baseClip.xyz / max(abs(baseClip.w), 1e-5);
    float baseL = length(baseNDC.xy);
    float distortFactor = (baseL > 0.00001) ? (baseL * 0.8 + 0.2) : 0.2;

    float oneTexelUV = 1.0 / max(SHADOW_MAP_RES, 512.0);
    float texelNDC = 2.0 * oneTexelUV * max(distortFactor, distortFactor * distortFactor * 5.0);
    float worldTexel = 120.0 * texelNDC;

    float slopeSin = sqrt(max(0.0, 1.0 - NdotL * NdotL));
    vec3 biasedPos = worldRel + geomN * clamp(worldTexel * (0.55 + 0.45 * slopeSin), 0.018, 0.14);

    vec4 shadowClip = shadowProjection * shadowModelView * vec4(biasedPos, 1.0);
    vec3 centerNDC = shadowClip.xyz / max(abs(shadowClip.w), 1e-5);
    vec2 centerUV = distortEntityShadowNDC(centerNDC.xy);

    float outdoorFallback = smoothstep(0.45, 0.85, skyLight);
    if (centerUV.x < 0.002 || centerUV.x > 0.998 ||
        centerUV.y < 0.002 || centerUV.y > 0.998 ||
        centerNDC.z < 0.0005 || centerNDC.z > 0.9995) {
        return outdoorFallback;
    }

    vec3 nLS = mat3(shadowModelView) * geomN;
    float safeNz = max(nLS.z, 0.14);
    vec2 dz_dNDC = clamp(vec2(nLS.x, -nLS.y) / (2.5 * safeNz), vec2(-3.2), vec2(3.2));
    float quantBias = 0.00010 + texelNDC * (0.35 + 1.15 * length(dz_dNDC));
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
        vec2 tapUV = clamp(distortEntityShadowNDC(centerNDC.xy + deltaNDC), vec2(0.001), vec2(0.999));
        float tapReceiverZ = centerReceiverZ + dot(dz_dNDC, deltaNDC);
        float mapZ = textureLod(shadowtex0, tapUV, 0.0).r;
        if (mapZ < tapReceiverZ) {
            blockerDistSum += (tapReceiverZ - mapZ);
            blockerCount++;
        }
    }

    if (blockerCount == 0) {
        return 1.0;
    }

    float blockerDistMeters = (blockerDistSum / float(blockerCount)) * 300.0;
    float penumbraTexels = clamp(0.85 + blockerDistMeters * 0.36, 0.85, 3.2);
    float filterRadiusNDC = penumbraTexels * texelNDC;

    float vis = 0.0;
    for (int i = 0; i < PCF_TAPS; i++) {
        vec2 deltaNDC = vogelDiskSample(i, PCF_TAPS, phi + 1.17) * filterRadiusNDC;
        vec2 tapUV = clamp(distortEntityShadowNDC(centerNDC.xy + deltaNDC), vec2(0.001), vec2(0.999));
        float tapReceiverZ = centerReceiverZ + dot(dz_dNDC, deltaNDC);
        float mapZ = textureLod(shadowtex0, tapUV, 0.0).r;
        vis += (tapReceiverZ <= mapZ) ? 1.0 : 0.0;
    }
    float shadow = vis * (1.0 / float(PCF_TAPS));

    vec2 edgeDist = abs(centerUV - 0.5) * 2.0;
    float borderFade = 1.0 - smoothstep(0.86, 0.98, max(edgeDist.x, edgeDist.y));
    return mix(outdoorFallback, shadow, borderFade);
}

void main() {
    vec4 tex = texture(Sampler0, vTexCoord);
    if (tex.a < 0.1) {
        discard;
    }

    // Normalize model world normal; fallback to geometric derivative normal if degenerate
    float nLen = length(vWorldNormal);
    vec3 worldN;
    if (nLen > 1e-4) {
        worldN = vWorldNormal / nLen;
    } else {
        vec3 dpdx = dFdx(vWorldRel);
        vec3 dpdy = dFdy(vWorldRel);
        vec3 cn = cross(dpdx, dpdy);
        float cLen = length(cn);
        worldN = (cLen > 1e-8) ? (cn / cLen) : vec3(0.0, 1.0, 0.0);
    }
    // Flip backfaces cleanly for double-sided entity geometry (clothing, wings, capes, foliage-like hats)
    if (!gl_FrontFacing) {
        worldN = -worldN;
    }

    vec4 albedo = tex * vColor;
    float wetness = 0.0;
    if (rainStrength > 0.005) {
        float skyExposure = smoothstep(0.50, 0.90, vLightmap.y);
        float upFactor = clamp(worldN.y * 0.65 + 0.35, 0.0, 1.0);
        wetness = saturate(rainStrength) * skyExposure * upFactor;
        albedo.rgb *= mix(1.0, 0.78, wetness);
    }

    vec3 linearAlbedo = pow(max(albedo.rgb, vec3(0.0)), vec3(2.1));

    vec3 worldSunDir = normalize((gbufferModelViewInverse * vec4(sunPosition, 0.0)).xyz);
    vec3 worldLightDir = (worldSunDir.y >= 0.0) ? worldSunDir : -worldSunDir;
    vec3 worldViewDir = normalize(-vWorldRel);

    float dayFactor = vParams.x;
    float sunIntensity = vParams.y;
    float emissive = vParams.z;
    float rainClear = 1.0 - saturate(rainStrength);
    float NdotL = max(dot(worldN, worldLightDir), 0.0);

    float skyShadowGate = smoothstep(0.20, 0.55, vLightmap.y);
    float shadow = 0.0;
    if (NdotL > 0.001 && skyShadowGate > 0.001) {
        shadow = sampleShadowPCSS(vWorldRel, worldN, NdotL, vLightmap.y) * skyShadowGate;
    }

    float nightSkyLift = mix(1.10, 1.0, smoothstep(-0.10, 0.18, worldSunDir.y));
    vec3 sunLightCol = vSunlight * (sunIntensity * (3.1 * rainClear + 0.30) * nightSkyLift);
    vec3 directLight = sunLightCol * (NdotL * shadow);

    // Same 3-Zone Directional Ambient as chunk_terrain.frag (strictly sky-gated, zero vanilla lighting)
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
    vec3 caveAmb = vec3(0.0);
    vec3 blockLight = vec3(0.0);

    // Clean physical dielectric + rain-wetness GGX PBR specular (coherent with terrain, zero bright-texel confetti)
    vec3 H = normalize(worldLightDir + worldViewDir);
    float NdotH = max(dot(worldN, H), 0.0);
    float NdotV = max(dot(worldN, worldViewDir), 0.001);
    float texLum = luminance(tex.rgb);
    float peakTex = max(tex.r, max(tex.g, tex.b));
    float rough = mix(0.72, 0.16, wetness);
    float D = entityD_GGX(NdotH, rough);
    float G = entityG_Smith(NdotV, max(NdotL, 0.001), rough);
    vec3 F0 = mix(vec3(0.04), vec3(0.06), wetness);
    vec3 F = entityF_Schlick(max(dot(H, worldViewDir), 0.0), F0);
    float horizonOcc = smoothstep(0.0, 0.12, NdotL);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * max(NdotL, 0.001), 0.001);
    float specWeight = mix(0.24, 0.92, wetness);
    spec = min(spec, vec3(1.8)) * vSunlight * (NdotL * shadow * horizonOcc * sunIntensity * mix(rainClear, 0.55, wetness) * specWeight);

    // Subtle warm organic / skin Subsurface Scattering
    float backRim = pow(clamp(dot(-worldViewDir, worldLightDir), 0.0, 1.0), 3.2) * pow(1.0 - NdotV, 1.4);
    float skinWrap = clamp((dot(worldN, worldLightDir) + 0.45) / 1.45, 0.0, 1.0) * (1.0 - NdotL * 0.78);
    vec3 skinSssTint = mix(vec3(1.12, 0.48, 0.32), vec3(1.04, 0.90, 0.82), smoothstep(0.68, 0.94, peakTex));
    float outdoorSssGate = smoothstep(0.28, 0.78, vLightmap.y);
    vec3 entitySSS = linearAlbedo * skinSssTint * sunLightCol * ((skinWrap * 0.22 + backRim * 0.44) * mix(0.35, 1.0, shadow) * outdoorSssGate);

    vec3 color = linearAlbedo * (directLight + skyAmb + caveAmb + blockLight) + spec + entitySSS;
    if (emissive > 0.001) {
        float pixelEmissiveMask = smoothstep(0.58, 0.86, peakTex) * smoothstep(0.42, 0.78, texLum);
        float emLum = luminance(linearAlbedo);
        vec3 vividEmissive = max(vec3(emLum) + (linearAlbedo - vec3(emLum)) * 1.25, vec3(0.0));
        color += vividEmissive * (emissive * pixelEmissiveMask * 3.4);
    }

    fragData0 = vec4(max(color, vec3(0.0)), 1.0);
    fragData1 = vec4(octEncode(worldN), 0.0, vLightmap.y);
    fragData2 = vec4(clamp(linearAlbedo, vec3(0.0), vec3(1.0)), 1.0);
}
