#version 450
#include "common/raindio_uniforms.glsl"

layout(location = 0) in vec2 texCoord;

layout(set = 0, binding = 1) uniform sampler2D depthtex0;
layout(set = 0, binding = 2) uniform sampler2D colortex1;
layout(set = 0, binding = 3) uniform sampler2D colortex6;
layout(set = 0, binding = 4) uniform sampler2D noisetex;
layout(set = 0, binding = 5) uniform sampler2D shadowtex0;
layout(set = 0, binding = 6) uniform sampler2D volumetricHistory;

#include "lib/common.glsl"
#include "lib/projection.glsl"
#include "lib/atmosphere.glsl"
#include "lib/clouds.glsl"
#include "lib/sky.glsl"
#include "lib/water.glsl"
#include "lib/volumetric.glsl"

layout(location = 0) out vec4 fragData0;

void main() {
    ivec2 volPx = ivec2(gl_FragCoord.xy);
    ivec2 gbufSize = max(textureSize(depthtex0, 0), ivec2(1));
    ivec2 volSize = max(gbufSize / 2, ivec2(2));
    // Match exact integer G-Buffer texel corresponding to this half-res pixel
    ivec2 gbufPx = clamp((volPx * gbufSize) / volSize, ivec2(0), gbufSize - ivec2(1));
    vec2 uv = (vec2(gbufPx) + 0.5) / vec2(gbufSize);

    bool underwater = (isEyeInWater == 1);
    if (underwater) {
        fragData0 = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float rawDepth = texelFetch(depthtex0, gbufPx, 0).r;
    // Instant early-out for all non-sky pixels (3D sunbeams are handled by Froxel compute)
    if (!isSkyDepth(rawDepth)) {
        fragData0 = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 realSunDir = normalize((gbufferModelViewInverse * vec4(sunPosition, 0.0)).xyz);
    float sunHeight = realSunDir.y;
    vec3 sunColor = mix(vec3(1.00, 0.44, 0.20), vec3(1.00, 0.98, 0.92), saturate(sunHeight * 2.5));
    float twilightBlend = smoothstep(-0.12, 0.06, sunHeight);
    vec3 camDelta = cameraPosition - previousCameraPosition;
    bool validHistory = (frameCounter > 2 && length(camDelta) < 10.0);

    {
        vec4 ndc = vec4(uv * 2.0 - 1.0, 0.5, 1.0);
        vec4 vp4 = gbufferProjectionInverse * ndc;
        vec3 viewDir = normalize(vp4.xyz / vp4.w);
        vec3 worldDir = normalize((gbufferModelViewInverse * vec4(viewDir, 0.0)).xyz);

        // Pure half-res volumetric sky + 3D clouds (all 3D volumetric sunbeams are now ray-traced in Froxel!)
        vec3 skyHDR = ComputeFullSkyHDR(colortex6, worldDir, realSunDir, sunColor, sunHeight, twilightBlend, rainStrength, frameTimeCounter, true);
        if (any(isnan(skyHDR)) || any(isinf(skyHDR))) skyHDR = vec3(0.0);

        // Motion-vector rotational temporal denoising for half-res sky & 3D volumetric clouds
        if (validHistory) {
            vec3 prevViewDir = mat3(gbufferPreviousModelView) * worldDir;
            if (prevViewDir.z < -0.01) {
                vec4 prevClip = gbufferPreviousProjection * vec4(prevViewDir * 100.0, 1.0);
                if (prevClip.w > 1e-4) {
                    vec2 prevUV = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
                    if (prevUV.x > 0.005 && prevUV.x < 0.995 && prevUV.y > 0.005 && prevUV.y < 0.995) {
                        vec4 prevHist = texture(volumetricHistory, prevUV);
                        // Alpha < -0.5 confirms previous pixel was also sky (zero terrain bleed into sky!)
                        if (prevHist.a < -0.5 && !any(isnan(prevHist.rgb)) && !any(isinf(prevHist.rgb))) {
                            vec3 clampedPrev = clamp(prevHist.rgb, skyHDR * 0.45 - vec3(0.04), skyHDR * 1.85 + vec3(0.08));
                            skyHDR = mix(clampedPrev, skyHDR, 0.20);
                        }
                    }
                }
            }
        }
        fragData0 = vec4(clamp(skyHDR, vec3(0.0), vec3(64.0)), -1.0);
    }
}
