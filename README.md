[中文](./README_ZH.md)

# Raindio Shaders (`raindio-mod`)

![Build](https://github.com/rowe1234/Raindio/actions/workflows/build.yml/badge.svg)

A standalone Fabric shader mod for **Minecraft 26.3 (native Vulkan backend)** — no extra shader loader required. Built for Apple Silicon (M1–M5+ / MoltenVK) and desktop Vulkan GPUs.

## Screenshots

![Night campfire](docs/screenshots/01-campfire-night.webp)
![Sunset castle](docs/screenshots/02-castle-sunset.jpeg)
![Forest and clouds](docs/screenshots/03-forest-clouds.webp)
![River and meadow](docs/screenshots/04-river-meadow.webp)
![Cabin and garden](docs/screenshots/05-cabin-garden.webp)
![Colorful indoor lighting](docs/screenshots/06-indoor-lights.webp)

## Features

- **Metal 3.1 hardware ray tracing (M3 / M4 / M5+)**: Automatically detects `MTLGPUFamilyApple9`; per-chunk BLAS and scene TLAS are built fully asynchronously with zero blocking on the main thread. M1 / M2, Intel Mac, Windows, and Linux automatically fall back to the Vulkan voxel ray tracing pipeline.
- **Three-stage hybrid ray-traced reflections**: 72-step screen-space ray marching + 6-step binary refinement (320m+ full view distance). Off-screen rays go through the Metal hardware BVH on M3+, and fall back to a two-level cascaded voxel DDA on other platforms (LOD 0 `64³ @ 1m` / LOD 1 `128×64×128 @ 2m`). Hits sample the block texture atlas and biome tinting directly; misses reflect the sky and volumetric clouds.
- **ReSTIR DI + GI**: Spatiotemporal reuse for 512 dynamic point lights, with tile culling, voxel occlusion, stained-glass transmission, and handheld dynamic lights. One screen-space bounce and an off-screen voxel DDA bounce complete in the same frame.
- **SH-LPV global illumination**: Hanning-windowed `64³` toroidal-grid L1 spherical harmonics, propagating multi-bounce colored diffuse reflections, stained-glass filtering, and sun bounce off terrain (RSM) in real time — eliminating negative-lobe ringing and dark edges next to bright emissive blocks.
- **Froxel volumetric fog and lighting**: Frustum-voxel fog and lighting injection.
- **PCSS soft shadows**: Dynamic shadow resolutions of 1024 / 2048 / 4096, Vogel disk blocker search + PCF; sunlight passes through glass windows to cast true light and shadow.
- **Physical water**: Wavy microfacet normals, Snell refraction, Beer-Lambert spectral absorption, dispersion, underwater caustics, and crest subsurface scattering; backface culling on water and glass.
- **Atmosphere and lighting**: 128×64 physical atmospheric scattering LUT, 3D volumetric clouds, volumetric light beams in air and underwater, wet-ground puddle reflections on rainy days, independent first-person hand lighting, GTAO.
- **Upscaling, anti-aliasing, and tone mapping**: TAA / TAAU (Halton jitter + YCoCg variance clipping), EASU / RCAS, FXAA fallback, GPU luminance-histogram auto exposure, dual-layer Bloom (Kawase), AgX Filmic.
- **MetalFX**: `RaindioMetalFxManager` / `RaindioMetalFxBridge` — MetalFX features on Apple Silicon.
- **Motion vectors and SHARC**: `motion_vectors` and `sharc_resolve`, providing motion vectors and spatial-reuse resolve for TAA.
- **Translucent tint**: `chunk_translucent_tint`, more accurate tinting for translucent blocks such as glass.
- **Config and shortcuts**: `J` opens the config screen (four presets: Low / Balanced / High / Cinematic, auto-saved to `config/raindio.json`); `K` toggles the shader pipeline; `F8` cycles through 17 debug views (normals, water, reflections, GTAO, GI, auto-exposure HUD, and more).

## Requirements

| Component | Requirement |
| :--- | :--- |
| Minecraft | `26.3` (enable the **Vulkan** backend in Video Settings) |
| Fabric Loader | `>= 0.19.5` |
| Fabric API | `0.166.2+26.3` |
| Java | `>= 25` |
| Hardware ray tracing (optional) | Apple Silicon M3 / M4 / M5+ (auto-enabled, automatic fallback on other devices) |
| Shader compiler (building from source only) | `glslc` (Vulkan SDK or `brew install shaderc`) |

> Vulkan backend only. If the game is currently running on the OpenGL backend, the mod will warn you and safely disable its render pipeline.

## Installation

1. Download `raindio-mod-1.2.4+mc26.3.jar` from [Releases](../../releases).
2. Place it in the `.minecraft/mods` folder.
3. Launch the game and switch the graphics backend to **Vulkan** in Video Settings.

## Building from source

```bash
# (Optional) Only needed when modifying the native Metal code: rebuild the hardware RT dylib on macOS
bash src/main/native/macos/build_metal_rt.sh

# Compile GLSL -> SPIR-V and package the mod JAR
./run-gradle.sh build
```

Build output: `build/libs/raindio-mod-1.2.4+mc26.3.jar` (embeds `libraindio_metal_rt.dylib` and all `.spv` shaders).

Every push to `main` is also built automatically by GitHub Actions, so the released jar always matches the source.

## Directory structure

```text
src/main/
├── java/com/raindio/
│   ├── client/      # Config screen and shortcuts
│   ├── config/      # Quality presets and JSON config persistence
│   ├── mixin/       # Render pipeline and game renderer hooks
│   ├── pipeline/    # Frame lifecycle scheduling
│   └── vulkan/      # Vulkan attachments, UBOs, LPV/voxel palette, ReSTIR DI/GI, hybrid RT reflections, Metal hardware RT bridge, and auto exposure
├── native/macos/    # Apple Silicon Metal 3.1 hardware RT native JNI source and build scripts
├── resources/
│   └── natives/     # Prebuilt macOS arm64 Metal hardware RT dylib (libraindio_metal_rt.dylib)
└── shaders/
    ├── chunks/      # Shadow, terrain, water, translucent, entity, and first-person hand G-Buffers
    ├── common/      # Global uniforms and fullscreen vertex shader
    ├── composite/   # Atmosphere LUT, water, GTAO, main composite, Bloom, TAAU, EASU/RCAS, AgX
    ├── compute/     # Hybrid RT reflections, ReSTIR DI/GI, LPV propagation, Froxel, luminance-histogram auto exposure
    └── lib/         # Shared math, projection, lighting, PBR, water, volumetric cloud, volumetric light, and sky libraries
```

## License

MIT
