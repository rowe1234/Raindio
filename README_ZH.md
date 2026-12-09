[English](./README.md)

# Raindio Shaders (`raindio-mod`)

![Build](https://github.com/rowe1234/Raindio/actions/workflows/build.yml/badge.svg)

面向 **Minecraft 26.3（原生 Vulkan 后端）** 的独立 Fabric 光影模组，无需额外光影加载器，专为 Apple Silicon（M1–M5+ / MoltenVK）与桌面 Vulkan GPU 打造。

## 截图

![夜晚营火](docs/screenshots/01-campfire-night.webp)
![日落城堡](docs/screenshots/02-castle-sunset.jpeg)
![森林与云层](docs/screenshots/03-forest-clouds.webp)
![河流与草原](docs/screenshots/04-river-meadow.webp)
![木屋与花园](docs/screenshots/05-cabin-garden.webp)
![彩色灯光室内](docs/screenshots/06-indoor-lights.webp)

## 功能

- **Metal 3.1 硬件光追（M3 / M4 / M5+）**：自动检测 `MTLGPUFamilyApple9`，区块级 BLAS 与场景 TLAS 全异步构建，主线程零等待；M1 / M2、Intel Mac、Windows、Linux 自动回退至 Vulkan 体素光追。
- **三阶段混合光追反射**：72 步屏幕空间光线步进 + 6 步二分精修（320m+ 全视距），离屏时 M3+ 走 Metal 硬件 BVH，其余平台走双层级联体素 DDA（LOD 0 `64³ @ 1m` / LOD 1 `128×64×128 @ 2m`）；命中面直接采样方块贴图集与群系染色，未命中时反射天空与体积云。
- **ReSTIR DI + GI**：512 动态点光源时空复用，支持 Tile 剔除、体素遮挡、染色玻璃透射与手持动态光源；同帧完成屏幕空间 1 跳反弹与体素 DDA 离屏反弹。
- **SH-LPV 全局光照**：Hanning 加窗 `64³` 环形网格 L1 球谐，实时传播多反弹彩色漫反射、染色玻璃滤光与太阳光地表反弹，消除强发光方块旁的负瓣黑边。
- **Froxel 体素雾与光照**：体素化的雾效与光照注入。
- **PCSS 软阴影**：1024 / 2048 / 4096 动态分辨率，Vogel Disk 阻塞搜索 + PCF，阳光可穿透玻璃窗投射真实光影。
- **物理水体**：波浪微表面法线、Snell 折射、Beer-Lambert 光谱吸收、色散、海底焦散与波峰次表面散射；水体与玻璃背面剔除。
- **大气与光效**：128×64 物理大气散射 LUT、3D 体积云、空气与水下体积光束、雨天湿滑地面水洼反射、第一人称手部独立光照、GTAO。
- **超分、抗锯齿与色调映射**：TAA / TAAU（Halton 抖动 + YCoCg 方差裁剪）、EASU / RCAS、FXAA 回退、GPU 亮度直方图自动曝光、双层 Bloom（Kawase）、AgX Filmic。
- **MetalFX**：`RaindioMetalFxManager` / `RaindioMetalFxBridge`，Apple Silicon 上的 MetalFX 相关功能。
- **运动矢量与 SHARC**：`motion_vectors` 与 `sharc_resolve`，为 TAA 提供运动矢量与空间复用解析。
- **半透明染色**：`chunk_translucent_tint`，玻璃等半透明方块的染色更准确。
- **配置与快捷键**：`J` 打开配置界面（Low / Balanced / High / Cinematic 四档预设，自动保存至 `config/raindio.json`）；`K` 开关光影管线；`F8` 循环切换 17 个调试视图（法线、水体、反射、GTAO、GI、自动曝光 HUD 等）。

## 环境要求

| 组件 | 要求 |
| :--- | :--- |
| Minecraft | `26.3`（视频设置中启用 **Vulkan** 后端） |
| Fabric Loader | `>= 0.19.5` |
| Fabric API | `0.166.2+26.3` |
| Java | `>= 25` |
| 硬件光追（可选） | Apple Silicon M3 / M4 / M5+（自动启用，其他设备自动回退） |
| 着色器编译工具（仅源码构建） | `glslc`（Vulkan SDK 或 `brew install shaderc`） |

> 仅支持 Vulkan 后端；若当前为 OpenGL 后端，模组会自动提示并安全禁用渲染管线。

## 安装

1. 下载 [Releases](../../releases) 中的 `raindio-mod-1.2.4+mc26.3.jar`。
2. 放入 `.minecraft/mods` 目录。
3. 启动游戏，在视频设置中将图形后端切换为 **Vulkan**。

## 从源码构建

```bash
# （可选）仅修改 Metal 原生代码时，在 macOS 上重新编译硬件光追动态库
bash src/main/native/macos/build_metal_rt.sh

# 编译 GLSL -> SPIR-V 并打包模组 JAR
./run-gradle.sh build
```

构建产物：`build/libs/raindio-mod-1.2.4+mc26.3.jar`（已内嵌 `libraindio_metal_rt.dylib` 与全部 `.spv` 着色器）。

每次推送到 `main` 也会由 GitHub Actions 自动构建，产物与源码一致。

## 目录结构

```text
src/main/
├── java/com/raindio/
│   ├── client/      # 配置界面与快捷键
│   ├── config/      # 画质预设与 JSON 配置持久化
│   ├── mixin/       # 渲染管线与游戏渲染器钩子
│   ├── pipeline/    # 帧生命周期调度
│   └── vulkan/      # Vulkan 附件、UBO、LPV/体素调色板、ReSTIR DI/GI、混合光追反射、Metal 硬件光追桥接与自动曝光
├── native/macos/    # Apple Silicon Metal 3.1 硬件光追原生 JNI 源码与构建脚本
├── resources/
│   └── natives/     # 预编译 macOS arm64 Metal 硬件光追动态库 (libraindio_metal_rt.dylib)
└── shaders/
    ├── chunks/      # 阴影、地形、水体、透明层、实体与第一人称手部 G-Buffer
    ├── common/      # 全局 Uniform 与全屏顶点着色器
    ├── composite/   # 大气 LUT、水体、GTAO、主合成、Bloom、TAAU、EASU/RCAS、AgX
    ├── compute/     # 混合光追反射、ReSTIR DI/GI、LPV 传播、Froxel、亮度直方图自动曝光
    └── lib/         # 公共数学、投影、光照、PBR、水体、体积云、体积光与天空库
```

## 许可证

MIT
