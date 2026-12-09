// ============================================================================
// Raindio Native Apple Silicon Hardware Ray-Tracing Engine (Objective-C++ / Metal 3.1)
//   - Automatically detects Apple Silicon M3 / M4 / M5+ dedicated hardware RT cores
//     via MTLDevice.supportsRaytracing && [device supportsFamily:MTLGPUFamilyApple9]
//   - ZERO-STALL ASYNC ARCHITECTURE:
//       * Batched Async BLAS + TLAS builder (single MTLCommandBuffer, atomic TLAS swap
//         in addCompletedHandler — ZERO per-section waitUntilCompleted stalls!)
//       * Dual-channel (0 = 1:1 Reflections, 1 = GI Bounces) 1-frame non-blocking
//         double-buffered async ray-tracing pipeline on Apple9+ Hardware RT silicon
//       * Outputs hitValid = 1.0 (Hardware RT Hit) or 2.0 (Hardware RT Confirmed Open Sky)
//         so Vulkan shaders completely bypass ALL software voxel DDA loops on M3/M4/M5+!
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct SectionBlas {
    id<MTLAccelerationStructure> blas = nil;
    id<MTLBuffer> primMetaBuf = nil;
    float originX = 0.0f;
    float originY = 0.0f;
    float originZ = 0.0f;
    uint32_t primCount = 0;
};

struct PendingBuild {
    int64_t key = 0;
    id<MTLAccelerationStructure> blas = nil;
    id<MTLBuffer> primMetaBuf = nil;
    id<MTLBuffer> vertBuf = nil; // kept alive until batch cmd completes
    id<MTLBuffer> scratchBuf = nil;
    MTLPrimitiveAccelerationStructureDescriptor* desc = nil;
    float originX = 0.0f;
    float originY = 0.0f;
    float originZ = 0.0f;
    uint32_t primCount = 0;
};

struct ActiveTlasSnapshot {
    id<MTLAccelerationStructure> tlas = nil;
    id<MTLBuffer> instanceDescBuf = nil;
    id<MTLBuffer> sectionMetaAddrBuf = nil;
    std::vector<id<MTLResource>> residentResources;
    uint32_t instanceCount = 0;
};

struct AsyncTraceChannel {
    id<MTLBuffer> rayInBuf[2] = { nil, nil };
    size_t rayInBytes[2] = { 0, 0 };
    id<MTLBuffer> hitOutBuf[2] = { nil, nil };
    size_t hitOutBytes[2] = { 0, 0 };
    id<MTLCommandBuffer> inFlightCmd[2] = { nil, nil };
    std::shared_ptr<const ActiveTlasSnapshot> inFlightTlas[2];
    uint32_t inFlightCount[2] = { 0, 0 };
    uint32_t inFlightStart[2] = { 0, 0 };
    uint32_t inFlightSpan[2] = { 0, 0 };
    jint inFlightTag[2] = { -1, -1 };
    int writeSlot = 0;

    bool ensureSlotBuffers(id<MTLDevice> dev, int slot, size_t rBytes, size_t hBytes) {
        if (rayInBuf[slot] == nil || rayInBytes[slot] < rBytes) {
            rayInBuf[slot] = [dev newBufferWithLength:rBytes options:MTLResourceStorageModeShared];
            rayInBytes[slot] = (rayInBuf[slot] != nil) ? rBytes : 0;
        }
        if (hitOutBuf[slot] == nil || hitOutBytes[slot] < hBytes) {
            hitOutBuf[slot] = [dev newBufferWithLength:hBytes options:MTLResourceStorageModeShared];
            hitOutBytes[slot] = (hitOutBuf[slot] != nil) ? hBytes : 0;
        }
        return (rayInBuf[slot] != nil && hitOutBuf[slot] != nil);
    }

    void reset() {
        for (int i = 0; i < 2; i++) {
            if (inFlightCmd[i] != nil) {
                [inFlightCmd[i] waitUntilCompleted];
                inFlightCmd[i] = nil;
            }
            inFlightTlas[i].reset();
            rayInBuf[i] = nil; rayInBytes[i] = 0;
            hitOutBuf[i] = nil; hitOutBytes[i] = 0;
            inFlightCount[i] = 0;
            inFlightStart[i] = 0;
            inFlightSpan[i] = 0;
            inFlightTag[i] = -1;
        }
        writeSlot = 0;
    }
};

static const char* kMetalRtShaderSource = R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct TraceParams {
    uint rayCount;
    uint instanceCount;
};

struct RayIn {
    packed_float3 origin;
    float tMax;
    packed_float3 dir;
    float active;
};

struct HitOut {
    float hitX;         // World-space hit position X on hit
    float hitY;         // World-space hit position Y on hit
    float hitZ;         // World-space hit position Z on hit
    float metaWord;     // Exact integer <= 2^20 in IEEE-754 float32:
                        //   bits 0..17  = palId[0..9], normId[10..12], isLeaf[13], em4[14..17]
                        //   bits 18..19 = hitValid (0=inactive, 1=hit, 2=miss)
};

kernel void raindio_hwrt_trace(
    uint gid [[thread_position_in_grid]],
    constant TraceParams &params [[buffer(0)]],
    const device RayIn *rays [[buffer(1)]],
    device HitOut *hits [[buffer(2)]],
    instance_acceleration_structure tlas [[buffer(3)]],
    const device uint64_t *sectionMetaAddrs [[buffer(4)]]
) {
    if (gid >= params.rayCount) return;

    RayIn r = rays[gid];
    if (r.active < 0.5f || r.tMax <= 0.05f) {
        hits[gid] = { 0.0f, 0.0f, 0.0f, 0.0f };
        return;
    }

    float3 d = float3(r.dir);
    float dLenSq = dot(d, d);
    if (dLenSq < 1e-8f) {
        hits[gid] = { 0.0f, 0.0f, 0.0f, float(2u << 18u) };
        return;
    }

    float3 dNorm = d * rsqrt(dLenSq);
    ray mr;
    mr.origin = float3(r.origin);
    mr.direction = dNorm;
    mr.min_distance = 0.06f;
    mr.max_distance = r.tMax;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    auto res = inter.intersect(mr, tlas, 0xFF);
    if (res.type == intersection_type::triangle) {
        float3 hitPos = mr.origin + dNorm * res.distance;
        uint instId = res.instance_id;
        uint primId = res.primitive_id;
        uint meta = 0u;
        if (instId < params.instanceCount) {
            const device uint32_t *metaPtr = (const device uint32_t *)sectionMetaAddrs[instId];
            meta = metaPtr[primId] & 0x3FFFFu;
        }
        uint packed = (1u << 18u) | meta;
        hits[gid] = { hitPos.x, hitPos.y, hitPos.z, float(packed) };
    } else {
        // 2 = Hardware RT missed within 128m TLAS bounds
        hits[gid] = { 0.0f, 0.0f, 0.0f, float(2u << 18u) };
    }
}
)MSL";

struct MetalRtState {
    std::mutex mtx;
    bool initialized = false;
    bool hwRtSupported = false;
    std::string deviceName = "Unavailable";

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> traceQueue = nil;
    id<MTLCommandQueue> buildQueue = nil;
    id<MTLComputePipelineState> tracePipeline = nil;

    std::unordered_map<int64_t, SectionBlas> sections;
    std::vector<PendingBuild> pendingBuilds;
    bool tlasDirty = false;
    bool buildInFlight = false;
    uint64_t tlasGeneration = 0;

    // Shared snapshot: trace command buffers retain shared_ptr until GPU completion
    std::shared_ptr<const ActiveTlasSnapshot> activeTlas;

    // Channel 0 = Reflections, Channel 1 = GI Bounces
    AsyncTraceChannel channels[2];

    void resetAll() {
        channels[0].reset();
        channels[1].reset();
        pendingBuilds.clear();
        sections.clear();
        activeTlas.reset();
        tlasGeneration++;
        tlasDirty = false;
        buildInFlight = false;
        tracePipeline = nil;
        traceQueue = nil;
        buildQueue = nil;
        device = nil;
        initialized = false;
        hwRtSupported = false;
    }
};

static MetalRtState gState;

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeInit(JNIEnv* /*env*/, jclass /*cls*/) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (gState.initialized) {
            return gState.hwRtSupported ? JNI_TRUE : JNI_FALSE;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            gState.deviceName = "No Metal Device";
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        gState.deviceName = std::string([[dev name] UTF8String]);
        // MTLGPUFamilyApple9 = Apple M3 / M4 / M5+ dedicated hardware ray-tracing silicon
        BOOL hasApple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        BOOL hasRaytracing = [dev supportsRaytracing];

        if (!hasApple9 || !hasRaytracing) {
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalRtShaderSource];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            NSLog(@"[Raindio Metal RT] Failed to compile MSL hardware RT kernel: %@", err);
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"raindio_hwrt_trace"];
        if (fn == nil) {
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            NSLog(@"[Raindio Metal RT] Failed to create Metal compute pipeline: %@", err);
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        id<MTLCommandQueue> tq = [dev newCommandQueue];
        id<MTLCommandQueue> bq = [dev newCommandQueue];
        if (tq == nil || bq == nil) {
            gState.initialized = true;
            gState.hwRtSupported = false;
            return JNI_FALSE;
        }

        gState.device = dev;
        gState.traceQueue = tq;
        gState.buildQueue = bq;
        gState.tracePipeline = pso;
        gState.initialized = true;
        gState.hwRtSupported = true;
        return JNI_TRUE;
    }
}

JNIEXPORT jstring JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeGetDeviceName(JNIEnv* env, jclass /*cls*/) {
    std::lock_guard<std::mutex> lock(gState.mtx);
    return env->NewStringUTF(gState.deviceName.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeHasApple9HwRt(JNIEnv* /*env*/, jclass /*cls*/) {
    std::lock_guard<std::mutex> lock(gState.mtx);
    return gState.hwRtSupported ? JNI_TRUE : JNI_FALSE;
}

// Queues a chunk-section BLAS build (ZERO waitUntilCompleted — batched into 1 async command buffer!)
JNIEXPORT jboolean JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeQueueSectionMesh(
    JNIEnv* env, jclass /*cls*/,
    jlong sectionKey, jfloat originX, jfloat originY, jfloat originZ,
    jobject vertsDirectBuf, jint vertexCount,
    jobject primMetaDirectBuf, jint primCount
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (!gState.hwRtSupported || gState.device == nil) return JNI_FALSE;

        if (vertexCount <= 0 || primCount <= 0 || vertsDirectBuf == nullptr || primMetaDirectBuf == nullptr) {
            if (gState.sections.erase(sectionKey) > 0) {
                gState.tlasDirty = true;
            }
            return JNI_TRUE;
        }

        void* vertPtr = env->GetDirectBufferAddress(vertsDirectBuf);
        void* metaPtr = env->GetDirectBufferAddress(primMetaDirectBuf);
        if (vertPtr == nullptr || metaPtr == nullptr) return JNI_FALSE;

        size_t vertBytes = static_cast<size_t>(vertexCount) * 3 * sizeof(float);
        size_t metaBytes = static_cast<size_t>(primCount) * sizeof(uint32_t);

        id<MTLBuffer> vBuf = [gState.device newBufferWithBytes:vertPtr length:vertBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> mBuf = [gState.device newBufferWithBytes:metaPtr length:metaBytes options:MTLResourceStorageModeShared];
        if (vBuf == nil || mBuf == nil) return JNI_FALSE;

        MTLAccelerationStructureTriangleGeometryDescriptor* geo =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geo.vertexBuffer = vBuf;
        geo.vertexStride = 3 * sizeof(float);
        geo.vertexFormat = MTLAttributeFormatFloat3;
        geo.triangleCount = static_cast<NSUInteger>(primCount);
        geo.opaque = YES;

        MTLPrimitiveAccelerationStructureDescriptor* blasDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        blasDesc.geometryDescriptors = @[ geo ];

        MTLAccelerationStructureSizes sizes = [gState.device accelerationStructureSizesWithDescriptor:blasDesc];
        id<MTLAccelerationStructure> blas = [gState.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratch = [gState.device newBufferWithLength:std::max<size_t>(sizes.buildScratchBufferSize, 256)
                                                           options:MTLResourceStorageModePrivate];
        if (blas == nil || scratch == nil) return JNI_FALSE;

        PendingBuild pb;
        pb.key = sectionKey;
        pb.blas = blas;
        pb.primMetaBuf = mBuf;
        pb.vertBuf = vBuf;
        pb.scratchBuf = scratch;
        pb.desc = blasDesc;
        pb.originX = originX;
        pb.originY = originY;
        pb.originZ = originZ;
        pb.primCount = static_cast<uint32_t>(primCount);
        gState.pendingBuilds.push_back(std::move(pb));
        gState.tlasDirty = true;
        return JNI_TRUE;
    }
}

JNIEXPORT void JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeRemoveSection(JNIEnv* /*env*/, jclass /*cls*/, jlong sectionKey) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (gState.sections.erase(sectionKey) > 0) {
            gState.tlasDirty = true;
        }
    }
}

JNIEXPORT void JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeClearSections(JNIEnv* /*env*/, jclass /*cls*/) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        gState.pendingBuilds.clear();
        gState.sections.clear();
        gState.activeTlas.reset();
        gState.tlasGeneration++;
        gState.tlasDirty = false;
    }
}

// Encodes ALL pending BLAS builds + TLAS rebuild into ONE asynchronous MTLCommandBuffer (ZERO main-thread stall!)
JNIEXPORT jint JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeCommitBatchAndRebuildTlasAsync(JNIEnv* /*env*/, jclass /*cls*/) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (!gState.hwRtSupported || gState.device == nil || gState.buildQueue == nil) return 0;

        jint activeCount = gState.activeTlas ? static_cast<jint>(gState.activeTlas->instanceCount) : 0;

        // If an async BLAS+TLAS build is already running on GPU, keep using activeTlas with zero stall
        if (gState.buildInFlight) {
            return activeCount;
        }

        if (!gState.tlasDirty && gState.pendingBuilds.empty()) {
            return activeCount;
        }

        std::vector<PendingBuild> batch = std::move(gState.pendingBuilds);
        gState.pendingBuilds.clear();

        // Register newly queued BLAS handles into section map
        for (const auto& pb : batch) {
            SectionBlas sb;
            sb.blas = pb.blas;
            sb.primMetaBuf = pb.primMetaBuf;
            sb.originX = pb.originX;
            sb.originY = pb.originY;
            sb.originZ = pb.originZ;
            sb.primCount = pb.primCount;
            gState.sections[pb.key] = std::move(sb);
        }

        if (gState.sections.empty()) {
            gState.activeTlas.reset();
            gState.tlasGeneration++;
            gState.tlasDirty = false;
            return 0;
        }

        const uint32_t count = static_cast<uint32_t>(gState.sections.size());
        NSMutableArray<id<MTLAccelerationStructure>>* blasList = [NSMutableArray arrayWithCapacity:count];
        std::vector<MTLAccelerationStructureInstanceDescriptor> instDescs(count);
        std::vector<uint64_t> metaAddrs(count);
        std::vector<id<MTLResource>> resources;
        resources.reserve(count * 2);

        uint32_t idx = 0;
        for (const auto& kv : gState.sections) {
            const SectionBlas& sb = kv.second;
            [blasList addObject:sb.blas];
            resources.push_back(sb.blas);
            resources.push_back(sb.primMetaBuf);

            MTLAccelerationStructureInstanceDescriptor desc{};
            desc.options = MTLAccelerationStructureInstanceOptionOpaque;
            desc.mask = 0xFF;
            desc.intersectionFunctionTableOffset = 0;
            desc.accelerationStructureIndex = idx;
            desc.transformationMatrix.columns[0] = MTLPackedFloat3Make(1.0f, 0.0f, 0.0f);
            desc.transformationMatrix.columns[1] = MTLPackedFloat3Make(0.0f, 1.0f, 0.0f);
            desc.transformationMatrix.columns[2] = MTLPackedFloat3Make(0.0f, 0.0f, 1.0f);
            desc.transformationMatrix.columns[3] = MTLPackedFloat3Make(sb.originX, sb.originY, sb.originZ);
            instDescs[idx] = desc;
            metaAddrs[idx] = [sb.primMetaBuf gpuAddress];
            idx++;
        }

        id<MTLBuffer> instBuf = [gState.device newBufferWithBytes:instDescs.data()
                                                           length:instDescs.size() * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> addrBuf = [gState.device newBufferWithBytes:metaAddrs.data()
                                                           length:metaAddrs.size() * sizeof(uint64_t)
                                                          options:MTLResourceStorageModeShared];
        if (instBuf == nil || addrBuf == nil) {
            return activeCount;
        }

        MTLInstanceAccelerationStructureDescriptor* tlasDesc =
            [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instancedAccelerationStructures = blasList;
        tlasDesc.instanceCount = count;
        tlasDesc.instanceDescriptorBuffer = instBuf;

        MTLAccelerationStructureSizes tlasSizes = [gState.device accelerationStructureSizesWithDescriptor:tlasDesc];
        id<MTLAccelerationStructure> newTlas = [gState.device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
        id<MTLBuffer> tlasScratch = [gState.device newBufferWithLength:std::max<size_t>(tlasSizes.buildScratchBufferSize, 256)
                                                               options:MTLResourceStorageModePrivate];
        if (newTlas == nil || tlasScratch == nil) {
            return activeCount;
        }

        // Dedicated async buildQueue: BLAS+TLAS builds NEVER block ray tracing on traceQueue!
        id<MTLCommandBuffer> cmd = [gState.buildQueue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
        for (const auto& pb : batch) {
            [enc buildAccelerationStructure:pb.blas descriptor:pb.desc scratchBuffer:pb.scratchBuf scratchBufferOffset:0];
        }
        [enc buildAccelerationStructure:newTlas descriptor:tlasDesc scratchBuffer:tlasScratch scratchBufferOffset:0];
        [enc endEncoding];

        // Keep temporary vertex/scratch buffers alive inside the completion block until GPU finishes
        auto keepBatch = std::make_shared<std::vector<PendingBuild>>(std::move(batch));
        auto nextSnap = std::make_shared<ActiveTlasSnapshot>();
        nextSnap->tlas = newTlas;
        nextSnap->instanceDescBuf = instBuf;
        nextSnap->sectionMetaAddrBuf = addrBuf;
        nextSnap->residentResources = std::move(resources);
        nextSnap->instanceCount = count;

        const uint64_t buildGen = gState.tlasGeneration;
        gState.buildInFlight = true;
        gState.tlasDirty = false;

        [cmd addCompletedHandler:^(id<MTLCommandBuffer> /*completed*/) {
            std::lock_guard<std::mutex> cbLock(gState.mtx);
            if (gState.initialized && gState.hwRtSupported && gState.tlasGeneration == buildGen) {
                gState.activeTlas = nextSnap;
            }
            gState.buildInFlight = false;
            keepBatch->clear();
        }];
        [cmd commit];

        return activeCount;
    }
}

namespace {

jint harvestSlotLocked(AsyncTraceChannel& ch, int s, uint32_t count, void* hitPtr, size_t hitBytes, bool waitIfPending) {
    if (ch.inFlightCmd[s] == nil) return -1;
    if (ch.inFlightCmd[s].status != MTLCommandBufferStatusCompleted) {
        if (!waitIfPending) return -1;
        [ch.inFlightCmd[s] waitUntilCompleted];
    }

    ch.inFlightCmd[s] = nil;
    ch.inFlightTlas[s].reset();
    uint32_t pStart = ch.inFlightStart[s];
    uint32_t pSpan  = ch.inFlightSpan[s];
    jint pTag       = ch.inFlightTag[s];
    ch.inFlightStart[s] = 0;
    ch.inFlightSpan[s]  = 0;
    ch.inFlightTag[s]   = -1;

    if (hitPtr != nullptr && ch.inFlightCount[s] == count && pSpan > 0 && pStart + pSpan <= count && ch.hitOutBuf[s] != nil) {
        if (pStart > 0 || pSpan < count) {
            std::memset(hitPtr, 0, hitBytes);
        }
        uint8_t* dstBytes = static_cast<uint8_t*>(hitPtr) + static_cast<size_t>(pStart) * 16;
        std::memcpy(dstBytes, [ch.hitOutBuf[s] contents], static_cast<size_t>(pSpan) * 16);
        return pTag;
    }
    return -1;
}

// Returns: 0 = kicked async trace, -2 = all rays inactive (dry scene), -1 = busy/failed
jint submitSpanToSlotLocked(AsyncTraceChannel& ch, int curSlot, const void* rayPtr, uint32_t count, jint rayTag) {
    if (ch.inFlightCmd[curSlot] != nil) {
        if (ch.inFlightCmd[curSlot].status != MTLCommandBufferStatusCompleted) {
            return -1;
        }
        ch.inFlightCmd[curSlot] = nil;
        ch.inFlightTlas[curSlot].reset();
    }

    const size_t rayBytes = static_cast<size_t>(count) * 8 * sizeof(float);
    const size_t hitBytes = static_cast<size_t>(count) * 4 * sizeof(float);
    if (!ch.ensureSlotBuffers(gState.device, curSlot, rayBytes, hitBytes)) {
        return -1;
    }

    const float* rayFloats = static_cast<const float*>(rayPtr);
    uint32_t firstActive = count;
    for (uint32_t i = 0; i < count; i++) {
        if (rayFloats[i * 8u + 7u] > 0.5f) {
            firstActive = i;
            break;
        }
    }
    if (firstActive >= count) {
        return -2;
    }

    uint32_t lastActive = firstActive;
    for (uint32_t i = count; i > firstActive + 1u; i--) {
        if (rayFloats[(i - 1u) * 8u + 7u] > 0.5f) {
            lastActive = i - 1u;
            break;
        }
    }
    uint32_t span = lastActive - firstActive + 1u;

    const uint8_t* srcSpanBytes = static_cast<const uint8_t*>(rayPtr) + static_cast<size_t>(firstActive) * 32;
    std::memcpy([ch.rayInBuf[curSlot] contents], srcSpanBytes, static_cast<size_t>(span) * 32);

    std::shared_ptr<const ActiveTlasSnapshot> snap = gState.activeTlas;
    struct { uint32_t rayCount; uint32_t instanceCount; } traceParams = { span, snap->instanceCount };

    id<MTLCommandBuffer> cmd = [gState.traceQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:gState.tracePipeline];
    [enc setBytes:&traceParams length:sizeof(traceParams) atIndex:0];
    [enc setBuffer:ch.rayInBuf[curSlot] offset:0 atIndex:1];
    [enc setBuffer:ch.hitOutBuf[curSlot] offset:0 atIndex:2];
    [enc setAccelerationStructure:snap->tlas atBufferIndex:3];
    [enc setBuffer:snap->sectionMetaAddrBuf offset:0 atIndex:4];

    if (!snap->residentResources.empty()) {
        [enc useResources:snap->residentResources.data()
                    count:snap->residentResources.size()
                    usage:MTLResourceUsageRead];
    }

    NSUInteger tgWidth = std::min<NSUInteger>(256, gState.tracePipeline.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(span, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
    [enc endEncoding];
    [cmd commit];

    ch.inFlightCmd[curSlot] = cmd;
    ch.inFlightTlas[curSlot] = std::move(snap);
    ch.inFlightCount[curSlot] = count;
    ch.inFlightStart[curSlot] = firstActive;
    ch.inFlightSpan[curSlot] = span;
    ch.inFlightTag[curSlot] = rayTag;
    ch.writeSlot = 1 - curSlot;
    return 0;
}

} // namespace

// Phase 1 (Start of Frame): Kick Metal Hardware RT asynchronously so it runs in parallel with Minecraft CPU/G-Buffer!
// Returns: 0 = kicked async trace, -2 = dry scene (all rays inactive), -1 = skipped/unavailable
JNIEXPORT jint JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeKickTraceAsync(
    JNIEnv* env, jclass /*cls*/,
    jint channelIdx,
    jint rayCount,
    jobject rayInDirectBuf,
    jint rayTag
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (!gState.hwRtSupported || !gState.activeTlas || gState.activeTlas->tlas == nil
                || gState.tracePipeline == nil || channelIdx < 0 || channelIdx > 1 || rayCount <= 0
                || rayInDirectBuf == nullptr) {
            return -1;
        }
        void* rayPtr = env->GetDirectBufferAddress(rayInDirectBuf);
        if (rayPtr == nullptr) return -1;

        AsyncTraceChannel& ch = gState.channels[channelIdx];
        const uint32_t count = static_cast<uint32_t>(rayCount);
        return submitSpanToSlotLocked(ch, ch.writeSlot, rayPtr, count, rayTag);
    }
}

// Phase 2 (Same-Frame Reflection Pass): Harvest completed (or nearly finished) Metal Hardware RT hits!
// Returns: >= 0 harvested rayTag, -1 pending/none, -2 idle (clear hit image)
JNIEXPORT jint JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeHarvestTraceAsync(
    JNIEnv* env, jclass /*cls*/,
    jint channelIdx,
    jint rayCount,
    jobject hitOutDirectBuf,
    jboolean waitIfPending
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (!gState.hwRtSupported || channelIdx < 0 || channelIdx > 1 || rayCount <= 0 || hitOutDirectBuf == nullptr) {
            return -1;
        }
        void* hitPtr = env->GetDirectBufferAddress(hitOutDirectBuf);
        if (hitPtr == nullptr) return -1;

        AsyncTraceChannel& ch = gState.channels[channelIdx];
        const uint32_t count = static_cast<uint32_t>(rayCount);
        const size_t hitBytes = static_cast<size_t>(count) * 4 * sizeof(float);

        // Most recently submitted slot is (1 - writeSlot); try that first!
        const int latestSlot = 1 - ch.writeSlot;
        const int olderSlot  = ch.writeSlot;

        jint tag = harvestSlotLocked(ch, latestSlot, count, hitPtr, hitBytes, waitIfPending == JNI_TRUE);
        if (tag >= 0) {
            // Drain any stale completed slot
            if (ch.inFlightCmd[olderSlot] != nil && ch.inFlightCmd[olderSlot].status == MTLCommandBufferStatusCompleted) {
                harvestSlotLocked(ch, olderSlot, count, nullptr, 0, false);
            }
            return tag;
        }

        tag = harvestSlotLocked(ch, olderSlot, count, hitPtr, hitBytes, waitIfPending == JNI_TRUE);
        if (tag >= 0) return tag;

        return (ch.inFlightCmd[0] == nil && ch.inFlightCmd[1] == nil) ? -2 : -1;
    }
}

// Single-call Non-Blocking Double-Buffered Async Hardware RT Trace
JNIEXPORT jint JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeTraceAsync(
    JNIEnv* env, jclass /*cls*/,
    jint channelIdx,
    jint rayCount,
    jobject rayInDirectBuf,
    jobject hitOutDirectBuf,
    jint rayTag
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        if (!gState.hwRtSupported || !gState.activeTlas || gState.activeTlas->tlas == nil
                || gState.tracePipeline == nil || channelIdx < 0 || channelIdx > 1 || rayCount <= 0
                || rayInDirectBuf == nullptr || hitOutDirectBuf == nullptr) {
            return -1;
        }

        void* rayPtr = env->GetDirectBufferAddress(rayInDirectBuf);
        void* hitPtr = env->GetDirectBufferAddress(hitOutDirectBuf);
        if (rayPtr == nullptr || hitPtr == nullptr) return -1;

        AsyncTraceChannel& ch = gState.channels[channelIdx];
        const int curSlot = ch.writeSlot;
        const int prevSlot = 1 - curSlot;
        const uint32_t count = static_cast<uint32_t>(rayCount);
        const size_t hitBytes = static_cast<size_t>(count) * 4 * sizeof(float);

        jint harvestedTag = harvestSlotLocked(ch, prevSlot, count, hitPtr, hitBytes, false);
        if (harvestedTag < 0) {
            harvestedTag = harvestSlotLocked(ch, curSlot, count, hitPtr, hitBytes, false);
        }

        jint submitStatus = submitSpanToSlotLocked(ch, ch.writeSlot, rayPtr, count, rayTag);
        if (harvestedTag >= 0) return harvestedTag;
        if (submitStatus == -2 && ch.inFlightCmd[0] == nil && ch.inFlightCmd[1] == nil) return -2;
        return -1;
    }
}

JNIEXPORT void JNICALL
Java_com_raindio_vulkan_RaindioMetalRtBridge_nativeShutdown(JNIEnv* /*env*/, jclass /*cls*/) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gState.mtx);
        gState.resetAll();
    }
}

// ============================================================================
// Zero-Copy Apple MetalFX Temporal Upscaler (MTLFXTemporalScaler) Bridge
//   - Receives non-owning MTLDevice / MTLCommandQueue / MTLTexture handles
//     exported directly from MoltenVK via VK_EXT_metal_objects
//   - Encodes MTLFXTemporalScaler directly onto MoltenVK's shared FIFO
//     MTLCommandQueue -> ZERO CPU copies & ZERO CPU stalls!
// ============================================================================
namespace {

struct MetalFxState {
    std::mutex mtx;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLFXTemporalScaler> scaler = nil;
    uint32_t inW = 0;
    uint32_t inH = 0;
    uint32_t outW = 0;
    uint32_t outH = 0;
    bool initialized = false;

    void reset() {
        scaler = nil;
        device = nil;
        queue = nil;
        inW = inH = outW = outH = 0;
        initialized = false;
    }
};

static MetalFxState gMetalFx;

} // namespace

JNIEXPORT jboolean JNICALL
Java_com_raindio_vulkan_RaindioMetalFxBridge_nativeInit(
    JNIEnv* /*env*/,
    jclass /*cls*/,
    jlong mtlDevicePtr,
    jlong mtlQueuePtr
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gMetalFx.mtx);
        gMetalFx.reset();
        if (mtlDevicePtr == 0 || mtlQueuePtr == 0) {
            return JNI_FALSE;
        }
        if (@available(macOS 13.0, *)) {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)reinterpret_cast<void*>(mtlDevicePtr);
            id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)reinterpret_cast<void*>(mtlQueuePtr);
            if (dev == nil || q == nil) {
                return JNI_FALSE;
            }
            if (![MTLFXTemporalScalerDescriptor supportsDevice:dev]) {
                return JNI_FALSE;
            }
            gMetalFx.device = dev;
            gMetalFx.queue = q;
            gMetalFx.initialized = true;
            return JNI_TRUE;
        }
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_raindio_vulkan_RaindioMetalFxBridge_nativeEncode(
    JNIEnv* /*env*/,
    jclass /*cls*/,
    jlong colorTexPtr,
    jlong depthTexPtr,
    jlong motionTexPtr,
    jlong outTexPtr,
    jint inW,
    jint inH,
    jint outW,
    jint outH,
    jfloat jitterX,
    jfloat jitterY,
    jboolean resetHistory
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gMetalFx.mtx);
        if (!gMetalFx.initialized || gMetalFx.device == nil || gMetalFx.queue == nil) {
            return JNI_FALSE;
        }
        if (colorTexPtr == 0 || depthTexPtr == 0 || motionTexPtr == 0 || outTexPtr == 0
                || inW <= 0 || inH <= 0 || outW <= 0 || outH <= 0) {
            return JNI_FALSE;
        }
        if (@available(macOS 13.0, *)) {
            id<MTLTexture> colorTex  = (__bridge id<MTLTexture>)reinterpret_cast<void*>(colorTexPtr);
            id<MTLTexture> depthTex  = (__bridge id<MTLTexture>)reinterpret_cast<void*>(depthTexPtr);
            id<MTLTexture> motionTex = (__bridge id<MTLTexture>)reinterpret_cast<void*>(motionTexPtr);
            id<MTLTexture> outTex    = (__bridge id<MTLTexture>)reinterpret_cast<void*>(outTexPtr);
            if (colorTex == nil || depthTex == nil || motionTex == nil || outTex == nil) {
                return JNI_FALSE;
            }

            if (gMetalFx.scaler == nil
                    || gMetalFx.inW != static_cast<uint32_t>(inW)
                    || gMetalFx.inH != static_cast<uint32_t>(inH)
                    || gMetalFx.outW != static_cast<uint32_t>(outW)
                    || gMetalFx.outH != static_cast<uint32_t>(outH)) {
                MTLFXTemporalScalerDescriptor* desc = [[MTLFXTemporalScalerDescriptor alloc] init];
                desc.colorTextureFormat  = colorTex.pixelFormat;
                desc.depthTextureFormat  = depthTex.pixelFormat;
                desc.motionTextureFormat = motionTex.pixelFormat;
                desc.outputTextureFormat = outTex.pixelFormat;
                desc.inputWidth  = static_cast<NSUInteger>(inW);
                desc.inputHeight = static_cast<NSUInteger>(inH);
                desc.outputWidth  = static_cast<NSUInteger>(outW);
                desc.outputHeight = static_cast<NSUInteger>(outH);
                desc.autoExposureEnabled = YES;
                desc.requiresSynchronousInitialization = NO;

                id<MTLFXTemporalScaler> newScaler = [desc newTemporalScalerWithDevice:gMetalFx.device];
                if (newScaler == nil) {
                    return JNI_FALSE;
                }
                gMetalFx.scaler = newScaler;
                gMetalFx.inW  = static_cast<uint32_t>(inW);
                gMetalFx.inH  = static_cast<uint32_t>(inH);
                gMetalFx.outW = static_cast<uint32_t>(outW);
                gMetalFx.outH = static_cast<uint32_t>(outH);
                resetHistory = JNI_TRUE;
            }

            id<MTLFXTemporalScaler> scaler = gMetalFx.scaler;
            scaler.colorTexture  = colorTex;
            scaler.depthTexture  = depthTex;
            scaler.motionTexture = motionTex;
            scaler.outputTexture = outTex;
            scaler.inputContentWidth  = static_cast<NSUInteger>(inW);
            scaler.inputContentHeight = static_cast<NSUInteger>(inH);
            scaler.jitterOffsetX = jitterX;
            scaler.jitterOffsetY = jitterY;
            scaler.motionVectorScaleX = 1.0f;
            scaler.motionVectorScaleY = 1.0f;
            scaler.depthReversed = YES;
            scaler.reset = (resetHistory == JNI_TRUE) ? YES : NO;

            id<MTLCommandBuffer> cmdBuf = [gMetalFx.queue commandBuffer];
            if (cmdBuf == nil) {
                return JNI_FALSE;
            }
            [scaler encodeToCommandBuffer:cmdBuf];
            [cmdBuf commit];
            return JNI_TRUE;
        }
        return JNI_FALSE;
    }
}

JNIEXPORT void JNICALL
Java_com_raindio_vulkan_RaindioMetalFxBridge_nativeShutdown(JNIEnv* /*env*/, jclass /*cls*/) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(gMetalFx.mtx);
        gMetalFx.reset();
    }
}

} // extern "C"
