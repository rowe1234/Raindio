package com.raindio.vulkan;

import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuBuffer;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuSampler;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import com.mojang.renderpearl.frontend.FrontendCommandEncoder;
import com.raindio.RaindioClientMod;
import com.raindio.client.RaindioKeybinds;
import com.raindio.mixin.VulkanCommandEncoderAccessor;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.LongBuffer;
import java.util.Arrays;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.TextureAtlas;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.util.vma.VmaAllocationInfo;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkBufferMemoryBarrier;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkImageSubresourceRange;
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

/**
 * Native Vulkan Hybrid Ray-Traced Reflections Compute Manager:
 * - Stage 1: Full-render-distance viewport-clipped screen-space raymarch (exact texelFetch).
 * - Stage 2: Apple Silicon M3 / M4 / M5+ Metal Hardware RT Cores (via RaindioMetalRtManager zero-stall UMA ring)
 *            with seamless automatic fallback to 2-level Cascaded 3D Voxel RT + live Block Texture Atlas.
 * - Stage 3: Physical Atmosphere Sky LUT + Volumetric Cloud Reflections.
 * Writes directly into att.colortex9().rgb while preserving colortex9.a (GTAO from composite2).
 */
public final class RaindioRtReflectionManager implements AutoCloseable {
    private static final String REFL_SPV = "/assets/raindio/shaders/spirv/compute/rt_reflections.comp.spv";
    private static final int RING_SIZE = 4;

    private VkDevice vkDevice;
    private long vmaAllocator;
    private long descLayout = VK12.VK_NULL_HANDLE;
    private long pipeLayout = VK12.VK_NULL_HANDLE;
    private long pipeline   = VK12.VK_NULL_HANDLE;
    private long descriptorPool = VK12.VK_NULL_HANDLE;
    private final long[] descSets = new long[RING_SIZE];
    private int ringIndex = 0;
    private long framesDispatched = 0L;

    private int outWidth = -1;
    private int outHeight = -1;
    private int hwWidth = -1;
    private int hwHeight = -1;
    private long outImage = VK12.VK_NULL_HANDLE;
    private long outAlloc = 0L;
    private long outView  = VK12.VK_NULL_HANDLE;
    private boolean imageTransitioned = false;

    // Zero-stall UMA ring buffers & hit texture for Apple M3+ Metal Hardware RT Cores
    private long hwHitImage = VK12.VK_NULL_HANDLE;
    private long hwHitAlloc = 0L;
    private long hwHitView  = VK12.VK_NULL_HANDLE;
    private final long[] hwRayBufs = new long[RING_SIZE];
    private final long[] hwRayAllocs = new long[RING_SIZE];
    private final long[] hwRayMappedPtrs = new long[RING_SIZE];
    private final long[] hwHitStagingBufs = new long[RING_SIZE];
    private final long[] hwHitStagingAllocs = new long[RING_SIZE];
    private final long[] hwHitMappedPtrs = new long[RING_SIZE];
    private int hwRayBufferBytes = 0;
    private int hwHitBufferBytes = 0;

    // Exact per-slot camera pose history & completion sentinels so asynchronous Metal HW RT runs at 1-frame latency!
    private final Matrix4f[] slotViewProj = new Matrix4f[] { new Matrix4f(), new Matrix4f(), new Matrix4f(), new Matrix4f() };
    private final Vector3f[] slotCamPos = new Vector3f[] { new Vector3f(), new Vector3f(), new Vector3f(), new Vector3f() };
    private final boolean[] slotPoseValid = new boolean[RING_SIZE];
    private final int[] slotSeq = new int[RING_SIZE];
    private int nextFrameSeq = 1;
    private int lastKickedSlot = -1;
    private boolean metalKickedThisFrame = false;
    private boolean metalDryIdleThisFrame = false;
    private int lastHitTag = -1;

    private boolean initialized = false;
    private boolean unavailable = false;

    public boolean isAvailable() {
        return !unavailable;
    }

    /**
     * Kicks Metal Hardware RT asynchronously at the VERY START of the frame (onLevelRenderBegin),
     * overlapping 100% with Minecraft's CPU/Vulkan chunk, shadow & G-Buffer rendering for 1-frame latency!
     */
    public void beginFrameMetalRt(RaindioMetalRtManager metalRt) {
        metalKickedThisFrame = false;
        metalDryIdleThisFrame = false;
        if (!initialized || unavailable || metalRt == null || !metalRt.isReady()
                || hwWidth <= 0 || hwHeight <= 0 || hwRayBufferBytes <= 0 || framesDispatched < 1) {
            return;
        }

        int pickSlot = -1;
        // Prefer k-1 (1 frame ago) if Vulkan already completed writing its ray buffer + sentinel!
        for (int age = 1; age <= 2; age++) {
            if (framesDispatched < age) continue;
            int cand = (ringIndex + RING_SIZE - age) % RING_SIZE;
            if (!slotPoseValid[cand] || slotSeq[cand] == 0 || cand == lastKickedSlot) continue;
            long addr = hwRayMappedPtrs[cand];
            if (addr == 0L) continue;
            Vma.vmaInvalidateAllocation(vmaAllocator, hwRayAllocs[cand], hwRayBufferBytes, 4);
            int doneSeq = MemoryUtil.memGetInt(addr + hwRayBufferBytes);
            if (doneSeq == slotSeq[cand]) {
                pickSlot = cand;
                break;
            }
        }

        // Safe fallback to k-2 if driver held sentinel visibility back slightly
        if (pickSlot < 0 && framesDispatched >= 2) {
            int cand2 = (ringIndex + RING_SIZE - 2) % RING_SIZE;
            if (slotPoseValid[cand2] && cand2 != lastKickedSlot && hwRayMappedPtrs[cand2] != 0L) {
                pickSlot = cand2;
            }
        }

        if (pickSlot >= 0) {
            long rayAddr = hwRayMappedPtrs[pickSlot];
            Vma.vmaInvalidateAllocation(vmaAllocator, hwRayAllocs[pickSlot], 0, hwRayBufferBytes);
            ByteBuffer rayBuf = MemoryUtil.memByteBuffer(rayAddr, hwRayBufferBytes).order(ByteOrder.nativeOrder());
            int kickStatus = metalRt.kickReflectionRaysAsync(hwWidth * hwHeight, rayBuf, pickSlot);
            if (kickStatus == 0) {
                lastKickedSlot = pickSlot;
                metalKickedThisFrame = true;
            } else if (kickStatus == -2) {
                lastKickedSlot = pickSlot;
                metalKickedThisFrame = true;
                metalDryIdleThisFrame = true;
            }
        }
    }

    public boolean dispatch(
            CommandEncoder encoder,
            RaindioAttachments att,
            RaindioUniformManager uniforms,
            RaindioNoiseTexture noise,
            RaindioLpvManager lpv,
            RaindioMetalRtManager metalRt
    ) {
        if (unavailable || att == null || uniforms == null || noise == null || lpv == null || !lpv.isReady()) {
            return false;
        }

        VulkanCommandEncoder vkEncoder = unwrapVulkanEncoder(encoder);
        if (vkEncoder == null) {
            unavailable = true;
            return false;
        }

        VulkanCommandEncoderAccessor accessor = (VulkanCommandEncoderAccessor) vkEncoder;
        VulkanDevice dev = accessor.raindio$getDevice();
        if (dev == null) return false;

        if (!initialized) {
            try {
                initVulkan(dev);
            } catch (Throwable t) {
                unavailable = true;
                RaindioClientMod.LOGGER.error("[Raindio] Failed to initialize Vulkan RT Reflections pipeline.", t);
                RaindioKeybinds.sendChatAndOverlay(Minecraft.getInstance(), "[Raindio RT Refl Error] " + t.getMessage());
                close();
                return false;
            }
        }

        GpuTexture c9Tex = att.colortex9();
        if (c9Tex == null) return false;
        int w = c9Tex.getWidth(0);
        int h = c9Tex.getHeight(0);
        ensureOutputImage(w, h);
        if (outView == VK12.VK_NULL_HANDLE || hwHitView == VK12.VK_NULL_HANDLE) return false;

        VkCommandBuffer cmd = accessor.raindio$commandBuffer();
        if (cmd == null) return false;

        long frameUbo = unwrapBuffer(uniforms.frameBuffer());
        long c0View = unwrapImageView(att.colortex0View());
        long c1View = unwrapImageView(att.colortex1View());
        long c3View = unwrapImageView(att.colortex3View());
        long c6View = unwrapImageView(att.colortex6View());
        long c9View = unwrapImageView(att.colortex9View());
        long d0View = unwrapImageView(att.depthtex0View());
        long s0View = unwrapImageView(att.shadowtex0View());
        long noiseView = unwrapImageView(noise.view());
        long farVoxelView = lpv.farVoxelView();
        GpuTextureView blockAtlasGpuView = Minecraft.getInstance().getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS).getTextureView();
        long blockAtlasView = unwrapImageView(blockAtlasGpuView);
        long paletteLutView = lpv.blockPaletteLutView();
        long voxelPaletteView = lpv.voxelPaletteView();
        long farPaletteView = lpv.farPaletteView();
        long dstImage = unwrapImage(c9Tex);
        long nearestSamp = unwrapSampler(att.nearestClampSampler());
        long linearSamp = unwrapSampler(att.linearClampSampler());
        long linearRepeatSamp = unwrapSampler(att.linearRepeatSampler());

        if (frameUbo == 0L || c0View == 0L || c1View == 0L || c3View == 0L || c6View == 0L
                || c9View == 0L || d0View == 0L || s0View == 0L || noiseView == 0L
                || farVoxelView == 0L || blockAtlasView == 0L || paletteLutView == 0L
                || voxelPaletteView == 0L || farPaletteView == 0L || dstImage == 0L) {
            return false;
        }

        int slot = ringIndex;
        ringIndex = (ringIndex + 1) % RING_SIZE;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            if (!imageTransitioned) {
                clearAndInitImage(cmd, stack, outImage);
                clearAndInitImageZero(cmd, stack, hwHitImage);
                imageTransitioned = true;
                lastHitTag = -1;
            }

            // Harvest Metal Hardware RT hits (started at onLevelRenderBegin -> already completed in parallel!)
            if (metalRt != null && metalRt.isReady() && framesDispatched >= 1) {
                long hitAddr = hwHitMappedPtrs[slot];
                if (hitAddr != 0L) {
                    int rayCount = hwWidth * hwHeight;
                    ByteBuffer hitBuf = MemoryUtil.memByteBuffer(hitAddr, hwHitBufferBytes).order(ByteOrder.nativeOrder());
                    int harvestedTag = -1;

                    if (metalKickedThisFrame) {
                        // Strictly non-blocking harvest (0.0ms render-thread stall; kicked 5..15ms ago at onLevelRenderBegin)
                        harvestedTag = metalRt.harvestReflectionRaysAsync(rayCount, hitBuf, false);
                        if (metalDryIdleThisFrame && harvestedTag == -1) {
                            harvestedTag = -2;
                        }
                    } else if (framesDispatched >= 2) {
                        int prevSlot = (slot + RING_SIZE - 2) % RING_SIZE;
                        long rayAddr = hwRayMappedPtrs[prevSlot];
                        if (rayAddr != 0L && slotPoseValid[prevSlot] && prevSlot != lastKickedSlot) {
                            Vma.vmaInvalidateAllocation(vmaAllocator, hwRayAllocs[prevSlot], 0, hwRayBufferBytes);
                            ByteBuffer rayBuf = MemoryUtil.memByteBuffer(rayAddr, hwRayBufferBytes).order(ByteOrder.nativeOrder());
                            harvestedTag = metalRt.traceReflectionRaysAsync(rayCount, rayBuf, hitBuf, prevSlot);
                            lastKickedSlot = prevSlot;
                        }
                    }

                    if (harvestedTag >= 0 && harvestedTag < RING_SIZE && slotPoseValid[harvestedTag]) {
                        Vma.vmaFlushAllocation(vmaAllocator, hwHitStagingAllocs[slot], 0, hwHitBufferBytes);
                        transitionImage(cmd, stack, hwHitImage,
                                VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK12.VK_ACCESS_SHADER_READ_BIT, VK12.VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);

                        VkBufferImageCopy.Buffer copyReg = VkBufferImageCopy.calloc(1, stack);
                        copyReg.bufferOffset(0).bufferRowLength(0).bufferImageHeight(0);
                        copyReg.imageSubresource().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
                        copyReg.imageOffset().set(0, 0, 0);
                        copyReg.imageExtent().set(hwWidth, hwHeight, 1);

                        VK12.vkCmdCopyBufferToImage(cmd, hwHitStagingBufs[slot], hwHitImage,
                                VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copyReg);

                        transitionImage(cmd, stack, hwHitImage,
                                VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                                VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                                VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        lastHitTag = harvestedTag;
                    } else if (harvestedTag == -2 && lastHitTag != -1) {
                        clearHwHitImage(cmd, stack, hwHitImage);
                        lastHitTag = -1;
                    }
                }
            } else if (lastHitTag != -1) {
                clearHwHitImage(cmd, stack, hwHitImage);
                lastHitTag = -1;
            }
            metalKickedThisFrame = false;
            metalDryIdleThisFrame = false;

            // Pack exact ViewProj & CameraPos for the historical frame sitting in hwHitImage BEFORE overwriting slot!
            // Pass hwState = -1.0f when Metal HW RT is disabled so GPU skips 7.4MB/frame of SSBO ray buffer writes!
            boolean hwActive = (metalRt != null && metalRt.isReady());
            ByteBuffer pcBuf = stack.malloc(80).order(ByteOrder.nativeOrder());
            float hwState = hwActive ? 0.0f : -1.0f;
            if (hwActive && lastHitTag >= 0 && lastHitTag < RING_SIZE && slotPoseValid[lastHitTag]) {
                slotViewProj[lastHitTag].get(0, pcBuf);
                Vector3f hc = slotCamPos[lastHitTag];
                pcBuf.putFloat(64, hc.x);
                pcBuf.putFloat(68, hc.y);
                pcBuf.putFloat(72, hc.z);
                hwState = metalRt.isWarmupComplete() ? 2.0f : 1.0f;
            } else {
                for (int i = 0; i < 19; i++) pcBuf.putFloat(i * 4, 0.0f);
            }
            pcBuf.putFloat(76, hwState);
            pcBuf.position(0).limit(80);

            int seq = 0;
            if (hwActive) {
                // Record exact camera state & reset trailing completion sentinel for hwRayBufs[slot]
                slotViewProj[slot].set(uniforms.projection()).mul(uniforms.modelView());
                slotCamPos[slot].set(uniforms.cameraPos());
                slotPoseValid[slot] = true;
                seq = nextFrameSeq++;
                if (nextFrameSeq == 0) nextFrameSeq = 1;
                slotSeq[slot] = seq;
                if (hwRayMappedPtrs[slot] != 0L) {
                    MemoryUtil.memPutInt(hwRayMappedPtrs[slot] + hwRayBufferBytes, 0);
                    Vma.vmaFlushAllocation(vmaAllocator, hwRayAllocs[slot], hwRayBufferBytes, 4);
                }
            }

            VulkanCommandEncoder.memoryBarrier(cmd, stack);

            updateDescriptorSet(
                    stack, descSets[slot], frameUbo,
                    c1View, c3View, c6View, c9View, d0View, s0View, farVoxelView,
                    nearestSamp, linearSamp, linearRepeatSamp,
                    lpv.voxelMaskView(), lpv.subVoxelView(), lpv.emissiveView(), lpv.nearestRepeatSampler(),
                    lpv.shRView(), lpv.shGView(), lpv.shBView(), lpv.linearRepeatSampler(),
                    c0View, noiseView,
                    blockAtlasView, paletteLutView, voxelPaletteView, farPaletteView,
                    outView, hwHitView, hwRayBufs[slot]
            );

            int groupsX = (outWidth + 15) / 16;
            int groupsY = (outHeight + 15) / 16;

            VK12.vkCmdBindPipeline(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            VK12.vkCmdBindDescriptorSets(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeLayout, 0, stack.longs(descSets[slot]), null);
            VK12.vkCmdPushConstants(cmd, pipeLayout, VK12.VK_SHADER_STAGE_COMPUTE_BIT, 0, pcBuf);
            VK12.vkCmdDispatch(cmd, groupsX, groupsY, 1);

            if (hwActive) {
                // Stamp completion sentinel AFTER compute writes finish so CPU can safely harvest k-1 at next frame start
                VkBufferMemoryBarrier.Buffer bufBarrier = VkBufferMemoryBarrier.calloc(1, stack);
                bufBarrier.get(0)
                        .sType$Default()
                        .srcAccessMask(VK12.VK_ACCESS_SHADER_WRITE_BIT)
                        .dstAccessMask(VK12.VK_ACCESS_TRANSFER_WRITE_BIT)
                        .srcQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                        .buffer(hwRayBufs[slot])
                        .offset(hwRayBufferBytes)
                        .size(4);
                VK12.vkCmdPipelineBarrier(cmd,
                        VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK12.VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, null, bufBarrier, null);
                VK12.vkCmdFillBuffer(cmd, hwRayBufs[slot], hwRayBufferBytes, 4, seq);
            }

            transitionImage(cmd, stack, outImage,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK12.VK_ACCESS_SHADER_WRITE_BIT, VK12.VK_ACCESS_TRANSFER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);

            VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
            region.srcSubresource().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
            region.srcOffset().set(0, 0, 0);
            region.dstSubresource().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
            region.dstOffset().set(0, 0, 0);
            region.extent().set(outWidth, outHeight, 1);

            VK12.vkCmdCopyImage(
                    cmd,
                    outImage, VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dstImage, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    region
            );

            transitionImage(cmd, stack, outImage,
                    VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_READ_BIT, VK12.VK_ACCESS_SHADER_WRITE_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            transitionImage(cmd, stack, dstImage,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

            VulkanCommandEncoder.memoryBarrier(cmd, stack);
            framesDispatched++;
        }

        return true;
    }

    private void initVulkan(VulkanDevice dev) throws IOException {
        this.vkDevice = dev.vkDevice();
        this.vmaAllocator = dev.vma();

        byte[] spvBytes = readResource(REFL_SPV);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer pHandle = stack.mallocLong(1);

            // 0=UBO, 1..19=19 samplers, 20=1 storage image, 21=uHwRtHitTex sampler, 22=HwRayOutBuf SSBO
            VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(23, stack);
            bind(bindings.get(0), 0, VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            for (int i = 1; i <= 19; i++) {
                bind(bindings.get(i), i, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            }
            bind(bindings.get(20), 20, VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            bind(bindings.get(21), 21, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(bindings.get(22), 22, VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

            VkDescriptorSetLayoutCreateInfo layoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType$Default().pBindings(bindings);
            checkVk(VK12.vkCreateDescriptorSetLayout(vkDevice, layoutInfo, null, pHandle), "vkCreateDescriptorSetLayout(rtRefl)");
            this.descLayout = pHandle.get(0);

            VkPushConstantRange.Buffer pcRanges = VkPushConstantRange.calloc(1, stack);
            pcRanges.get(0)
                    .stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT)
                    .offset(0)
                    .size(80);

            VkPipelineLayoutCreateInfo pLayoutInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType$Default()
                    .pSetLayouts(stack.longs(descLayout))
                    .pPushConstantRanges(pcRanges);
            checkVk(VK12.vkCreatePipelineLayout(vkDevice, pLayoutInfo, null, pHandle), "vkCreatePipelineLayout(rtRefl)");
            this.pipeLayout = pHandle.get(0);

            this.pipeline = createComputePipeline(stack, spvBytes, pipeLayout);

            VkDescriptorPoolSize.Buffer poolSizes = VkDescriptorPoolSize.calloc(4, stack);
            poolSizes.get(0).type(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(RING_SIZE);
            poolSizes.get(1).type(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(RING_SIZE * 20);
            poolSizes.get(2).type(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(RING_SIZE);
            poolSizes.get(3).type(VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(RING_SIZE);

            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType$Default().maxSets(RING_SIZE).pPoolSizes(poolSizes);
            checkVk(VK12.vkCreateDescriptorPool(vkDevice, poolInfo, null, pHandle), "vkCreateDescriptorPool(rtRefl)");
            this.descriptorPool = pHandle.get(0);

            LongBuffer layouts = stack.mallocLong(RING_SIZE);
            for (int i = 0; i < RING_SIZE; i++) layouts.put(i, descLayout);
            VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType$Default().descriptorPool(descriptorPool).pSetLayouts(layouts);
            LongBuffer setsOut = stack.mallocLong(RING_SIZE);
            checkVk(VK12.vkAllocateDescriptorSets(vkDevice, allocInfo, setsOut), "vkAllocateDescriptorSets(rtRefl)");
            for (int i = 0; i < RING_SIZE; i++) descSets[i] = setsOut.get(i);
        }

        this.initialized = true;
        RaindioClientMod.LOGGER.info("[Raindio] Initialized Native Vulkan Hybrid RT Reflections pipeline (with Apple M3+ Metal RT hook).");
    }

    private void ensureOutputImage(int w, int h) {
        int safeW = Math.max(2, w);
        int safeH = Math.max(2, h);
        if (safeW == outWidth && safeH == outHeight && outImage != VK12.VK_NULL_HANDLE) {
            return;
        }
        destroyOutputImage();
        this.outWidth = safeW;
        this.outHeight = safeH;
        // SLC-resident high-precision HW RT grid (<=640x360 = ~11MB total, 1:1 on half-res 720p/1080p, 5.6x lighter than 1440x900!)
        long maxHwPixels = 640L * 360L;
        long outPixels = (long) safeW * safeH;
        if (outPixels <= maxHwPixels) {
            this.hwWidth = safeW;
            this.hwHeight = safeH;
        } else {
            double scale = Math.sqrt((double) maxHwPixels / (double) outPixels);
            this.hwWidth = Math.max(1, (int) Math.floor(safeW * scale));
            this.hwHeight = Math.max(1, (int) Math.floor(safeH * scale));
        }
        this.hwRayBufferBytes = hwWidth * hwHeight * 32; // 2x vec4 per ray
        this.hwHitBufferBytes = hwWidth * hwHeight * 16; // 1x vec4 (RGBA32F) per hit

        try (MemoryStack stack = MemoryStack.stackPush()) {
            long[] out = create2DImage(stack, safeW, safeH, VK12.VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK12.VK_IMAGE_USAGE_STORAGE_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            this.outImage = out[0]; this.outAlloc = out[1]; this.outView = out[2];

            long[] hit = create2DImage(stack, hwWidth, hwHeight, VK12.VK_FORMAT_R32G32B32A32_SFLOAT,
                    VK12.VK_IMAGE_USAGE_SAMPLED_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            this.hwHitImage = hit[0]; this.hwHitAlloc = hit[1]; this.hwHitView = hit[2];

            for (int i = 0; i < RING_SIZE; i++) {
                // +4 bytes trailing GPU completion sentinel (written via vkCmdFillBuffer after compute finishes)
                long[] rb = createHostBuffer(stack, hwRayBufferBytes + 4,
                        VK12.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK12.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        Vma.VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | Vma.VMA_ALLOCATION_CREATE_MAPPED_BIT);
                hwRayBufs[i] = rb[0]; hwRayAllocs[i] = rb[1]; hwRayMappedPtrs[i] = rb[2];
                if (hwRayMappedPtrs[i] != 0L) {
                    MemoryUtil.memPutInt(hwRayMappedPtrs[i] + hwRayBufferBytes, 0);
                }

                long[] hb = createHostBuffer(stack, hwHitBufferBytes,
                        VK12.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        Vma.VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | Vma.VMA_ALLOCATION_CREATE_MAPPED_BIT);
                hwHitStagingBufs[i] = hb[0]; hwHitStagingAllocs[i] = hb[1]; hwHitMappedPtrs[i] = hb[2];
            }
        }
        this.imageTransitioned = false;
        this.framesDispatched = 0L;
        this.lastHitTag = -1;
        this.lastKickedSlot = -1;
        this.metalKickedThisFrame = false;
        this.metalDryIdleThisFrame = false;
        Arrays.fill(this.slotPoseValid, false);
        Arrays.fill(this.slotSeq, 0);
    }

    private long[] create2DImage(MemoryStack stack, int w, int h, int format, int usage) {
        VkImageCreateInfo imgInfo = VkImageCreateInfo.calloc(stack)
                .sType$Default()
                .imageType(VK12.VK_IMAGE_TYPE_2D)
                .format(format)
                .mipLevels(1).arrayLayers(1)
                .samples(VK12.VK_SAMPLE_COUNT_1_BIT)
                .tiling(VK12.VK_IMAGE_TILING_OPTIMAL)
                .usage(usage)
                .sharingMode(VK12.VK_SHARING_MODE_EXCLUSIVE)
                .initialLayout(VK12.VK_IMAGE_LAYOUT_UNDEFINED);
        imgInfo.extent().set(w, h, 1);

        VmaAllocationCreateInfo allocInfo = VmaAllocationCreateInfo.calloc(stack)
                .usage(Vma.VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        LongBuffer pImg = stack.mallocLong(1);
        PointerBuffer pAlloc = stack.mallocPointer(1);
        checkVk(Vma.vmaCreateImage(vmaAllocator, imgInfo, allocInfo, pImg, pAlloc, null), "vmaCreateImage(rtRefl)");
        long img = pImg.get(0);
        long alloc = pAlloc.get(0);

        VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                .sType$Default()
                .image(img)
                .viewType(VK12.VK_IMAGE_VIEW_TYPE_2D)
                .format(format);
        viewInfo.subresourceRange()
                .aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);

        LongBuffer pView = stack.mallocLong(1);
        checkVk(VK12.vkCreateImageView(vkDevice, viewInfo, null, pView), "vkCreateImageView(rtRefl)");
        return new long[] { img, alloc, pView.get(0) };
    }

    private long[] createHostBuffer(MemoryStack stack, int sizeBytes, int usage, int vmaFlags) {
        VkBufferCreateInfo bufInfo = VkBufferCreateInfo.calloc(stack)
                .sType$Default()
                .size(Math.max(64, sizeBytes))
                .usage(usage)
                .sharingMode(VK12.VK_SHARING_MODE_EXCLUSIVE);
        VmaAllocationCreateInfo vmaAlloc = VmaAllocationCreateInfo.calloc(stack)
                .usage(Vma.VMA_MEMORY_USAGE_AUTO)
                .flags(vmaFlags);

        LongBuffer pBuf = stack.mallocLong(1);
        PointerBuffer pAlloc = stack.mallocPointer(1);
        VmaAllocationInfo allocInfo = VmaAllocationInfo.calloc(stack);
        checkVk(Vma.vmaCreateBuffer(vmaAllocator, bufInfo, vmaAlloc, pBuf, pAlloc, allocInfo), "vmaCreateBuffer(rtReflHw)");
        return new long[] { pBuf.get(0), pAlloc.get(0), allocInfo.pMappedData() };
    }

    private void updateDescriptorSet(
            MemoryStack stack, long set, long frameUbo,
            long c1View, long c3View, long c6View, long c9View, long d0View, long s0View, long farVoxelView,
            long nearestSamp, long linearSamp, long linearRepeatSamp,
            long voxelMaskView, long subVoxelView, long emissiveView, long voxelNearestSamp,
            long shRView, long shGView, long shBView, long lpvLinearSamp,
            long c0View, long noiseView,
            long blockAtlasView, long paletteLutView, long voxelPaletteView, long farPaletteView,
            long outStorageView, long hwHitTexView, long hwRayBuf
    ) {
        VkDescriptorBufferInfo.Buffer uboInfo = VkDescriptorBufferInfo.calloc(1, stack)
                .buffer(frameUbo).offset(0).range(RaindioUniformManager.FRAME_UBO_SIZE);

        VkDescriptorBufferInfo.Buffer rayBufInfo = VkDescriptorBufferInfo.calloc(1, stack)
                .buffer(hwRayBuf).offset(0).range(hwRayBufferBytes);

        VkDescriptorImageInfo.Buffer imgs = VkDescriptorImageInfo.calloc(21, stack);
        imgs.get(0).sampler(nearestSamp).imageView(c1View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(1).sampler(linearSamp).imageView(c3View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(2).sampler(linearSamp).imageView(c6View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(3).sampler(nearestSamp).imageView(c9View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(4).sampler(nearestSamp).imageView(d0View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(5).sampler(nearestSamp).imageView(s0View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(6).sampler(voxelNearestSamp).imageView(farVoxelView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(7).sampler(voxelNearestSamp).imageView(voxelMaskView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(8).sampler(voxelNearestSamp).imageView(subVoxelView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(9).sampler(voxelNearestSamp).imageView(emissiveView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(10).sampler(lpvLinearSamp).imageView(shRView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(11).sampler(lpvLinearSamp).imageView(shGView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(12).sampler(lpvLinearSamp).imageView(shBView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(13).sampler(nearestSamp).imageView(c0View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(14).sampler(linearRepeatSamp).imageView(noiseView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(15).sampler(linearSamp).imageView(blockAtlasView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(16).sampler(nearestSamp).imageView(paletteLutView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(17).sampler(voxelNearestSamp).imageView(voxelPaletteView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(18).sampler(voxelNearestSamp).imageView(farPaletteView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(19).sampler(VK12.VK_NULL_HANDLE).imageView(outStorageView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(20).sampler(nearestSamp).imageView(hwHitTexView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);

        VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(23, stack);
        writes.get(0).sType$Default().dstSet(set).dstBinding(0)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(1).pBufferInfo(uboInfo);
        for (int i = 0; i < 19; i++) {
            writes.get(1 + i).sType$Default().dstSet(set).dstBinding(1 + i)
                    .descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1)
                    .pImageInfo(VkDescriptorImageInfo.create(imgs.address(i), 1));
        }
        writes.get(20).sType$Default().dstSet(set).dstBinding(20)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(1)
                .pImageInfo(VkDescriptorImageInfo.create(imgs.address(19), 1));
        writes.get(21).sType$Default().dstSet(set).dstBinding(21)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1)
                .pImageInfo(VkDescriptorImageInfo.create(imgs.address(20), 1));
        writes.get(22).sType$Default().dstSet(set).dstBinding(22)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(1)
                .pBufferInfo(rayBufInfo);
        VK12.vkUpdateDescriptorSets(vkDevice, writes, null);
    }

    private long createComputePipeline(MemoryStack stack, byte[] spvBytes, long pLayout) {
        ByteBuffer codeBuf = MemoryUtil.memAlloc(spvBytes.length);
        long shaderModule = VK12.VK_NULL_HANDLE;
        try {
            codeBuf.put(spvBytes).flip();
            VkShaderModuleCreateInfo modInfo = VkShaderModuleCreateInfo.calloc(stack)
                    .sType$Default().pCode(codeBuf);
            LongBuffer pMod = stack.mallocLong(1);
            checkVk(VK12.vkCreateShaderModule(vkDevice, modInfo, null, pMod), "vkCreateShaderModule(rtRefl)");
            shaderModule = pMod.get(0);

            VkPipelineShaderStageCreateInfo stageInfo = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType$Default()
                    .stage(VK12.VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(shaderModule)
                    .pName(stack.UTF8("main"));

            VkComputePipelineCreateInfo.Buffer pipeInfo = VkComputePipelineCreateInfo.calloc(1, stack);
            pipeInfo.get(0).sType$Default().stage(stageInfo).layout(pLayout);

            LongBuffer pPipe = stack.mallocLong(1);
            checkVk(VK12.vkCreateComputePipelines(vkDevice, VK12.VK_NULL_HANDLE, pipeInfo, null, pPipe), "vkCreateComputePipelines(rtRefl)");
            return pPipe.get(0);
        } finally {
            if (shaderModule != VK12.VK_NULL_HANDLE) VK12.vkDestroyShaderModule(vkDevice, shaderModule, null);
            MemoryUtil.memFree(codeBuf);
        }
    }

    private static void clearAndInitImage(VkCommandBuffer cmd, MemoryStack stack, long image) {
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                0, VK12.VK_ACCESS_TRANSFER_WRITE_BIT,
                VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue clearVal = VkClearColorValue.calloc(stack);
        clearVal.float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 1.0f);
        VkImageSubresourceRange range = VkImageSubresourceRange.calloc(stack)
                .aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
        VK12.vkCmdClearColorImage(cmd, image, VK12.VK_IMAGE_LAYOUT_GENERAL, clearVal, range);
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT | VK12.VK_ACCESS_SHADER_WRITE_BIT,
                VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    private static void clearAndInitImageZero(VkCommandBuffer cmd, MemoryStack stack, long image) {
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                0, VK12.VK_ACCESS_TRANSFER_WRITE_BIT,
                VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue clearVal = VkClearColorValue.calloc(stack);
        clearVal.float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
        VkImageSubresourceRange range = VkImageSubresourceRange.calloc(stack)
                .aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
        VK12.vkCmdClearColorImage(cmd, image, VK12.VK_IMAGE_LAYOUT_GENERAL, clearVal, range);
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    private static void clearHwHitImage(VkCommandBuffer cmd, MemoryStack stack, long image) {
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK12.VK_ACCESS_SHADER_READ_BIT, VK12.VK_ACCESS_TRANSFER_WRITE_BIT,
                VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue clearVal = VkClearColorValue.calloc(stack);
        clearVal.float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
        VkImageSubresourceRange range = VkImageSubresourceRange.calloc(stack)
                .aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
        VK12.vkCmdClearColorImage(cmd, image, VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearVal, range);
        transitionImage(cmd, stack, image,
                VK12.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    private static void transitionImage(
            VkCommandBuffer cmd, MemoryStack stack, long image,
            int oldLayout, int newLayout,
            int srcAccess, int dstAccess,
            int srcStage, int dstStage
    ) {
        VkImageMemoryBarrier.Buffer barrier = VkImageMemoryBarrier.calloc(1, stack);
        barrier.get(0)
                .sType$Default()
                .oldLayout(oldLayout)
                .newLayout(newLayout)
                .srcQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                .image(image)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess);
        barrier.get(0).subresourceRange()
                .aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
        VK12.vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, null, null, barrier);
    }

    private static void bind(VkDescriptorSetLayoutBinding b, int binding, int type) {
        b.binding(binding).descriptorType(type).descriptorCount(1).stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT);
    }

    private static VulkanCommandEncoder unwrapVulkanEncoder(CommandEncoder encoder) {
        if (encoder instanceof VulkanCommandEncoder vk) return vk;
        if (encoder instanceof FrontendCommandEncoder fe && fe.backend() instanceof VulkanCommandEncoder vk) return vk;
        return null;
    }

    private static long unwrapBuffer(GpuBuffer buf) { return (buf instanceof VulkanGpuBuffer vb) ? vb.vkBuffer() : 0L; }
    private static long unwrapImageView(GpuTextureView view) { return (view instanceof VulkanGpuTextureView vv) ? vv.vkImageView() : 0L; }
    private static long unwrapImage(GpuTexture tex) { return (tex instanceof VulkanGpuTexture vt) ? vt.vkImage() : 0L; }
    private static long unwrapSampler(GpuSampler samp) { return (samp instanceof VulkanGpuSampler vs) ? vs.vkSampler() : 0L; }

    private static byte[] readResource(String path) throws IOException {
        try (InputStream in = RaindioClientMod.class.getResourceAsStream(path)) {
            if (in == null) throw new IOException("Missing Compute SPIR-V resource: " + path);
            return in.readAllBytes();
        }
    }

    private static void checkVk(int result, String op) {
        if (result != VK12.VK_SUCCESS) throw new IllegalStateException("Vulkan call failed: " + op + " (VkResult=" + result + ")");
    }

    private void destroyOutputImage() {
        if (vkDevice == null) return;
        if (outImage != VK12.VK_NULL_HANDLE || hwHitImage != VK12.VK_NULL_HANDLE) {
            VK12.vkDeviceWaitIdle(vkDevice);
        }
        if (outView != VK12.VK_NULL_HANDLE) VK12.vkDestroyImageView(vkDevice, outView, null);
        if (outImage != VK12.VK_NULL_HANDLE) Vma.vmaDestroyImage(vmaAllocator, outImage, outAlloc);
        outImage = outView = VK12.VK_NULL_HANDLE;
        outAlloc = 0L;

        if (hwHitView != VK12.VK_NULL_HANDLE) VK12.vkDestroyImageView(vkDevice, hwHitView, null);
        if (hwHitImage != VK12.VK_NULL_HANDLE) Vma.vmaDestroyImage(vmaAllocator, hwHitImage, hwHitAlloc);
        hwHitImage = hwHitView = VK12.VK_NULL_HANDLE;
        hwHitAlloc = 0L;

        for (int i = 0; i < RING_SIZE; i++) {
            if (hwRayBufs[i] != VK12.VK_NULL_HANDLE) {
                Vma.vmaDestroyBuffer(vmaAllocator, hwRayBufs[i], hwRayAllocs[i]);
                hwRayBufs[i] = VK12.VK_NULL_HANDLE; hwRayAllocs[i] = 0L;
            }
            if (hwHitStagingBufs[i] != VK12.VK_NULL_HANDLE) {
                Vma.vmaDestroyBuffer(vmaAllocator, hwHitStagingBufs[i], hwHitStagingAllocs[i]);
                hwHitStagingBufs[i] = VK12.VK_NULL_HANDLE; hwHitStagingAllocs[i] = 0L;
            }
        }
        imageTransitioned = false;
        framesDispatched = 0L;
    }

    @Override
    public void close() {
        if (vkDevice != null) {
            VK12.vkDeviceWaitIdle(vkDevice);
            destroyOutputImage();
            if (pipeline != VK12.VK_NULL_HANDLE) { VK12.vkDestroyPipeline(vkDevice, pipeline, null); pipeline = VK12.VK_NULL_HANDLE; }
            if (pipeLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyPipelineLayout(vkDevice, pipeLayout, null); pipeLayout = VK12.VK_NULL_HANDLE; }
            if (descLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyDescriptorSetLayout(vkDevice, descLayout, null); descLayout = VK12.VK_NULL_HANDLE; }
            if (descriptorPool != VK12.VK_NULL_HANDLE) { VK12.vkDestroyDescriptorPool(vkDevice, descriptorPool, null); descriptorPool = VK12.VK_NULL_HANDLE; }
        }
        initialized = false;
        outWidth = outHeight = hwWidth = hwHeight = -1;
    }
}
