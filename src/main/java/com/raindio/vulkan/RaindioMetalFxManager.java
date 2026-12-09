package com.raindio.vulkan;

import com.mojang.renderpearl.api.commands.CommandEncoder;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuBuffer;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import com.raindio.RaindioClientMod;
import com.raindio.mixin.VulkanCommandEncoderAccessor;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.vulkan.EXTMetalObjects;
import org.lwjgl.vulkan.VK12;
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
import org.lwjgl.vulkan.VkExportMetalCommandQueueInfoEXT;
import org.lwjgl.vulkan.VkExportMetalDeviceInfoEXT;
import org.lwjgl.vulkan.VkExportMetalObjectCreateInfoEXT;
import org.lwjgl.vulkan.VkExportMetalObjectsInfoEXT;
import org.lwjgl.vulkan.VkExportMetalTextureInfoEXT;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkSamplerCreateInfo;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

/**
 * Zero-copy macOS Apple Silicon MetalFX Temporal Upscaler (MTLFXTemporalScaler) manager.
 *
 * Architecture (Zero CPU Copy, Zero CPU Stall, Strict GPU FIFO Order):
 *   1. Dispatches Vulkan compute shader `motion_vectors.comp` -> `fxMotionImg` (RG16F).
 *   2. GPU-copies `colortex0Scratch` -> `fxColorImg` (RGBA16F) and `depthtex0` -> `fxDepthImg` (D32F).
 *      All 4 `fx*` images are created with `VkExportMetalObjectCreateInfoEXT` and exported ONCE per
 *      resize to native `id<MTLTexture>` handles via `VK_EXT_metal_objects`.
 *   3. Calls `vkEncoder.submit()` to flush Vulkan commands onto MoltenVK's shared `id<MTLCommandQueue>`.
 *   4. Immediately encodes `MTLFXTemporalScaler` onto the EXACT SAME exported `id<MTLCommandQueue>`
 *      (strict Metal FIFO ordering on GPU — zero CPU wait!) writing native display-res HDR to `fxOutImg`.
 *   5. Copies `fxOutImg` -> `att.taaHistoryWriteTexture()` in the next Vulkan command buffer.
 *
 * Automatically falls back to TAAU on non-macOS, Intel Macs, or when VK_EXT_metal_objects is absent.
 */
public final class RaindioMetalFxManager implements AutoCloseable {
    private static final String MOTION_SPV = "/assets/raindio/shaders/spirv/compute/motion_vectors.comp.spv";
    private static final int RING_SIZE = 4;

    private static Field cachedBackendField;

    private VkDevice vkDevice;
    private long vmaAllocator = 0L;

    private long nearestSampler = VK12.VK_NULL_HANDLE;
    private long descLayout     = VK12.VK_NULL_HANDLE;
    private long pipeLayout     = VK12.VK_NULL_HANDLE;
    private long motionPipeline = VK12.VK_NULL_HANDLE;
    private long descPool       = VK12.VK_NULL_HANDLE;
    private final long[] descSets = new long[RING_SIZE];
    private int ringIndex = 0;

    // Exportable Vulkan images (each created with VkExportMetalObjectCreateInfoEXT) + cached id<MTLTexture> pointers
    private int curInW = -1, curInH = -1, curOutW = -1, curOutH = -1;
    private long fxColorImg = 0L, fxColorAlloc = 0L, fxColorMtlPtr = 0L;
    private long fxDepthImg = 0L, fxDepthAlloc = 0L, fxDepthMtlPtr = 0L;
    private long fxMotionImg = 0L, fxMotionAlloc = 0L, fxMotionView = 0L, fxMotionMtlPtr = 0L;
    private long fxOutImg = 0L, fxOutAlloc = 0L, fxOutMtlPtr = 0L;
    private boolean imagesTransitioned = false;
    private boolean needsReset = true;

    private boolean initialized = false;
    private boolean unavailable = !RaindioMetalFxBridge.isMacAppleSilicon();

    public boolean isAvailable() {
        return !unavailable;
    }

    /**
     * Runs motion vector generation + zero-copy MetalFX Temporal Upscaling from internal HDR
     * (`colortex0Scratch`) to native display resolution HDR (`att.taaHistoryWriteTexture()`).
     *
     * @return true if MetalFX succeeded; false if caller should fall back to Vulkan TAAU.
     */
    public boolean dispatch(
            CommandEncoder encoder,
            RaindioAttachments att,
            RaindioUniformManager uniforms
    ) {
        if (unavailable || encoder == null || att == null || uniforms == null) {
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
                if (!initVulkanAndMetal(dev)) {
                    unavailable = true;
                    close();
                    return false;
                }
                initialized = true;
            } catch (Throwable t) {
                RaindioClientMod.LOGGER.warn("[Raindio MetalFX] Initialization failed; falling back to TAAU.", t);
                unavailable = true;
                close();
                return false;
            }
        }

        int inW = att.width();
        int inH = att.height();
        int outW = att.displayWidth();
        int outH = att.displayHeight();
        if (inW <= 0 || inH <= 0 || outW <= 0 || outH <= 0) return false;

        long frameUbo = unwrapBuffer(uniforms.frameBuffer());
        long srcColorImg = unwrapImage(att.colortex0Scratch());
        long srcDepthImg = unwrapImage(att.depthtex0());
        long srcDepthView = unwrapImageView(att.depthtex0View());
        long dstOutImg = unwrapImage(att.taaHistoryWriteTexture());
        if (frameUbo == 0L || srcColorImg == 0L || srcDepthImg == 0L || srcDepthView == 0L || dstOutImg == 0L) {
            return false;
        }

        try {
            ensureTextures(inW, inH, outW, outH);
            if (fxColorMtlPtr == 0L || fxDepthMtlPtr == 0L || fxMotionMtlPtr == 0L || fxOutMtlPtr == 0L) {
                return false;
            }
        } catch (Throwable t) {
            RaindioClientMod.LOGGER.warn("[Raindio MetalFX] Texture allocation/export failed; falling back to TAAU.", t);
            unavailable = true;
            close();
            return false;
        }

        VkCommandBuffer cmd = accessor.raindio$commandBuffer();
        if (cmd == null) return false;

        int slot = ringIndex;
        ringIndex = (ringIndex + 1) % RING_SIZE;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            if (!imagesTransitioned) {
                transitionImage(cmd, stack, fxColorImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                        VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                        0, VK12.VK_ACCESS_TRANSFER_WRITE_BIT | VK12.VK_ACCESS_SHADER_READ_BIT,
                        VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT | VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                transitionImage(cmd, stack, fxDepthImg, VK12.VK_IMAGE_ASPECT_DEPTH_BIT,
                        VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                        0, VK12.VK_ACCESS_TRANSFER_WRITE_BIT | VK12.VK_ACCESS_SHADER_READ_BIT,
                        VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT | VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                transitionImage(cmd, stack, fxMotionImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                        VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                        0, VK12.VK_ACCESS_SHADER_WRITE_BIT | VK12.VK_ACCESS_SHADER_READ_BIT,
                        VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                transitionImage(cmd, stack, fxOutImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                        VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                        0, VK12.VK_ACCESS_TRANSFER_READ_BIT | VK12.VK_ACCESS_SHADER_WRITE_BIT,
                        VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT | VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                imagesTransitioned = true;
            }

            // 1. Dispatch motion_vectors.comp -> fxMotionImg (RG16F)
            updateMotionDescriptorSet(stack, descSets[slot], frameUbo, srcDepthView, fxMotionView);
            VK12.vkCmdBindPipeline(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE, motionPipeline);
            VK12.vkCmdBindDescriptorSets(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeLayout, 0, stack.longs(descSets[slot]), null);
            VK12.vkCmdDispatch(cmd, (inW + 15) / 16, (inH + 15) / 16, 1);

            // 2. GPU-copy internal HDR color & depth into exportable MetalFX textures (UMA < 0.06ms)
            copyImage2D(cmd, stack, srcColorImg, fxColorImg, inW, inH, VK12.VK_IMAGE_ASPECT_COLOR_BIT);
            copyImage2D(cmd, stack, srcDepthImg, fxDepthImg, inW, inH, VK12.VK_IMAGE_ASPECT_DEPTH_BIT);

            // Flush all writes before handing off on the shared MTLCommandQueue
            transitionImage(cmd, stack, fxColorImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_MEMORY_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            transitionImage(cmd, stack, fxDepthImg, VK12.VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_MEMORY_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            transitionImage(cmd, stack, fxMotionImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_SHADER_WRITE_BIT, VK12.VK_ACCESS_MEMORY_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }

        // 3. Submit Vulkan command buffer onto MoltenVK's shared MTLCommandQueue (zero CPU stall!)
        vkEncoder.submit();

        // 4. Encode MTLFXTemporalScaler onto the EXACT SAME FIFO MTLCommandQueue
        boolean reset = needsReset || uniforms.cameraTeleported();
        boolean ok = RaindioMetalFxBridge.encode(
                fxColorMtlPtr, fxDepthMtlPtr, fxMotionMtlPtr, fxOutMtlPtr,
                inW, inH, outW, outH,
                uniforms.currentJitterPixelsX(), uniforms.currentJitterPixelsY(),
                reset
        );
        if (!ok) {
            return false;
        }
        needsReset = false;

        // 5. Open next Vulkan command buffer (executes strictly AFTER MetalFX on shared MTLCommandQueue)
        //    and GPU-copy native display-res HDR fxOutImg -> att.taaHistoryWriteTexture()
        VkCommandBuffer postCmd = accessor.raindio$commandBuffer();
        if (postCmd == null) return false;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            transitionImage(postCmd, stack, fxOutImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_MEMORY_WRITE_BIT, VK12.VK_ACCESS_TRANSFER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);
            copyImage2D(postCmd, stack, fxOutImg, dstOutImg, outW, outH, VK12.VK_IMAGE_ASPECT_COLOR_BIT);
            transitionImage(postCmd, stack, dstOutImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK12.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        return true;
    }

    private boolean initVulkanAndMetal(VulkanDevice dev) throws IOException {
        this.vkDevice = dev.vkDevice();
        this.vmaAllocator = dev.vma();

        if (!vkDevice.getCapabilities().VK_EXT_metal_objects) {
            RaindioClientMod.LOGGER.info("[Raindio MetalFX] VK_EXT_metal_objects not enabled on VkDevice; falling back to TAAU.");
            return false;
        }

        long mtlDevicePtr;
        long mtlQueuePtr;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkExportMetalDeviceInfoEXT devInfo = VkExportMetalDeviceInfoEXT.calloc(stack)
                    .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT);
            VkExportMetalCommandQueueInfoEXT queueInfo = VkExportMetalCommandQueueInfoEXT.calloc(stack)
                    .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT)
                    .pNext(devInfo.address())
                    .queue(dev.graphicsQueue().vkQueue());
            VkExportMetalObjectsInfoEXT exportInfo = VkExportMetalObjectsInfoEXT.calloc(stack)
                    .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT)
                    .pNext(queueInfo.address());

            EXTMetalObjects.vkExportMetalObjectsEXT(vkDevice, exportInfo);
            mtlDevicePtr = devInfo.mtlDevice();
            mtlQueuePtr = queueInfo.mtlCommandQueue();
        }

        if (!RaindioMetalFxBridge.init(mtlDevicePtr, mtlQueuePtr)) {
            return false;
        }

        byte[] motionSpv = readResource(MOTION_SPV);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer pHandle = stack.mallocLong(1);

            VkSamplerCreateInfo sampInfo = VkSamplerCreateInfo.calloc(stack)
                    .sType$Default()
                    .magFilter(VK12.VK_FILTER_NEAREST).minFilter(VK12.VK_FILTER_NEAREST)
                    .mipmapMode(VK12.VK_SAMPLER_MIPMAP_MODE_NEAREST)
                    .addressModeU(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeV(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeW(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .maxLod(1.0f);
            checkVk(VK12.vkCreateSampler(vkDevice, sampInfo, null, pHandle), "vkCreateSampler(metalfx)");
            this.nearestSampler = pHandle.get(0);

            VkDescriptorSetLayoutBinding.Buffer bindings = VkDescriptorSetLayoutBinding.calloc(3, stack);
            bindings.get(0).binding(0).descriptorType(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                    .descriptorCount(1).stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(1).binding(1).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    .descriptorCount(1).stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT);
            bindings.get(2).binding(2).descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                    .descriptorCount(1).stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT);

            VkDescriptorSetLayoutCreateInfo dlInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType$Default().pBindings(bindings);
            checkVk(VK12.vkCreateDescriptorSetLayout(vkDevice, dlInfo, null, pHandle), "vkCreateDescriptorSetLayout(metalfx)");
            this.descLayout = pHandle.get(0);

            VkPipelineLayoutCreateInfo plInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType$Default().pSetLayouts(stack.longs(descLayout));
            checkVk(VK12.vkCreatePipelineLayout(vkDevice, plInfo, null, pHandle), "vkCreatePipelineLayout(metalfx)");
            this.pipeLayout = pHandle.get(0);

            this.motionPipeline = createComputePipeline(stack, motionSpv, pipeLayout);

            VkDescriptorPoolSize.Buffer poolSizes = VkDescriptorPoolSize.calloc(3, stack);
            poolSizes.get(0).type(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(RING_SIZE);
            poolSizes.get(1).type(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(RING_SIZE);
            poolSizes.get(2).type(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(RING_SIZE);

            VkDescriptorPoolCreateInfo poolInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType$Default().maxSets(RING_SIZE).pPoolSizes(poolSizes);
            checkVk(VK12.vkCreateDescriptorPool(vkDevice, poolInfo, null, pHandle), "vkCreateDescriptorPool(metalfx)");
            this.descPool = pHandle.get(0);

            LongBuffer layouts = stack.mallocLong(RING_SIZE);
            for (int i = 0; i < RING_SIZE; i++) layouts.put(i, descLayout);
            VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType$Default().descriptorPool(descPool).pSetLayouts(layouts);
            LongBuffer setsOut = stack.mallocLong(RING_SIZE);
            checkVk(VK12.vkAllocateDescriptorSets(vkDevice, allocInfo, setsOut), "vkAllocateDescriptorSets(metalfx)");
            for (int i = 0; i < RING_SIZE; i++) descSets[i] = setsOut.get(i);
        }
        return true;
    }

    private void ensureTextures(int inW, int inH, int outW, int outH) {
        if (curInW == inW && curInH == inH && curOutW == outW && curOutH == outH && fxOutImg != 0L) {
            return;
        }
        if (vkDevice != null) {
            VK12.vkDeviceWaitIdle(vkDevice);
        }
        destroyTextures();

        try (MemoryStack stack = MemoryStack.stackPush()) {
            int colorUsage = VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK12.VK_IMAGE_USAGE_SAMPLED_BIT;
            long[] c = createExportable2DImage(stack, inW, inH, VK12.VK_FORMAT_R16G16B16A16_SFLOAT, colorUsage);
            fxColorImg = c[0]; fxColorAlloc = c[1];
            fxColorMtlPtr = exportMetalTexture(stack, fxColorImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT);

            int depthUsage = VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK12.VK_IMAGE_USAGE_SAMPLED_BIT;
            long[] d = createExportable2DImage(stack, inW, inH, VK12.VK_FORMAT_D32_SFLOAT, depthUsage);
            fxDepthImg = d[0]; fxDepthAlloc = d[1];
            fxDepthMtlPtr = exportMetalTexture(stack, fxDepthImg, VK12.VK_IMAGE_ASPECT_DEPTH_BIT);

            int motionUsage = VK12.VK_IMAGE_USAGE_STORAGE_BIT | VK12.VK_IMAGE_USAGE_SAMPLED_BIT;
            long[] m = createExportable2DImage(stack, inW, inH, VK12.VK_FORMAT_R16G16_SFLOAT, motionUsage);
            fxMotionImg = m[0]; fxMotionAlloc = m[1];
            fxMotionView = createImageView(stack, fxMotionImg, VK12.VK_FORMAT_R16G16_SFLOAT, VK12.VK_IMAGE_ASPECT_COLOR_BIT);
            fxMotionMtlPtr = exportMetalTexture(stack, fxMotionImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT);

            int outUsage = VK12.VK_IMAGE_USAGE_STORAGE_BIT | VK12.VK_IMAGE_USAGE_SAMPLED_BIT
                    | VK12.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK12.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            long[] o = createExportable2DImage(stack, outW, outH, VK12.VK_FORMAT_R16G16B16A16_SFLOAT, outUsage);
            fxOutImg = o[0]; fxOutAlloc = o[1];
            fxOutMtlPtr = exportMetalTexture(stack, fxOutImg, VK12.VK_IMAGE_ASPECT_COLOR_BIT);
        }

        curInW = inW; curInH = inH; curOutW = outW; curOutH = outH;
        imagesTransitioned = false;
        needsReset = true;
    }

    private long[] createExportable2DImage(MemoryStack stack, int w, int h, int format, int usage) {
        VkExportMetalObjectCreateInfoEXT exportCreate = VkExportMetalObjectCreateInfoEXT.calloc(stack)
                .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT)
                .exportObjectType(EXTMetalObjects.VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT);

        VkImageCreateInfo imgInfo = VkImageCreateInfo.calloc(stack)
                .sType$Default()
                .pNext(exportCreate.address())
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
        checkVk(Vma.vmaCreateImage(vmaAllocator, imgInfo, allocInfo, pImg, pAlloc, null), "vmaCreateImage(metalfx)");
        return new long[] { pImg.get(0), pAlloc.get(0) };
    }

    private long createImageView(MemoryStack stack, long image, int format, int aspect) {
        VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                .sType$Default().image(image).viewType(VK12.VK_IMAGE_VIEW_TYPE_2D).format(format);
        viewInfo.subresourceRange().aspectMask(aspect).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        LongBuffer pView = stack.mallocLong(1);
        checkVk(VK12.vkCreateImageView(vkDevice, viewInfo, null, pView), "vkCreateImageView(metalfx)");
        return pView.get(0);
    }

    private long exportMetalTexture(MemoryStack stack, long vkImage, int aspect) {
        VkExportMetalTextureInfoEXT texInfo = VkExportMetalTextureInfoEXT.calloc(stack)
                .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT)
                .image(vkImage)
                .plane(aspect);
        VkExportMetalObjectsInfoEXT exportInfo = VkExportMetalObjectsInfoEXT.calloc(stack)
                .sType(EXTMetalObjects.VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT)
                .pNext(texInfo.address());
        EXTMetalObjects.vkExportMetalObjectsEXT(vkDevice, exportInfo);
        return texInfo.mtlTexture();
    }

    private void updateMotionDescriptorSet(MemoryStack stack, long set, long frameUbo, long depthView, long motionView) {
        VkDescriptorBufferInfo.Buffer uboInfo = VkDescriptorBufferInfo.calloc(1, stack)
                .buffer(frameUbo).offset(0).range(RaindioUniformManager.FRAME_UBO_SIZE);
        VkDescriptorImageInfo.Buffer depthInfo = VkDescriptorImageInfo.calloc(1, stack)
                .sampler(nearestSampler).imageView(depthView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        VkDescriptorImageInfo.Buffer outInfo = VkDescriptorImageInfo.calloc(1, stack)
                .sampler(VK12.VK_NULL_HANDLE).imageView(motionView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);

        VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(3, stack);
        writes.get(0).sType$Default().dstSet(set).dstBinding(0)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(1).pBufferInfo(uboInfo);
        writes.get(1).sType$Default().dstSet(set).dstBinding(1)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(depthInfo);
        writes.get(2).sType$Default().dstSet(set).dstBinding(2)
                .descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(1).pImageInfo(outInfo);
        VK12.vkUpdateDescriptorSets(vkDevice, writes, null);
    }

    private static void copyImage2D(VkCommandBuffer cmd, MemoryStack stack, long src, long dst, int w, int h, int aspect) {
        VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
        region.srcSubresource().aspectMask(aspect).mipLevel(0).baseArrayLayer(0).layerCount(1);
        region.srcOffset().set(0, 0, 0);
        region.dstSubresource().aspectMask(aspect).mipLevel(0).baseArrayLayer(0).layerCount(1);
        region.dstOffset().set(0, 0, 0);
        region.extent().set(w, h, 1);
        VK12.vkCmdCopyImage(cmd, src, VK12.VK_IMAGE_LAYOUT_GENERAL, dst, VK12.VK_IMAGE_LAYOUT_GENERAL, region);
    }

    private static void transitionImage(
            VkCommandBuffer cmd, MemoryStack stack, long image, int aspect,
            int oldLayout, int newLayout, int srcAccess, int dstAccess, int srcStage, int dstStage
    ) {
        VkImageMemoryBarrier.Buffer b = VkImageMemoryBarrier.calloc(1, stack)
                .sType$Default()
                .oldLayout(oldLayout).newLayout(newLayout)
                .srcQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                .image(image)
                .srcAccessMask(srcAccess).dstAccessMask(dstAccess);
        b.subresourceRange().aspectMask(aspect).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        VK12.vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, null, null, b);
    }

    private long createComputePipeline(MemoryStack stack, byte[] spv, long layout) {
        ByteBuffer code = stack.malloc(spv.length);
        code.put(spv).flip();
        VkShaderModuleCreateInfo modInfo = VkShaderModuleCreateInfo.calloc(stack).sType$Default().pCode(code);
        LongBuffer pMod = stack.mallocLong(1);
        checkVk(VK12.vkCreateShaderModule(vkDevice, modInfo, null, pMod), "vkCreateShaderModule(metalfx)");
        long mod = pMod.get(0);
        try {
            VkPipelineShaderStageCreateInfo stage = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType$Default().stage(VK12.VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(mod).pName(stack.UTF8("main"));
            VkComputePipelineCreateInfo.Buffer pipeInfo = VkComputePipelineCreateInfo.calloc(1, stack);
            pipeInfo.get(0).sType$Default().stage(stage).layout(layout);
            LongBuffer pPipe = stack.mallocLong(1);
            checkVk(VK12.vkCreateComputePipelines(vkDevice, VK12.VK_NULL_HANDLE, pipeInfo, null, pPipe), "vkCreateComputePipelines(metalfx)");
            return pPipe.get(0);
        } finally {
            if (mod != VK12.VK_NULL_HANDLE) VK12.vkDestroyShaderModule(vkDevice, mod, null);
        }
    }

    private static byte[] readResource(String path) throws IOException {
        try (InputStream in = RaindioMetalFxManager.class.getResourceAsStream(path)) {
            if (in == null) throw new IOException("Missing SPIR-V resource: " + path);
            return in.readAllBytes();
        }
    }

    private static void checkVk(int res, String op) {
        if (res != VK12.VK_SUCCESS) {
            throw new IllegalStateException(op + " failed with VkResult=" + res);
        }
    }

    private static VulkanCommandEncoder unwrapVulkanEncoder(CommandEncoder encoder) {
        if (encoder == null) return null;
        try {
            if (cachedBackendField == null) {
                Field f = encoder.getClass().getDeclaredField("backend");
                f.setAccessible(true);
                cachedBackendField = f;
            }
            Object backend = cachedBackendField.get(encoder);
            return (backend instanceof VulkanCommandEncoder vk) ? vk : null;
        } catch (Throwable t) {
            return null;
        }
    }

    private static long unwrapBuffer(com.mojang.renderpearl.api.buffers.GpuBuffer buf) {
        return (buf instanceof VulkanGpuBuffer vb) ? vb.vkBuffer() : 0L;
    }

    private static long unwrapImage(GpuTexture tex) {
        return (tex instanceof VulkanGpuTexture vt) ? vt.vkImage() : 0L;
    }

    private static long unwrapImageView(GpuTextureView view) {
        return (view instanceof VulkanGpuTextureView vv) ? vv.vkImageView() : 0L;
    }

    private void destroyTextures() {
        if (vkDevice != null && fxMotionView != 0L) {
            VK12.vkDestroyImageView(vkDevice, fxMotionView, null);
            fxMotionView = 0L;
        }
        if (vmaAllocator != 0L) {
            if (fxColorImg != 0L)  { Vma.vmaDestroyImage(vmaAllocator, fxColorImg, fxColorAlloc);   fxColorImg = 0L;  fxColorAlloc = 0L; }
            if (fxDepthImg != 0L)  { Vma.vmaDestroyImage(vmaAllocator, fxDepthImg, fxDepthAlloc);   fxDepthImg = 0L;  fxDepthAlloc = 0L; }
            if (fxMotionImg != 0L) { Vma.vmaDestroyImage(vmaAllocator, fxMotionImg, fxMotionAlloc); fxMotionImg = 0L; fxMotionAlloc = 0L; }
            if (fxOutImg != 0L)    { Vma.vmaDestroyImage(vmaAllocator, fxOutImg, fxOutAlloc);       fxOutImg = 0L;    fxOutAlloc = 0L; }
        }
        fxColorMtlPtr = fxDepthMtlPtr = fxMotionMtlPtr = fxOutMtlPtr = 0L;
        curInW = curInH = curOutW = curOutH = -1;
        imagesTransitioned = false;
    }

    @Override
    public void close() {
        if (vkDevice != null) {
            try { VK12.vkDeviceWaitIdle(vkDevice); } catch (Throwable ignored) {}
        }
        RaindioMetalFxBridge.shutdown();
        destroyTextures();
        if (vkDevice != null) {
            if (motionPipeline != VK12.VK_NULL_HANDLE) { VK12.vkDestroyPipeline(vkDevice, motionPipeline, null); motionPipeline = VK12.VK_NULL_HANDLE; }
            if (pipeLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyPipelineLayout(vkDevice, pipeLayout, null); pipeLayout = VK12.VK_NULL_HANDLE; }
            if (descLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyDescriptorSetLayout(vkDevice, descLayout, null); descLayout = VK12.VK_NULL_HANDLE; }
            if (descPool != VK12.VK_NULL_HANDLE) { VK12.vkDestroyDescriptorPool(vkDevice, descPool, null); descPool = VK12.VK_NULL_HANDLE; }
            if (nearestSampler != VK12.VK_NULL_HANDLE) { VK12.vkDestroySampler(vkDevice, nearestSampler, null); nearestSampler = VK12.VK_NULL_HANDLE; }
        }
        vkDevice = null;
        vmaAllocator = 0L;
        initialized = false;
    }
}
