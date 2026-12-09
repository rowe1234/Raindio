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
import com.raindio.mixin.VulkanCommandEncoderAccessor;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.vulkan.VK12;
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
import org.lwjgl.vulkan.VkSamplerCreateInfo;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

/**
 * Native Vulkan 3D Froxel Volumetric Lighting Manager (Local Point-Light Volumetric Scattering):
 *   - 160x90x64 Exponential Camera-Frustum 3D Froxel Grid (0.45m .. 48m)
 *   - Pass 1 (froxel_inject.comp): Point-light Mie scattering + 3D Voxel DDA shadows + Stained-glass tint + Temporal EMA
 *   - Pass 2 (froxel_integrate.comp): Front-to-back 3D volumetric slice integration
 *   - Pass 3 (froxel_apply.comp): Hardware trilinear 3D froxel lookup composited onto HDR colortex0Scratch
 *   - Automatically skips with 0.00 ms GPU cost when no local point lights are active!
 */
public final class RaindioFroxelManager implements AutoCloseable {
    private static final String INJECT_SPV    = "/assets/raindio/shaders/spirv/compute/froxel_inject.comp.spv";
    private static final String INTEGRATE_SPV = "/assets/raindio/shaders/spirv/compute/froxel_integrate.comp.spv";
    private static final String APPLY_SPV     = "/assets/raindio/shaders/spirv/compute/froxel_apply.comp.spv";

    private static final int FROXEL_X = 160;
    private static final int FROXEL_Y = 90;
    private static final int FROXEL_Z = 64;
    private static final int RING_SIZE = 4;

    private VkDevice vkDevice;
    private long vmaAllocator;

    private long injectDescLayout = VK12.VK_NULL_HANDLE, injectPipeLayout = VK12.VK_NULL_HANDLE, injectPipeline = VK12.VK_NULL_HANDLE;
    private long integDescLayout  = VK12.VK_NULL_HANDLE, integPipeLayout  = VK12.VK_NULL_HANDLE, integPipeline  = VK12.VK_NULL_HANDLE;
    private long applyDescLayout  = VK12.VK_NULL_HANDLE, applyPipeLayout  = VK12.VK_NULL_HANDLE, applyPipeline  = VK12.VK_NULL_HANDLE;
    private long descriptorPool   = VK12.VK_NULL_HANDLE;
    private long froxelLinearSamp = VK12.VK_NULL_HANDLE;

    private final long[] injectDescSets = new long[RING_SIZE];
    private final long[] integDescSets  = new long[RING_SIZE];
    private final long[] applyDescSets  = new long[RING_SIZE];
    private int ringIndex = 0;

    private final long[] scatterImg = new long[2], scatterAlloc = new long[2], scatterView = new long[2];
    private long integImg = VK12.VK_NULL_HANDLE, integAlloc = 0L, integView = VK12.VK_NULL_HANDLE;
    private int froxelPingIdx = 0;
    private boolean froxel3DTransitioned = false;
    private boolean historyValid = false;

    private int applyW = -1, applyH = -1;
    private long applyOutImg = VK12.VK_NULL_HANDLE, applyOutAlloc = 0L, applyOutView = VK12.VK_NULL_HANDLE;
    private boolean applyImgTransitioned = false;

    private boolean initialized = false;
    private boolean unavailable = false;

    public boolean isAvailable() {
        return !unavailable;
    }

    public boolean dispatch(
            CommandEncoder encoder,
            RaindioAttachments att,
            RaindioUniformManager uniforms,
            RaindioPointLightManager pointLights,
            RaindioLpvManager lpv,
            boolean volumetricLightEnabled,
            int debugView
    ) {
        if (unavailable || debugView > 0 || att == null || uniforms == null
                || pointLights == null || !pointLights.isAvailable()
                || lpv == null || !lpv.isReady()) {
            return false;
        }
        // Instant 0.00ms skip when volumetric sunbeams are OFF and no local point lights are nearby
        if (!volumetricLightEnabled && pointLights.activeLightCount() <= 0) {
            historyValid = false;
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
                RaindioClientMod.LOGGER.error("[Raindio] Failed to initialize Froxel Volumetric Lighting pipeline.", t);
                close();
                return false;
            }
        }

        int w = att.width();
        int h = att.height();
        ensureApplyImage(w, h);
        if (applyOutView == VK12.VK_NULL_HANDLE) return false;

        VkCommandBuffer cmd = accessor.raindio$commandBuffer();
        if (cmd == null) return false;

        long frameUbo = unwrapBuffer(uniforms.frameBuffer());
        long lightSsbo = pointLights.activeLightSsbo();
        long hdrInView = unwrapImageView(att.colortex0ScratchView());
        long hdrDstImage = unwrapImage(att.colortex0Scratch());
        long d0View = unwrapImageView(att.depthtex0View());
        long nearestSamp = unwrapSampler(att.nearestClampSampler());
        if (frameUbo == 0L || lightSsbo == 0L || hdrInView == 0L || hdrDstImage == 0L || d0View == 0L) {
            return false;
        }

        int slot = ringIndex;
        ringIndex = (ringIndex + 1) % RING_SIZE;
        int prevIdx = froxelPingIdx;
        int curIdx = 1 - froxelPingIdx;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            if (!froxel3DTransitioned) {
                clearAndInit3D(cmd, stack, scatterImg[0]);
                clearAndInit3D(cmd, stack, scatterImg[1]);
                clearAndInit3D(cmd, stack, integImg);
                froxel3DTransitioned = true;
                historyValid = false;
            }
            if (!applyImgTransitioned) {
                clearAndInit2D(cmd, stack, applyOutImg);
                applyImgTransitioned = true;
            }

            VulkanCommandEncoder.memoryBarrier(cmd, stack);

            // 1. Froxel Point-Light Injection + 3D Voxel Shadows + Temporal EMA
            updateInjectSet(stack, injectDescSets[slot], frameUbo, lightSsbo,
                    lpv.voxelMaskView(), lpv.nearestRepeatSampler(),
                    scatterView[prevIdx], froxelLinearSamp, scatterView[curIdx]);
            IntBuffer pushBuf = stack.mallocInt(4);
            pushBuf.put(0, historyValid ? 1 : 0).put(1, volumetricLightEnabled ? 1 : 0).put(2, 0).put(3, 0);
            VK12.vkCmdBindPipeline(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE, injectPipeline);
            VK12.vkCmdPushConstants(cmd, injectPipeLayout, VK12.VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBuf);
            VK12.vkCmdBindDescriptorSets(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE,
                    injectPipeLayout, 0, stack.longs(injectDescSets[slot]), null);
            VK12.vkCmdDispatch(cmd, (FROXEL_X + 7) / 8, (FROXEL_Y + 7) / 8, (FROXEL_Z + 3) / 4);

            barrierCompute3D(cmd, stack, scatterImg[curIdx]);

            // 2. Front-to-Back Slice Integration (160x90x64)
            updateIntegSet(stack, integDescSets[slot], scatterView[curIdx], froxelLinearSamp, integView);
            VK12.vkCmdBindPipeline(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE, integPipeline);
            VK12.vkCmdBindDescriptorSets(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE,
                    integPipeLayout, 0, stack.longs(integDescSets[slot]), null);
            VK12.vkCmdDispatch(cmd, (FROXEL_X + 7) / 8, (FROXEL_Y + 7) / 8, 1);

            barrierCompute3D(cmd, stack, integImg);

            // 3. Hardware Trilinear Froxel Apply onto HDR colortex0Scratch
            updateApplySet(stack, applyDescSets[slot], frameUbo, hdrInView, d0View, nearestSamp,
                    integView, froxelLinearSamp, applyOutView);
            VK12.vkCmdBindPipeline(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE, applyPipeline);
            VK12.vkCmdBindDescriptorSets(cmd, VK12.VK_PIPELINE_BIND_POINT_COMPUTE,
                    applyPipeLayout, 0, stack.longs(applyDescSets[slot]), null);
            VK12.vkCmdDispatch(cmd, (applyW + 15) / 16, (applyH + 15) / 16, 1);

            transition2D(cmd, stack, applyOutImg,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK12.VK_ACCESS_SHADER_WRITE_BIT, VK12.VK_ACCESS_TRANSFER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);

            VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
            region.srcSubresource().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
            region.srcOffset().set(0, 0, 0);
            region.dstSubresource().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
            region.dstOffset().set(0, 0, 0);
            region.extent().set(applyW, applyH, 1);

            VK12.vkCmdCopyImage(cmd,
                    applyOutImg, VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    hdrDstImage, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    region);

            transition2D(cmd, stack, applyOutImg,
                    VK12.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_READ_BIT, VK12.VK_ACCESS_SHADER_WRITE_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            transition2D(cmd, stack, hdrDstImage,
                    VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                    VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                    VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        froxelPingIdx = curIdx;
        historyValid = true;
        return true;
    }

    private void initVulkan(VulkanDevice dev) throws IOException {
        this.vkDevice = dev.vkDevice();
        this.vmaAllocator = dev.vma();

        byte[] injectSpv = readResource(INJECT_SPV);
        byte[] integSpv  = readResource(INTEGRATE_SPV);
        byte[] applySpv  = readResource(APPLY_SPV);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer pHandle = stack.mallocLong(1);

            // Clamped trilinear 3D sampler for froxel volume
            VkSamplerCreateInfo sampInfo = VkSamplerCreateInfo.calloc(stack)
                    .sType$Default()
                    .magFilter(VK12.VK_FILTER_LINEAR)
                    .minFilter(VK12.VK_FILTER_LINEAR)
                    .mipmapMode(VK12.VK_SAMPLER_MIPMAP_MODE_NEAREST)
                    .addressModeU(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeV(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeW(VK12.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .maxAnisotropy(1.0f);
            checkVk(VK12.vkCreateSampler(vkDevice, sampInfo, null, pHandle), "vkCreateSampler(froxelLinear)");
            this.froxelLinearSamp = pHandle.get(0);

            VkPushConstantRange.Buffer pushRange = VkPushConstantRange.calloc(1, stack)
                    .stageFlags(VK12.VK_SHADER_STAGE_COMPUTE_BIT).offset(0).size(16);

            // 1. Inject layout: 0=UBO, 1=LightSSBO, 2=uVoxelMask, 3=uPrevFroxel, 4=uCurFroxel
            VkDescriptorSetLayoutBinding.Buffer iBindings = VkDescriptorSetLayoutBinding.calloc(5, stack);
            bind(iBindings.get(0), 0, VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            bind(iBindings.get(1), 1, VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            bind(iBindings.get(2), 2, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(iBindings.get(3), 3, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(iBindings.get(4), 4, VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            checkVk(VK12.vkCreateDescriptorSetLayout(vkDevice,
                    VkDescriptorSetLayoutCreateInfo.calloc(stack).sType$Default().pBindings(iBindings), null, pHandle), "layout(froxelInject)");
            this.injectDescLayout = pHandle.get(0);
            checkVk(VK12.vkCreatePipelineLayout(vkDevice,
                    VkPipelineLayoutCreateInfo.calloc(stack).sType$Default().pSetLayouts(stack.longs(injectDescLayout)).pPushConstantRanges(pushRange),
                    null, pHandle), "pipeLayout(froxelInject)");
            this.injectPipeLayout = pHandle.get(0);
            this.injectPipeline = createComputePipeline(stack, injectSpv, injectPipeLayout);

            // 2. Integrate layout: 0=uScatterFroxel, 1=uIntegratedFroxel
            VkDescriptorSetLayoutBinding.Buffer gBindings = VkDescriptorSetLayoutBinding.calloc(2, stack);
            bind(gBindings.get(0), 0, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(gBindings.get(1), 1, VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            checkVk(VK12.vkCreateDescriptorSetLayout(vkDevice,
                    VkDescriptorSetLayoutCreateInfo.calloc(stack).sType$Default().pBindings(gBindings), null, pHandle), "layout(froxelInteg)");
            this.integDescLayout = pHandle.get(0);
            checkVk(VK12.vkCreatePipelineLayout(vkDevice,
                    VkPipelineLayoutCreateInfo.calloc(stack).sType$Default().pSetLayouts(stack.longs(integDescLayout)),
                    null, pHandle), "pipeLayout(froxelInteg)");
            this.integPipeLayout = pHandle.get(0);
            this.integPipeline = createComputePipeline(stack, integSpv, integPipeLayout);

            // 3. Apply layout: 0=UBO, 1=uHdrIn, 2=depthtex0, 3=uIntegratedFroxel, 4=uHdrOut
            VkDescriptorSetLayoutBinding.Buffer aBindings = VkDescriptorSetLayoutBinding.calloc(5, stack);
            bind(aBindings.get(0), 0, VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            bind(aBindings.get(1), 1, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(aBindings.get(2), 2, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(aBindings.get(3), 3, VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            bind(aBindings.get(4), 4, VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            checkVk(VK12.vkCreateDescriptorSetLayout(vkDevice,
                    VkDescriptorSetLayoutCreateInfo.calloc(stack).sType$Default().pBindings(aBindings), null, pHandle), "layout(froxelApply)");
            this.applyDescLayout = pHandle.get(0);
            checkVk(VK12.vkCreatePipelineLayout(vkDevice,
                    VkPipelineLayoutCreateInfo.calloc(stack).sType$Default().pSetLayouts(stack.longs(applyDescLayout)),
                    null, pHandle), "pipeLayout(froxelApply)");
            this.applyPipeLayout = pHandle.get(0);
            this.applyPipeline = createComputePipeline(stack, applySpv, applyPipeLayout);

            VkDescriptorPoolSize.Buffer poolSizes = VkDescriptorPoolSize.calloc(4, stack);
            poolSizes.get(0).type(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(RING_SIZE * 2);
            poolSizes.get(1).type(VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(RING_SIZE);
            poolSizes.get(2).type(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(RING_SIZE * 6);
            poolSizes.get(3).type(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(RING_SIZE * 3);
            checkVk(VK12.vkCreateDescriptorPool(vkDevice,
                    VkDescriptorPoolCreateInfo.calloc(stack).sType$Default().maxSets(RING_SIZE * 3).pPoolSizes(poolSizes),
                    null, pHandle), "pool(froxel)");
            this.descriptorPool = pHandle.get(0);

            allocateSets(stack, injectDescLayout, injectDescSets);
            allocateSets(stack, integDescLayout, integDescSets);
            allocateSets(stack, applyDescLayout, applyDescSets);

            for (int i = 0; i < 2; i++) {
                long[] s3 = create3DImage(stack, FROXEL_X, FROXEL_Y, FROXEL_Z);
                scatterImg[i] = s3[0]; scatterAlloc[i] = s3[1]; scatterView[i] = s3[2];
            }
            long[] i3 = create3DImage(stack, FROXEL_X, FROXEL_Y, FROXEL_Z);
            integImg = i3[0]; integAlloc = i3[1]; integView = i3[2];
        }

        this.initialized = true;
        RaindioClientMod.LOGGER.info("[Raindio] Initialized Native Vulkan 3D Froxel Volumetric Lighting ({}x{}x{}).", FROXEL_X, FROXEL_Y, FROXEL_Z);
    }

    private void ensureApplyImage(int w, int h) {
        int safeW = Math.max(2, w), safeH = Math.max(2, h);
        if (safeW == applyW && safeH == applyH && applyOutImg != VK12.VK_NULL_HANDLE) return;
        if (vkDevice != null && applyOutImg != VK12.VK_NULL_HANDLE) {
            VK12.vkDeviceWaitIdle(vkDevice);
            VK12.vkDestroyImageView(vkDevice, applyOutView, null);
            Vma.vmaDestroyImage(vmaAllocator, applyOutImg, applyOutAlloc);
            applyOutImg = applyOutView = VK12.VK_NULL_HANDLE; applyOutAlloc = 0L;
        }
        applyW = safeW; applyH = safeH;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imgInfo = VkImageCreateInfo.calloc(stack)
                    .sType$Default().imageType(VK12.VK_IMAGE_TYPE_2D)
                    .format(VK12.VK_FORMAT_R16G16B16A16_SFLOAT)
                    .mipLevels(1).arrayLayers(1).samples(VK12.VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK12.VK_IMAGE_TILING_OPTIMAL)
                    .usage(VK12.VK_IMAGE_USAGE_STORAGE_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK12.VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK12.VK_IMAGE_LAYOUT_UNDEFINED);
            imgInfo.extent().set(safeW, safeH, 1);
            VmaAllocationCreateInfo allocInfo = VmaAllocationCreateInfo.calloc(stack).usage(Vma.VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            LongBuffer pImg = stack.mallocLong(1);
            PointerBuffer pAlloc = stack.mallocPointer(1);
            checkVk(Vma.vmaCreateImage(vmaAllocator, imgInfo, allocInfo, pImg, pAlloc, null), "vmaCreateImage(froxelApply)");
            applyOutImg = pImg.get(0); applyOutAlloc = pAlloc.get(0);

            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType$Default().image(applyOutImg).viewType(VK12.VK_IMAGE_VIEW_TYPE_2D)
                    .format(VK12.VK_FORMAT_R16G16B16A16_SFLOAT);
            viewInfo.subresourceRange().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
            LongBuffer pView = stack.mallocLong(1);
            checkVk(VK12.vkCreateImageView(vkDevice, viewInfo, null, pView), "vkCreateImageView(froxelApply)");
            applyOutView = pView.get(0);
        }
        applyImgTransitioned = false;
    }

    private long[] create3DImage(MemoryStack stack, int w, int h, int d) {
        VkImageCreateInfo imgInfo = VkImageCreateInfo.calloc(stack)
                .sType$Default().imageType(VK12.VK_IMAGE_TYPE_3D)
                .format(VK12.VK_FORMAT_R16G16B16A16_SFLOAT)
                .mipLevels(1).arrayLayers(1).samples(VK12.VK_SAMPLE_COUNT_1_BIT)
                .tiling(VK12.VK_IMAGE_TILING_OPTIMAL)
                .usage(VK12.VK_IMAGE_USAGE_SAMPLED_BIT | VK12.VK_IMAGE_USAGE_STORAGE_BIT | VK12.VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .sharingMode(VK12.VK_SHARING_MODE_EXCLUSIVE)
                .initialLayout(VK12.VK_IMAGE_LAYOUT_UNDEFINED);
        imgInfo.extent().set(w, h, d);
        VmaAllocationCreateInfo allocInfo = VmaAllocationCreateInfo.calloc(stack).usage(Vma.VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        LongBuffer pImg = stack.mallocLong(1);
        PointerBuffer pAlloc = stack.mallocPointer(1);
        checkVk(Vma.vmaCreateImage(vmaAllocator, imgInfo, allocInfo, pImg, pAlloc, null), "vmaCreateImage(froxel3D)");
        long img = pImg.get(0), alloc = pAlloc.get(0);

        VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                .sType$Default().image(img).viewType(VK12.VK_IMAGE_VIEW_TYPE_3D)
                .format(VK12.VK_FORMAT_R16G16B16A16_SFLOAT);
        viewInfo.subresourceRange().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        LongBuffer pView = stack.mallocLong(1);
        checkVk(VK12.vkCreateImageView(vkDevice, viewInfo, null, pView), "vkCreateImageView(froxel3D)");
        return new long[] { img, alloc, pView.get(0) };
    }

    private void updateInjectSet(MemoryStack stack, long set, long ubo, long ssbo, long vMaskView, long vMaskSamp,
                                 long prevView, long linSamp, long curStorageView) {
        VkDescriptorBufferInfo.Buffer uboInfo = VkDescriptorBufferInfo.calloc(1, stack).buffer(ubo).offset(0).range(RaindioUniformManager.FRAME_UBO_SIZE);
        VkDescriptorBufferInfo.Buffer ssboInfo = VkDescriptorBufferInfo.calloc(1, stack).buffer(ssbo).offset(0).range(RaindioPointLightManager.lightSsboBytes());
        VkDescriptorImageInfo.Buffer imgs = VkDescriptorImageInfo.calloc(3, stack);
        imgs.get(0).sampler(vMaskSamp).imageView(vMaskView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(1).sampler(linSamp).imageView(prevView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(2).sampler(VK12.VK_NULL_HANDLE).imageView(curStorageView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);

        VkWriteDescriptorSet.Buffer w = VkWriteDescriptorSet.calloc(5, stack);
        w.get(0).sType$Default().dstSet(set).dstBinding(0).descriptorType(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(1).pBufferInfo(uboInfo);
        w.get(1).sType$Default().dstSet(set).dstBinding(1).descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(1).pBufferInfo(ssboInfo);
        w.get(2).sType$Default().dstSet(set).dstBinding(2).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(0), 1));
        w.get(3).sType$Default().dstSet(set).dstBinding(3).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(1), 1));
        w.get(4).sType$Default().dstSet(set).dstBinding(4).descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(2), 1));
        VK12.vkUpdateDescriptorSets(vkDevice, w, null);
    }

    private void updateIntegSet(MemoryStack stack, long set, long scatterInView, long linSamp, long integOutView) {
        VkDescriptorImageInfo.Buffer imgs = VkDescriptorImageInfo.calloc(2, stack);
        imgs.get(0).sampler(linSamp).imageView(scatterInView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(1).sampler(VK12.VK_NULL_HANDLE).imageView(integOutView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);

        VkWriteDescriptorSet.Buffer w = VkWriteDescriptorSet.calloc(2, stack);
        w.get(0).sType$Default().dstSet(set).dstBinding(0).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(0), 1));
        w.get(1).sType$Default().dstSet(set).dstBinding(1).descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(1), 1));
        VK12.vkUpdateDescriptorSets(vkDevice, w, null);
    }

    private void updateApplySet(MemoryStack stack, long set, long ubo, long hdrInView, long d0View, long nearSamp,
                                long integInView, long linSamp, long outStorageView) {
        VkDescriptorBufferInfo.Buffer uboInfo = VkDescriptorBufferInfo.calloc(1, stack).buffer(ubo).offset(0).range(RaindioUniformManager.FRAME_UBO_SIZE);
        VkDescriptorImageInfo.Buffer imgs = VkDescriptorImageInfo.calloc(4, stack);
        imgs.get(0).sampler(nearSamp).imageView(hdrInView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(1).sampler(nearSamp).imageView(d0View).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(2).sampler(linSamp).imageView(integInView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);
        imgs.get(3).sampler(VK12.VK_NULL_HANDLE).imageView(outStorageView).imageLayout(VK12.VK_IMAGE_LAYOUT_GENERAL);

        VkWriteDescriptorSet.Buffer w = VkWriteDescriptorSet.calloc(5, stack);
        w.get(0).sType$Default().dstSet(set).dstBinding(0).descriptorType(VK12.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(1).pBufferInfo(uboInfo);
        w.get(1).sType$Default().dstSet(set).dstBinding(1).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(0), 1));
        w.get(2).sType$Default().dstSet(set).dstBinding(2).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(1), 1));
        w.get(3).sType$Default().dstSet(set).dstBinding(3).descriptorType(VK12.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(2), 1));
        w.get(4).sType$Default().dstSet(set).dstBinding(4).descriptorType(VK12.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(1).pImageInfo(VkDescriptorImageInfo.create(imgs.address(3), 1));
        VK12.vkUpdateDescriptorSets(vkDevice, w, null);
    }

    private void allocateSets(MemoryStack stack, long layout, long[] outSets) {
        LongBuffer layouts = stack.mallocLong(RING_SIZE);
        for (int i = 0; i < RING_SIZE; i++) layouts.put(i, layout);
        LongBuffer setsOut = stack.mallocLong(RING_SIZE);
        checkVk(VK12.vkAllocateDescriptorSets(vkDevice,
                VkDescriptorSetAllocateInfo.calloc(stack).sType$Default().descriptorPool(descriptorPool).pSetLayouts(layouts), setsOut), "allocSets(froxel)");
        for (int i = 0; i < RING_SIZE; i++) outSets[i] = setsOut.get(i);
    }

    private long createComputePipeline(MemoryStack stack, byte[] spvBytes, long pLayout) {
        ByteBuffer codeBuf = MemoryUtil.memAlloc(spvBytes.length);
        long mod = VK12.VK_NULL_HANDLE;
        try {
            codeBuf.put(spvBytes).flip();
            LongBuffer pMod = stack.mallocLong(1);
            checkVk(VK12.vkCreateShaderModule(vkDevice, VkShaderModuleCreateInfo.calloc(stack).sType$Default().pCode(codeBuf), null, pMod), "shaderMod(froxel)");
            mod = pMod.get(0);
            VkPipelineShaderStageCreateInfo stage = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType$Default().stage(VK12.VK_SHADER_STAGE_COMPUTE_BIT).module(mod).pName(stack.UTF8("main"));
            VkComputePipelineCreateInfo.Buffer ci = VkComputePipelineCreateInfo.calloc(1, stack);
            ci.get(0).sType$Default().stage(stage).layout(pLayout);
            LongBuffer pPipe = stack.mallocLong(1);
            checkVk(VK12.vkCreateComputePipelines(vkDevice, VK12.VK_NULL_HANDLE, ci, null, pPipe), "computePipe(froxel)");
            return pPipe.get(0);
        } finally {
            if (mod != VK12.VK_NULL_HANDLE) VK12.vkDestroyShaderModule(vkDevice, mod, null);
            MemoryUtil.memFree(codeBuf);
        }
    }

    private static void clearAndInit3D(VkCommandBuffer cmd, MemoryStack stack, long image) {
        transition2D(cmd, stack, image, VK12.VK_IMAGE_LAYOUT_UNDEFINED, VK12.VK_IMAGE_LAYOUT_GENERAL,
                0, VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK12.VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue cv = VkClearColorValue.calloc(stack);
        cv.float32(0, 0f).float32(1, 0f).float32(2, 0f).float32(3, 0f);
        VkImageSubresourceRange r = VkImageSubresourceRange.calloc(stack).aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        VK12.vkCmdClearColorImage(cmd, image, VK12.VK_IMAGE_LAYOUT_GENERAL, cv, r);
        transition2D(cmd, stack, image, VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                VK12.VK_ACCESS_TRANSFER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT | VK12.VK_ACCESS_SHADER_WRITE_BIT,
                VK12.VK_PIPELINE_STAGE_TRANSFER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    private static void clearAndInit2D(VkCommandBuffer cmd, MemoryStack stack, long image) {
        clearAndInit3D(cmd, stack, image);
    }

    private static void barrierCompute3D(VkCommandBuffer cmd, MemoryStack stack, long image) {
        transition2D(cmd, stack, image, VK12.VK_IMAGE_LAYOUT_GENERAL, VK12.VK_IMAGE_LAYOUT_GENERAL,
                VK12.VK_ACCESS_SHADER_WRITE_BIT, VK12.VK_ACCESS_SHADER_READ_BIT,
                VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK12.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    private static void transition2D(VkCommandBuffer cmd, MemoryStack stack, long image, int oldL, int newL,
                                     int srcA, int dstA, int srcS, int dstS) {
        VkImageMemoryBarrier.Buffer b = VkImageMemoryBarrier.calloc(1, stack);
        b.get(0).sType$Default().oldLayout(oldL).newLayout(newL)
                .srcQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED).dstQueueFamilyIndex(VK12.VK_QUEUE_FAMILY_IGNORED)
                .image(image).srcAccessMask(srcA).dstAccessMask(dstA);
        b.get(0).subresourceRange().aspectMask(VK12.VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        VK12.vkCmdPipelineBarrier(cmd, srcS, dstS, 0, null, null, b);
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
    private static long unwrapImageView(GpuTextureView v) { return (v instanceof VulkanGpuTextureView vv) ? vv.vkImageView() : 0L; }
    private static long unwrapImage(GpuTexture t) { return (t instanceof VulkanGpuTexture vt) ? vt.vkImage() : 0L; }
    private static long unwrapSampler(GpuSampler s) { return (s instanceof VulkanGpuSampler vs) ? vs.vkSampler() : 0L; }

    private static byte[] readResource(String path) throws IOException {
        try (InputStream in = RaindioClientMod.class.getResourceAsStream(path)) {
            if (in == null) throw new IOException("Missing Froxel SPIR-V resource: " + path);
            return in.readAllBytes();
        }
    }

    private static void checkVk(int res, String op) {
        if (res != VK12.VK_SUCCESS) throw new IllegalStateException("Vulkan failed: " + op + " (" + res + ")");
    }

    @Override
    public void close() {
        if (vkDevice != null) {
            VK12.vkDeviceWaitIdle(vkDevice);
            for (int i = 0; i < 2; i++) {
                if (scatterView[i] != VK12.VK_NULL_HANDLE) { VK12.vkDestroyImageView(vkDevice, scatterView[i], null); scatterView[i] = VK12.VK_NULL_HANDLE; }
                if (scatterImg[i] != VK12.VK_NULL_HANDLE)  { Vma.vmaDestroyImage(vmaAllocator, scatterImg[i], scatterAlloc[i]); scatterImg[i] = VK12.VK_NULL_HANDLE; }
            }
            if (integView != VK12.VK_NULL_HANDLE)    { VK12.vkDestroyImageView(vkDevice, integView, null); integView = VK12.VK_NULL_HANDLE; }
            if (integImg != VK12.VK_NULL_HANDLE)     { Vma.vmaDestroyImage(vmaAllocator, integImg, integAlloc); integImg = VK12.VK_NULL_HANDLE; }
            if (applyOutView != VK12.VK_NULL_HANDLE) { VK12.vkDestroyImageView(vkDevice, applyOutView, null); applyOutView = VK12.VK_NULL_HANDLE; }
            if (applyOutImg != VK12.VK_NULL_HANDLE)  { Vma.vmaDestroyImage(vmaAllocator, applyOutImg, applyOutAlloc); applyOutImg = VK12.VK_NULL_HANDLE; }
            if (injectPipeline != VK12.VK_NULL_HANDLE)   { VK12.vkDestroyPipeline(vkDevice, injectPipeline, null); injectPipeline = VK12.VK_NULL_HANDLE; }
            if (injectPipeLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyPipelineLayout(vkDevice, injectPipeLayout, null); injectPipeLayout = VK12.VK_NULL_HANDLE; }
            if (injectDescLayout != VK12.VK_NULL_HANDLE) { VK12.vkDestroyDescriptorSetLayout(vkDevice, injectDescLayout, null); injectDescLayout = VK12.VK_NULL_HANDLE; }
            if (integPipeline != VK12.VK_NULL_HANDLE)    { VK12.vkDestroyPipeline(vkDevice, integPipeline, null); integPipeline = VK12.VK_NULL_HANDLE; }
            if (integPipeLayout != VK12.VK_NULL_HANDLE)  { VK12.vkDestroyPipelineLayout(vkDevice, integPipeLayout, null); integPipeLayout = VK12.VK_NULL_HANDLE; }
            if (integDescLayout != VK12.VK_NULL_HANDLE)  { VK12.vkDestroyDescriptorSetLayout(vkDevice, integDescLayout, null); integDescLayout = VK12.VK_NULL_HANDLE; }
            if (applyPipeline != VK12.VK_NULL_HANDLE)    { VK12.vkDestroyPipeline(vkDevice, applyPipeline, null); applyPipeline = VK12.VK_NULL_HANDLE; }
            if (applyPipeLayout != VK12.VK_NULL_HANDLE)  { VK12.vkDestroyPipelineLayout(vkDevice, applyPipeLayout, null); applyPipeLayout = VK12.VK_NULL_HANDLE; }
            if (applyDescLayout != VK12.VK_NULL_HANDLE)  { VK12.vkDestroyDescriptorSetLayout(vkDevice, applyDescLayout, null); applyDescLayout = VK12.VK_NULL_HANDLE; }
            if (froxelLinearSamp != VK12.VK_NULL_HANDLE) { VK12.vkDestroySampler(vkDevice, froxelLinearSamp, null); froxelLinearSamp = VK12.VK_NULL_HANDLE; }
            if (descriptorPool != VK12.VK_NULL_HANDLE)   { VK12.vkDestroyDescriptorPool(vkDevice, descriptorPool, null); descriptorPool = VK12.VK_NULL_HANDLE; }
        }
        initialized = false;
        froxel3DTransitioned = false;
        applyImgTransitioned = false;
        historyValid = false;
    }
}
