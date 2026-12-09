package com.raindio.mixin;

import com.mojang.renderpearl.api.device.BackendCreationException;
import com.mojang.renderpearl.backend.vulkan.VulkanBackend;
import com.mojang.renderpearl.backend.vulkan.VulkanPhysicalDevice;
import com.mojang.renderpearl.backend.vulkan.init.FeatureSet;
import com.raindio.RaindioClientMod;
import java.util.Locale;
import java.util.Set;
import org.lwjgl.vulkan.EXTMetalObjects;
import org.lwjgl.vulkan.VkDevice;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * On macOS (MoltenVK), safely appends VK_EXT_metal_objects to RenderPearl's Vulkan device extensions
 * when supported by the physical device, enabling zero-copy GPU interop with Apple MetalFX Temporal Scaler.
 */
@Mixin(value = VulkanBackend.class, remap = false)
public abstract class VulkanBackendMixin {
    private static final boolean IS_MACOS =
            System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("mac");

    @Shadow
    private static VkDevice createDevice(FeatureSet featureSet, VulkanPhysicalDevice physicalDevice)
            throws BackendCreationException {
        throw new AssertionError();
    }

    @Redirect(
            method = "createDevice(Lcom/mojang/renderpearl/api/device/GpuDebugOptions;)Lcom/mojang/renderpearl/api/device/GpuDevice;",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/renderpearl/backend/vulkan/VulkanBackend;createDevice(Lcom/mojang/renderpearl/backend/vulkan/init/FeatureSet;Lcom/mojang/renderpearl/backend/vulkan/VulkanPhysicalDevice;)Lorg/lwjgl/vulkan/VkDevice;"
            )
    )
    private VkDevice raindio$enableMetalObjectsExtension(
            FeatureSet featureSet,
            VulkanPhysicalDevice physicalDevice
    ) throws BackendCreationException {
        FeatureSet effective = featureSet;
        if (IS_MACOS && featureSet != null && physicalDevice != null) {
            try {
                if (physicalDevice.hasDeviceExtension(EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME)) {
                    RaindioClientMod.LOGGER.info(
                            "[Raindio MetalFX] Enabling {} on MoltenVK device for zero-copy MetalFX Temporal Upscaler.",
                            EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME
                    );
                    effective = featureSet.composite(new FeatureSet(
                            "raindio_metal_objects",
                            Set.of(EXTMetalObjects.VK_EXT_METAL_OBJECTS_EXTENSION_NAME),
                            Set.of()
                    ));
                }
            } catch (Throwable t) {
                RaindioClientMod.LOGGER.warn("[Raindio MetalFX] Could not append VK_EXT_metal_objects; falling back to TAAU.", t);
            }
        }
        return createDevice(effective, physicalDevice);
    }
}
