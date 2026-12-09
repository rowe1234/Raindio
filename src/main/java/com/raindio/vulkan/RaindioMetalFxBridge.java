package com.raindio.vulkan;

import com.raindio.RaindioClientMod;
import java.util.Locale;

/**
 * JNI bridge to Apple Silicon's native MetalFX Temporal Upscaler (MTLFXTemporalScaler).
 * Shares libraindio_metal_rt.dylib and operates zero-copy on MTLDevice / MTLCommandQueue / MTLTexture
 * handles exported directly from MoltenVK via VK_EXT_metal_objects.
 */
public final class RaindioMetalFxBridge {
    private static volatile boolean initialized = false;

    private RaindioMetalFxBridge() {}

    public static boolean isMacAppleSilicon() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        return os.contains("mac") && (arch.contains("aarch64") || arch.contains("arm64"));
    }

    public static synchronized boolean init(long mtlDevicePtr, long mtlQueuePtr) {
        if (initialized) return true;
        if (!isMacAppleSilicon() || mtlDevicePtr == 0L || mtlQueuePtr == 0L) {
            return false;
        }
        if (!RaindioMetalRtBridge.ensureLibraryLoaded()) {
            return false;
        }
        try {
            initialized = nativeInit(mtlDevicePtr, mtlQueuePtr);
            if (initialized) {
                RaindioClientMod.LOGGER.info("[Raindio MetalFX] Zero-copy MTLFXTemporalScaler initialized on Apple Silicon!");
            } else {
                RaindioClientMod.LOGGER.info("[Raindio MetalFX] MTLFXTemporalScaler unsupported on this device; falling back to TAAU.");
            }
            return initialized;
        } catch (Throwable t) {
            RaindioClientMod.LOGGER.warn("[Raindio MetalFX] Native init failed; falling back to TAAU.", t);
            initialized = false;
            return false;
        }
    }

    public static boolean isInitialized() {
        return initialized;
    }

    public static boolean encode(
            long colorTexPtr,
            long depthTexPtr,
            long motionTexPtr,
            long outTexPtr,
            int inW,
            int inH,
            int outW,
            int outH,
            float jitterX,
            float jitterY,
            boolean resetHistory
    ) {
        if (!initialized) return false;
        return nativeEncode(
                colorTexPtr, depthTexPtr, motionTexPtr, outTexPtr,
                inW, inH, outW, outH, jitterX, jitterY, resetHistory
        );
    }

    public static synchronized void shutdown() {
        if (initialized) {
            try {
                nativeShutdown();
            } catch (Throwable ignored) {
            }
            initialized = false;
        }
    }

    private static native boolean nativeInit(long mtlDevicePtr, long mtlQueuePtr);

    private static native boolean nativeEncode(
            long colorTexPtr,
            long depthTexPtr,
            long motionTexPtr,
            long outTexPtr,
            int inW,
            int inH,
            int outW,
            int outH,
            float jitterX,
            float jitterY,
            boolean resetHistory
    );

    private static native void nativeShutdown();
}
